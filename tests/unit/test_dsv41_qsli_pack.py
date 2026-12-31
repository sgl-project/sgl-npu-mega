from pathlib import Path
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sgl_npu_mega.integration import mxfp4_pad
from sgl_npu_mega.integration.mxfp4_pad import pack_qsli_pa_bbnd_k

ASCENDC_SRC = (
    Path(__file__).resolve().parents[2]
    / "sgl_npu_mega"
    / "operators"
    / "ascendc"
    / "src"
)


def _reference_radix_topk_u16(
    scores: list[int], k_want: int, *, write_valid_cnt: bool = False
) -> tuple[list[int], int]:
    """Bit-exact scalar model of ``dsv41::vf_radix_topk_u16<WriteValidCnt>``."""
    n_valid = len(scores)
    assert 1 <= k_want < n_valid <= 17408
    bottom_k = n_valid - k_want + 1

    # Pass 1: 256-bin cumulative histogram on high byte.
    hi_hist = [0] * 256
    for v in scores:
        hi_hist[(v >> 8) & 0xFF] += 1
    cum = 0
    ht = 0
    prev_cum = 0
    for b in range(256):
        if cum + hi_hist[b] >= bottom_k:
            ht = b
            prev_cum = cum
            break
        cum += hi_hist[b]
    next_k = bottom_k - prev_cum

    # Pass 2: 256-bin cumulative histogram on low byte where hi == ht.
    lo_hist = [0] * 256
    for v in scores:
        if ((v >> 8) & 0xFF) == ht:
            lo_hist[v & 0xFF] += 1
    cum_lo = 0
    lt = 0
    l_at_lt = 0
    for b in range(256):
        cum_lo += lo_hist[b]
        if cum_lo >= next_k:
            lt = b
            l_at_lt = cum_lo
            break

    kth = (ht << 8) | lt
    if write_valid_cnt:
        raw_need_eq = (l_at_lt - next_k) + 1
        n_valid_out = (k_want - raw_need_eq) if kth == 0 else k_want
        allow_eq = kth > 0
    else:
        n_valid_out = k_want
        allow_eq = True

    out_pos = [p for p, v in enumerate(scores) if v > kth]
    if allow_eq:
        out_pos.extend(p for p, v in enumerate(scores) if v == kth)
    return out_pos[:k_want], n_valid_out


class QsliPackTest(unittest.TestCase):
    def tearDown(self):
        mxfp4_pad.reset_for_tests()

    def test_pack_separate_pa_rows(self):
        pages, rows = 2, 16
        k = torch.arange(pages * rows * 64, dtype=torch.int32).to(torch.uint8).reshape(
            pages, rows, 1, 64
        )
        scale = torch.arange(pages * rows * 4, dtype=torch.int32).to(torch.uint8).reshape(
            pages, rows, 1, 4
        )
        packed, descale = pack_qsli_pa_bbnd_k(k, scale)
        self.assertIsNone(descale)
        self.assertEqual(tuple(packed.shape), (pages, rows // 8, 544))
        block = 1
        token0 = block * 8
        self.assertTrue(torch.equal(packed[0, block, :512], k[0, token0 : token0 + 8].reshape(512)))
        self.assertTrue(
            torch.equal(packed[0, block, 512:], scale[0, token0 : token0 + 8].reshape(32))
        )

    def test_already_packed_drops_descale(self):
        packed_in = torch.zeros(2, 2, 544, dtype=torch.uint8)
        packed, descale = pack_qsli_pa_bbnd_k(packed_in, torch.ones(2, 16, 1, 4, dtype=torch.uint8))
        self.assertIsNone(descale)
        self.assertEqual(tuple(packed.shape), (2, 2, 544))

    def test_legacy_wrapper_packs_and_clears_descale(self):
        seen = {}

        def original(q, k, *args, **kwargs):
            seen["k"] = k
            seen["descale_k"] = kwargs.get("descale_k")
            return "ok"

        module = SimpleNamespace(quant_sparse_lightning_indexer_dsl=original)
        with patch.object(mxfp4_pad, "_qsli_legacy_packed_abi", return_value=True):
            wrapped = mxfp4_pad._wrap_qsli_dsl(original)
            k = torch.zeros(1, 8, 1, 64, dtype=torch.uint8)
            scale = torch.ones(1, 8, 1, 4, dtype=torch.uint8)
            self.assertEqual(
                wrapped(
                    torch.zeros(1, 32, 64, dtype=torch.uint8),
                    k,
                    layout_k="PA_BBND",
                    descale_k=scale,
                ),
                "ok",
            )
        self.assertEqual(tuple(seen["k"].shape), (1, 1, 544))
        self.assertIsNone(seen["descale_k"])
        self.assertTrue(mxfp4_pad._bind_qsli(module))
        self.assertTrue(getattr(module.quant_sparse_lightning_indexer_dsl, mxfp4_pad._QSLI_WRAP_FLAG))


class IndexerRadixTopKSharedHelperTests(unittest.TestCase):
    def test_both_indexers_share_common_radix_topk_header(self):
        shared = ASCENDC_SRC / "common" / "indexer_radix_topk.h"
        qli = (
            ASCENDC_SRC
            / "quant_lightning_indexer"
            / "op_kernel"
            / "quant_lightning_indexer_kernel.h"
        )
        qsli = (
            ASCENDC_SRC
            / "quant_sparse_lightning_indexer"
            / "op_kernel"
            / "quant_sparse_lightning_indexer_kernel.h"
        )
        self.assertTrue(shared.is_file())
        shared_src = shared.read_text(encoding="utf-8")
        self.assertIn("vf_radix_topk_u16", shared_src)
        self.assertIn("vf_bitonic_sort_u32_512", shared_src)
        for path in (qli, qsli):
            src = path.read_text(encoding="utf-8")
            self.assertIn('#include "indexer_radix_topk.h"', src)
            self.assertNotIn("void vf_radix_topk_u16(", src)
            self.assertNotIn("void vf_bitonic_sort_u32_512(", src)

    def test_radix_topk_ties_at_cutoff_are_position_stable(self):
        # 5 strict winners + 10 tied at cutoff 0x4200; k_want=8 must take all 5 strict
        # winners in ascending position order, followed by the first 3 tied positions.
        scores = [0x1000] * 32
        strict_pos = [3, 9, 14, 21, 29]
        tied_pos = [1, 4, 7, 11, 15, 18, 22, 25, 27, 30]
        for idx, p in enumerate(strict_pos):
            scores[p] = 0x5000 + idx
        for p in tied_pos:
            scores[p] = 0x4200

        dense_pos, dense_cnt = _reference_radix_topk_u16(scores, 8, write_valid_cnt=False)
        sparse_pos, sparse_cnt = _reference_radix_topk_u16(scores, 8, write_valid_cnt=True)
        expected = strict_pos + tied_pos[:3]
        self.assertEqual(dense_pos, expected)
        self.assertEqual(sparse_pos, expected)
        self.assertEqual(dense_cnt, 8)
        self.assertEqual(sparse_cnt, 8)

    def test_radix_topk_zero_score_padding_sparse_vs_dense(self):
        # Only 3 positive scores among 64 candidates with k_want=8 -> kth == 0.
        scores = [0] * 64
        pos_hits = [5, 17, 42]
        scores[5], scores[17], scores[42] = 0x3C00, 0x4000, 0x3800

        # Sparse (WriteValidCnt=true): masks out kth==0 ties and reports exact n_valid=3.
        sparse_pos, sparse_cnt = _reference_radix_topk_u16(scores, 8, write_valid_cnt=True)
        self.assertEqual(sparse_cnt, 3)
        self.assertEqual(sparse_pos, pos_hits)

        # Dense (WriteValidCnt=false): emits all k_want=8 slots (3 winners + first 5 zeros).
        dense_pos, dense_cnt = _reference_radix_topk_u16(scores, 8, write_valid_cnt=False)
        self.assertEqual(dense_cnt, 8)
        self.assertEqual(dense_pos, pos_hits + [0, 1, 2, 3, 4])

    def test_radix_topk_max_dense_candidate_count_17408(self):
        # Dense QLI Stage 2b upper bound: n_valid = kMaxCandBlocks = 17408, k_want = 2048.
        n_valid = 17408
        k_want = 2048
        scores = [(i * 37) % 1000 + 1 for i in range(n_valid)]
        # Plant 1024 strict winners (high byte 0xFE) and 2048 tied cutoff items (0x8000).
        strict_pos = list(range(0, 1024 * 8, 8))
        tied_pos = list(range(1, 2048 * 8, 8))
        for p in strict_pos:
            scores[p] = 0xFE00 + (p & 0xFF)
        for p in tied_pos:
            scores[p] = 0x8000
        # Force latest causal block (17407) to +inf (0xFF80), matching QLI Stage 2b.
        scores[n_valid - 1] = 0xFF80

        out_pos, out_cnt = _reference_radix_topk_u16(scores, k_want, write_valid_cnt=False)
        self.assertEqual(out_cnt, k_want)
        self.assertEqual(len(out_pos), k_want)
        expected_strict = strict_pos + [n_valid - 1]
        self.assertEqual(out_pos[: len(expected_strict)], expected_strict)
        self.assertEqual(out_pos[len(expected_strict) :], tied_pos[: k_want - len(expected_strict)])
