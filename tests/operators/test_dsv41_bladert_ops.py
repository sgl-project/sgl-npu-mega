#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Consolidated BladeRT ABI-4 operator descriptor, DAG, and artifact tests for DeepSeek-V4.1-Flash.

Usage:
    python3 tests/operators/test_dsv41_bladert_ops.py          # CPU-only descriptor + 4-topology DAG check
    python3 tests/operators/test_dsv41_bladert_ops.py --npu    # Also verify compiled 4 .so + 27 .o artifacts
"""

from __future__ import annotations

import argparse
import ctypes as ct
import sys
import unittest
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sgl_npu_mega.operators.ascendc import _dsv41_abi4 as abi4
from sgl_npu_mega.operators.ascendc import draft_native as dn
from sgl_npu_mega.operators.ascendc import kv_compressor as kvc
from sgl_npu_mega.operators.ascendc import quant_lightning_indexer as indexer_mod
from sgl_npu_mega.operators.ascendc import quant_sparse_lightning_indexer as sparse_indexer_mod
from sgl_npu_mega.operators.ascendc import target_aux_native as tax
from sgl_npu_mega.operators.ascendc import target_verify_native as tvn


class _MockTensor:
    _next_ptr = 0x100000

    def __init__(self, shape: tuple[int, ...], dtype: str = "float32", ptr: int | None = None):
        self.shape = tuple(shape)
        self.dtype = f"torch.{dtype}"
        if ptr is None:
            _MockTensor._next_ptr += 4096
            self._ptr = _MockTensor._next_ptr
        else:
            self._ptr = ptr

    def data_ptr(self) -> int:
        return self._ptr

    def is_contiguous(self) -> bool:
        return True

    def detach(self) -> _MockTensor:
        return _MockTensor(self.shape, self.dtype.removeprefix("torch."), ptr=self._ptr)

    def _mock_empty(self, shape: tuple[int, ...], dt_name: str) -> _MockTensor:
        return _MockTensor(tuple(shape), dt_name)


class _MockOpNode:
    def __init__(self, op_name: str, inputs: list[Any], outputs: list[Any], bundle: dict[str, Any]):
        self.op_name = op_name
        self.inputs = inputs
        self.outputs = outputs
        self.bundle = bundle
        self.control_predecessors: tuple[int, ...] = ()

    @classmethod
    def from_capture(cls, op_name: str, inputs: list[Any], outputs: list[Any], bundle: dict[str, Any]):
        return cls(op_name, inputs, outputs, bundle)


class _MockCapture:
    def __init__(self):
        self._nodes: list[_MockOpNode] = []
        self.retained: list[Any] = []

    def record(self, node: _MockOpNode):
        self._nodes.append(node)
        return node.outputs[0] if len(node.outputs) == 1 else tuple(node.outputs)

    def retain_output(self, tensor: Any) -> None:
        self.retained.append(tensor)


def _mock_bundle_factory(elf_path: Path, manifest: dict[str, Any], *, reuse_workspace: bool = False):
    return {"elf": str(elf_path), "manifest": manifest, "reuse_workspace": reuse_workspace}


def _mock_windows() -> list[int]:
    return [0x10000 + i * 0x1000 for i in range(8)]


class Dsv41Abi4DescriptorTests(unittest.TestCase):
    """Pure-Python bit-layout and contract checks for all 27 BladeRT ABI-4 kernels."""

    def test_u64_and_f32_roundtrip(self):
        val = (1 << 63) | 0xDEADBEEF
        self.assertEqual(abi4.i64_to_u64(abi4.u64_to_i64(val)), val)
        self.assertAlmostEqual(abi4.u32_to_f32(abi4.f32_to_u32(1e-6)), 1e-6, places=10)
        self.assertEqual(abi4.pack_u32_pair(0x11223344, 0x55667788), 0x5566778811223344)

    def test_qli_tp8_rejects_incomplete_windows(self):
        for wins in (None, _mock_windows()[:-1], [0, *_mock_windows()[1:]]):
            with self.subTest(windows=wins), self.assertRaises(ValueError):
                indexer_mod.pack_quant_lightning_indexer_params_list(
                    t=6, bs=1, max_pages=1088, cmp_ratio=1, max_idx_pages=2176,
                    tp_world=8, windows=wins,
                )

    def test_qli_tp8_sharding_thresholds(self):
        def threshold(bs, emit, **kwargs):
            return indexer_mod.pack_quant_lightning_indexer_params_list(
                t=kwargs.pop("t", 6 * bs), bs=bs, max_pages=1088, max_idx_pages=2176,
                cmp_ratio=1 if emit else 2, emit_candidates=emit, use_positions=emit,
                tp_world=8, windows=_mock_windows(), **kwargs,
            )[12:14]

        for bs, compressed, full in ((1, 288, 416), (2, 192, 224), (4, 112, 112), (8, 80, 80)):
            with self.subTest(bs=bs):
                self.assertEqual(threshold(bs, False), [32, compressed])
                self.assertEqual(threshold(bs, True), [32, full])
        self.assertEqual(threshold(1, True, s8_min_tiles=64), [64, 0])
        self.assertEqual(threshold(1, True, s8_min_tiles=0), [0, 0])
        self.assertEqual(threshold(1, True, t=4), [32, 0])
        self.assertEqual(threshold(1, False, topk=128), [32, 0])
        self.assertEqual(threshold(3, False), [32, 0])

    def test_indexer_param_and_manifest_contracts(self):
        q_p = indexer_mod.pack_quant_lightning_indexer_params_list(
            t=48, bs=8, max_pages=1088, cmp_ratio=2, max_idx_pages=2048, emit_candidates=False
        )
        self.assertEqual(len(q_p), indexer_mod.QUANT_LIGHTNING_INDEXER_PARAMS_LEN)
        self.assertEqual(q_p[:6], [48, 8, 1088, 2, 512, 0])
        wins = _mock_windows()
        q_p8 = indexer_mod.pack_quant_lightning_indexer_params_list(
            t=48, bs=8, max_pages=1088, cmp_ratio=1, max_idx_pages=2048,
            emit_candidates=True, tp_rank=3, tp_world=8, windows=wins,
        )
        self.assertEqual(len(q_p8), indexer_mod.QUANT_LIGHTNING_INDEXER_TP8_PARAMS_LEN)
        self.assertEqual(q_p8[10:14], [3, 8, 32, 80])
        unpacked_wins = [
            (q_p8[16 + 2 * i] & 0xFFFFFFFF) | ((q_p8[17 + 2 * i] & 0xFFFFFFFF) << 32)
            for i in range(8)
        ]
        self.assertEqual(unpacked_wins, wins)
        qm = indexer_mod.build_quant_lightning_indexer_manifest(t=48, topk=512, cand_topk_blocks=2048)
        self.assertEqual(qm["abi"], 4)
        self.assertEqual(
            qm["kernel"]["workspace_sizes"],
            [indexer_mod.QUANT_LIGHTNING_INDEXER_WORKSPACE_BYTES],
        )

        qs_p = sparse_indexer_mod.pack_quant_sparse_lightning_indexer_params_list(48, 8, 1088, 2048)
        self.assertEqual(len(qs_p), sparse_indexer_mod.QUANT_SPARSE_LIGHTNING_INDEXER_PARAMS_LEN)
        self.assertEqual(qs_p[:4], [48, 8, 1088, 512])
        qsm = sparse_indexer_mod.build_quant_sparse_lightning_indexer_manifest(num_tokens=48)
        self.assertEqual(
            qsm["kernel"]["workspace_sizes"],
            [sparse_indexer_mod.QUANT_SPARSE_LIGHTNING_INDEXER_WS_BYTES],
        )

        kc_p = kvc.pack_kv_compressor_params_list(48, 8, 32, 4, 16, cmp_ratio=2)
        self.assertEqual(kc_p, [48, 8, 32, 4, 16, 2, 0, 0])
        kcm = kvc.build_kv_compressor_manifest(t_cmp=32, state_shape=[16, 4, 1024])
        self.assertEqual(kcm["kernel"]["workspace_sizes"], [kvc.KV_COMPRESSOR_WS_BYTES])

    def test_target_aux_descriptors(self):
        wins = _mock_windows()
        eng = tax.pack_engram_hash_gather_desc_words(
            token_map=1, mult=2, primes=3, offsets=4, t0=5, s0=6, t1=7, s1=8,
            b0=9, b1=10, g0_bounds=11, g1_bounds=12, windows=wins,
            num_tokens=24, bs=4, rank=3, vocab_size=129280, ids_is_i32=True,
        )
        self.assertEqual(len(eng), tax.ENGRAM_DESC_WORDS)
        self.assertEqual(eng[12:20], wins)
        self.assertEqual(eng[20:25], [24, 4, 3, 129280, 1])

        mhc = tax.pack_mhc_boundary_desc_words(
            fn_dual=1, base=2, scale=3, norm=4, qk=5,
            mode=tax.MHC_MODE_M2_ENGRAM_MB, num_tokens=24, kv_slot=1,
        )
        self.assertEqual(len(mhc), tax.MHC_DESC_WORDS)
        self.assertEqual(mhc[5], tax.MHC_MODE_M2_ENGRAM_MB)
        self.assertEqual(mhc[14], 1)

        voc = tax.pack_vocab_top1_mx4_mb_desc_words(
            b_mx4=10, w_bf16=20, num_tokens=24, n_local=16160, vocab_offset=16160,
            rank=1, windows=wins, norm_w_bf16=30, is_fused=True, with_comm=True,
        )
        self.assertEqual(len(voc), tax.VOCAB_DESC_WORDS)
        self.assertEqual(voc[11], 24 | 0x100)
        self.assertEqual(voc[16], tax.VOCAB_MODE_FUSED | tax.VOCAB_MODE_WITH_COMM)

        seed = tax.pack_dspark_seed_mx8_mb_desc_words(
            b_wm=1, sb_wm=2, mn_f32=3, b_wk=4, sb_wk=5, kn_f32=6, table_f32=7,
            num_tokens=24, max_slots=8192,
        )
        self.assertEqual(len(seed), tax.SEED_DESC_WORDS)
        self.assertEqual(seed[7], 24)
        self.assertEqual(seed[10], 8192)

        lrk = tax.pack_low_ratio_k_epilogue_desc_words(
            kv_norm_w=1, rope_table=2, wk_bf16=3, k_norm_w=4,
            t_cmp=16, max_cmp_slots=4096, max_idx_slots=4096, cmp_loc_is_i64=True,
        )
        self.assertEqual(len(lrk), tax.LOW_RATIO_K_DESC_WORDS)
        self.assertEqual(lrk[9], tax.LOW_RATIO_K_FLAG_CMP_LOC_I64)

        hi = tax.pack_head_input_desc_words(norm_f32=99, num_tokens=6, ffn_slots=1, x_is_fp32=True)
        self.assertEqual(len(hi), tax.HEAD_INPUT_DESC_WORDS)
        self.assertEqual(hi[0], 99)

    def test_draft_and_target_layer_flag_invariants(self):
        for s_idx in range(3):
            af, mf = dn.compute_draft_stage_flags(s_idx, 3, with_comm=True, use_mte64=True)
            self.assertTrue(af & dn.ATTN_FLAG_IS_V4_608)
            self.assertEqual(bool(af & dn.ATTN_FLAG_PRE_COLLAPSED), s_idx > 0)
            self.assertEqual(bool(mf & dn.MOE_FLAG_EMIT_NEXT), s_idx < 2)

        tail_w = dn.pack_draft_tail_mx4_mb_desc_u64(
            norm=1, b_mx4=2, w_bf16=3, markov_embed=4, markov_head_bf16=5,
            bs=4, steps=5, n_local=16160, offset=0, eps=1e-6, rank=0, with_mte=True,
            flags=(
                dn.TAIL_FLAG_WRITE_VERIFY_IDS
                | dn.TAIL_FLAG_ANCHOR_STRIDE_STEPS
                | dn.TAIL_FLAG_TOP16
            ),
            windows=_mock_windows(),
        )
        self.assertEqual(len(tail_w), dn.DRAFT_TAIL_DESC_WORDS)
        self.assertTrue((tail_w[17] & 0xFFFFFFFF) & dn.TAIL_FLAG_TOP16)

        # Target L0/L13 must NOT emit PreCollapsed into Engram L1/L14; L36/37/38 emit tap for L37/38/39.
        for lid in range(tvn.TARGET_NUM_LAYERS):
            af, mf, idx_hc = tvn.compute_target_layer_flags(lid)
            self.assertFalse(af & dn.ATTN_FLAG_IS_V4_608, f"Target L{lid} must remain causal (IsV4_608=False)")
            if lid in (0, 13, 39):
                self.assertFalse(mf & dn.MOE_FLAG_EMIT_NEXT, f"L{lid} must not emit next")
            else:
                self.assertTrue(mf & dn.MOE_FLAG_EMIT_NEXT, f"L{lid} should emit next")
            self.assertEqual(bool(mf & dn.MOE_FLAG_EMIT_TAP), lid in (36, 37, 38))
            self.assertEqual(bool(af & dn.ATTN_FLAG_SKIP_WQA), lid in tvn.TARGET_INDEX_SOURCE_LAYERS)
            if lid == 14:
                self.assertEqual(idx_hc, 0)
            elif lid in tvn.TARGET_INDEX_SOURCE_LAYERS:
                self.assertEqual(idx_hc, 2)
            else:
                self.assertEqual(idx_hc, -1)


class Dsv41GraphCompositionTests(unittest.TestCase):
    """Verify all 4 1-segment BladeRT topologies (Draft SB/MB, Target 40L SB/MB) on CPU."""

    def _draft_elfs(self) -> dict[str, str]:
        return {
            name: f"/mock/{name}.o"
            for name in (
                dn.REPLAY_META_BATCH_KERNEL_NAME,
                dn.SHARDED_EMBED_KERNEL_NAME,
                dn.ATTN_NORMAL_MB_HC_KERNEL_NAME,
                dn.DRAFT_MOE_MB_KERNEL_NAME,
                dn.DRAFT_TAIL_MX4_MB_KERNEL_NAME,
                dn.DRAFT_ATTN_SB_KERNEL_NAME,
                dn.DRAFT_FFN_SB_KERNEL_NAME,
                dn.DRAFT_TAIL_SB_KERNEL_NAME,
            )
        }

    def test_draft_sb_and_mb_graphs(self):
        # BS=1 SB Draft: replay_meta + embed + 3*(attn_sb + ffn_sb) + tail_sb = 9 nodes
        cap_sb = _MockCapture()
        rm = dn.ReplayMetaInputs(
            req_to_token=_MockTensor((8, 128), "int32"),
            req_pool_indices=_MockTensor((1,), "int32"),
            full_to_swa_mapping=_MockTensor((256,), "int32"),
            seq_lens_dev=_MockTensor((1,), "int32"),
            desc_u64=_MockTensor((dn.REPLAY_META_DESC_WORDS,), "int64"),
        )
        out_sb = dn.record_dsv41_draft_sb_graph(
            capture=cap_sb, steps=5,
            input_ids=_MockTensor((5,), "int64"),
            w_embed_local=_MockTensor((16160, 5120), "bfloat16"),
            embed_desc_u64=_MockTensor((dn.EMBED_DESC_WORDS,), "int64"),
            positions=_MockTensor((5,), "int64"),
            ori_kv_layers=[_MockTensor((64, 608), "uint8") for _ in range(3)],
            swa_pt=_MockTensor((1, 16), "int32"),
            onehot_pre=_MockTensor((5, 4), "float32"),
            anchor=_MockTensor((5,), "int64"),
            attn_descs=[_MockTensor((dn.DRAFT_ATTN_SB_DESC_WORDS,), "int64") for _ in range(3)],
            ffn_descs=[_MockTensor((dn.MOE_SB_DESC_WORDS,), "int64") for _ in range(3)],
            tail_desc_u64=_MockTensor((dn.DRAFT_TAIL_SB_DESC_WORDS,), "int64"),
            replay_meta=rm, elf_paths=self._draft_elfs(),
            bundle_factory=_mock_bundle_factory, op_node_cls=_MockOpNode,
        )
        self.assertEqual(len(cap_sb._nodes), 9)
        self.assertEqual(cap_sb._nodes[1].control_predecessors, (0,))
        self.assertIn(out_sb.proposed, cap_sb.retained)
        self.assertIn(out_sb.verify_ids, cap_sb.retained)

        # BS=4 MB Draft: replay_meta + embed + 3*(attn_mb_hc + moe_mb) + tail_mx4_mb = 9 nodes
        cap_mb = _MockCapture()
        out_mb = dn.record_dsv41_draft_mb_graph(
            capture=cap_mb, bs=4, steps=5,
            input_ids=_MockTensor((20,), "int64"),
            w_embed_local=_MockTensor((16160, 5120), "bfloat16"),
            embed_desc_u64=_MockTensor((dn.EMBED_DESC_WORDS,), "int64"),
            positions=_MockTensor((20,), "int64"),
            ori_kv_layers=[_MockTensor((64, 608), "uint8") for _ in range(3)],
            swa_pt=_MockTensor((4, 16), "int32"),
            onehot_pre=_MockTensor((20, 4), "float32"),
            anchor=_MockTensor((20,), "int64"),
            res_bufs=(_MockTensor((20, 4, 5120), "bfloat16"), _MockTensor((20, 4, 5120), "bfloat16")),
            moe_ws_misc=_MockTensor((dn.MOE_MB_WS_MISC_BYTES,), "uint8"),
            attn_ws=_MockTensor((dn.ATTN_MB_WS_BYTES,), "uint8"),
            attn_descs=[_MockTensor((dn.ATTN_DESC_WORDS,), "int64") for _ in range(3)],
            moe_descs=[_MockTensor((dn.MOE_DESC_WORDS,), "int64") for _ in range(3)],
            tail_desc_u64=_MockTensor((dn.DRAFT_TAIL_DESC_WORDS,), "int64"),
            replay_meta=rm, elf_paths=self._draft_elfs(),
            bundle_factory=_mock_bundle_factory, op_node_cls=_MockOpNode,
        )
        self.assertEqual(len(cap_mb._nodes), 9)
        self.assertEqual(out_mb.proposed.shape, (4, 5))
        self.assertEqual(out_mb.verify_ids.shape, (4, 6))

    def _build_target_common_args(self, bs: int, sb: bool):
        t = bs * 6
        c2 = min(t, t // 2 + bs)
        shared_c1_k = _MockTensor((256, 64), "uint8")
        shared_c1_dk = _MockTensor((256, 4), "uint8")
        kv_cmp = {}
        lrk = {}
        indexer_p = {}
        sparse_indexer_p = {}
        for lid in tvn.TARGET_INDEX_SOURCE_LAYERS:
            if lid in tvn.TARGET_KV_SOURCE_LAYERS:
                kv_cmp[lid] = (
                    _MockTensor((512, 5120), "bfloat16"),
                    _MockTensor((512, 5120), "bfloat16"),
                    _MockTensor((8, 4, 1024), "float32"),
                    _MockTensor((bs,), "int32"),
                    _MockTensor((8,), "int32"),
                )
                ik = shared_c1_k if lid == tvn.TARGET_CAND_INDEXER_LAYER else _MockTensor((256, 64), "uint8")
                idk = shared_c1_dk if lid == tvn.TARGET_CAND_INDEXER_LAYER else _MockTensor((256, 4), "uint8")
                lrk[lid] = (
                    _MockTensor((256, 320), "uint8"), ik, idk,
                    _MockTensor((tax.LOW_RATIO_K_DESC_WORDS,), "int64"),
                )
                indexer_p[lid] = (ik, idk, _MockTensor((16,), "int32"))
            else:
                sparse_indexer_p[lid] = (shared_c1_k, shared_c1_dk, _MockTensor((16,), "int32"))

        descs: dict[str, Any] = {
            "verify_meta": _MockTensor((tvn.VERIFY_META_DESC_WORDS,), "int64"),
            "embed": _MockTensor((dn.EMBED_DESC_WORDS,), "int64"),
            "engram": _MockTensor((tax.ENGRAM_DESC_WORDS,), "int64"),
            "mhc": {lid: _MockTensor((tax.MHC_DESC_WORDS,), "int64") for lid in tvn.TARGET_ENGRAM_LAYERS},
            "idx_q": {
                lid: _MockTensor((tvn.IDX_Q_SB_DESC_WORDS if sb else tvn.IDX_Q_DESC_WORDS,), "int64")
                for lid in tvn.TARGET_INDEX_SOURCE_LAYERS
            },
            "attn": [
                _MockTensor((tvn.TARGET_ATTN_SB_DESC_WORDS if sb else dn.ATTN_DESC_WORDS,), "int64")
                for _ in range(tvn.TARGET_NUM_LAYERS)
            ],
            "moe": [
                _MockTensor((dn.MOE_SB_DESC_WORDS if sb else dn.MOE_DESC_WORDS,), "int64")
                for _ in range(tvn.TARGET_NUM_LAYERS)
            ],
            "vocab": _MockTensor((tax.VOCAB_DESC_WORDS,), "int64"),
            "static_epilogue": _MockTensor((tvn.STATIC_EPI_DESC_WORDS,), "int64"),
            "seed": _MockTensor((tax.SEED_DESC_WORDS,), "int64"),
        }
        if sb:
            descs["head_input"] = _MockTensor((tax.HEAD_INPUT_DESC_WORDS,), "int64")
        elfs = {
            k: f"/mock/{k}.o"
            for k in (
                dn.REPLAY_META_BATCH_KERNEL_NAME, tvn.VERIFY_META_KERNEL_NAME,
                dn.SHARDED_EMBED_KERNEL_NAME, tax.ENGRAM_KERNEL_NAME, tax.MHC_KERNEL_NAME,
                tvn.INDEXED_Q_PROLOGUE_KERNEL_NAME, tvn.INDEXED_Q_PROLOGUE_SB_KERNEL_NAME,
                kvc.KV_COMPRESSOR_KERNEL_NAME, tax.LOW_RATIO_K_KERNEL_NAME,
                indexer_mod.QUANT_LIGHTNING_INDEXER_KERNEL_NAME,
                sparse_indexer_mod.QUANT_SPARSE_LIGHTNING_INDEXER_KERNEL_NAME,
                tvn.TARGET_ATTN_NORMAL_MB_KERNEL_NAME, dn.TARGET_ATTN_NORMAL_MB_HC_KERNEL_NAME,
                dn.TARGET_MOE_MB_KERNEL_NAME, tvn.TARGET_ATTN_HC_PA_ORI_SB_KERNEL_NAME,
                tvn.TARGET_ATTN_PA_ORI_SB_KERNEL_NAME, tvn.TARGET_MOE_SB_KERNEL_NAME,
                tax.HEAD_INPUT_KERNEL_NAME, tax.VOCAB_KERNEL_NAME,
                tvn.STATIC_EPILOGUE_KERNEL_NAME, tax.SEED_KERNEL_NAME,
            )
        }
        rm = dn.ReplayMetaInputs(
            req_to_token=_MockTensor((8, 128), "int32"),
            req_pool_indices=_MockTensor((bs,), "int32"),
            full_to_swa_mapping=_MockTensor((256,), "int32"),
            seq_lens_dev=_MockTensor((bs,), "int32"),
            desc_u64=_MockTensor((dn.REPLAY_META_DESC_WORDS,), "int64"),
        )
        return dict(
            input_ids=_MockTensor((t,), "int64"),
            positions=_MockTensor((t,), "int64"),
            out_cache_loc=_MockTensor((t,), "int32"),
            live_mask=_MockTensor((t,), "uint8"),
            block_tables=_MockTensor((bs, 16), "int32"),
            actual_seq_lengths_kv=_MockTensor((bs,), "int32"),
            seqused=_MockTensor((bs,), "int32"),
            start_pos=_MockTensor((bs,), "int32"),
            cu_seqlens_q=_MockTensor((bs + 1,), "int32"),
            seqused_q=_MockTensor((bs,), "int32"),
            seq_lens=_MockTensor((bs,), "int32"),
            req_pool_indices=_MockTensor((bs,), "int32"),
            full_to_swa=_MockTensor((256,), "int32"),
            swa_pt=_MockTensor((bs, 16), "int32"),
            engram_history=_MockTensor((8, 3), "int32"),
            w_embed_local=_MockTensor((16160, 5120), "bfloat16"),
            onehot_pre=_MockTensor((t, 4), "float32"),
            main_hidden_tap=_MockTensor((t, 3 * 5120), "bfloat16"),
            ori_kv_layers=[_MockTensor((64, 544), "uint8") for _ in range(tvn.TARGET_NUM_LAYERS)],
            seed_ori_kv=tuple(_MockTensor((64, 608), "uint8") for _ in range(3)),
            kv_cmp_weights=kv_cmp,
            low_ratio_pools=lrk,
            indexer_pools=indexer_p,
            sparse_indexer_pools=sparse_indexer_p,
            descs=descs,
            replay_meta=rm,
            cap_c2=c2,
            elf_paths=elfs,
            bundle_factory=_mock_bundle_factory,
            op_node_cls=_MockOpNode,
        )

    def test_target_40l_mb_and_sb_skeletons(self):
        # MB 40L: 4 prologue + 2 mhc + 8 idx_q + 4*(kv_cmp+lrk) + 8 qli/qsli + 80 attn/moe + 3 epilogue = 113
        cap_mb = _MockCapture()
        args_mb = self._build_target_common_args(bs=4, sb=False)
        tvn.record_dsv41_target_40l_skeleton(
            capture=cap_mb, bs=4, n_tok=6,
            res_bufs=(_MockTensor((24, 4, 5120), "bfloat16"), _MockTensor((24, 4, 5120), "bfloat16")),
            moe_ws_misc=_MockTensor((dn.MOE_MB_WS_MISC_BYTES,), "uint8"),
            attn_ws=_MockTensor((dn.ATTN_MB_WS_BYTES,), "uint8"),
            y_io_buf=_MockTensor((24, 5120), "bfloat16"),
            **args_mb,
        )
        self.assertEqual(len(cap_mb._nodes), 113)
        self.assertEqual(cap_mb._nodes[1].control_predecessors, (0,))
        self.assertEqual(cap_mb._nodes[2].control_predecessors, (1,))
        self.assertEqual(cap_mb._nodes[3].control_predecessors, (2,))
        self.assertEqual(cap_mb._nodes[4].control_predecessors, (3,))

        # SB 40L: MB 113 + 1 head_input = 114 nodes
        cap_sb = _MockCapture()
        args_sb = self._build_target_common_args(bs=1, sb=True)
        tvn.record_dsv41_target_40l_sb_skeleton(
            capture=cap_sb,
            pa_attn_ws=_MockTensor((tvn.TARGET_ATTN_SB_WS_BYTES,), "uint8"),
            **args_sb,
        )
        self.assertEqual(len(cap_sb._nodes), 114)
        self.assertEqual(cap_sb._nodes[-4].op_name, tax.HEAD_INPUT_KERNEL_NAME)
        self.assertEqual(cap_sb._nodes[-3].op_name, tax.VOCAB_KERNEL_NAME)
        self.assertEqual(cap_sb._nodes[-2].op_name, tvn.STATIC_EPILOGUE_KERNEL_NAME)
        self.assertEqual(cap_sb._nodes[-1].op_name, tax.SEED_KERNEL_NAME)


def verify_npu_artifacts() -> None:
    """Verify the 4 compiled runtime .so libraries and all 27 BladeRT ABI-4 .o kernel ELFs."""
    from sgl_npu_mega.models.dsv41_flash.weights import resolve_fused_ops_dir

    fused_dir = resolve_fused_ops_dir()
    required_so = {
        "libmoe.so": ("v41_init", "v41_windows", "v41_has_mb64", "v41_has_sent", "v41_close"),
        "libmoe_mb.so": ("project_ffn_tp8_mb", "moe_mb_ws_misc_bytes"),
        "libpa_kv_bridge.so": ("run_pa_assign_extend_uniform",),
        "libdsv41_opcmd.so": ("opcmd_moe_ffn_mb", "opcmd_pa_assign_extend_uniform", "opcmd_drain_task_queue"),
    }
    for name, syms in required_so.items():
        lib = ct.CDLL(str((fused_dir / name).resolve(strict=True)))
        for sym in syms:
            if getattr(lib, sym, None) is None:
                raise AssertionError(f"{name} missing required symbol {sym}")

    kernels = (
        "dsv41_attn_normal_mb_hc", "dsv41_draft_attn_sb", "dsv41_draft_ffn_sb",
        "dsv41_draft_moe_mb", "dsv41_draft_tail_mx4_mb", "dsv41_draft_tail_sb",
        "dsv41_dspark_seed_mx8_mb", "dsv41_dspark_static_epilogue",
        "dsv41_engram_hash_gather", "dsv41_head_input",
        "dsv41_indexed_q_prologue_mb", "dsv41_indexed_q_prologue_sb",
        "dsv41_kv_compressor", "dsv41_low_ratio_k_epilogue", "dsv41_mhc_boundary",
        "dsv41_quant_lightning_indexer", "dsv41_quant_sparse_lightning_indexer",
        "dsv41_replay_meta_batch",
        "dsv41_sharded_embed_mte64", "dsv41_target_attn_hc_pa_ori_sb",
        "dsv41_target_attn_normal_mb", "dsv41_target_attn_normal_mb_hc",
        "dsv41_target_attn_pa_ori_sb", "dsv41_target_moe_mb", "dsv41_target_moe_sb",
        "dsv41_verify_in_graph_meta", "dsv41_vocab_top1_mx4_mb",
    )
    for kname in kernels:
        elf = abi4.resolve_dsv41_elf(kname)
        if elf.stat().st_size == 0:
            raise AssertionError(f"Empty ELF: {elf}")
    print(f"[PASS] Verified 4 runtime .so ({fused_dir}) and {len(kernels)}/27 BladeRT ABI-4 .o ELFs")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npu", action="store_true", help="Also verify compiled .so and 27 .o artifacts")
    args, remaining = parser.parse_known_args()
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        return 1
    if args.npu:
        verify_npu_artifacts()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
