# SPDX-License-Identifier: Apache-2.0
"""``dsv41_quant_lightning_indexer`` — BladeRT ABI-4 MIX parameter & manifest helpers."""

from __future__ import annotations

from typing import Any

from sgl_npu_mega.operators.ascendc import _dsv41_abi4 as abi4

QUANT_LIGHTNING_INDEXER_KERNEL_NAME = "dsv41_quant_lightning_indexer"
QUANT_LIGHTNING_INDEXER_NUM_AIC = 32
QUANT_LIGHTNING_INDEXER_MAX_T = 64
QUANT_LIGHTNING_INDEXER_MAX_BS = 8
QUANT_LIGHTNING_INDEXER_MAX_Q_PER_REQ = 6
QUANT_LIGHTNING_INDEXER_HEADS = 32
QUANT_LIGHTNING_INDEXER_PACKED_D = 64
QUANT_LIGHTNING_INDEXER_SCALE_D = 4
QUANT_LIGHTNING_INDEXER_IDX_PAGE_KEYS = 64
QUANT_LIGHTNING_INDEXER_MAX_PAGES = 1088
QUANT_LIGHTNING_INDEXER_DEFAULT_TOPK = 512
QUANT_LIGHTNING_INDEXER_CAND_BLOCK_SIZE = 8
QUANT_LIGHTNING_INDEXER_DEFAULT_CAND_TOPK_BLOCKS = 2048
QUANT_LIGHTNING_INDEXER_PARAMS_LEN = 16
QUANT_LIGHTNING_INDEXER_TP8_PARAMS_LEN = 32
QUANT_LIGHTNING_INDEXER_DEFAULT_S8_MIN_TILES = 32
# A5 TP8, six queries per request. Enable S/8 when the longest request exceeds this many 128-key tiles.
# Columns are compressed keys (L2/8/14) and full keys with candidate blocks (L20).
_S8_VERIFY_MIN_TILES = {1: (288, 416), 2: (192, 224), 4: (112, 112), 8: (80, 80)}
# Exact recyclable workspace size matching quant_lightning_indexer_kernel.h (~5.73 MiB).
QUANT_LIGHTNING_INDEXER_WORKSPACE_BYTES = 6_010_880

QUANT_LIGHTNING_INDEXER_INPUT_NAMES = (
    "q",
    "descale_q",
    "w",
    "k",
    "descale_k",
    "block_tables",
    "cu_seqlens_q",
    "seqused_q",
    "positions_or_seqk",
    "aux_res_k",
    "params_i32",
)


def pack_quant_lightning_indexer_params_list(  # pylint: disable=too-many-arguments,too-many-locals
    *,
    t: int,
    bs: int,
    max_pages: int,
    cmp_ratio: int,
    max_idx_pages: int,
    topk: int = QUANT_LIGHTNING_INDEXER_DEFAULT_TOPK,
    emit_candidates: bool = False,
    cand_block_size: int = QUANT_LIGHTNING_INDEXER_CAND_BLOCK_SIZE,
    cand_topk_blocks: int = QUANT_LIGHTNING_INDEXER_DEFAULT_CAND_TOPK_BLOCKS,
    use_positions: bool = True,
    tp_rank: int = 0,
    tp_world: int = 1,
    s8_min_tiles: int | None = None,
    windows: Any = None,
) -> list[int]:
    """Build 16-element (or 32-element TP8 S/8) INT32 parameter list for ``dsv41_quant_lightning_indexer``."""
    if not 1 <= int(t) <= QUANT_LIGHTNING_INDEXER_MAX_T:
        raise ValueError(f"t={t} out of supported [1, {QUANT_LIGHTNING_INDEXER_MAX_T}] range")
    if not 1 <= int(bs) <= QUANT_LIGHTNING_INDEXER_MAX_BS:
        raise ValueError(f"bs={bs} out of supported [1, {QUANT_LIGHTNING_INDEXER_MAX_BS}] range")
    if int(cmp_ratio) not in (1, 2):
        raise ValueError(f"cmp_ratio={cmp_ratio} must be 1 or 2")
    if not 1 <= int(topk) <= QUANT_LIGHTNING_INDEXER_DEFAULT_TOPK:
        raise ValueError(
            f"topk={topk} out of supported [1, {QUANT_LIGHTNING_INDEXER_DEFAULT_TOPK}] range"
        )
    if not 1 <= int(cand_topk_blocks) <= QUANT_LIGHTNING_INDEXER_DEFAULT_CAND_TOPK_BLOCKS:
        raise ValueError(
            f"cand_topk_blocks={cand_topk_blocks} out of "
            f"[1, {QUANT_LIGHTNING_INDEXER_DEFAULT_CAND_TOPK_BLOCKS}]"
        )
    if int(cand_block_size) != QUANT_LIGHTNING_INDEXER_CAND_BLOCK_SIZE:
        raise ValueError(
            f"cand_block_size={cand_block_size} must be {QUANT_LIGHTNING_INDEXER_CAND_BLOCK_SIZE}"
        )
    if int(max_pages) <= 0 or int(max_pages) > QUANT_LIGHTNING_INDEXER_MAX_PAGES:
        raise ValueError(
            f"max_pages={max_pages} out of [1, {QUANT_LIGHTNING_INDEXER_MAX_PAGES}]"
        )
    if int(max_idx_pages) <= 0:
        raise ValueError(f"max_idx_pages={max_idx_pages} must be positive")
    tp_world_i, tp_rank_i = int(tp_world), int(tp_rank)
    if tp_world_i not in (1, 8):
        raise ValueError(f"tp_world={tp_world} must be 1 or 8")
    if not 0 <= tp_rank_i < tp_world_i:
        raise ValueError(f"tp_rank={tp_rank} out of [0, {tp_world_i})")
    # [12] is the per-request floor. [13] gates the batch, avoiding slow mixed execution near the crossover.
    batch_min_tiles = 0
    if s8_min_tiles is None:
        s8_min_tiles = QUANT_LIGHTNING_INDEXER_DEFAULT_S8_MIN_TILES
        thresholds = _S8_VERIFY_MIN_TILES.get(int(bs))
        if (
            tp_world_i == 8 and thresholds is not None
            and int(t) == int(bs) * QUANT_LIGHTNING_INDEXER_MAX_Q_PER_REQ
            and int(topk) == QUANT_LIGHTNING_INDEXER_DEFAULT_TOPK
            and bool(emit_candidates) == (int(cmp_ratio) == 1)
        ):
            batch_min_tiles = thresholds[1 if emit_candidates else 0]
    out = [
        int(t),
        int(bs),
        int(max_pages),
        int(cmp_ratio),
        int(topk),
        1 if emit_candidates else 0,
        int(cand_block_size),
        int(cand_topk_blocks),
        1 if use_positions else 0,
        int(max_idx_pages),
        tp_rank_i,
        tp_world_i,
        int(s8_min_tiles),
        batch_min_tiles, 0, 0,
    ]
    if tp_world_i == 8:
        for u in abi4.norm_windows(windows, required=True):
            lo = u & 0xFFFFFFFF
            hi = (u >> 32) & 0xFFFFFFFF
            out.append(lo - 0x100000000 if lo >= 0x80000000 else lo)
            out.append(hi - 0x100000000 if hi >= 0x80000000 else hi)
    return out


def make_quant_lightning_indexer_params(*, device: Any = None, **kwargs: Any):
    """Build contiguous ``[16]`` or TP8 ``[32]`` INT32 runtime parameter tensor for ``dsv41_quant_lightning_indexer``."""
    import torch  # pylint: disable=import-outside-toplevel

    return torch.tensor(
        pack_quant_lightning_indexer_params_list(**kwargs), dtype=torch.int32, device=device
    )


def build_quant_lightning_indexer_manifest(  # pylint: disable=too-many-arguments
    *,
    t: int,
    topk: int = QUANT_LIGHTNING_INDEXER_DEFAULT_TOPK,
    cand_topk_blocks: int = QUANT_LIGHTNING_INDEXER_DEFAULT_CAND_TOPK_BLOCKS,
    blocks: int = QUANT_LIGHTNING_INDEXER_NUM_AIC,
    sync_all: bool = True,
    no_dcci: bool = True,
) -> dict[str, Any]:
    """Build BladeRT ABI-4 MIX manifest for ``dsv41_quant_lightning_indexer``."""
    t_i, topk_i, cand_i = int(t), int(topk), int(cand_topk_blocks)
    if not 1 <= t_i <= QUANT_LIGHTNING_INDEXER_MAX_T:
        raise ValueError(f"t={t_i} out of supported [1, {QUANT_LIGHTNING_INDEXER_MAX_T}] range")
    if not 1 <= topk_i <= QUANT_LIGHTNING_INDEXER_DEFAULT_TOPK:
        raise ValueError(
            f"topk={topk_i} out of supported [1, {QUANT_LIGHTNING_INDEXER_DEFAULT_TOPK}] range"
        )
    if not 1 <= cand_i <= QUANT_LIGHTNING_INDEXER_DEFAULT_CAND_TOPK_BLOCKS:
        raise ValueError(
            f"cand_topk_blocks={cand_i} out of "
            f"[1, {QUANT_LIGHTNING_INDEXER_DEFAULT_CAND_TOPK_BLOCKS}]"
        )
    return abi4.make_mix_manifest(
        QUANT_LIGHTNING_INDEXER_KERNEL_NAME,
        QUANT_LIGHTNING_INDEXER_INPUT_NAMES,
        (
            ("out_indices", "int32", [t_i, topk_i]),
            ("out_cand_indices", "int32", [t_i, cand_i]),
            ("out_cand_lengths", "int32", [t_i]),
        ),
        blocks=blocks,
        workspace_sizes=(QUANT_LIGHTNING_INDEXER_WORKSPACE_BYTES,),
        sync_all=sync_all,
        no_dcci=no_dcci,
    )
