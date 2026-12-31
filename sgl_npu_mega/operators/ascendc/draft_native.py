# SPDX-License-Identifier: Apache-2.0
"""BladeRT ABI-4 descriptor packers & 1-segment DSPARK Draft composers (SB + MB).

Composes the complete DeepSeek-V4.1-Flash DSPARK Draft forward pass into ONE
BladeRT ``GraphUnit`` segment:
- BS=1 (T=5): ``[replay_meta_batch] -> sharded_embed_mte64 -> 3x(draft_attn_sb + draft_ffn_sb) -> draft_tail_sb``
- BS=2..8:    ``[replay_meta_batch] -> sharded_embed_mte64 -> 3x(attn_normal_mb_hc + draft_moe_mb) -> draft_tail_mx4_mb``
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sgl_npu_mega.operators.ascendc import _dsv41_abi4 as abi4

SHARDED_EMBED_KERNEL_NAME = "dsv41_sharded_embed_mte64"
REPLAY_META_BATCH_KERNEL_NAME = "dsv41_replay_meta_batch"
ATTN_NORMAL_MB_HC_KERNEL_NAME = "dsv41_attn_normal_mb_hc"
TARGET_ATTN_NORMAL_MB_KERNEL_NAME = "dsv41_target_attn_normal_mb"
TARGET_ATTN_NORMAL_MB_HC_KERNEL_NAME = "dsv41_target_attn_normal_mb_hc"
DRAFT_MOE_MB_KERNEL_NAME = "dsv41_draft_moe_mb"
TARGET_MOE_MB_KERNEL_NAME = "dsv41_target_moe_mb"
DRAFT_TAIL_MX4_MB_KERNEL_NAME = "dsv41_draft_tail_mx4_mb"
DRAFT_ATTN_SB_KERNEL_NAME = "dsv41_draft_attn_sb"
DRAFT_FFN_SB_KERNEL_NAME = "dsv41_draft_ffn_sb"
DRAFT_TAIL_SB_KERNEL_NAME = "dsv41_draft_tail_sb"
TARGET_MOE_SB_KERNEL_NAME = "dsv41_target_moe_sb"

DRAFT_HIDDEN_DIM = abi4.DSV41_HIDDEN
DRAFT_HC_STREAMS = abi4.DSV41_HC_STREAMS
DRAFT_NUM_STAGES = 3
DRAFT_MAX_BS = 8
DRAFT_MAX_NTOK = 8
DRAFT_MAX_T = 64
DRAFT_WORLD_SIZE = abi4.DSV41_WORLD

ATTN_MB_WS_BYTES = 22 * 1024 * 1024  # 23,068,672 B (ag_attn_mb::WS_TOTAL_BYTES)
MOE_MB_WS_MISC_BYTES = 11_329_536
DRAFT_TAIL_WS_BYTES = 4608 * 1024  # 4,718,592 B

EMBED_DESC_WORDS = 16
REPLAY_META_DESC_WORDS = 16
ATTN_DESC_WORDS = 48
MOE_DESC_WORDS = 32
DRAFT_TAIL_DESC_WORDS = 24
DRAFT_ATTN_SB_DESC_WORDS = 48
MOE_SB_DESC_WORDS = 48
DRAFT_TAIL_SB_DESC_WORDS = 24

# BS=1 specialized flags
SB_ATTN_FLAG_WITH_COMM = 1 << 0
SB_ATTN_FLAG_MERGE_MODE_1 = 1 << 1
SB_MOE_FLAG_WITH_COMM = 1 << 0
SB_TAIL_FLAG_WITH_COMM = 1 << 0
SB_TAIL_FLAG_X_IS_FP32 = 1 << 1
SB_TAIL_FLAG_EMBED_IS_FP32 = 1 << 2
SB_TAIL_FLAG_WRITE_VERIFY_IDS = 1 << 3
SB_TAIL_FLAG_ANCHOR_IS_I32 = 1 << 4

# Attention flags (attn_normal_mb_kernel.h)
ATTN_FLAG_WITH_COMM = 1 << 0
ATTN_FLAG_IS_V4_608 = 1 << 1
ATTN_FLAG_DO_SCATTER_ORI = 1 << 2
ATTN_FLAG_SWA_LOC_I64 = 1 << 3
ATTN_FLAG_MTE64 = 1 << 4
ATTN_FLAG_WOA_TN64 = 1 << 5
ATTN_FLAG_FUSE_EXPAND = 1 << 7
ATTN_FLAG_PRE_COLLAPSED = 1 << 12
ATTN_FLAG_SKIP_WQA = 1 << 13

# MoE flags (moe_mb_kernel.h)
MOE_FLAG_ATTN_BF16 = 1 << 0
MOE_FLAG_FUSE_POST = 1 << 1
MOE_FLAG_WITH_COMM = 1 << 2
MOE_FLAG_MTE64 = 1 << 3
MOE_FLAG_EMIT_NEXT = 1 << 4
MOE_FLAG_EMIT_TAP = 1 << 5
MOE_FLAG_PRE_EXPANDED = 1 << 7
MOE_FLAG_W13_HYBRID_FP4 = 1 << 13

# Draft tail flags (dspark_draft_tail_tiling.h & dspark_draft_tail_native.cpp)
TAIL_FLAG_EMBED_FP32 = 1 << 16
TAIL_FLAG_NORM_BF16 = 1 << 17
TAIL_FLAG_TOP16 = 1 << 18
TAIL_FLAG_WRITE_VERIFY_IDS = 1 << 19
TAIL_FLAG_ANCHOR_STRIDE_STEPS = 1 << 20
TAIL_FLAG_ANCHOR_I32 = 1 << 21

_EMBED_INPUT_NAMES = ("ids", "w_local_bf16", "desc_u64")
_REPLAY_META_INPUT_NAMES = (
    "req_to_token", "req_pool_indices", "full_to_swa_mapping",
    "seq_lens_dev", "swa_page_table_in", "desc_u64",
)
_ATTN_INPUT_NAMES = (
    "h_in", "pre_in", "pos_t", "ori_kv", "swa_pt",
    "attn_ws_in", "moe_ws_misc_in", "out_res_in", "desc_u64",
)
_TARGET_ATTN_HC_INPUT_NAMES = (*_ATTN_INPUT_NAMES, "cmp_topk")
_MOE_INPUT_NAMES = (
    "h_in", "attn_in", "hc_post", "hc_comb", "hc_pre",
    "out_res_in", "moe_ws_misc_in", "next_attn_ws_in", "desc_u64",
)
_TAIL_INPUT_NAMES = ("h_in", "pre_in", "anchor", "desc_u64")
_DRAFT_ATTN_SB_INPUT_NAMES = (
    "h_in", "pre_in", "x_pend_in", "post_pend_in", "comb_pend_in",
    "positions", "ori_kv", "swa_pt", "desc_u64",
)
_MOE_SB_INPUT_NAMES = ("h_in", "attn_in", "post_in", "comb_in", "pre_in", "desc_u64")
_DRAFT_TAIL_SB_INPUT_NAMES = (
    "h_in", "x_pend_in", "post_pend_in", "comb_pend_in", "pre_in", "anchor", "desc_u64",
)


@dataclass(frozen=True)
class ReplayMetaInputs:
    """Dynamic tensors & descriptor for optional in-graph ``dsv41_replay_meta_batch``."""

    req_to_token: Any
    req_pool_indices: Any
    full_to_swa_mapping: Any
    seq_lens_dev: Any
    desc_u64: Any


@dataclass(frozen=True)
class DraftGraphOutputs:
    """Outputs produced by ``record_dsv41_draft_{mb,sb}_graph`` in one BladeRT segment."""

    proposed: Any
    verify_ids: Any
    h_final: Any
    pre_final: Any
    swa_pt: Any


# ---------------------------------------------------------------------------
# Descriptor flag calculators & pure-Python packers
# ---------------------------------------------------------------------------

def compute_draft_stage_flags(
    stage_idx: int,
    num_stages: int = DRAFT_NUM_STAGES,
    *,
    with_comm: bool = True,
    use_mte64: bool | None = None,
    use_fuse_exp: bool | None = None,
    use_fuse_col: bool | None = None,
    extra_attn_flags: int = 0,
    extra_moe_flags: int = 0,
) -> tuple[int, int]:
    """Compute exact ``(attn_flags, moe_flags)`` for Draft stage ``stage_idx``."""
    if not 0 <= stage_idx < num_stages:
        raise ValueError(f"stage_idx={stage_idx} out of [0, {num_stages})")
    mte64 = bool(with_comm) if use_mte64 is None else bool(use_mte64)
    fuse_exp = (with_comm and mte64) if use_fuse_exp is None else bool(use_fuse_exp)
    fuse_col = (with_comm and mte64) if use_fuse_col is None else bool(use_fuse_col)
    if (fuse_exp or fuse_col) and not (with_comm and mte64):
        raise ValueError("FuseExpand and FuseCol require with_comm=True and use_mte64=True")

    attn_flags = ATTN_FLAG_IS_V4_608 | ATTN_FLAG_WOA_TN64 | int(extra_attn_flags)
    if with_comm:
        attn_flags |= ATTN_FLAG_WITH_COMM
    if mte64:
        attn_flags |= ATTN_FLAG_MTE64
    if fuse_exp:
        attn_flags |= ATTN_FLAG_FUSE_EXPAND
    if fuse_col and stage_idx > 0:
        attn_flags |= ATTN_FLAG_PRE_COLLAPSED

    moe_flags = MOE_FLAG_ATTN_BF16 | MOE_FLAG_FUSE_POST | int(extra_moe_flags)
    if with_comm:
        moe_flags |= MOE_FLAG_WITH_COMM
    if mte64:
        moe_flags |= MOE_FLAG_MTE64
    if fuse_exp:
        moe_flags |= MOE_FLAG_PRE_EXPANDED
    if fuse_col and stage_idx + 1 < num_stages:
        moe_flags |= MOE_FLAG_EMIT_NEXT
    return attn_flags, moe_flags


def pack_sharded_embed_desc_u64(  # pylint: disable=too-many-arguments
    *,
    n_tokens: int,
    rows_per_rank: int,
    repeat_rows: int = 4,
    id_is_i32: bool = False,
    rank: int = 0,
    with_comm: bool = True,
    windows: Sequence[Any] | None = None,
) -> list[int]:
    """Pack ``desc_u64[16]`` for ``dsv41_sharded_embed_mte64``."""
    if not 1 <= int(n_tokens) <= DRAFT_MAX_T:
        raise ValueError(f"n_tokens={n_tokens} out of [1, {DRAFT_MAX_T}]")
    if int(rows_per_rank) <= 0:
        raise ValueError(f"rows_per_rank must be positive, got {rows_per_rank}")
    if int(repeat_rows) not in (1, 4):
        raise ValueError(f"repeat_rows must be 1 or 4, got {repeat_rows}")
    if with_comm and not 0 <= int(rank) < DRAFT_WORLD_SIZE:
        raise ValueError(f"rank={rank} out of [0, {DRAFT_WORLD_SIZE})")

    words = [0] * EMBED_DESC_WORDS
    words[0:8] = abi4.norm_windows(windows, required=bool(with_comm))
    words[8] = abi4.pack_u32_pair(n_tokens, rows_per_rank)
    words[9] = abi4.pack_u32_pair(repeat_rows, 1 if id_is_i32 else 0)
    words[10] = abi4.pack_u32_pair(rank, 1 if with_comm else 0)
    return words


def build_sharded_embed_desc_u64(*, device: Any = None, **kwargs: Any):
    return abi4.desc_u64_to_tensor(pack_sharded_embed_desc_u64(**kwargs), device=device)


def compute_replay_meta_dtype_flags(  # pylint: disable=too-many-arguments,too-many-locals
    *,
    req_to_token: Any,
    req_pool_indices: Any,
    full_to_swa_mapping: Any,
    swa_page_table: Any,
    seq_lens_dev: Any,
    out_cache_loc: Any = None,
    block_tables: Any = None,
    block_tables_swa: Any = None,
    cycle_tbl: Any = None,
    actual_seq_lengths_kv: Any = None,
    start_pos: Any = None,
    seqused: Any = None,
    live_mask_buf: Any = None,
    swa_loc_out: Any = None,
) -> int:
    """Compute ``dtype_flags`` bitmask for ``dsv41_replay_meta_batch``."""
    ordered = (
        req_to_token, req_pool_indices, full_to_swa_mapping, out_cache_loc,
        block_tables, block_tables_swa, swa_page_table, cycle_tbl,
        actual_seq_lengths_kv, start_pos, seqused, live_mask_buf, swa_loc_out,
    )
    flags = 0
    for idx, ten in enumerate(ordered):
        if ten is None:
            continue
        dt = abi4.dtype_name(ten)
        if dt == "int64":
            flags |= 1 << idx
        elif idx == 11 and dt in ("bool", "uint8"):
            flags |= 1 << 16
        elif dt != "int32":
            raise ValueError(f"Unsupported replay_meta tensor[{idx}] dtype={dt}")
    sl_dt = abi4.dtype_name(seq_lens_dev)
    if sl_dt == "int64":
        flags |= 1 << 17
    elif sl_dt != "int32":
        raise ValueError(f"Unsupported seq_lens_dev dtype={sl_dt}")
    return flags


def pack_replay_meta_batch_desc_u64(  # pylint: disable=too-many-arguments,too-many-locals
    *,
    bs: int,
    req_stride: int,
    bt_stride: int,
    page_size: int,
    max_seq_pages: int,
    map_len: int,
    clear_to_pages: int = 0,
    n_loc: int = 0,
    swa_loc_cap: int = 0,
    n_tok: int = 5,
    dtype_flags: int = 0,
    out_cache_loc: Any = None,
    block_tables: Any = None,
    block_tables_swa: Any = None,
    cycle_tbl: Any = None,
    actual_seq_lengths_kv: Any = None,
    start_pos: Any = None,
    seqused: Any = None,
    live_mask_buf: Any = None,
    swa_loc_out: Any = None,
) -> list[int]:
    """Pack ``desc_u64[16]`` for ``dsv41_replay_meta_batch``."""
    if not 1 <= int(bs) <= 64:
        raise ValueError(f"bs={bs} out of [1, 64]")
    if int(page_size) <= 0:
        raise ValueError(f"page_size must be positive, got {page_size}")
    for name, val in (
        ("max_seq_pages", max_seq_pages), ("clear_to_pages", clear_to_pages),
        ("n_loc", n_loc), ("swa_loc_cap", swa_loc_cap),
    ):
        if not 0 <= int(val) <= 0xFFFF:
            raise ValueError(f"{name}={val} out of uint16 range")

    pages_packed = (int(max_seq_pages) & 0xFFFF) | ((int(clear_to_pages) & 0xFFFF) << 16)
    n_loc_packed = (int(n_loc) & 0xFFFF) | ((int(swa_loc_cap) & 0xFFFF) << 16)
    words = [0] * REPLAY_META_DESC_WORDS
    for i, obj in enumerate((
        out_cache_loc, block_tables, block_tables_swa, cycle_tbl,
        actual_seq_lengths_kv, start_pos, seqused, live_mask_buf, swa_loc_out,
    )):
        words[i] = abi4.ptr_of(obj)
    words[9] = abi4.pack_u32_pair(bs, req_stride)
    words[10] = abi4.pack_u32_pair(bt_stride, page_size)
    words[11] = abi4.pack_u32_pair(pages_packed, map_len)
    words[12] = abi4.pack_u32_pair(n_loc_packed, n_tok)
    words[13] = abi4.pack_u32_pair(dtype_flags, 0)
    return words


def build_replay_meta_batch_desc_u64(*, device: Any = None, **kwargs: Any):
    return abi4.desc_u64_to_tensor(pack_replay_meta_batch_desc_u64(**kwargs), device=device)


def pack_attn_normal_mb_hc_desc_u64(  # pylint: disable=too-many-arguments,too-many-locals
    *,
    b_in: Any, sb_in: Any, qn: Any, kn: Any,
    b_q: Any, sb_q: Any, b_a: Any, sb_a: Any, b_b: Any, sb_b: Any,
    rope_table: Any, sink: Any, lut_fp8: Any,
    fn_dual: Any, hc_base: Any, hc_scale: Any, hc_norm: Any,
    bs: int, n_tok: int, swa_pt_stride: int, swa_max_pages: int, max_ori_slots: int,
    eps: float, hc_eps: float, hc_rms_eps: float, hc_rounds: int, rank: int, flags: int,
    windows: Sequence[Any] | None = None,
    swa_loc: Any = None, cmp_kv: Any = None, cmp_pt: Any = None,
    cmp_topk: Any = None, cmp_topk_len: Any = None, lut_fp4: Any = None, tap_gm: Any = None,
    ncp: int = 0, cmp_page_size: int = 0, cmp_pt_stride: int = 0, cmp_max_pages: int = 0,
) -> list[int]:
    """Pack ``desc_u64[48]`` for ``dsv41_attn_normal_mb_hc`` / ``dsv41_target_attn_normal_mb[_hc]``."""
    if not 1 <= int(bs) <= DRAFT_MAX_BS or not 1 <= int(n_tok) <= DRAFT_MAX_NTOK:
        raise ValueError(f"bs={bs}, n_tok={n_tok} out of supported [1..8] range")
    if int(bs) * int(n_tok) > DRAFT_MAX_T:
        raise ValueError(f"T={int(bs) * int(n_tok)} exceeds {DRAFT_MAX_T}")
    with_comm = (int(flags) & ATTN_FLAG_WITH_COMM) != 0
    if with_comm and not 0 <= int(rank) < DRAFT_WORLD_SIZE:
        raise ValueError(f"rank={rank} out of [0, {DRAFT_WORLD_SIZE})")

    words = [0] * ATTN_DESC_WORDS
    for i, obj in enumerate((
        b_in, sb_in, qn, kn, b_q, sb_q, b_a, sb_a, b_b, sb_b,
        rope_table, sink, lut_fp8, swa_loc, cmp_kv, cmp_pt, cmp_topk, cmp_topk_len,
        lut_fp4, fn_dual, hc_base, hc_scale, hc_norm, tap_gm,
    )):
        words[i] = abi4.ptr_of(obj)
    words[24:32] = abi4.norm_windows(windows, required=with_comm)
    words[32] = abi4.pack_u32_pair(bs, n_tok)
    words[33] = abi4.pack_u32_pair(swa_pt_stride, swa_max_pages)
    words[34] = abi4.as_u64(max_ori_slots)
    words[35] = abi4.pack_u32_pair(ncp, cmp_page_size)
    words[36] = abi4.pack_u32_pair(cmp_pt_stride, cmp_max_pages)
    words[37] = abi4.pack_u32_pair(abi4.f32_to_u32(eps), abi4.f32_to_u32(hc_eps))
    words[38] = abi4.pack_u32_pair(abi4.f32_to_u32(hc_rms_eps), hc_rounds)
    words[39] = abi4.pack_u32_pair(rank, flags)
    return words


def build_attn_normal_mb_hc_desc_u64(*, device: Any = None, **kwargs: Any):
    return abi4.desc_u64_to_tensor(pack_attn_normal_mb_hc_desc_u64(**kwargs), device=device)


def pack_moe_mb_desc_u64(  # pylint: disable=too-many-arguments,too-many-locals
    *,
    gate: Any, bias: Any, shup: Any, shdown: Any,
    b: Any, sb: Any, db: Any, dsb: Any, mx4_table: Any,
    fn_dual: Any, hc_base: Any, hc_scale: Any, hc_norm: Any,
    out_bf16: Any, next_post: Any, next_comb: Any, ws_a_task: Any, ws_sa_task: Any,
    rows: int, rank: int, flags: int, temp: float, scale: float, eps: float, rms: float,
    windows: Sequence[Any] | None = None,
) -> list[int]:
    """Pack ``desc_u64[32]`` for ``dsv41_draft_moe_mb`` / ``dsv41_target_moe_mb``."""
    if not 1 <= int(rows) <= DRAFT_MAX_T:
        raise ValueError(f"rows={rows} out of [1, {DRAFT_MAX_T}]")
    if not 0 <= int(rank) < DRAFT_WORLD_SIZE:
        raise ValueError(f"rank={rank} out of [0, {DRAFT_WORLD_SIZE})")
    if not float(temp) > 0.0:
        raise ValueError(f"temp must be > 0, got {temp}")
    with_comm = (int(flags) & MOE_FLAG_WITH_COMM) != 0

    words = [0] * MOE_DESC_WORDS
    for i, obj in enumerate((
        gate, bias, shup, shdown, b, sb, db, dsb, mx4_table,
        fn_dual, hc_base, hc_scale, hc_norm,
        out_bf16, next_post, next_comb, ws_a_task, ws_sa_task,
    )):
        words[i] = abi4.ptr_of(obj)
    words[18:26] = abi4.norm_windows(windows, required=with_comm)
    words[26] = abi4.pack_u32_pair(rows, rank)
    words[27] = abi4.pack_u32_pair(flags, abi4.f32_to_u32(temp))
    words[28] = abi4.pack_u32_pair(abi4.f32_to_u32(scale), abi4.f32_to_u32(eps))
    words[29] = abi4.pack_u32_pair(abi4.f32_to_u32(rms), 0)
    return words


def build_moe_mb_desc_u64(*, device: Any = None, **kwargs: Any):
    return abi4.desc_u64_to_tensor(pack_moe_mb_desc_u64(**kwargs), device=device)


def pack_draft_tail_mx4_mb_desc_u64(  # pylint: disable=too-many-arguments,too-many-locals
    *,
    norm: Any, b_mx4: Any, markov_embed: Any, markov_head_bf16: Any,
    bs: int, steps: int, n_local: int, offset: int, eps: float,
    rank: int = 0, with_mte: bool = True, flags: int = TAIL_FLAG_WRITE_VERIFY_IDS,
    w_bf16: Any = None, opt_out_head: Any = None, opt_out_logits: Any = None,
    opt_out_pairs: Any = None, windows: Sequence[Any] | None = None,
) -> list[int]:
    """Pack ``desc_u64[24]`` for ``dsv41_draft_tail_mx4_mb``."""
    if not 1 <= int(bs) <= DRAFT_MAX_BS or not 1 <= int(steps) <= 8 or int(bs) * int(steps) > DRAFT_MAX_T:
        raise ValueError(f"bs={bs}, steps={steps} out of supported Draft tail range")
    if int(n_local) < 32 or (int(n_local) & 31) != 0 or int(n_local) > 16384:
        raise ValueError(f"n_local={n_local} must be a multiple of 32 in [32, 16384]")
    if with_mte and not 0 <= int(rank) < DRAFT_WORLD_SIZE:
        raise ValueError(f"rank={rank} out of [0, {DRAFT_WORLD_SIZE})")

    words = [0] * DRAFT_TAIL_DESC_WORDS
    for i, obj in enumerate((
        norm, b_mx4, w_bf16, markov_embed, markov_head_bf16,
        opt_out_head, opt_out_logits, opt_out_pairs,
    )):
        words[i] = abi4.ptr_of(obj)
    words[8:16] = abi4.norm_windows(windows, required=bool(with_mte))
    words[16] = abi4.pack_u32_pair(bs, steps)
    words[17] = abi4.pack_u32_pair(flags, n_local)
    words[18] = abi4.pack_u32_pair(offset, abi4.f32_to_u32(eps))
    words[19] = abi4.pack_u32_pair(rank, 1 if with_mte else 0)
    return words


def build_draft_tail_mx4_mb_desc_u64(*, device: Any = None, **kwargs: Any):
    return abi4.desc_u64_to_tensor(pack_draft_tail_mx4_mb_desc_u64(**kwargs), device=device)


def pack_moe_sb_desc_u64(  # pylint: disable=too-many-arguments,too-many-locals
    *,
    gate: Any, bias: Any, shup: Any, shdown: Any,
    b: Any, sb: Any, db: Any, dsb: Any, mx4_table: Any,
    fn: Any, hc_base: Any, hc_scale: Any, hc_norm: Any,
    x: Any, a: Any, sa: Any, da: Any, dsa: Any,
    ids: Any, coeff: Any, up: Any, down: Any, logits: Any,
    xq: Any, shared_up: Any, mid: Any, shared: Any, raw: Any, tmp: Any,
    rows: int, rank: int = 0, with_comm: bool = True,
    temp: float = 1.0, scale: float = 1.5, eps: float = 1e-6, rms: float = 1e-6,
    windows: Sequence[Any] | None = None,
) -> list[int]:
    """Pack ``desc_u64[48]`` shared by ``dsv41_target_moe_sb`` and ``dsv41_draft_ffn_sb``."""
    r_i = int(rows)
    if not 1 <= r_i <= 6:
        raise ValueError(f"rows={r_i} out of [1, 6]")
    if with_comm and not 0 <= int(rank) < DRAFT_WORLD_SIZE:
        raise ValueError(f"rank={rank} out of [0, {DRAFT_WORLD_SIZE})")

    words = [0] * MOE_SB_DESC_WORDS
    ptrs = (
        gate, bias, shup, shdown, b, sb, db, dsb, mx4_table,
        fn, hc_base, hc_scale, hc_norm,
        x, a, sa, da, dsa, ids, coeff, up, down, logits,
        xq, shared_up, mid, shared, raw, tmp,
    )
    for idx, p_obj in enumerate(ptrs):
        p_val = abi4.ptr_of(p_obj)
        if p_val == 0:
            raise ValueError(f"moe_sb descriptor pointer slot {idx} must be non-null")
        words[idx] = p_val
    words[29:37] = abi4.norm_windows(windows, required=bool(with_comm))
    flags = SB_MOE_FLAG_WITH_COMM if with_comm else 0
    words[37] = abi4.pack_u32_pair(r_i, rank if with_comm else 0)
    words[38] = abi4.pack_u32_pair(flags, abi4.f32_to_u32(temp))
    words[39] = abi4.pack_u32_pair(abi4.f32_to_u32(scale), abi4.f32_to_u32(eps))
    words[40] = abi4.pack_u32_pair(abi4.f32_to_u32(rms), 0)
    return words


def build_moe_sb_desc_u64(*, device: Any = None, **kwargs: Any):
    return abi4.desc_u64_to_tensor(pack_moe_sb_desc_u64(**kwargs), device=device)


def pack_draft_attn_sb_desc_u64(  # pylint: disable=too-many-arguments,too-many-locals
    *,
    b_in: Any, sb_in: Any, q_norm: Any, kv_norm: Any,
    b_q: Any, sb_q: Any, b_a: Any, sb_a: Any, b_b: Any, sb_b: Any,
    rope_table: Any, sink: Any, lut_fp8: Any,
    fn_dual: Any, hc_base: Any, hc_scale: Any, hc_norm: Any,
    pa_ring: Any, win_mask: Any,
    a_x: Any, sa_x: Any, both_f32: Any, a_qr: Any, sa_qr: Any, q_f32: Any,
    new_kv: Any, tmp_attn: Any, a_mix: Any, sa_mix: Any, down_f32: Any,
    a_down: Any, sa_down: Any, tmp_hc: Any,
    rows: int = 5, max_pos: int = 131072, max_pages: int = 1, merge_mode: int = 0,
    with_comm: bool = True, rank: int = 0,
    eps: float = 1e-6, hc_eps: float = 1e-6, hc_rms_eps: float = 1e-6, hc_rounds: int = 20,
    windows: Sequence[Any] | None = None,
) -> list[int]:
    """Pack ``desc_u64[48]`` for ``dsv41_draft_attn_sb``."""
    r_i, mm_i = int(rows), int(merge_mode)
    if not 1 <= r_i <= DRAFT_MAX_NTOK:
        raise ValueError(f"rows={r_i} out of [1, {DRAFT_MAX_NTOK}]")
    if mm_i not in (0, 1):
        raise ValueError(f"merge_mode must be 0 or 1, got {mm_i}")
    if int(max_pages) <= 0:
        raise ValueError(f"max_pages must be positive, got {max_pages}")
    if with_comm and not 0 <= int(rank) < DRAFT_WORLD_SIZE:
        raise ValueError(f"rank={rank} out of [0, {DRAFT_WORLD_SIZE})")

    words = [0] * DRAFT_ATTN_SB_DESC_WORDS
    ptrs = (
        b_in, sb_in, q_norm, kv_norm, b_q, sb_q, b_a, sb_a, b_b, sb_b,
        rope_table, sink, lut_fp8, fn_dual, hc_base, hc_scale, hc_norm,
        pa_ring, win_mask, a_x, sa_x, both_f32, a_qr, sa_qr, q_f32,
        new_kv, tmp_attn, a_mix, sa_mix, down_f32, a_down, sa_down, tmp_hc,
    )
    for idx, p_obj in enumerate(ptrs):
        p_val = abi4.ptr_of(p_obj)
        if p_val == 0:
            raise ValueError(f"draft_attn_sb descriptor pointer slot {idx} must be non-null")
        words[idx] = p_val
    words[33:41] = abi4.norm_windows(windows, required=bool(with_comm))
    flags = (SB_ATTN_FLAG_WITH_COMM if with_comm else 0) | (SB_ATTN_FLAG_MERGE_MODE_1 if mm_i == 1 else 0)
    words[41] = abi4.pack_u32_pair(r_i, max_pos)
    words[42] = abi4.pack_u32_pair(max_pages, rank if with_comm else 0)
    words[43] = abi4.pack_u32_pair(flags, hc_rounds)
    words[44] = abi4.pack_u32_pair(abi4.f32_to_u32(eps), abi4.f32_to_u32(hc_eps))
    words[45] = abi4.pack_u32_pair(abi4.f32_to_u32(hc_rms_eps), 0)
    return words


def build_draft_attn_sb_desc_u64(*, device: Any = None, **kwargs: Any):
    return abi4.desc_u64_to_tensor(pack_draft_attn_sb_desc_u64(**kwargs), device=device)


def pack_draft_tail_sb_desc_u64(  # pylint: disable=too-many-arguments,too-many-locals
    *,
    norm_f32: Any, b_mx: Any, sb_mx: Any, markov_embed: Any, markov_head_bf16: Any,
    b_in: int = 5, steps: int = 5, ffn_slots: int = 1, n_local: int = 16384, offset: int = 0,
    eps: float = 1e-6, rank: int = 0, with_comm: bool = True,
    x_is_fp32: bool = True, embed_is_fp32: bool = False, write_verify_ids: bool = True,
    anchor_is_i32: bool = False, opt_out_head: Any = None, opt_out_logits: Any = None,
    windows: Sequence[Any] | None = None,
) -> list[int]:
    """Pack ``desc_u64[24]`` for ``dsv41_draft_tail_sb``."""
    if not 1 <= int(b_in) <= 9 or not 1 <= int(steps) <= 8:
        raise ValueError(f"b_in={b_in}, steps={steps} out of range")
    if int(ffn_slots) not in (1, 7):
        raise ValueError(f"ffn_slots must be 1 or 7, got {ffn_slots}")
    if int(n_local) < 32 or (int(n_local) & 31) != 0 or int(n_local) > 16384:
        raise ValueError(f"n_local={n_local} must be a multiple of 32 in [32, 16384]")
    if with_comm and not 0 <= int(rank) < DRAFT_WORLD_SIZE:
        raise ValueError(f"rank={rank} out of [0, {DRAFT_WORLD_SIZE})")

    words = [0] * DRAFT_TAIL_SB_DESC_WORDS
    for idx, p_obj in enumerate((norm_f32, b_mx, sb_mx, markov_embed, markov_head_bf16)):
        p_val = abi4.ptr_of(p_obj)
        if p_val == 0:
            raise ValueError(f"draft_tail_sb descriptor pointer slot {idx} must be non-null")
        words[idx] = p_val
    words[5] = abi4.ptr_of(opt_out_head)
    words[6] = abi4.ptr_of(opt_out_logits)
    words[7:15] = abi4.norm_windows(windows, required=bool(with_comm))
    flags = (
        (SB_TAIL_FLAG_WITH_COMM if with_comm else 0)
        | (SB_TAIL_FLAG_X_IS_FP32 if x_is_fp32 else 0)
        | (SB_TAIL_FLAG_EMBED_IS_FP32 if embed_is_fp32 else 0)
        | (SB_TAIL_FLAG_WRITE_VERIFY_IDS if write_verify_ids else 0)
        | (SB_TAIL_FLAG_ANCHOR_IS_I32 if anchor_is_i32 else 0)
    )
    words[15] = abi4.pack_u32_pair(b_in, steps)
    words[16] = abi4.pack_u32_pair(ffn_slots, flags)
    words[17] = abi4.pack_u32_pair(n_local, offset)
    words[18] = abi4.pack_u32_pair(rank if with_comm else 0, abi4.f32_to_u32(eps))
    return words


def build_draft_tail_sb_desc_u64(*, device: Any = None, **kwargs: Any):
    return abi4.desc_u64_to_tensor(pack_draft_tail_sb_desc_u64(**kwargs), device=device)


# ---------------------------------------------------------------------------
# Per-op MegaCapture recorders (shared by Draft and Target Verify composers)
# ---------------------------------------------------------------------------

def record_dsv41_replay_meta_batch(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    req_to_token: Any, req_pool_indices: Any, full_to_swa_mapping: Any,
    seq_lens_dev: Any, swa_page_table: Any, desc_u64: Any,
    *, capture: Any, elf_path: str | Path | None = None, blocks: int = 32,
    sync_all: bool = True, no_dcci: bool = True, retain_output: bool = True,
    bundle_factory: Callable[..., Any] | None = None, op_node_cls: Any = None,
) -> Any:
    """Record ``dsv41_replay_meta_batch`` and return detached ``swa_page_table_out``."""
    if tuple(desc_u64.shape) != (REPLAY_META_DESC_WORDS,) or abi4.dtype_name(desc_u64) != "int64":
        raise ValueError(f"desc_u64 must be [{REPLAY_META_DESC_WORDS}] INT64")
    swa_dt = abi4.dtype_name(swa_page_table)
    if swa_dt not in ("int32", "int64"):
        raise ValueError(f"swa_page_table dtype must be int32/int64, got {swa_dt}")
    abi4.check_contiguous("swa_page_table", swa_page_table)
    abi4.check_contiguous("desc_u64", desc_u64)
    swa_pt_out = swa_page_table.detach()
    manifest = abi4.make_mix_manifest(
        REPLAY_META_BATCH_KERNEL_NAME,
        _REPLAY_META_INPUT_NAMES,
        (("swa_page_table_out", swa_dt, list(swa_page_table.shape)),),
        blocks=blocks, sync_all=sync_all, no_dcci=no_dcci,
    )
    return abi4.record_abi4_op(
        capture, REPLAY_META_BATCH_KERNEL_NAME, manifest,
        [req_to_token, req_pool_indices, full_to_swa_mapping, seq_lens_dev, swa_page_table, desc_u64],
        [swa_pt_out], elf_path=elf_path, reuse_workspace=False,
        retain_indices=(0,) if retain_output else (),
        bundle_factory=bundle_factory, op_node_cls=op_node_cls,
    )


def record_dsv41_sharded_embed_mte64(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    ids: Any, w_local_bf16: Any, desc_u64: Any,
    *, capture: Any, repeat_rows: int = 4, out_bf16: Any = None,
    elf_path: str | Path | None = None, blocks: int = 32,
    sync_all: bool = True, no_dcci: bool = True, tp_group: Any = None,
    control_predecessors: Sequence[int] = (), retain_output: bool = False,
    bundle_factory: Callable[..., Any] | None = None, op_node_cls: Any = None,
) -> Any:
    """Record ``dsv41_sharded_embed_mte64`` into ``capture``."""
    if abi4.dtype_name(ids) not in ("int32", "int64"):
        raise ValueError(f"ids must be INT32/INT64, got {abi4.dtype_name(ids)}")
    if tuple(desc_u64.shape) != (EMBED_DESC_WORDS,) or abi4.dtype_name(desc_u64) != "int64":
        raise ValueError(f"desc_u64 must be [{EMBED_DESC_WORDS}] INT64")
    for name, ten in (("ids", ids), ("w_local_bf16", w_local_bf16), ("desc_u64", desc_u64)):
        abi4.check_contiguous(name, ten)
    n_tokens = int(ids.shape[0])
    out_shape = (n_tokens, int(repeat_rows), DRAFT_HIDDEN_DIM) if repeat_rows > 1 else (n_tokens, DRAFT_HIDDEN_DIM)
    if out_bf16 is None:
        out_bf16 = abi4.alloc_like(w_local_bf16, out_shape, "bfloat16")
    manifest = abi4.make_mix_manifest(
        SHARDED_EMBED_KERNEL_NAME,
        _EMBED_INPUT_NAMES,
        (("out_bf16", "bfloat16", out_shape),),
        blocks=blocks, sync_all=sync_all, no_dcci=no_dcci,
    )
    return abi4.record_abi4_op(
        capture, SHARDED_EMBED_KERNEL_NAME, manifest,
        [ids, w_local_bf16, desc_u64], [out_bf16],
        elf_path=elf_path, reuse_workspace=False, tp_group=tp_group,
        control_predecessors=control_predecessors,
        retain_indices=(0,) if retain_output else (),
        bundle_factory=bundle_factory, op_node_cls=op_node_cls,
    )


def record_dsv41_attn_normal_mb_hc(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    h_in: Any, pre_in: Any, pos_t: Any, ori_kv: Any, swa_pt: Any,
    attn_ws: Any, moe_ws_misc: Any, out_res: Any, desc_u64: Any,
    *, capture: Any, cmp_topk: Any = None,
    elf_path: str | Path | None = None, kernel_name: str = ATTN_NORMAL_MB_HC_KERNEL_NAME,
    blocks: int = 32, sync_all: bool = True, no_dcci: bool = True,
    tp_group: Any = None, control_predecessors: Sequence[int] = (), retain_outputs: bool = False,
    bundle_factory: Callable[..., Any] | None = None, op_node_cls: Any = None,
) -> tuple[Any, ...]:
    """Record ``dsv41_attn_normal_mb_hc`` or ``dsv41_target_attn_normal_mb_hc``."""
    t = int(h_in.shape[0])
    if tuple(desc_u64.shape) != (ATTN_DESC_WORDS,) or abi4.dtype_name(desc_u64) != "int64":
        raise ValueError(f"desc_u64 must be [{ATTN_DESC_WORDS}] INT64")
    if int(attn_ws.shape[0]) < ATTN_MB_WS_BYTES or int(moe_ws_misc.shape[0]) < MOE_MB_WS_MISC_BYTES:
        raise ValueError("attn_ws or moe_ws_misc smaller than required workspace")
    for name, ten in (
        ("h_in", h_in), ("pre_in", pre_in), ("pos_t", pos_t), ("swa_pt", swa_pt),
        ("attn_ws", attn_ws), ("moe_ws_misc", moe_ws_misc), ("out_res", out_res), ("desc_u64", desc_u64),
    ):
        abi4.check_contiguous(name, ten)

    attn_out = abi4.alloc_like(h_in, (t, DRAFT_HIDDEN_DIM), "bfloat16")
    hc_nxt = abi4.alloc_like(pre_in, (t, DRAFT_HC_STREAMS), "float32")
    hc_post = abi4.alloc_like(pre_in, (t, DRAFT_HC_STREAMS), "float32")
    hc_comb = abi4.alloc_like(pre_in, (t, DRAFT_HC_STREAMS, DRAFT_HC_STREAMS), "float32")
    out_res_o, moe_ws_o, attn_ws_o = out_res.detach(), moe_ws_misc.detach(), attn_ws.detach()

    inputs = [h_in, pre_in, pos_t, ori_kv, swa_pt, attn_ws, moe_ws_misc, out_res, desc_u64]
    in_names = _ATTN_INPUT_NAMES
    if kernel_name == TARGET_ATTN_NORMAL_MB_HC_KERNEL_NAME:
        in_names = _TARGET_ATTN_HC_INPUT_NAMES
        if cmp_topk is None:
            cmp_topk = abi4.alloc_like(swa_pt, (1,), "int32")
        else:
            abi4.check_contiguous("cmp_topk", cmp_topk)
        inputs.append(cmp_topk)

    manifest = abi4.make_mix_manifest(
        kernel_name, in_names,
        (
            ("attn_out", "bfloat16", [t, DRAFT_HIDDEN_DIM]),
            ("hc_nxt", "float32", [t, DRAFT_HC_STREAMS]),
            ("hc_post", "float32", [t, DRAFT_HC_STREAMS]),
            ("hc_comb", "float32", [t, DRAFT_HC_STREAMS, DRAFT_HC_STREAMS]),
            ("out_res_out", "bfloat16", [t, DRAFT_HC_STREAMS, DRAFT_HIDDEN_DIM]),
            ("moe_ws_misc_out", "uint8", [int(moe_ws_misc.shape[0])]),
            ("attn_ws_out", "uint8", [int(attn_ws.shape[0])]),
        ),
        blocks=blocks, sync_all=sync_all, no_dcci=no_dcci,
    )
    outputs = [attn_out, hc_nxt, hc_post, hc_comb, out_res_o, moe_ws_o, attn_ws_o]
    return abi4.record_abi4_op(
        capture, kernel_name, manifest, inputs, outputs,
        elf_path=elf_path, reuse_workspace=False, tp_group=tp_group,
        control_predecessors=control_predecessors,
        retain_indices=tuple(range(len(outputs))) if retain_outputs else (),
        bundle_factory=bundle_factory, op_node_cls=op_node_cls,
    )


def record_dsv41_draft_moe_mb(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    h_in: Any, attn_in: Any, hc_post: Any, hc_comb: Any, hc_pre: Any,
    out_res: Any, moe_ws_misc: Any, next_attn_ws: Any, desc_u64: Any,
    *, capture: Any, elf_path: str | Path | None = None,
    kernel_name: str = DRAFT_MOE_MB_KERNEL_NAME, blocks: int = 32,
    sync_all: bool = True, no_dcci: bool = True, tp_group: Any = None, retain_outputs: bool = False,
    bundle_factory: Callable[..., Any] | None = None, op_node_cls: Any = None,
) -> tuple[Any, ...]:
    """Record ``dsv41_draft_moe_mb`` or ``dsv41_target_moe_mb``."""
    rows = int(h_in.shape[0])
    if tuple(desc_u64.shape) != (MOE_DESC_WORDS,) or abi4.dtype_name(desc_u64) != "int64":
        raise ValueError(f"desc_u64 must be [{MOE_DESC_WORDS}] INT64")
    out_pre = abi4.alloc_like(hc_pre, (rows, DRAFT_HC_STREAMS), "float32")
    out_res_o, moe_ws_o, attn_ws_o = out_res.detach(), moe_ws_misc.detach(), next_attn_ws.detach()
    manifest = abi4.make_mix_manifest(
        kernel_name, _MOE_INPUT_NAMES,
        (
            ("out_res_out", "bfloat16", [rows, DRAFT_HC_STREAMS, DRAFT_HIDDEN_DIM]),
            ("out_pre", "float32", [rows, DRAFT_HC_STREAMS]),
            ("moe_ws_misc_out", "uint8", [int(moe_ws_misc.shape[0])]),
            ("next_attn_ws_out", "uint8", [int(next_attn_ws.shape[0])]),
        ),
        blocks=blocks, sync_all=sync_all, no_dcci=no_dcci,
    )
    outputs = [out_res_o, out_pre, moe_ws_o, attn_ws_o]
    return abi4.record_abi4_op(
        capture, kernel_name, manifest,
        [h_in, attn_in, hc_post, hc_comb, hc_pre, out_res, moe_ws_misc, next_attn_ws, desc_u64],
        outputs, elf_path=elf_path, reuse_workspace=False, tp_group=tp_group,
        retain_indices=tuple(range(len(outputs))) if retain_outputs else (),
        bundle_factory=bundle_factory, op_node_cls=op_node_cls,
    )


def record_dsv41_draft_ffn_sb(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    h_in: Any, attn_in: Any, post_in: Any, comb_in: Any, pre_in: Any, desc_u64: Any,
    *, capture: Any, kernel_name: str = DRAFT_FFN_SB_KERNEL_NAME,
    pad_next_pre_rows: int | None = 6, elf_path: str | Path | None = None,
    blocks: int = 32, sync_all: bool = True, no_dcci: bool = True,
    tp_group: Any = None, retain_outputs: bool = False,
    bundle_factory: Callable[..., Any] | None = None, op_node_cls: Any = None,
) -> tuple[Any, ...]:
    """Record ``dsv41_draft_ffn_sb`` or ``dsv41_target_moe_sb`` (11 IO slots)."""
    r_i = int(h_in.shape[0])
    pre_rows = r_i if pad_next_pre_rows is None else int(pad_next_pre_rows)
    if tuple(desc_u64.shape) != (MOE_SB_DESC_WORDS,) or abi4.dtype_name(desc_u64) != "int64":
        raise ValueError(f"desc_u64 must be [{MOE_SB_DESC_WORDS}] INT64")
    outputs = [
        abi4.alloc_like(h_in, (r_i, DRAFT_HC_STREAMS, DRAFT_HIDDEN_DIM), "bfloat16"),
        abi4.alloc_like(attn_in, (r_i, DRAFT_HIDDEN_DIM), "float32"),
        abi4.alloc_like(pre_in, (pre_rows, DRAFT_HC_STREAMS), "float32"),
        abi4.alloc_like(pre_in, (pre_rows, DRAFT_HC_STREAMS), "float32"),
        abi4.alloc_like(pre_in, (r_i, DRAFT_HC_STREAMS, DRAFT_HC_STREAMS), "float32"),
    ]
    manifest = abi4.make_mix_manifest(
        kernel_name, _MOE_SB_INPUT_NAMES,
        (
            ("res_out", "bfloat16", [r_i, DRAFT_HC_STREAMS, DRAFT_HIDDEN_DIM]),
            ("moe_out_f32", "float32", [r_i, DRAFT_HIDDEN_DIM]),
            ("next_pre_out", "float32", [pre_rows, DRAFT_HC_STREAMS]),
            ("next_post_out", "float32", [pre_rows, DRAFT_HC_STREAMS]),
            ("next_comb_out", "float32", [r_i, DRAFT_HC_STREAMS, DRAFT_HC_STREAMS]),
        ),
        blocks=blocks, sync_all=sync_all, no_dcci=no_dcci,
    )
    return abi4.record_abi4_op(
        capture, kernel_name, manifest,
        [h_in, attn_in, post_in, comb_in, pre_in, desc_u64], outputs,
        elf_path=elf_path, reuse_workspace=False, tp_group=tp_group,
        retain_indices=tuple(range(len(outputs))) if retain_outputs else (),
        bundle_factory=bundle_factory, op_node_cls=op_node_cls,
    )


# ---------------------------------------------------------------------------
# 1-Segment DSPARK Draft Composers (MB & SB)
# ---------------------------------------------------------------------------

def _record_draft_prologue(  # pylint: disable=too-many-arguments
    *, capture: Any, input_ids: Any, w_embed_local: Any, embed_desc_u64: Any,
    swa_pt: Any, replay_meta: ReplayMetaInputs | None, paths: Mapping[str, str | Path],
    blocks: int, sync_all: bool, no_dcci: bool, tp_group: Any,
    bundle_factory: Callable[..., Any] | None, op_node_cls: Any,
) -> tuple[Any, Any]:
    cur_swa_pt = swa_pt
    rm_idx: int | None = None
    if replay_meta is not None:
        rm_idx = len(getattr(capture, "_nodes", ()))
        cur_swa_pt = record_dsv41_replay_meta_batch(
            replay_meta.req_to_token, replay_meta.req_pool_indices,
            replay_meta.full_to_swa_mapping, replay_meta.seq_lens_dev,
            swa_pt, replay_meta.desc_u64,
            capture=capture, elf_path=paths.get(REPLAY_META_BATCH_KERNEL_NAME),
            blocks=blocks, sync_all=sync_all, no_dcci=no_dcci, retain_output=True,
            bundle_factory=bundle_factory, op_node_cls=op_node_cls,
        )
    dh = record_dsv41_sharded_embed_mte64(
        input_ids, w_embed_local, embed_desc_u64,
        capture=capture, repeat_rows=DRAFT_HC_STREAMS,
        elf_path=paths.get(SHARDED_EMBED_KERNEL_NAME),
        blocks=blocks, sync_all=sync_all, no_dcci=no_dcci, tp_group=tp_group,
        control_predecessors=(rm_idx,) if rm_idx is not None else (),
        retain_output=False, bundle_factory=bundle_factory, op_node_cls=op_node_cls,
    )
    return cur_swa_pt, dh


def record_dsv41_draft_mb_graph(  # pylint: disable=too-many-arguments,too-many-locals
    *,
    capture: Any, bs: int, steps: int = 5,
    input_ids: Any, w_embed_local: Any, embed_desc_u64: Any,
    positions: Any, ori_kv_layers: Sequence[Any], swa_pt: Any,
    onehot_pre: Any, anchor: Any, res_bufs: tuple[Any, Any],
    moe_ws_misc: Any, attn_ws: Any,
    attn_descs: Sequence[Any], moe_descs: Sequence[Any], tail_desc_u64: Any,
    replay_meta: ReplayMetaInputs | None = None,
    proposed: Any = None, verify_ids: Any = None,
    elf_paths: Mapping[str, str | Path] | None = None,
    blocks: int = 32, reuse_workspace: bool = True,
    sync_all: bool = True, no_dcci: bool = True, tp_group: Any = None,
    bundle_factory: Callable[..., Any] | None = None, op_node_cls: Any = None,
) -> DraftGraphOutputs:
    """Record the multi-batch DSPARK Draft graph into ONE BladeRT segment."""
    num_stages = len(ori_kv_layers)
    if num_stages == 0 or len(attn_descs) != num_stages or len(moe_descs) != num_stages:
        raise ValueError("ori_kv_layers, attn_descs, and moe_descs must have identical non-zero length")
    if len(res_bufs) != 2:
        raise ValueError("res_bufs must be a 2-tuple of ping-pong [T, 4, 5120] BF16 buffers")
    paths = elf_paths or {}
    cur_swa_pt, dh = _record_draft_prologue(
        capture=capture, input_ids=input_ids, w_embed_local=w_embed_local,
        embed_desc_u64=embed_desc_u64, swa_pt=swa_pt, replay_meta=replay_meta,
        paths=paths, blocks=blocks, sync_all=sync_all, no_dcci=no_dcci,
        tp_group=tp_group, bundle_factory=bundle_factory, op_node_cls=op_node_cls,
    )
    dpre = onehot_pre
    cur_res = [res_bufs[0], res_bufs[1]]
    cur_moe_ws_misc, cur_attn_ws = moe_ws_misc, attn_ws

    for s_idx in range(num_stages):
        slot = s_idx & 1
        attn_out, hc_nxt, hc_post, hc_comb, out_res_a, cur_moe_ws_misc, cur_attn_ws = (
            record_dsv41_attn_normal_mb_hc(
                dh, dpre, positions, ori_kv_layers[s_idx], cur_swa_pt,
                cur_attn_ws, cur_moe_ws_misc, cur_res[slot], attn_descs[s_idx],
                capture=capture, elf_path=paths.get(ATTN_NORMAL_MB_HC_KERNEL_NAME),
                blocks=blocks, sync_all=sync_all, no_dcci=no_dcci, tp_group=tp_group,
                bundle_factory=bundle_factory, op_node_cls=op_node_cls,
            )
        )
        out_res_b, out_pre, cur_moe_ws_misc, cur_attn_ws = record_dsv41_draft_moe_mb(
            dh, attn_out, hc_post, hc_comb, hc_nxt,
            out_res_a, cur_moe_ws_misc, cur_attn_ws, moe_descs[s_idx],
            capture=capture, elf_path=paths.get(DRAFT_MOE_MB_KERNEL_NAME),
            blocks=blocks, sync_all=sync_all, no_dcci=no_dcci, tp_group=tp_group,
            bundle_factory=bundle_factory, op_node_cls=op_node_cls,
        )
        cur_res[slot], dh, dpre = out_res_b, out_res_b, out_pre

    prop_buf = abi4.alloc_like(anchor, (int(bs), int(steps)), "int64") if proposed is None else proposed
    ver_buf = abi4.alloc_like(anchor, (int(bs), 1 + int(steps)), "int64") if verify_ids is None else verify_ids
    tail_manifest = abi4.make_mix_manifest(
        DRAFT_TAIL_MX4_MB_KERNEL_NAME, _TAIL_INPUT_NAMES,
        (("proposed", "int64", [int(bs), int(steps)]), ("verify_ids", "int64", [int(bs), 1 + int(steps)])),
        blocks=blocks, workspace_sizes=(DRAFT_TAIL_WS_BYTES,), sync_all=sync_all, no_dcci=no_dcci,
    )
    prop_out, ver_out = abi4.record_abi4_op(
        capture, DRAFT_TAIL_MX4_MB_KERNEL_NAME, tail_manifest,
        [dh, dpre, anchor, tail_desc_u64], [prop_buf, ver_buf],
        elf_path=paths.get(DRAFT_TAIL_MX4_MB_KERNEL_NAME), reuse_workspace=reuse_workspace,
        tp_group=tp_group, retain_indices=(0, 1),
        bundle_factory=bundle_factory, op_node_cls=op_node_cls,
    )
    return DraftGraphOutputs(proposed=prop_out, verify_ids=ver_out, h_final=dh, pre_final=dpre, swa_pt=cur_swa_pt)


def record_dsv41_draft_sb_graph(  # pylint: disable=too-many-arguments,too-many-locals
    *,
    capture: Any, steps: int = 5,
    input_ids: Any, w_embed_local: Any, embed_desc_u64: Any,
    positions: Any, ori_kv_layers: Sequence[Any], swa_pt: Any,
    onehot_pre: Any, anchor: Any,
    attn_descs: Sequence[Any], ffn_descs: Sequence[Any], tail_desc_u64: Any,
    replay_meta: ReplayMetaInputs | None = None,
    proposed: Any = None, verify_ids: Any = None,
    elf_paths: Mapping[str, str | Path] | None = None,
    blocks: int = 32, reuse_workspace: bool = True,
    sync_all: bool = True, no_dcci: bool = True, tp_group: Any = None,
    bundle_factory: Callable[..., Any] | None = None, op_node_cls: Any = None,
) -> DraftGraphOutputs:
    """Record the BS=1 (T=5) specialized DSPARK Draft graph into ONE BladeRT segment."""
    num_stages = len(ori_kv_layers)
    if num_stages == 0 or len(attn_descs) != num_stages or len(ffn_descs) != num_stages:
        raise ValueError("ori_kv_layers, attn_descs, and ffn_descs must have identical non-zero length")
    paths = elf_paths or {}
    cur_swa_pt, dh = _record_draft_prologue(
        capture=capture, input_ids=input_ids, w_embed_local=w_embed_local,
        embed_desc_u64=embed_desc_u64, swa_pt=swa_pt, replay_meta=replay_meta,
        paths=paths, blocks=blocks, sync_all=sync_all, no_dcci=no_dcci,
        tp_group=tp_group, bundle_factory=bundle_factory, op_node_cls=op_node_cls,
    )
    dpre = onehot_pre
    pending: tuple[Any, Any, Any] | None = None
    dummy_f32 = abi4.alloc_like(onehot_pre, (1,), "float32")
    r_i = int(dh.shape[0])

    for s_idx in range(num_stages):
        mm = 0 if pending is None else 1
        x_p, post_p, comb_p = (dummy_f32, dummy_f32, dummy_f32) if pending is None else pending
        res_shape = [r_i, DRAFT_HC_STREAMS, DRAFT_HIDDEN_DIM] if mm == 1 else [1]
        attn_outs = [
            abi4.alloc_like(dh, res_shape, "bfloat16"),
            abi4.alloc_like(onehot_pre, (r_i, DRAFT_HIDDEN_DIM), "float32"),
            abi4.alloc_like(onehot_pre, (r_i, DRAFT_HC_STREAMS), "float32"),
            abi4.alloc_like(onehot_pre, (r_i, DRAFT_HC_STREAMS), "float32"),
            abi4.alloc_like(onehot_pre, (r_i, DRAFT_HC_STREAMS, DRAFT_HC_STREAMS), "float32"),
        ]
        attn_manifest = abi4.make_mix_manifest(
            DRAFT_ATTN_SB_KERNEL_NAME, _DRAFT_ATTN_SB_INPUT_NAMES,
            (
                ("res_out", "bfloat16", res_shape),
                ("attn_out_f32", "float32", [r_i, DRAFT_HIDDEN_DIM]),
                ("next_pre_out", "float32", [r_i, DRAFT_HC_STREAMS]),
                ("next_post_out", "float32", [r_i, DRAFT_HC_STREAMS]),
                ("next_comb_out", "float32", [r_i, DRAFT_HC_STREAMS, DRAFT_HC_STREAMS]),
            ),
            blocks=blocks, sync_all=sync_all, no_dcci=no_dcci,
        )
        res_a, attn_out, hc_nxt, hc_post, hc_comb = abi4.record_abi4_op(
            capture, DRAFT_ATTN_SB_KERNEL_NAME, attn_manifest,
            [dh, dpre, x_p, post_p, comb_p, positions, ori_kv_layers[s_idx], cur_swa_pt, attn_descs[s_idx]],
            attn_outs, elf_path=paths.get(DRAFT_ATTN_SB_KERNEL_NAME), reuse_workspace=False,
            tp_group=tp_group, bundle_factory=bundle_factory, op_node_cls=op_node_cls,
        )
        dh_mid = dh if mm == 0 else res_a
        res_f, ffn_out, next_pre, next_post, next_comb = record_dsv41_draft_ffn_sb(
            dh_mid, attn_out, hc_post, hc_comb, hc_nxt, ffn_descs[s_idx],
            capture=capture, kernel_name=DRAFT_FFN_SB_KERNEL_NAME, pad_next_pre_rows=6,
            elf_path=paths.get(DRAFT_FFN_SB_KERNEL_NAME), blocks=blocks,
            sync_all=sync_all, no_dcci=no_dcci, tp_group=tp_group,
            bundle_factory=bundle_factory, op_node_cls=op_node_cls,
        )
        dh, dpre, pending = res_f, next_pre, (ffn_out, next_post, next_comb)

    assert pending is not None
    s_i = int(steps)
    prop_buf = abi4.alloc_like(tail_desc_u64, (1, s_i), "int64") if proposed is None else proposed
    ver_buf = abi4.alloc_like(tail_desc_u64, (1, 1 + s_i), "int64") if verify_ids is None else verify_ids
    tail_manifest = abi4.make_mix_manifest(
        DRAFT_TAIL_SB_KERNEL_NAME, _DRAFT_TAIL_SB_INPUT_NAMES,
        (("proposed", "int64", [1, s_i]), ("verify_ids", "int64", [1, 1 + s_i])),
        blocks=blocks, workspace_sizes=(DRAFT_TAIL_WS_BYTES,), sync_all=sync_all, no_dcci=no_dcci,
    )
    prop_out, ver_out = abi4.record_abi4_op(
        capture, DRAFT_TAIL_SB_KERNEL_NAME, tail_manifest,
        [dh, pending[0], pending[1], pending[2], dpre, anchor, tail_desc_u64],
        [prop_buf, ver_buf], elf_path=paths.get(DRAFT_TAIL_SB_KERNEL_NAME),
        reuse_workspace=reuse_workspace, tp_group=tp_group, retain_indices=(0, 1),
        bundle_factory=bundle_factory, op_node_cls=op_node_cls,
    )
    return DraftGraphOutputs(proposed=prop_out, verify_ids=ver_out, h_final=dh, pre_final=dpre, swa_pt=cur_swa_pt)
