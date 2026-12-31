# SPDX-License-Identifier: Apache-2.0
"""BladeRT ABI-4 Target Verify descriptor packers & 40-layer 1-segment composers (SB + MB).

Composes ALL 40 layers of DeepSeek-V4.1-Flash Target Verify into ONE BladeRT
``MegaCapture`` segment (``len(capture.segments()) == 1``, zero ``sgl_kernel_npu``
launches, every node ``<= 16 << 32`` IO slots).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sgl_npu_mega.operators.ascendc import _dsv41_abi4 as abi4
from sgl_npu_mega.operators.ascendc import draft_native as dn
from sgl_npu_mega.operators.ascendc import kv_compressor as kvc
from sgl_npu_mega.operators.ascendc import quant_lightning_indexer as indexer_mod
from sgl_npu_mega.operators.ascendc import quant_sparse_lightning_indexer as sparse_indexer_mod
from sgl_npu_mega.operators.ascendc import target_aux_native as tax

INDEXED_Q_PROLOGUE_KERNEL_NAME = "dsv41_indexed_q_prologue_mb"
TARGET_ATTN_NORMAL_MB_KERNEL_NAME = dn.TARGET_ATTN_NORMAL_MB_KERNEL_NAME
VERIFY_META_KERNEL_NAME = "dsv41_verify_in_graph_meta"
STATIC_EPILOGUE_KERNEL_NAME = "dsv41_dspark_static_epilogue"
TARGET_ATTN_HC_PA_ORI_SB_KERNEL_NAME = "dsv41_target_attn_hc_pa_ori_sb"
TARGET_ATTN_PA_ORI_SB_KERNEL_NAME = "dsv41_target_attn_pa_ori_sb"
INDEXED_Q_PROLOGUE_SB_KERNEL_NAME = "dsv41_indexed_q_prologue_sb"
TARGET_MOE_SB_KERNEL_NAME = dn.TARGET_MOE_SB_KERNEL_NAME

TARGET_ATTN_SB_DESC_WORDS = 48
TARGET_ATTN_SB_WS_BYTES = 6 * 1024 * 1024  # ag_normal::WS_TOTAL_BYTES (6 MiB)
IDX_Q_SB_DESC_WORDS = 24
TARGET_ATTN_SB_FLAG_WITH_COMM = 1 << 0
TARGET_ATTN_SB_FLAG_MERGE_MODE_1 = 1 << 1
TARGET_ATTN_SB_FLAG_X_IS_FP32 = 1 << 2
TARGET_ATTN_SB_FLAG_INLINE_PA_CMP = 1 << 3

IDX_Q_DESC_WORDS = 24
VERIFY_META_DESC_WORDS = 16
STATIC_EPI_DESC_WORDS = 16
IDX_Q_HEADS = 32
IDX_Q_PACKED_DIM = 64
IDX_Q_SCALE_DIM = 4

VERIFY_META_FLAG_IGNORE_LIVE_MASK = 1 << 18
STATIC_EPI_CTRL_DISABLE_SWA = 1 << 0
STATIC_EPI_CTRL_DISABLE_ENGRAM = 1 << 1

# DeepSeek-V4.1-Flash 40-layer Target Verify topology
TARGET_NUM_LAYERS = 40
TARGET_ENGRAM_LAYERS = (1, 14)
TARGET_RATIO2_LAYERS = (2, 8, 14)
TARGET_CAND_INDEXER_LAYER = 20
TARGET_KV_SOURCE_LAYERS = (2, 8, 14, 20)
TARGET_SPARSE_INDEXER_LAYERS = (24, 28, 32, 36)
TARGET_INDEX_SOURCE_LAYERS = (2, 8, 14, 20, 24, 28, 32, 36)
TARGET_FUSED_TAP_LAYERS = (37, 38, 39)

_IDX_Q_INPUT_NAMES = ("h_in", "pre_in", "pos_t", "attn_ws_in", "y_io_in", "desc_u64")
_TARGET_ATTN_HC_SB_INPUT_NAMES = (
    "h_in", "pre_in", "x_pend_in", "post_pend_in", "comb_pend_in",
    "positions", "ori_kv", "swa_pt", "attn_ws_in", "desc_u64",
)
_TARGET_ATTN_PA_SB_INPUT_NAMES = (
    "x_bf16", "positions", "ori_kv", "swa_pt", "cmp_topk", "cmp_topk_len", "attn_ws_in", "desc_u64",
)
_IDX_Q_SB_INPUT_NAMES = ("h_in", "pre_in", "x_or_y_in", "post_pend_in", "comb_pend_in", "positions", "desc_u64")
_TARGET_ATTN_MB_INPUT_NAMES = (
    "x_bf16", "h_exp", "post_exp", "comb_exp", "pre_exp", "pos_t", "ori_kv",
    "swa_pt", "cmp_topk", "attn_ws_in", "moe_ws_misc_in", "out_res_in", "desc_u64",
)
_VERIFY_META_INPUT_NAMES = (
    "positions", "out_cache_loc", "live_mask", "block_tables",
    "actual_seq_lengths_kv", "seqused", "desc_u64",
)
_STATIC_EPI_INPUT_NAMES = (
    "candidates", "target_predict", "seq_lens", "req_pool_indices",
    "out_cache_loc", "full_to_swa", "engram_history_in", "desc_u64",
)


@dataclass(frozen=True)
class VerifyMetaOutputs:
    pos_c1: Any
    loc_c1: Any
    topk_len_c1: Any
    pos_c2: Any
    loc_c2: Any
    topk_len_c2: Any
    cmp_lens_c2: Any
    cmp_res_c2: Any


@dataclass(frozen=True)
class StaticEpilogueOutputs:
    num_correct_drafts: Any
    bonus: Any
    cap_trim_lens: Any
    accept_lens: Any
    new_seq_lens: Any
    out_tokens: Any
    committed_swa_loc: Any
    engram_history: Any


@dataclass(frozen=True)
class Target40LOutputs:
    target_predict: Any
    epilogue: StaticEpilogueOutputs
    seed_ori_kv: tuple[Any, Any, Any]
    h_final: Any
    pre_final: Any


# ---------------------------------------------------------------------------
# Flag calculators & pure-Python descriptor packers
# ---------------------------------------------------------------------------

def pack_indexed_q_prologue_mb_desc_u64(  # pylint: disable=too-many-arguments,too-many-locals
    *,
    b_in: Any, sb_in: Any, qn: Any, b_idx_q: Any, sb_idx_q: Any, w_proj: Any, rope_table: Any,
    num_tokens: int, with_hc: int,
    eps: float = 1e-6, hc_eps: float = 1e-5, hc_rms_eps: float = 1e-6, hc_rounds: int = 20,
    hw_scale: float = 1.0,
    fn_dual: Any = None, hc_base: Any = None, hc_scale: Any = None, hc_norm: Any = None,
) -> list[int]:
    """Pack ``desc_u64[24]`` for ``dsv41_indexed_q_prologue_mb``."""
    t_i, mode_i = int(num_tokens), int(with_hc)
    if not 1 <= t_i <= dn.DRAFT_MAX_T:
        raise ValueError(f"num_tokens={t_i} out of [1, {dn.DRAFT_MAX_T}]")
    if mode_i not in (0, 1, 2):
        raise ValueError(f"with_hc must be 0, 1, or 2, got {mode_i}")
    words = [0] * IDX_Q_DESC_WORDS
    for i, obj in enumerate((
        b_in, sb_in, qn, b_idx_q, sb_idx_q, w_proj, rope_table,
        fn_dual, hc_base, hc_scale, hc_norm,
    )):
        words[i] = abi4.ptr_of(obj)
    words[11] = abi4.pack_u32_pair(t_i, mode_i)
    words[12] = abi4.pack_u32_pair(abi4.f32_to_u32(eps), abi4.f32_to_u32(hc_eps))
    words[13] = abi4.pack_u32_pair(abi4.f32_to_u32(hc_rms_eps), hc_rounds)
    words[14] = abi4.pack_u32_pair(abi4.f32_to_u32(hw_scale), 0)
    return words


def build_indexed_q_prologue_mb_desc_u64(*, device: Any = None, **kwargs: Any):
    return abi4.desc_u64_to_tensor(pack_indexed_q_prologue_mb_desc_u64(**kwargs), device=device)


def compute_verify_meta_dtype_flags(  # pylint: disable=too-many-arguments
    *,
    positions: Any, out_cache_loc: Any, live_mask: Any, block_tables: Any,
    actual_seq_lengths_kv: Any, seqused: Any,
    pos_c1: Any, loc_c1: Any, pos_c2: Any, loc_c2: Any,
    ignore_live_mask: bool = False,
) -> int:
    """Compute ``dtype_flags`` bitmask for ``dsv41_verify_in_graph_meta``."""
    bit_slots = (
        (0, positions), (1, out_cache_loc), (2, live_mask), (3, block_tables),
        (4, actual_seq_lengths_kv), (5, seqused),
        (6, pos_c1), (7, loc_c1), (10, pos_c2), (11, loc_c2),
    )
    flags = VERIFY_META_FLAG_IGNORE_LIVE_MASK if ignore_live_mask else 0
    for bit, ten in bit_slots:
        if ten is None:
            continue
        dt = abi4.dtype_name(ten)
        if dt == "int64":
            flags |= 1 << bit
        elif bit == 2 and dt in ("bool", "uint8"):
            flags |= 1 << 16
        elif dt != "int32":
            raise ValueError(f"Unsupported verify_in_graph_meta tensor bit {bit} dtype={dt}")
    return flags


def pack_verify_in_graph_meta_desc_u64(  # pylint: disable=too-many-arguments
    *,
    num_tokens: int, bs: int, cap_c2: int,
    page_size: int = 128, max_pages: int = 64, index_topk: int = 512,
    cand_step: int = 8, cand_topk_blocks: int = 2048, dtype_flags: int = 0,
    idx_pt_c1: Any = None, idx_pt_c2: Any = None, kv_lens_c1: Any = None, vis_blocks_c1: Any = None,
) -> list[int]:
    """Pack ``desc_u64[16]`` for ``dsv41_verify_in_graph_meta``."""
    t_i, bs_i = int(num_tokens), int(bs)
    if not 1 <= t_i <= 64 or not 1 <= bs_i <= 16:
        raise ValueError(f"T={t_i}, bs={bs_i} out of supported verify_in_graph_meta range")
    if int(page_size) <= 0:
        raise ValueError(f"page_size must be positive, got {page_size}")
    t_packed = (t_i & 0xFFFF) | ((bs_i & 0xFFFF) << 16)
    words = [0] * VERIFY_META_DESC_WORDS
    words[0:4] = [abi4.ptr_of(x) for x in (idx_pt_c1, idx_pt_c2, kv_lens_c1, vis_blocks_c1)]
    words[4] = abi4.pack_u32_pair(t_packed, cap_c2)
    words[5] = abi4.pack_u32_pair(page_size, max_pages)
    words[6] = abi4.pack_u32_pair(index_topk, cand_step)
    words[7] = abi4.pack_u32_pair(cand_topk_blocks, dtype_flags)
    return words


def build_verify_in_graph_meta_desc_u64(*, device: Any = None, **kwargs: Any):
    return abi4.desc_u64_to_tensor(pack_verify_in_graph_meta_desc_u64(**kwargs), device=device)


def compute_target_layer_flags(  # pylint: disable=too-many-arguments
    layer_id: int,
    *,
    num_layers: int = TARGET_NUM_LAYERS,
    engram_layers: Sequence[int] = TARGET_ENGRAM_LAYERS,
    index_source_layers: Sequence[int] = TARGET_INDEX_SOURCE_LAYERS,
    fused_tap_layers: Sequence[int] = TARGET_FUSED_TAP_LAYERS,
    swa_loc_is_i64: bool = False,
    with_comm: bool = True,
    use_mte64: bool = True,
) -> tuple[int, int, int]:
    """Compute exact ``(attn_flags, moe_flags, idx_with_hc)`` for Target MB layer ``layer_id``."""
    lid = int(layer_id)
    if not 0 <= lid < int(num_layers):
        raise ValueError(f"layer_id={lid} out of [0, {num_layers})")
    eng_set, idx_set, tap_set = set(engram_layers), set(index_source_layers), set(fused_tap_layers)
    fuse = bool(with_comm and use_mte64)
    prev_emitted_next = fuse and lid > 0 and lid not in eng_set
    can_emit_next = fuse and (lid + 1 < int(num_layers)) and ((lid + 1) not in eng_set)
    emit_tap = can_emit_next and ((lid + 1) in tap_set)
    is_non_hc = (lid in eng_set) or (lid in idx_set)

    attn_flags = dn.ATTN_FLAG_DO_SCATTER_ORI
    if with_comm:
        attn_flags |= dn.ATTN_FLAG_WITH_COMM
    if swa_loc_is_i64:
        attn_flags |= dn.ATTN_FLAG_SWA_LOC_I64
    if use_mte64:
        attn_flags |= dn.ATTN_FLAG_MTE64
    if fuse:
        attn_flags |= dn.ATTN_FLAG_FUSE_EXPAND
    if not is_non_hc and prev_emitted_next:
        attn_flags |= dn.ATTN_FLAG_PRE_COLLAPSED
    if lid in idx_set:
        attn_flags |= dn.ATTN_FLAG_SKIP_WQA

    moe_flags = dn.MOE_FLAG_ATTN_BF16 | dn.MOE_FLAG_FUSE_POST
    if with_comm:
        moe_flags |= dn.MOE_FLAG_WITH_COMM
    if use_mte64:
        moe_flags |= dn.MOE_FLAG_MTE64
    if fuse:
        moe_flags |= dn.MOE_FLAG_PRE_EXPANDED
    if can_emit_next:
        moe_flags |= dn.MOE_FLAG_EMIT_NEXT
    if emit_tap:
        moe_flags |= dn.MOE_FLAG_EMIT_TAP

    if lid not in idx_set:
        idx_with_hc = -1
    elif lid in eng_set:
        idx_with_hc = 0
    elif prev_emitted_next:
        idx_with_hc = 2
    else:
        idx_with_hc = 1
    return attn_flags, moe_flags, idx_with_hc


def compute_static_epilogue_dtype_flags(  # pylint: disable=too-many-arguments
    *,
    candidates: Any, target_predict: Any, seq_lens: Any, req_pool_indices: Any,
    out_cache_loc: Any, full_to_swa: Any, new_seq_lens_out: Any, num_correct_drafts_out: Any,
    engram_history: Any = None, verify_lens: Any = None, inject_gate: Any = None,
    future_relay_new_seq_lens: Any = None,
) -> int:
    """Compute ``dtype_flags`` for ``dsv41_dspark_static_epilogue``."""
    checks = (
        (0, seq_lens, "int64"), (1, req_pool_indices, "int64"), (2, out_cache_loc, "int64"),
        (3, verify_lens, "int64"), (4, inject_gate, "int64"), (5, new_seq_lens_out, "int64"),
        (6, future_relay_new_seq_lens, "int64"), (7, num_correct_drafts_out, "int64"),
        (8, engram_history, "int32"), (9, full_to_swa, "int64"),
        (10, candidates, "int32"), (11, target_predict, "int32"),
    )
    flags = 0
    for bit, ten, match_dt in checks:
        if ten is not None and abi4.dtype_name(ten) == match_dt:
            flags |= 1 << bit
    return flags


def pack_dspark_static_epilogue_desc_u64(  # pylint: disable=too-many-arguments
    *,
    bs: int, hist_stride: int, hist_width: int, map_len: int,
    dtype_flags: int = 0, ctrl_flags: int = 0,
    verify_lens: Any = None, inject_gate: Any = None, block_accept_lens_out: Any = None,
    future_relay_new_seq_lens: Any = None, future_relay_output_tokens: Any = None,
    gated_commit_lens_out: Any = None,
) -> list[int]:
    """Pack ``desc_u64[16]`` for ``dsv41_dspark_static_epilogue``."""
    bs_i = int(bs)
    if not 1 <= bs_i <= 64:
        raise ValueError(f"bs={bs_i} out of [1, 64]")
    if int(hist_width) > 8 or (int(hist_width) > 0 and int(hist_stride) < int(hist_width)):
        raise ValueError(f"invalid engram history geometry stride={hist_stride}, width={hist_width}")
    words = [0] * STATIC_EPI_DESC_WORDS
    for i, obj in enumerate((
        verify_lens, inject_gate, block_accept_lens_out,
        future_relay_new_seq_lens, future_relay_output_tokens, gated_commit_lens_out,
    )):
        words[i] = abi4.ptr_of(obj)
    words[6] = abi4.pack_u32_pair(bs_i, hist_stride)
    words[7] = abi4.pack_u32_pair(hist_width, map_len)
    words[8] = abi4.pack_u32_pair(dtype_flags, ctrl_flags)
    return words


def build_dspark_static_epilogue_desc_u64(*, device: Any = None, **kwargs: Any):
    return abi4.desc_u64_to_tensor(pack_dspark_static_epilogue_desc_u64(**kwargs), device=device)


def pack_target_attn_sb_desc_u64(  # pylint: disable=too-many-arguments,too-many-locals
    *,
    b_in: Any, sb_in: Any, qn: Any, kn: Any,
    b_q: Any, sb_q: Any, b_a: Any, sb_a: Any, b_b: Any, sb_b: Any,
    pa_ring: Any, pa_cp: Any, rope_table: Any, sink: Any,
    win_mask: Any, cmp_mask: Any, pa_lut_fp8: Any, pa_swa_loc: Any,
    pa_max_pages: int, pa_max_slots: int, pa_loc_is_i64: bool = False,
    ncp: int = 0, cp_stride: int = 0, num_tokens: int = 6, eps: float = 1e-6,
    rank: int = 0, with_comm: bool = True, merge_mode: int = 0, x_is_fp32: bool = True,
    inline_pa_cmp: bool = False,
    fn_dual: Any = None, hc_base: Any = None, hc_scale: Any = None, hc_norm: Any = None,
    hc_eps: float = 1e-6, hc_rms_eps: float = 1e-6, hc_rounds: int = 20,
    pa_cmp_kv: Any = None, pa_cmp_pt: Any = None, pa_lut_fp4: Any = None,
    pa_cmp_page_size: int = 0, pa_cmp_max_pages: int = 0, tap_gm: Any = None,
    windows: Sequence[Any] | None = None,
) -> list[int]:
    """Pack ``desc_u64[48]`` shared by ``dsv41_target_attn_{hc_,}pa_ori_sb``."""
    t_i = int(num_tokens)
    if t_i != 6:
        raise ValueError(f"BS=1 FastT6 Target Attention requires num_tokens=6, got {t_i}")
    if int(merge_mode) not in (0, 1):
        raise ValueError(f"merge_mode must be 0 or 1, got {merge_mode}")
    if int(pa_max_pages) <= 0 or int(pa_max_slots) <= 0:
        raise ValueError(f"pa_max_pages={pa_max_pages}, pa_max_slots={pa_max_slots} must be positive")
    if with_comm and not 0 <= int(rank) < dn.DRAFT_WORLD_SIZE:
        raise ValueError(f"rank={rank} out of [0, {dn.DRAFT_WORLD_SIZE})")

    words = [0] * TARGET_ATTN_SB_DESC_WORDS
    required_slots = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 16}
    all_ptrs = (
        b_in, sb_in, qn, kn, b_q, sb_q, b_a, sb_a, b_b, sb_b,
        pa_ring, pa_cp, rope_table, sink, win_mask, cmp_mask, pa_lut_fp8, pa_swa_loc,
        fn_dual, hc_base, hc_scale, hc_norm, pa_cmp_kv, pa_cmp_pt, pa_lut_fp4, tap_gm,
    )
    for idx, p_obj in enumerate(all_ptrs):
        p_val = abi4.ptr_of(p_obj)
        if idx in required_slots and p_val == 0:
            raise ValueError(f"target_attn_sb descriptor pointer slot {idx} must be non-null")
        words[idx] = p_val
    if int(ncp) > 0 and (words[11] == 0 or words[15] == 0):
        raise ValueError("ncp > 0 requires non-null pa_cp and cmp_mask")
    if inline_pa_cmp and (int(ncp) <= 0 or words[22] == 0 or words[23] == 0 or words[24] == 0 or int(pa_cmp_page_size) <= 0):
        raise ValueError("inline_pa_cmp=True requires ncp>0, pa_cmp_kv, pa_cmp_pt, pa_lut_fp4, pa_cmp_page_size>0")
    words[26:34] = abi4.norm_windows(windows, required=bool(with_comm))

    max_pages_flags = (int(pa_max_pages) & 0x7FFFFFFF) | ((1 if pa_loc_is_i64 else 0) << 31)
    flags = (
        (TARGET_ATTN_SB_FLAG_WITH_COMM if with_comm else 0)
        | (TARGET_ATTN_SB_FLAG_MERGE_MODE_1 if int(merge_mode) == 1 else 0)
        | (TARGET_ATTN_SB_FLAG_X_IS_FP32 if x_is_fp32 else 0)
        | (TARGET_ATTN_SB_FLAG_INLINE_PA_CMP if inline_pa_cmp else 0)
    )
    words[34] = abi4.pack_u32_pair(max_pages_flags, int(ncp))
    words[35] = abi4.as_u64(pa_max_slots)
    words[36] = abi4.pack_u32_pair(int(cp_stride), t_i)
    words[37] = abi4.pack_u32_pair(int(pa_cmp_page_size), int(pa_cmp_max_pages))
    words[38] = abi4.pack_u32_pair(abi4.f32_to_u32(eps), abi4.f32_to_u32(hc_eps))
    words[39] = abi4.pack_u32_pair(abi4.f32_to_u32(hc_rms_eps), int(hc_rounds))
    words[40] = abi4.pack_u32_pair(int(rank) if with_comm else 0, flags)
    return words


def build_target_attn_sb_desc_u64(*, device: Any = None, **kwargs: Any):
    return abi4.desc_u64_to_tensor(pack_target_attn_sb_desc_u64(**kwargs), device=device)


def pack_indexed_q_prologue_sb_desc_u64(  # pylint: disable=too-many-arguments,too-many-locals
    *,
    b_in: Any, sb_in: Any, qn: Any, b_idx_q: Any, sb_idx_q: Any, w_proj: Any, rope_table: Any,
    ws: Any, merge_mode: int = 1, x_is_fp32: bool = True,
    eps: float = 1e-6, hc_eps: float = 1e-6, hc_rms_eps: float = 1e-6, hc_rounds: int = 20,
    hw_scale: float = 1.0,
    fn_dual: Any = None, hc_base: Any = None, hc_scale: Any = None, hc_norm: Any = None, tmp_hc: Any = None,
) -> list[int]:
    """Pack ``desc_u64[24]`` for ``dsv41_indexed_q_prologue_sb``."""
    mm_i = int(merge_mode)
    if mm_i not in (0, 1, 2):
        raise ValueError(f"merge_mode must be 0, 1, or 2, got {mm_i}")
    words = [0] * IDX_Q_SB_DESC_WORDS
    for idx, p_obj in enumerate((
        b_in, sb_in, qn, b_idx_q, sb_idx_q, w_proj, rope_table,
        fn_dual, hc_base, hc_scale, hc_norm, ws, tmp_hc,
    )):
        p_val = abi4.ptr_of(p_obj)
        if idx < 7 and p_val == 0:
            raise ValueError(f"indexed_q_prologue_sb descriptor pointer slot {idx} must be non-null")
        words[idx] = p_val
    if words[11] == 0:
        raise ValueError("indexed_q_prologue_sb requires non-null ws (pa_attn_ws)")
    if mm_i < 2 and any(words[i] == 0 for i in (7, 8, 9, 10, 12)):
        raise ValueError("merge_mode < 2 requires fn_dual, hc_base, hc_scale, hc_norm, and tmp_hc")
    words[13] = abi4.pack_u32_pair(mm_i, 1 if x_is_fp32 else 0)
    words[14] = abi4.pack_u32_pair(abi4.f32_to_u32(eps), abi4.f32_to_u32(hc_eps))
    words[15] = abi4.pack_u32_pair(abi4.f32_to_u32(hc_rms_eps), int(hc_rounds))
    words[16] = abi4.pack_u32_pair(abi4.f32_to_u32(hw_scale), 0)
    return words


def build_indexed_q_prologue_sb_desc_u64(*, device: Any = None, **kwargs: Any):
    return abi4.desc_u64_to_tensor(pack_indexed_q_prologue_sb_desc_u64(**kwargs), device=device)


# ---------------------------------------------------------------------------
# Shared Target Verify Prologue, Indexer Stage, and Epilogue Recorders
# ---------------------------------------------------------------------------

def _resolve_outputs(
    ref: Any,
    specs: Sequence[tuple[str, Any, tuple[int, ...], str, tuple[str, ...]]],
) -> tuple[list[Any], list[int]]:
    outs: list[Any] = []
    caller_indices: list[int] = []
    for idx, (name, ten, expected_shape, default_dt, allowed_dts) in enumerate(specs):
        if ten is None:
            outs.append(abi4.alloc_like(ref, expected_shape, default_dt))
        else:
            abi4.check_contiguous(name, ten)
            dt = abi4.dtype_name(ten)
            if tuple(ten.shape) != expected_shape or dt not in allowed_dts:
                raise ValueError(f"{name} must be {expected_shape} {allowed_dts}, got {tuple(ten.shape)} {dt}")
            outs.append(ten)
            caller_indices.append(idx)
    return outs, caller_indices


def _record_target_prologue(  # pylint: disable=too-many-arguments,too-many-locals
    *,
    capture: Any, bs: int, t: int, c2: int,
    input_ids: Any, positions: Any, out_cache_loc: Any, live_mask: Any,
    block_tables: Any, actual_seq_lengths_kv: Any, seqused: Any,
    req_pool_indices: Any, swa_pt: Any, engram_history: Any, w_embed_local: Any,
    descs: Mapping[str, Any], replay_meta: dn.ReplayMetaInputs | None,
    pos_c1: Any, loc_c1: Any, topk_len_c1: Any, pos_c2: Any, loc_c2: Any,
    topk_len_c2: Any, cmp_lens_c2: Any, cmp_res_c2: Any,
    paths: Mapping[str, str | Path], blocks: int, sync_all: bool,
    tp_group: Any, bundle_factory: Callable[..., Any] | None, op_node_cls: Any,
) -> tuple[Any, VerifyMetaOutputs, Any, Any, int]:
    def _next_idx() -> int:
        return len(getattr(capture, "_nodes", ()))

    cur_swa_pt = swa_pt
    rm_idx: int | None = None
    if replay_meta is not None:
        rm_idx = _next_idx()
        cur_swa_pt = dn.record_dsv41_replay_meta_batch(
            replay_meta.req_to_token, replay_meta.req_pool_indices,
            replay_meta.full_to_swa_mapping, replay_meta.seq_lens_dev,
            swa_pt, replay_meta.desc_u64,
            capture=capture, elf_path=paths.get(dn.REPLAY_META_BATCH_KERNEL_NAME),
            blocks=blocks, sync_all=sync_all, bundle_factory=bundle_factory, op_node_cls=op_node_cls,
        )

    vmeta_idx = _next_idx()
    vm_outs, vm_caller = _resolve_outputs(positions, (
        ("pos_c1", pos_c1, (t,), "int64", ("int32", "int64")),
        ("loc_c1", loc_c1, (t,), "int32", ("int32", "int64")),
        ("topk_len_c1", topk_len_c1, (t,), "int32", ("int32",)),
        ("pos_c2", pos_c2, (c2,), "int64", ("int32", "int64")),
        ("loc_c2", loc_c2, (c2,), "int32", ("int32", "int64")),
        ("topk_len_c2", topk_len_c2, (t,), "int32", ("int32",)),
        ("cmp_lens_c2", cmp_lens_c2, (bs,), "int32", ("int32",)),
        ("cmp_res_c2", cmp_res_c2, (bs,), "int32", ("int32",)),
    ))
    vmeta_manifest = abi4.make_mix_manifest(
        VERIFY_META_KERNEL_NAME, _VERIFY_META_INPUT_NAMES,
        (
            ("pos_c1", abi4.dtype_name(vm_outs[0]), [t]),
            ("loc_c1", abi4.dtype_name(vm_outs[1]), [t]),
            ("topk_len_c1", "int32", [t]),
            ("pos_c2", abi4.dtype_name(vm_outs[3]), [c2]),
            ("loc_c2", abi4.dtype_name(vm_outs[4]), [c2]),
            ("topk_len_c2", "int32", [t]),
            ("cmp_lens_c2", "int32", [bs]),
            ("cmp_res_c2", "int32", [bs]),
        ),
        blocks=blocks, sync_all=sync_all,
    )
    vm_rec = abi4.record_abi4_op(
        capture, VERIFY_META_KERNEL_NAME, vmeta_manifest,
        [positions, out_cache_loc, live_mask, block_tables, actual_seq_lengths_kv, seqused, descs["verify_meta"]],
        vm_outs, elf_path=paths.get(VERIFY_META_KERNEL_NAME), reuse_workspace=False,
        control_predecessors=(rm_idx,) if rm_idx is not None else (),
        retain_indices=vm_caller, bundle_factory=bundle_factory, op_node_cls=op_node_cls,
    )
    vmeta = VerifyMetaOutputs(*vm_rec)

    embed_idx = _next_idx()
    dh = dn.record_dsv41_sharded_embed_mte64(
        input_ids, w_embed_local, descs["embed"],
        capture=capture, repeat_rows=dn.DRAFT_HC_STREAMS,
        elf_path=paths.get(dn.SHARDED_EMBED_KERNEL_NAME), blocks=blocks, sync_all=sync_all,
        tp_group=tp_group, control_predecessors=(vmeta_idx,),
        bundle_factory=bundle_factory, op_node_cls=op_node_cls,
    )

    engram_idx = _next_idx()
    engram_out = abi4.alloc_like(w_embed_local, (2, t, tax.ENGRAM_OUT_COLS), "bfloat16")
    engram_kv = abi4.record_abi4_op(
        capture, tax.ENGRAM_KERNEL_NAME,
        tax.build_engram_hash_gather_manifest(num_tokens=t, blocks=blocks, sync_all=sync_all),
        [input_ids, positions, req_pool_indices, engram_history, descs["engram"]],
        [engram_out], elf_path=paths.get(tax.ENGRAM_KERNEL_NAME), tp_group=tp_group,
        control_predecessors=(embed_idx,), bundle_factory=bundle_factory, op_node_cls=op_node_cls,
    )
    return cur_swa_pt, vmeta, dh, engram_kv, engram_idx


def _record_target_indexer_stage(  # pylint: disable=too-many-arguments,too-many-locals
    *,
    capture: Any, lid: int, t: int, tc: int, topk: int, cand_topk_blocks: int,
    y_for_idx: Any, q_pack: Any, q_sc: Any, head_w: Any, w_embed_local: Any,
    vmeta: VerifyMetaOutputs, positions: Any, block_tables: Any,
    cu_seqlens_q: Any, seqused: Any, seqused_q: Any, start_pos: Any,
    kv_cmp_weights: Mapping[int, tuple[Any, Any, Any, Any, Any]],
    low_ratio_pools: Mapping[int, tuple[Any, Any, Any, Any]],
    indexer_pools: Mapping[int, tuple[Any, Any, Any]],
    sparse_indexer_pools: Mapping[int, tuple[Any, Any, Any]],
    c1_idx_k: Any, c1_idx_dk: Any, cand_indices: Any, cand_lengths: Any,
    paths: Mapping[str, str | Path], blocks: int, sync_all: bool,
    bundle_factory: Callable[..., Any] | None, op_node_cls: Any,
) -> tuple[Any, Any, Any, Any, Any]:
    if lid in TARGET_RATIO2_LAYERS or (
        lid == TARGET_CAND_INDEXER_LAYER and lid in kv_cmp_weights and lid in low_ratio_pools
    ):
        is_r2 = lid in TARGET_RATIO2_LAYERS
        out_rows = tc if is_r2 else t
        wkv, wgate, state_cache, state_bt, cmp_params = kv_cmp_weights[lid]
        out_kv = abi4.alloc_like(w_embed_local, (out_rows, kvc.KV_COMPRESSOR_DIM), "bfloat16")
        st_out = state_cache.detach()
        out_kv, _ = abi4.record_abi4_op(
            capture, kvc.KV_COMPRESSOR_KERNEL_NAME,
            kvc.build_kv_compressor_manifest(
                t_cmp=out_rows, state_shape=state_cache.shape, blocks=blocks, sync_all=sync_all,
            ),
            [y_for_idx, wkv, wgate, state_cache, state_bt, cu_seqlens_q, seqused, start_pos, cmp_params],
            [out_kv, st_out], elf_path=paths.get(kvc.KV_COMPRESSOR_KERNEL_NAME),
            retain_indices=(1,) if is_r2 else (),
            bundle_factory=bundle_factory, op_node_cls=op_node_cls,
        )
        cmp_kv_pool, idx_k_pool, idx_sc_pool, lrk_desc = low_ratio_pools[lid]
        cmp_kv_o, idx_k_o, idx_sc_o = cmp_kv_pool.detach(), idx_k_pool.detach(), idx_sc_pool.detach()
        lrk_pos = vmeta.pos_c2 if is_r2 else vmeta.pos_c1
        lrk_loc = vmeta.loc_c2 if is_r2 else vmeta.loc_c1
        _, idx_k_o, idx_sc_o = abi4.record_abi4_op(
            capture, tax.LOW_RATIO_K_KERNEL_NAME,
            tax.build_low_ratio_k_epilogue_manifest(
                max_cmp_slots=int(cmp_kv_pool.shape[0]), max_idx_slots=int(idx_k_pool.shape[0]),
                blocks=blocks, sync_all=sync_all,
            ),
            [out_kv, lrk_pos, lrk_loc, lrk_loc, cmp_kv_pool, idx_k_pool, idx_sc_pool, lrk_desc],
            [cmp_kv_o, idx_k_o, idx_sc_o], elf_path=paths.get(tax.LOW_RATIO_K_KERNEL_NAME),
            retain_indices=(0, 1, 2), bundle_factory=bundle_factory, op_node_cls=op_node_cls,
        )
        if not is_r2:
            c1_idx_k, c1_idx_dk = idx_k_o, idx_sc_o
        idx_k, idx_dk, idx_params = idx_k_o, idx_sc_o, indexer_pools[lid][2]
        idx_pos = vmeta.cmp_lens_c2 if is_r2 else positions
    else:
        idx_k, idx_dk, idx_params = (
            indexer_pools[lid] if lid == TARGET_CAND_INDEXER_LAYER else sparse_indexer_pools[lid]
        )
        if lid in TARGET_SPARSE_INDEXER_LAYERS and c1_idx_k is not None and idx_k.data_ptr() == c1_idx_k.data_ptr():
            idx_k, idx_dk = c1_idx_k, c1_idx_dk
        idx_pos = positions

    if lid in TARGET_RATIO2_LAYERS or lid == TARGET_CAND_INDEXER_LAYER:
        q_idx = abi4.alloc_like(positions, (t, topk), "int32")
        q_cidx = abi4.alloc_like(positions, (t, cand_topk_blocks), "int32")
        q_clen = abi4.alloc_like(positions, (t,), "int32")
        q_idx, q_cidx, q_clen = abi4.record_abi4_op(
            capture, indexer_mod.QUANT_LIGHTNING_INDEXER_KERNEL_NAME,
            indexer_mod.build_quant_lightning_indexer_manifest(
                t=t, topk=topk, cand_topk_blocks=cand_topk_blocks, blocks=blocks, sync_all=sync_all,
            ),
            [q_pack, q_sc, head_w, idx_k, idx_dk, block_tables,
             cu_seqlens_q, seqused_q, idx_pos, vmeta.cmp_res_c2, idx_params],
            [q_idx, q_cidx, q_clen],
            elf_path=paths.get(indexer_mod.QUANT_LIGHTNING_INDEXER_KERNEL_NAME),
            bundle_factory=bundle_factory, op_node_cls=op_node_cls,
        )
        if lid == TARGET_CAND_INDEXER_LAYER:
            cand_indices, cand_lengths = q_cidx, q_clen
        return q_idx, c1_idx_k, c1_idx_dk, cand_indices, cand_lengths

    assert cand_indices is not None and cand_lengths is not None
    sp_idx = abi4.alloc_like(positions, (t, topk), "int32")
    sp_idx = abi4.record_abi4_op(
        capture, sparse_indexer_mod.QUANT_SPARSE_LIGHTNING_INDEXER_KERNEL_NAME,
        sparse_indexer_mod.build_quant_sparse_lightning_indexer_manifest(
            num_tokens=t, topk=topk, blocks=blocks, sync_all=sync_all,
        ),
        [q_pack, q_sc, head_w, idx_k, idx_dk, block_tables, cand_indices, cand_lengths,
         cu_seqlens_q, seqused_q, positions, idx_params],
        [sp_idx], elf_path=paths.get(sparse_indexer_mod.QUANT_SPARSE_LIGHTNING_INDEXER_KERNEL_NAME),
        bundle_factory=bundle_factory, op_node_cls=op_node_cls,
    )
    return sp_idx, c1_idx_k, c1_idx_dk, cand_indices, cand_lengths


def _record_target_epilogue(  # pylint: disable=too-many-arguments,too-many-locals
    *,
    capture: Any, bs: int, t: int, dh: Any, dpre: Any,
    pending: tuple[Any, Any, Any] | None,
    onehot_pre: Any, dummy_bf16: Any, dummy_f32: Any,
    input_ids: Any, positions: Any, seq_lens: Any, req_pool_indices: Any,
    out_cache_loc: Any, full_to_swa: Any, engram_history: Any,
    main_hidden_tap: Any, seed_ori_kv: tuple[Any, Any, Any], descs: Mapping[str, Any],
    target_predict: Any, num_correct_drafts: Any, bonus: Any, cap_trim_lens: Any,
    accept_lens: Any, new_seq_lens: Any, out_tokens: Any, committed_swa_loc: Any,
    paths: Mapping[str, str | Path], blocks: int, sync_all: bool,
    tp_group: Any, bundle_factory: Callable[..., Any] | None, op_node_cls: Any,
) -> Target40LOutputs:
    if pending is not None:
        x_head_f32 = abi4.alloc_like(onehot_pre, (t, dn.DRAFT_HIDDEN_DIM), "float32")
        x_head_f32 = abi4.record_abi4_op(
            capture, tax.HEAD_INPUT_KERNEL_NAME,
            tax.build_head_input_manifest(num_tokens=t, blocks=blocks, sync_all=sync_all),
            [dh, pending[0], pending[1], pending[2], dpre, descs["head_input"]],
            [x_head_f32], elf_path=paths.get(tax.HEAD_INPUT_KERNEL_NAME),
            bundle_factory=bundle_factory, op_node_cls=op_node_cls,
        )
        vocab_inputs = [x_head_f32, dummy_bf16, dummy_f32, descs["vocab"]]
    else:
        vocab_inputs = [dummy_f32, dh, dpre, descs["vocab"]]

    if target_predict is None:
        pred_ids = abi4.alloc_like(positions, (t,), "int64")
    else:
        abi4.check_contiguous("target_predict", target_predict)
        if tuple(target_predict.shape) != (t,) or abi4.dtype_name(target_predict) != "int64":
            raise ValueError(f"target_predict must be ({t},) int64")
        pred_ids = target_predict
    pred_pairs = abi4.alloc_like(onehot_pre, (t, 2), "float32")
    pred_ids, _ = abi4.record_abi4_op(
        capture, tax.VOCAB_KERNEL_NAME,
        tax.build_vocab_top1_mx4_mb_manifest(num_tokens=t, blocks=blocks, sync_all=sync_all),
        vocab_inputs, [pred_ids, pred_pairs],
        elf_path=paths.get(tax.VOCAB_KERNEL_NAME), tp_group=tp_group, retain_indices=(0,),
        bundle_factory=bundle_factory, op_node_cls=op_node_cls,
    )

    b = int(bs)
    epi_outs, _ = _resolve_outputs(seq_lens, (
        ("num_correct_drafts", num_correct_drafts, (b,), "int32", ("int32", "int64")),
        ("bonus", bonus, (b,), "int64", ("int64",)),
        ("cap_trim_lens", cap_trim_lens, (b,), "int32", ("int32",)),
        ("accept_lens", accept_lens, (b,), "int32", ("int32",)),
        ("new_seq_lens", new_seq_lens, (b,), "int32", ("int32", "int64")),
        ("out_tokens", out_tokens, (b, 6), "int64", ("int64",)),
        ("committed_swa_loc", committed_swa_loc, (b * 6,), "int32", ("int32",)),
    ))
    engram_out = engram_history.detach()
    epi_outs.append(engram_out)
    epi_manifest = abi4.make_mix_manifest(
        STATIC_EPILOGUE_KERNEL_NAME, _STATIC_EPI_INPUT_NAMES,
        (
            ("num_correct_drafts_out", abi4.dtype_name(epi_outs[0]), [b]),
            ("bonus_out", "int64", [b]),
            ("cap_trim_lens_out", "int32", [b]),
            ("accept_lens_out", "int32", [b]),
            ("new_seq_lens_out", abi4.dtype_name(epi_outs[4]), [b]),
            ("out_tokens_out", "int64", [b, 6]),
            ("committed_swa_loc_out", "int32", [b * 6]),
            ("engram_history_out", abi4.dtype_name(engram_history), list(engram_history.shape)),
        ),
        blocks=blocks, sync_all=sync_all,
    )
    epi_rec = abi4.record_abi4_op(
        capture, STATIC_EPILOGUE_KERNEL_NAME, epi_manifest,
        [input_ids, pred_ids, seq_lens, req_pool_indices, out_cache_loc,
         full_to_swa, engram_history, descs["static_epilogue"]],
        epi_outs, elf_path=paths.get(STATIC_EPILOGUE_KERNEL_NAME), reuse_workspace=False,
        retain_indices=tuple(range(len(epi_outs))),
        bundle_factory=bundle_factory, op_node_cls=op_node_cls,
    )
    epi_out = StaticEpilogueOutputs(*epi_rec)

    ori0, ori1, ori2 = seed_ori_kv
    seed_outs = [ori0.detach(), ori1.detach(), ori2.detach()]
    s0, s1, s2 = abi4.record_abi4_op(
        capture, tax.SEED_KERNEL_NAME,
        tax.build_dspark_seed_mx8_mb_manifest(max_slots=int(ori0.shape[0]), blocks=blocks, sync_all=sync_all),
        [main_hidden_tap, positions, epi_out.committed_swa_loc, ori0, ori1, ori2, descs["seed"]],
        seed_outs, elf_path=paths.get(tax.SEED_KERNEL_NAME), retain_indices=(0, 1, 2),
        bundle_factory=bundle_factory, op_node_cls=op_node_cls,
    )
    return Target40LOutputs(
        target_predict=pred_ids, epilogue=epi_out, seed_ori_kv=(s0, s1, s2), h_final=dh, pre_final=dpre,
    )


def _record_engram_mhc(  # pylint: disable=too-many-arguments
    *,
    capture: Any, t: int, mode: int, dh: Any, dpre: Any,
    x_in: Any, post_in: Any, comb_in: Any, engram_kv: Any, desc_u64: Any,
    w_embed_local: Any, onehot_pre: Any, elf_path: str | Path | None,
    blocks: int, sync_all: bool, bundle_factory: Callable[..., Any] | None, op_node_cls: Any,
) -> tuple[Any, Any, Any, Any, Any]:
    outs = [
        abi4.alloc_like(w_embed_local, (t, 4, dn.DRAFT_HIDDEN_DIM), "bfloat16"),
        abi4.alloc_like(w_embed_local, (t, dn.DRAFT_HIDDEN_DIM), "bfloat16"),
        abi4.alloc_like(onehot_pre, (t, 4), "float32"),
        abi4.alloc_like(onehot_pre, (t, 4), "float32"),
        abi4.alloc_like(onehot_pre, (t, 4, 4), "float32"),
        abi4.alloc_like(w_embed_local, (1,), "bfloat16"),
    ]
    res, y, pre, post, comb, _ = abi4.record_abi4_op(
        capture, tax.MHC_KERNEL_NAME,
        tax.build_mhc_boundary_manifest(num_tokens=t, mode=mode, blocks=blocks, sync_all=sync_all),
        [dh, dpre, x_in, post_in, comb_in, engram_kv, desc_u64], outs,
        elf_path=elf_path, bundle_factory=bundle_factory, op_node_cls=op_node_cls,
    )
    return res, y, pre, post, comb


# ---------------------------------------------------------------------------
# 40-Layer 1-Segment Target Verify Composers (Multi-Batch & BS=1 Specialized)
# ---------------------------------------------------------------------------

def record_dsv41_target_40l_skeleton(  # pylint: disable=too-many-arguments,too-many-locals
    *,
    capture: Any, bs: int, n_tok: int = 6,
    input_ids: Any, positions: Any, out_cache_loc: Any, live_mask: Any,
    block_tables: Any, actual_seq_lengths_kv: Any, seqused: Any,
    start_pos: Any, cu_seqlens_q: Any, seqused_q: Any,
    seq_lens: Any, req_pool_indices: Any, full_to_swa: Any, swa_pt: Any,
    engram_history: Any, w_embed_local: Any, onehot_pre: Any,
    res_bufs: tuple[Any, Any], moe_ws_misc: Any, attn_ws: Any, y_io_buf: Any,
    main_hidden_tap: Any, ori_kv_layers: Sequence[Any], seed_ori_kv: tuple[Any, Any, Any],
    kv_cmp_weights: Mapping[int, tuple[Any, Any, Any, Any, Any]],
    low_ratio_pools: Mapping[int, tuple[Any, Any, Any, Any]],
    indexer_pools: Mapping[int, tuple[Any, Any, Any]],
    sparse_indexer_pools: Mapping[int, tuple[Any, Any, Any]],
    descs: Mapping[str, Any], replay_meta: dn.ReplayMetaInputs | None = None,
    cap_c2: int | None = None, t_cmp: int | None = None,
    topk: int = 512, cand_topk_blocks: int = 2048,
    pos_c1: Any = None, loc_c1: Any = None, topk_len_c1: Any = None,
    pos_c2: Any = None, loc_c2: Any = None, topk_len_c2: Any = None,
    cmp_lens_c2: Any = None, cmp_res_c2: Any = None,
    target_predict: Any = None, num_correct_drafts: Any = None, bonus: Any = None,
    cap_trim_lens: Any = None, accept_lens: Any = None, new_seq_lens: Any = None,
    out_tokens: Any = None, committed_swa_loc: Any = None,
    elf_paths: Mapping[str, str | Path] | None = None,
    blocks: int = 32, sync_all: bool = True, tp_group: Any = None,
    bundle_factory: Callable[..., Any] | None = None, op_node_cls: Any = None,
) -> Target40LOutputs:
    """Record ALL 40 layers of multi-batch Target Verify into ONE BladeRT segment."""
    if len(ori_kv_layers) != TARGET_NUM_LAYERS:
        raise ValueError(f"Expected {TARGET_NUM_LAYERS} SWA ori_kv layers, got {len(ori_kv_layers)}")
    t = int(bs) * int(n_tok)
    c2 = int(cap_c2) if cap_c2 is not None else min(t, t // 2 + int(bs))
    tc = int(t_cmp) if t_cmp is not None else c2
    paths = elf_paths or {}

    cur_swa_pt, vmeta, dh, engram_kv, engram_idx = _record_target_prologue(
        capture=capture, bs=bs, t=t, c2=c2,
        input_ids=input_ids, positions=positions, out_cache_loc=out_cache_loc, live_mask=live_mask,
        block_tables=block_tables, actual_seq_lengths_kv=actual_seq_lengths_kv, seqused=seqused,
        req_pool_indices=req_pool_indices, swa_pt=swa_pt, engram_history=engram_history,
        w_embed_local=w_embed_local, descs=descs, replay_meta=replay_meta,
        pos_c1=pos_c1, loc_c1=loc_c1, topk_len_c1=topk_len_c1, pos_c2=pos_c2, loc_c2=loc_c2,
        topk_len_c2=topk_len_c2, cmp_lens_c2=cmp_lens_c2, cmp_res_c2=cmp_res_c2,
        paths=paths, blocks=blocks, sync_all=sync_all, tp_group=tp_group,
        bundle_factory=bundle_factory, op_node_cls=op_node_cls,
    )

    dpre = onehot_pre
    cur_res = [res_bufs[0], res_bufs[1]]
    cur_moe_ws, cur_attn_ws, cur_y_io = moe_ws_misc, attn_ws, y_io_buf
    cand_indices = cand_lengths = c1_idx_k = c1_idx_dk = active_topk = None
    dummy_bf16 = abi4.alloc_like(w_embed_local, (1,), "bfloat16")
    dummy_f32 = abi4.alloc_like(onehot_pre, (1,), "float32")
    dummy_i32 = abi4.alloc_like(swa_pt, (1,), "int32")

    for lid in range(TARGET_NUM_LAYERS):
        slot = lid & 1
        precomp = None
        if lid in TARGET_ENGRAM_LAYERS:
            precomp = _record_engram_mhc(
                capture=capture, t=t, mode=tax.MHC_MODE_M2_ENGRAM_MB,
                dh=dh, dpre=dpre, x_in=dummy_bf16, post_in=dummy_f32, comb_in=dummy_f32,
                engram_kv=engram_kv, desc_u64=descs["mhc"][lid],
                w_embed_local=w_embed_local, onehot_pre=onehot_pre,
                elf_path=paths.get(tax.MHC_KERNEL_NAME), blocks=blocks, sync_all=sync_all,
                bundle_factory=bundle_factory, op_node_cls=op_node_cls,
            )

        if lid in TARGET_INDEX_SOURCE_LAYERS:
            y_in = precomp[1] if precomp is not None else cur_y_io
            idx_outs = [
                y_in.detach(),
                abi4.alloc_like(onehot_pre, (t, dn.DRAFT_HC_STREAMS), "float32"),
                abi4.alloc_like(onehot_pre, (t, dn.DRAFT_HC_STREAMS), "float32"),
                abi4.alloc_like(onehot_pre, (t, dn.DRAFT_HC_STREAMS, dn.DRAFT_HC_STREAMS), "float32"),
                abi4.alloc_like(cur_attn_ws, (t, IDX_Q_HEADS, IDX_Q_PACKED_DIM), "uint8"),
                abi4.alloc_like(cur_attn_ws, (t, IDX_Q_HEADS, IDX_Q_SCALE_DIM), "uint8"),
                abi4.alloc_like(onehot_pre, (t, IDX_Q_HEADS), "float32"),
                cur_attn_ws.detach(),
            ]
            idx_manifest = abi4.make_mix_manifest(
                INDEXED_Q_PROLOGUE_KERNEL_NAME, _IDX_Q_INPUT_NAMES,
                (
                    ("y_io_out", "bfloat16", [t, dn.DRAFT_HIDDEN_DIM]),
                    ("hc_nxt", "float32", [t, dn.DRAFT_HC_STREAMS]),
                    ("hc_post", "float32", [t, dn.DRAFT_HC_STREAMS]),
                    ("hc_comb", "float32", [t, dn.DRAFT_HC_STREAMS, dn.DRAFT_HC_STREAMS]),
                    ("q_packed_out", "uint8", [t, IDX_Q_HEADS, IDX_Q_PACKED_DIM]),
                    ("descale_q_out", "uint8", [t, IDX_Q_HEADS, IDX_Q_SCALE_DIM]),
                    ("head_w_out", "float32", [t, IDX_Q_HEADS]),
                    ("attn_ws_out", "uint8", [int(cur_attn_ws.shape[0])]),
                ),
                blocks=blocks, sync_all=sync_all,
            )
            y_out, idx_nxt, idx_post, idx_comb, q_pack, q_sc, head_w, cur_attn_ws = abi4.record_abi4_op(
                capture, INDEXED_Q_PROLOGUE_KERNEL_NAME, idx_manifest,
                [dh, dpre, positions, cur_attn_ws, y_in, descs["idx_q"][lid]], idx_outs,
                elf_path=paths.get(INDEXED_Q_PROLOGUE_KERNEL_NAME), reuse_workspace=False,
                bundle_factory=bundle_factory, op_node_cls=op_node_cls,
            )
            if precomp is None:
                cur_y_io = y_out
                precomp = (dh, y_out, idx_nxt, idx_post, idx_comb)
            else:
                precomp = (precomp[0], y_out, precomp[2], precomp[3], precomp[4])

            active_topk, c1_idx_k, c1_idx_dk, cand_indices, cand_lengths = _record_target_indexer_stage(
                capture=capture, lid=lid, t=t, tc=tc, topk=topk, cand_topk_blocks=cand_topk_blocks,
                y_for_idx=y_out, q_pack=q_pack, q_sc=q_sc, head_w=head_w, w_embed_local=w_embed_local,
                vmeta=vmeta, positions=positions, block_tables=block_tables,
                cu_seqlens_q=cu_seqlens_q, seqused=seqused, seqused_q=seqused_q, start_pos=start_pos,
                kv_cmp_weights=kv_cmp_weights, low_ratio_pools=low_ratio_pools,
                indexer_pools=indexer_pools, sparse_indexer_pools=sparse_indexer_pools,
                c1_idx_k=c1_idx_k, c1_idx_dk=c1_idx_dk, cand_indices=cand_indices, cand_lengths=cand_lengths,
                paths=paths, blocks=blocks, sync_all=sync_all,
                bundle_factory=bundle_factory, op_node_cls=op_node_cls,
            )

        topk_edge = active_topk if active_topk is not None else dummy_i32
        if precomp is not None:
            pre_res, pre_x, hc_nxt, hc_post, hc_comb = precomp
            attn_out = abi4.alloc_like(pre_x, (t, dn.DRAFT_HIDDEN_DIM), "bfloat16")
            attn_manifest = abi4.make_mix_manifest(
                TARGET_ATTN_NORMAL_MB_KERNEL_NAME, _TARGET_ATTN_MB_INPUT_NAMES,
                (
                    ("attn_out", "bfloat16", [t, dn.DRAFT_HIDDEN_DIM]),
                    ("out_res_out", "bfloat16", [t, dn.DRAFT_HC_STREAMS, dn.DRAFT_HIDDEN_DIM]),
                    ("moe_ws_misc_out", "uint8", [int(cur_moe_ws.shape[0])]),
                    ("attn_ws_out", "uint8", [int(cur_attn_ws.shape[0])]),
                ),
                blocks=blocks, sync_all=sync_all,
            )
            attn_out, out_res_a, cur_moe_ws, cur_attn_ws = abi4.record_abi4_op(
                capture, TARGET_ATTN_NORMAL_MB_KERNEL_NAME, attn_manifest,
                [pre_x, pre_res, hc_post, hc_comb, hc_nxt, positions, ori_kv_layers[lid],
                 cur_swa_pt, topk_edge, cur_attn_ws, cur_moe_ws, cur_res[slot], descs["attn"][lid]],
                [attn_out, cur_res[slot].detach(), cur_moe_ws.detach(), cur_attn_ws.detach()],
                elf_path=paths.get(TARGET_ATTN_NORMAL_MB_KERNEL_NAME), reuse_workspace=False,
                tp_group=tp_group, bundle_factory=bundle_factory, op_node_cls=op_node_cls,
            )
            moe_h = pre_res
        else:
            attn_out, hc_nxt, hc_post, hc_comb, out_res_a, cur_moe_ws, cur_attn_ws = dn.record_dsv41_attn_normal_mb_hc(
                dh, dpre, positions, ori_kv_layers[lid], cur_swa_pt, cur_attn_ws, cur_moe_ws, cur_res[slot],
                descs["attn"][lid], capture=capture, cmp_topk=topk_edge,
                kernel_name=dn.TARGET_ATTN_NORMAL_MB_HC_KERNEL_NAME,
                elf_path=paths.get(dn.TARGET_ATTN_NORMAL_MB_HC_KERNEL_NAME),
                blocks=blocks, sync_all=sync_all, tp_group=tp_group,
                control_predecessors=(engram_idx,) if lid == 0 else (),
                bundle_factory=bundle_factory, op_node_cls=op_node_cls,
            )
            moe_h = dh

        out_res_b, out_pre, cur_moe_ws, cur_attn_ws = dn.record_dsv41_draft_moe_mb(
            moe_h, attn_out, hc_post, hc_comb, hc_nxt, out_res_a, cur_moe_ws, cur_attn_ws,
            descs["moe"][lid], capture=capture, kernel_name=dn.TARGET_MOE_MB_KERNEL_NAME,
            elf_path=paths.get(dn.TARGET_MOE_MB_KERNEL_NAME),
            blocks=blocks, sync_all=sync_all, tp_group=tp_group,
            bundle_factory=bundle_factory, op_node_cls=op_node_cls,
        )
        cur_res[slot], dh, dpre = out_res_b, out_res_b, out_pre

    return _record_target_epilogue(
        capture=capture, bs=bs, t=t, dh=dh, dpre=dpre, pending=None,
        onehot_pre=onehot_pre, dummy_bf16=dummy_bf16, dummy_f32=dummy_f32,
        input_ids=input_ids, positions=positions, seq_lens=seq_lens, req_pool_indices=req_pool_indices,
        out_cache_loc=out_cache_loc, full_to_swa=full_to_swa, engram_history=engram_history,
        main_hidden_tap=main_hidden_tap, seed_ori_kv=seed_ori_kv, descs=descs,
        target_predict=target_predict, num_correct_drafts=num_correct_drafts, bonus=bonus,
        cap_trim_lens=cap_trim_lens, accept_lens=accept_lens, new_seq_lens=new_seq_lens,
        out_tokens=out_tokens, committed_swa_loc=committed_swa_loc,
        paths=paths, blocks=blocks, sync_all=sync_all, tp_group=tp_group,
        bundle_factory=bundle_factory, op_node_cls=op_node_cls,
    )


def record_dsv41_target_40l_sb_skeleton(  # pylint: disable=too-many-arguments,too-many-locals
    *,
    capture: Any,
    input_ids: Any, positions: Any, out_cache_loc: Any, live_mask: Any,
    block_tables: Any, actual_seq_lengths_kv: Any, seqused: Any,
    start_pos: Any, cu_seqlens_q: Any, seqused_q: Any,
    seq_lens: Any, req_pool_indices: Any, full_to_swa: Any, swa_pt: Any,
    engram_history: Any, w_embed_local: Any, onehot_pre: Any,
    pa_attn_ws: Any, main_hidden_tap: Any, ori_kv_layers: Sequence[Any],
    seed_ori_kv: tuple[Any, Any, Any],
    kv_cmp_weights: Mapping[int, tuple[Any, Any, Any, Any, Any]],
    low_ratio_pools: Mapping[int, tuple[Any, Any, Any, Any]],
    indexer_pools: Mapping[int, tuple[Any, Any, Any]],
    sparse_indexer_pools: Mapping[int, tuple[Any, Any, Any]],
    descs: Mapping[str, Any], replay_meta: dn.ReplayMetaInputs | None = None,
    cap_c2: int = 4, t_cmp: int | None = None,
    topk: int = 512, cand_topk_blocks: int = 256,
    pos_c1: Any = None, loc_c1: Any = None, topk_len_c1: Any = None,
    pos_c2: Any = None, loc_c2: Any = None, topk_len_c2: Any = None,
    cmp_lens_c2: Any = None, cmp_res_c2: Any = None,
    target_predict: Any = None, num_correct_drafts: Any = None, bonus: Any = None,
    cap_trim_lens: Any = None, accept_lens: Any = None, new_seq_lens: Any = None,
    out_tokens: Any = None, committed_swa_loc: Any = None,
    elf_paths: Mapping[str, str | Path] | None = None,
    blocks: int = 32, sync_all: bool = True, tp_group: Any = None,
    bundle_factory: Callable[..., Any] | None = None, op_node_cls: Any = None,
) -> Target40LOutputs:
    """Record the BS=1 (T=6) specialized 40-layer Target Verify graph into ONE BladeRT segment."""
    if len(ori_kv_layers) != TARGET_NUM_LAYERS:
        raise ValueError(f"Expected {TARGET_NUM_LAYERS} ori_kv layers, got {len(ori_kv_layers)}")
    bs, t, c2 = 1, 6, int(cap_c2)
    tc = int(t_cmp) if t_cmp is not None else c2
    paths = elf_paths or {}

    cur_swa_pt, vmeta, dh, engram_kv, engram_idx = _record_target_prologue(
        capture=capture, bs=bs, t=t, c2=c2,
        input_ids=input_ids, positions=positions, out_cache_loc=out_cache_loc, live_mask=live_mask,
        block_tables=block_tables, actual_seq_lengths_kv=actual_seq_lengths_kv, seqused=seqused,
        req_pool_indices=req_pool_indices, swa_pt=swa_pt, engram_history=engram_history,
        w_embed_local=w_embed_local, descs=descs, replay_meta=replay_meta,
        pos_c1=pos_c1, loc_c1=loc_c1, topk_len_c1=topk_len_c1, pos_c2=pos_c2, loc_c2=loc_c2,
        topk_len_c2=topk_len_c2, cmp_lens_c2=cmp_lens_c2, cmp_res_c2=cmp_res_c2,
        paths=paths, blocks=blocks, sync_all=sync_all, tp_group=tp_group,
        bundle_factory=bundle_factory, op_node_cls=op_node_cls,
    )

    dpre = onehot_pre
    pending: tuple[Any, Any, Any] | None = None
    cur_attn_ws = pa_attn_ws
    cand_indices = cand_lengths = c1_idx_k = c1_idx_dk = None
    dummy_bf16 = abi4.alloc_like(w_embed_local, (1,), "bfloat16")
    dummy_f32 = abi4.alloc_like(onehot_pre, (1,), "float32")
    dummy_i32 = abi4.alloc_like(swa_pt, (1,), "int32")

    for lid in range(TARGET_NUM_LAYERS):
        precomp = None
        if lid in TARGET_ENGRAM_LAYERS:
            assert pending is not None
            precomp = _record_engram_mhc(
                capture=capture, t=t, mode=tax.MHC_MODE_M2_ENGRAM_SB,
                dh=dh, dpre=dpre, x_in=pending[0], post_in=pending[1], comb_in=pending[2],
                engram_kv=engram_kv, desc_u64=descs["mhc"][lid],
                w_embed_local=w_embed_local, onehot_pre=onehot_pre,
                elf_path=paths.get(tax.MHC_KERNEL_NAME), blocks=blocks, sync_all=sync_all,
                bundle_factory=bundle_factory, op_node_cls=op_node_cls,
            )
            pending = None

        active_topk = None
        if lid in TARGET_INDEX_SOURCE_LAYERS:
            if precomp is not None:
                mm_idx = 2
                idx_inputs = [dummy_bf16, dummy_f32, precomp[1], dummy_f32, dummy_f32, positions, descs["idx_q"][lid]]
                res_s, y_s, vec_s, comb_s = [1], [1], [1], [1]
            else:
                assert pending is not None
                mm_idx = 1
                idx_inputs = [dh, dpre, pending[0], pending[1], pending[2], positions, descs["idx_q"][lid]]
                res_s = [6, dn.DRAFT_HC_STREAMS, dn.DRAFT_HIDDEN_DIM]
                y_s = [6, dn.DRAFT_HIDDEN_DIM]
                vec_s = [6, dn.DRAFT_HC_STREAMS]
                comb_s = [6, dn.DRAFT_HC_STREAMS, dn.DRAFT_HC_STREAMS]
            idx_outs = [
                abi4.alloc_like(w_embed_local, res_s, "bfloat16"),
                abi4.alloc_like(w_embed_local, y_s, "bfloat16"),
                abi4.alloc_like(onehot_pre, vec_s, "float32"),
                abi4.alloc_like(onehot_pre, vec_s, "float32"),
                abi4.alloc_like(onehot_pre, comb_s, "float32"),
                abi4.alloc_like(positions, (6, IDX_Q_HEADS, IDX_Q_PACKED_DIM), "uint8"),
                abi4.alloc_like(positions, (6, IDX_Q_HEADS, IDX_Q_SCALE_DIM), "uint8"),
                abi4.alloc_like(onehot_pre, (6, IDX_Q_HEADS), "float32"),
            ]
            idx_manifest = abi4.make_mix_manifest(
                INDEXED_Q_PROLOGUE_SB_KERNEL_NAME, _IDX_Q_SB_INPUT_NAMES,
                (
                    ("res_out", "bfloat16", res_s), ("y_out", "bfloat16", y_s),
                    ("next_pre_out", "float32", vec_s), ("next_post_out", "float32", vec_s),
                    ("next_comb_out", "float32", comb_s),
                    ("q_packed_out", "uint8", [6, IDX_Q_HEADS, IDX_Q_PACKED_DIM]),
                    ("descale_q_out", "uint8", [6, IDX_Q_HEADS, IDX_Q_SCALE_DIM]),
                    ("head_w_out", "float32", [6, IDX_Q_HEADS]),
                ),
                blocks=blocks, sync_all=sync_all,
            )
            idx_res, idx_y, idx_nxt, idx_post, idx_comb, q_pack, q_sc, head_w = abi4.record_abi4_op(
                capture, INDEXED_Q_PROLOGUE_SB_KERNEL_NAME, idx_manifest,
                idx_inputs, idx_outs, elf_path=paths.get(INDEXED_Q_PROLOGUE_SB_KERNEL_NAME),
                reuse_workspace=False, bundle_factory=bundle_factory, op_node_cls=op_node_cls,
            )
            if mm_idx == 1:
                precomp = (idx_res, idx_y, idx_nxt, idx_post, idx_comb)
                pending = None
            y_for_idx = precomp[1]

            active_topk, c1_idx_k, c1_idx_dk, cand_indices, cand_lengths = _record_target_indexer_stage(
                capture=capture, lid=lid, t=t, tc=tc, topk=topk, cand_topk_blocks=cand_topk_blocks,
                y_for_idx=y_for_idx, q_pack=q_pack, q_sc=q_sc, head_w=head_w, w_embed_local=w_embed_local,
                vmeta=vmeta, positions=positions, block_tables=block_tables,
                cu_seqlens_q=cu_seqlens_q, seqused=seqused, seqused_q=seqused_q, start_pos=start_pos,
                kv_cmp_weights=kv_cmp_weights, low_ratio_pools=low_ratio_pools,
                indexer_pools=indexer_pools, sparse_indexer_pools=sparse_indexer_pools,
                c1_idx_k=c1_idx_k, c1_idx_dk=c1_idx_dk, cand_indices=cand_indices, cand_lengths=cand_lengths,
                paths=paths, blocks=blocks, sync_all=sync_all,
                bundle_factory=bundle_factory, op_node_cls=op_node_cls,
            )

        if precomp is not None:
            moe_h, pre_x, hc_nxt, hc_post, hc_comb = precomp
            if lid in TARGET_RATIO2_LAYERS:
                tl_edge = vmeta.topk_len_c2
            elif lid in TARGET_INDEX_SOURCE_LAYERS:
                tl_edge = vmeta.topk_len_c1
            else:
                tl_edge = dummy_i32
            pa_manifest = abi4.make_mix_manifest(
                TARGET_ATTN_PA_ORI_SB_KERNEL_NAME, _TARGET_ATTN_PA_SB_INPUT_NAMES,
                (
                    ("attn_out_f32", "float32", [6, dn.DRAFT_HIDDEN_DIM]),
                    ("attn_ws_out", "uint8", [int(cur_attn_ws.shape[0])]),
                ),
                blocks=blocks, sync_all=sync_all,
            )
            attn_out, cur_attn_ws = abi4.record_abi4_op(
                capture, TARGET_ATTN_PA_ORI_SB_KERNEL_NAME, pa_manifest,
                [pre_x, positions, ori_kv_layers[lid], cur_swa_pt,
                 active_topk if active_topk is not None else dummy_i32,
                 tl_edge, cur_attn_ws, descs["attn"][lid]],
                [abi4.alloc_like(onehot_pre, (6, dn.DRAFT_HIDDEN_DIM), "float32"), cur_attn_ws.detach()],
                elf_path=paths.get(TARGET_ATTN_PA_ORI_SB_KERNEL_NAME), reuse_workspace=False,
                tp_group=tp_group, bundle_factory=bundle_factory, op_node_cls=op_node_cls,
            )
        else:
            mm = 0 if pending is None else 1
            x_p, post_p, comb_p = (dummy_f32, dummy_f32, dummy_f32) if pending is None else pending
            res_s = [6, dn.DRAFT_HC_STREAMS, dn.DRAFT_HIDDEN_DIM] if mm == 1 else [1]
            hc_manifest = abi4.make_mix_manifest(
                TARGET_ATTN_HC_PA_ORI_SB_KERNEL_NAME, _TARGET_ATTN_HC_SB_INPUT_NAMES,
                (
                    ("res_out", "bfloat16", res_s),
                    ("attn_out_f32", "float32", [6, dn.DRAFT_HIDDEN_DIM]),
                    ("next_pre_out", "float32", [6, dn.DRAFT_HC_STREAMS]),
                    ("next_post_out", "float32", [6, dn.DRAFT_HC_STREAMS]),
                    ("next_comb_out", "float32", [6, dn.DRAFT_HC_STREAMS, dn.DRAFT_HC_STREAMS]),
                    ("attn_ws_out", "uint8", [int(cur_attn_ws.shape[0])]),
                ),
                blocks=blocks, sync_all=sync_all,
            )
            hc_outs = [
                abi4.alloc_like(dh, res_s, "bfloat16"),
                abi4.alloc_like(onehot_pre, (6, dn.DRAFT_HIDDEN_DIM), "float32"),
                abi4.alloc_like(onehot_pre, (6, dn.DRAFT_HC_STREAMS), "float32"),
                abi4.alloc_like(onehot_pre, (6, dn.DRAFT_HC_STREAMS), "float32"),
                abi4.alloc_like(onehot_pre, (6, dn.DRAFT_HC_STREAMS, dn.DRAFT_HC_STREAMS), "float32"),
                cur_attn_ws.detach(),
            ]
            res_a, attn_out, hc_nxt, hc_post, hc_comb, cur_attn_ws = abi4.record_abi4_op(
                capture, TARGET_ATTN_HC_PA_ORI_SB_KERNEL_NAME, hc_manifest,
                [dh, dpre, x_p, post_p, comb_p, positions, ori_kv_layers[lid], cur_swa_pt,
                 cur_attn_ws, descs["attn"][lid]],
                hc_outs, elf_path=paths.get(TARGET_ATTN_HC_PA_ORI_SB_KERNEL_NAME), reuse_workspace=False,
                tp_group=tp_group, control_predecessors=(engram_idx,) if lid == 0 else (),
                bundle_factory=bundle_factory, op_node_cls=op_node_cls,
            )
            moe_h = dh if mm == 0 else res_a
            pending = None

        res_m, moe_out, next_pre, next_post, next_comb = dn.record_dsv41_draft_ffn_sb(
            moe_h, attn_out, hc_post, hc_comb, hc_nxt, descs["moe"][lid],
            capture=capture, kernel_name=TARGET_MOE_SB_KERNEL_NAME, pad_next_pre_rows=6,
            elf_path=paths.get(TARGET_MOE_SB_KERNEL_NAME), blocks=blocks,
            sync_all=sync_all, tp_group=tp_group,
            bundle_factory=bundle_factory, op_node_cls=op_node_cls,
        )
        dh, dpre, pending = res_m, next_pre, (moe_out, next_post, next_comb)

    assert pending is not None
    return _record_target_epilogue(
        capture=capture, bs=bs, t=t, dh=dh, dpre=dpre, pending=pending,
        onehot_pre=onehot_pre, dummy_bf16=dummy_bf16, dummy_f32=dummy_f32,
        input_ids=input_ids, positions=positions, seq_lens=seq_lens, req_pool_indices=req_pool_indices,
        out_cache_loc=out_cache_loc, full_to_swa=full_to_swa, engram_history=engram_history,
        main_hidden_tap=main_hidden_tap, seed_ori_kv=seed_ori_kv, descs=descs,
        target_predict=target_predict, num_correct_drafts=num_correct_drafts, bonus=bonus,
        cap_trim_lens=cap_trim_lens, accept_lens=accept_lens, new_seq_lens=new_seq_lens,
        out_tokens=out_tokens, committed_swa_loc=committed_swa_loc,
        paths=paths, blocks=blocks, sync_all=sync_all, tp_group=tp_group,
        bundle_factory=bundle_factory, op_node_cls=op_node_cls,
    )
