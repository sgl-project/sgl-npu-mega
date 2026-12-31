# SPDX-License-Identifier: Apache-2.0
"""BladeRT ABI-4 descriptor & manifest helpers for DeepSeek-V4.1-Flash Target aux ops.

Covers the 6 auxiliary AscendC megakernels inside Target Verify's 1-segment BladeRT GraphUnit:
1. ``dsv41_engram_hash_gather``
2. ``dsv41_mhc_boundary``
3. ``dsv41_vocab_top1_mx4_mb``
4. ``dsv41_dspark_seed_mx8_mb``
5. ``dsv41_low_ratio_k_epilogue``
6. ``dsv41_head_input``
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from sgl_npu_mega.operators.ascendc import _dsv41_abi4 as abi4

TARGET_AUX_DEFAULT_BLOCKS = abi4.DEFAULT_BLOCKS
DSV41_HIDDEN = abi4.DSV41_HIDDEN
DSV41_WORLD = abi4.DSV41_WORLD

# 1. dsv41_engram_hash_gather
ENGRAM_KERNEL_NAME = "dsv41_engram_hash_gather"
ENGRAM_WS_BYTES = 4 * 1024 * 1024
ENGRAM_DESC_WORDS = 32
ENGRAM_MAX_BS = 8
ENGRAM_MAX_T = 64
ENGRAM_OUT_COLS = 25600
ENGRAM_INPUT_NAMES = ("ids", "positions", "req_pool_indices", "history", "desc_u64")

# 2. dsv41_mhc_boundary
MHC_KERNEL_NAME = "dsv41_mhc_boundary"
MHC_WS_BYTES = 106_496 * 4  # 425,984 B
MHC_DESC_WORDS = 16
MHC_MAX_T_SB = 8
MHC_MAX_T_MB = 64
MHC_MODE_M0_SB = 0
MHC_MODE_M1_SB = 1
MHC_MODE_M2_ENGRAM_SB = 2
MHC_MODE_M0_MB = 3
MHC_MODE_M2_ENGRAM_MB = 4
MHC_VALID_MODES = (
    MHC_MODE_M0_SB,
    MHC_MODE_M1_SB,
    MHC_MODE_M2_ENGRAM_SB,
    MHC_MODE_M0_MB,
    MHC_MODE_M2_ENGRAM_MB,
)
MHC_INPUT_NAMES = ("h", "pre", "x", "post_in", "comb_in", "kv", "desc_u64")

# 3. dsv41_vocab_top1_mx4_mb
VOCAB_KERNEL_NAME = "dsv41_vocab_top1_mx4_mb"
VOCAB_WS_BYTES = 1_179_648  # 1.125 MiB
VOCAB_DESC_WORDS = 24
VOCAB_MAX_B = 64
VOCAB_MODE_FUSED = 1 << 0
VOCAB_MODE_WITH_COMM = 1 << 1
VOCAB_MODE_WRITE_PAIRS = 1 << 2
VOCAB_INPUT_NAMES = ("x_f32", "h_res_bf16", "pre_f32", "desc_u64")

# 4. dsv41_dspark_seed_mx8_mb
SEED_KERNEL_NAME = "dsv41_dspark_seed_mx8_mb"
SEED_WS_BYTES = 3_057_664  # Must match kWsTotalBytes in dspark_seed_mx8_mb_native.cpp
SEED_DESC_WORDS = 16
SEED_MAX_T = 64
SEED_HIDDEN_IN = 3 * DSV41_HIDDEN
SEED_ORI_ROW_BYTES = 608
SEED_INPUT_NAMES = ("main_hidden", "positions", "swa_loc", "ori0_in", "ori1_in", "ori2_in", "desc_u64")

# 5. dsv41_low_ratio_k_epilogue
LOW_RATIO_K_KERNEL_NAME = "dsv41_low_ratio_k_epilogue"
LOW_RATIO_K_WS_BYTES = 131_072  # 128 KiB
LOW_RATIO_K_DESC_WORDS = 16
LOW_RATIO_K_MAX_T = 64
LOW_RATIO_K_DIM = 512
LOW_RATIO_K_CMP_ROW_BYTES = 320
LOW_RATIO_K_IDX_K_BYTES = 64
LOW_RATIO_K_IDX_SCALE_BYTES = 4
LOW_RATIO_K_FLAG_CMP_LOC_I64 = 1 << 0
LOW_RATIO_K_FLAG_IDX_LOC_I64 = 1 << 1
LOW_RATIO_K_INPUT_NAMES = (
    "kv_in", "positions_cmp", "cmp_loc", "idx_loc",
    "cmp_kv_in", "index_k_in", "index_scale_in", "desc_u64",
)

# 6. dsv41_head_input (BS=1 deferred L39 post-merge + mHC combine + RMSNorm -> x_f32)
HEAD_INPUT_KERNEL_NAME = "dsv41_head_input"
HEAD_INPUT_WS_BYTES = 8 * 512 * 4  # 16,384 B; must match kHeadInputWsBytes in head_input_native.cpp
HEAD_INPUT_DESC_WORDS = 16
HEAD_INPUT_MAX_B = 8
HEAD_INPUT_INPUT_NAMES = ("h_in", "x_in", "post_in", "comb_in", "pre_in", "desc_u64")


# ---------------------------------------------------------------------------
# 1. dsv41_engram_hash_gather
# ---------------------------------------------------------------------------

def pack_engram_hash_gather_desc_words(  # pylint: disable=too-many-arguments,too-many-locals
    *,
    token_map: Any,
    mult: Any,
    primes: Any,
    offsets: Any,
    t0: Any,
    s0: Any,
    t1: Any,
    s1: Any,
    b0: Any,
    b1: Any,
    g0_bounds: Any,
    g1_bounds: Any,
    windows: Sequence[Any],
    num_tokens: int,
    bs: int,
    rank: int,
    vocab_size: int,
    ids_is_i32: bool = False,
    slot_is_i32: bool = False,
    pad_id: int = 0,
    image_token_id: int = -1,
    mm_pad_shift: int = 0,
) -> list[int]:
    """Pack 32 ``uint64`` descriptor words for ``dsv41_engram_hash_gather``."""
    t_i, bs_i, rank_i = int(num_tokens), int(bs), int(rank)
    if not 1 <= t_i <= ENGRAM_MAX_T:
        raise ValueError(f"num_tokens={t_i} out of [1, {ENGRAM_MAX_T}]")
    if not 1 <= bs_i <= ENGRAM_MAX_BS:
        raise ValueError(f"bs={bs_i} out of [1, {ENGRAM_MAX_BS}]")
    if (bs_i > 1 or t_i > 9) and ((t_i % bs_i) != 0 or not 1 <= (t_i // bs_i) <= 8):
        raise ValueError(f"multi-batch Engram requires T=bs*n_tok with 1<=n_tok<=8 (T={t_i}, bs={bs_i})")
    if not 0 <= rank_i < DSV41_WORLD:
        raise ValueError(f"rank={rank_i} out of [0, {DSV41_WORLD})")
    if int(vocab_size) <= 0:
        raise ValueError(f"vocab_size must be positive, got {vocab_size}")
    win_ptrs = abi4.norm_windows(windows, required=True)
    flags = (1 if ids_is_i32 else 0) | ((1 << 1) if slot_is_i32 else 0)
    words = [
        abi4.ptr_of(token_map), abi4.ptr_of(mult), abi4.ptr_of(primes), abi4.ptr_of(offsets),
        abi4.ptr_of(t0), abi4.ptr_of(s0), abi4.ptr_of(t1), abi4.ptr_of(s1),
        abi4.ptr_of(b0), abi4.ptr_of(b1), abi4.ptr_of(g0_bounds), abi4.ptr_of(g1_bounds),
        *win_ptrs,
        abi4.as_u64(t_i), abi4.as_u64(bs_i), abi4.as_u64(rank_i), abi4.as_u64(int(vocab_size)),
        abi4.as_u64(flags), abi4.as_u64(int(pad_id)), abi4.as_u64(int(image_token_id)),
        abi4.as_u64(int(mm_pad_shift)),
        0, 0, 0, 0,
    ]
    assert len(words) == ENGRAM_DESC_WORDS
    return words


def build_engram_hash_gather_desc(*, device: Any = None, **kwargs: Any):
    """Build contiguous ``[32]`` INT64 descriptor tensor for ``dsv41_engram_hash_gather``."""
    return abi4.desc_u64_to_tensor(pack_engram_hash_gather_desc_words(**kwargs), device=device)


def build_engram_hash_gather_manifest(
    *, num_tokens: int, blocks: int = TARGET_AUX_DEFAULT_BLOCKS, sync_all: bool = True, no_dcci: bool = True
) -> dict[str, Any]:
    t_i = int(num_tokens)
    if not 1 <= t_i <= ENGRAM_MAX_T:
        raise ValueError(f"num_tokens={t_i} out of [1, {ENGRAM_MAX_T}]")
    return abi4.make_mix_manifest(
        ENGRAM_KERNEL_NAME,
        ENGRAM_INPUT_NAMES,
        (("out_kv", "bfloat16", [2, t_i, ENGRAM_OUT_COLS]),),
        blocks=blocks,
        workspace_sizes=(ENGRAM_WS_BYTES,),
        sync_all=sync_all,
        no_dcci=no_dcci,
    )


# ---------------------------------------------------------------------------
# 2. dsv41_mhc_boundary
# ---------------------------------------------------------------------------

def pack_mhc_boundary_desc_words(  # pylint: disable=too-many-arguments
    *,
    fn_dual: Any,
    base: Any,
    scale: Any,
    norm: Any,
    mode: int,
    num_tokens: int,
    qk: Any = None,
    ffn_slots: int = 1,
    x_is_fp32: bool = False,
    has_tap: bool = False,
    tap_slot: int = 0,
    eps: float = 1e-6,
    rms_eps: float = 1e-6,
    rounds: int = 20,
    kv_slot: int = 0,
) -> list[int]:
    """Pack 16 ``uint64`` descriptor words for ``dsv41_mhc_boundary``."""
    mode_i, t_i = int(mode), int(num_tokens)
    if mode_i not in MHC_VALID_MODES:
        raise ValueError(f"mode={mode_i} not in supported {MHC_VALID_MODES}")
    max_t = MHC_MAX_T_SB if mode_i in (MHC_MODE_M0_SB, MHC_MODE_M1_SB, MHC_MODE_M2_ENGRAM_SB) else MHC_MAX_T_MB
    if not 1 <= t_i <= max_t:
        raise ValueError(f"num_tokens={t_i} out of [1, {max_t}] for mode={mode_i}")
    if int(ffn_slots) not in (1, 7):
        raise ValueError(f"ffn_slots must be 1 or 7, got {ffn_slots}")
    if has_tap and not 0 <= int(tap_slot) < 3:
        raise ValueError(f"tap_slot must be in [0, 2], got {tap_slot}")
    if int(rounds) < 1:
        raise ValueError(f"rounds must be >= 1, got {rounds}")
    qk_ptr = abi4.ptr_of(qk)
    if mode_i in (MHC_MODE_M2_ENGRAM_SB, MHC_MODE_M2_ENGRAM_MB) and qk_ptr == 0:
        raise ValueError("Engram mHC modes require non-null qk pointer")
    words = [
        abi4.ptr_of(fn_dual), abi4.ptr_of(base), abi4.ptr_of(scale), abi4.ptr_of(norm), qk_ptr,
        abi4.as_u64(mode_i), abi4.as_u64(t_i), abi4.as_u64(int(ffn_slots)),
        abi4.as_u64(1 if x_is_fp32 else 0), abi4.as_u64(1 if has_tap else 0),
        abi4.as_u64(int(tap_slot)), abi4.as_u64(abi4.f32_to_u32(eps)),
        abi4.as_u64(abi4.f32_to_u32(rms_eps)), abi4.as_u64(int(rounds)),
        abi4.as_u64(int(kv_slot)), 0,
    ]
    assert len(words) == MHC_DESC_WORDS
    return words


def build_mhc_boundary_desc(*, device: Any = None, **kwargs: Any):
    """Build contiguous ``[16]`` INT64 descriptor tensor for ``dsv41_mhc_boundary``."""
    return abi4.desc_u64_to_tensor(pack_mhc_boundary_desc_words(**kwargs), device=device)


def build_mhc_boundary_manifest(  # pylint: disable=too-many-arguments
    *,
    num_tokens: int,
    mode: int,
    has_tap: bool = False,
    blocks: int = TARGET_AUX_DEFAULT_BLOCKS,
    sync_all: bool = True,
    no_dcci: bool = True,
) -> dict[str, Any]:
    mode_i, t_i = int(mode), int(num_tokens)
    if mode_i not in MHC_VALID_MODES:
        raise ValueError(f"mode={mode_i} not in supported {MHC_VALID_MODES}")
    max_t = MHC_MAX_T_SB if mode_i in (MHC_MODE_M0_SB, MHC_MODE_M1_SB, MHC_MODE_M2_ENGRAM_SB) else MHC_MAX_T_MB
    if not 1 <= t_i <= max_t:
        raise ValueError(f"num_tokens={t_i} out of [1, {max_t}] for mode={mode_i}")
    writes_res = mode_i in (MHC_MODE_M1_SB, MHC_MODE_M2_ENGRAM_SB, MHC_MODE_M2_ENGRAM_MB)
    res_shape = [t_i, 4, DSV41_HIDDEN] if writes_res else [1]
    tap_shape = [t_i, 3, DSV41_HIDDEN] if (mode_i == MHC_MODE_M1_SB and has_tap) else [1]
    return abi4.make_mix_manifest(
        MHC_KERNEL_NAME,
        MHC_INPUT_NAMES,
        (
            ("res_out", "bfloat16", res_shape),
            ("y_out", "bfloat16", [t_i, DSV41_HIDDEN]),
            ("next_pre_out", "float32", [t_i, 4]),
            ("next_post_out", "float32", [t_i, 4]),
            ("next_comb_out", "float32", [t_i, 4, 4]),
            ("tap_out", "bfloat16", tap_shape),
        ),
        blocks=blocks,
        workspace_sizes=(MHC_WS_BYTES,),
        sync_all=sync_all,
        no_dcci=no_dcci,
    )


# ---------------------------------------------------------------------------
# 3. dsv41_vocab_top1_mx4_mb
# ---------------------------------------------------------------------------

def pack_vocab_top1_mx4_mb_desc_words(  # pylint: disable=too-many-arguments
    *,
    b_mx4: Any,
    w_bf16: Any,
    num_tokens: int,
    n_local: int,
    vocab_offset: int,
    rank: int = 0,
    windows: Sequence[Any] | None = None,
    norm_w_bf16: Any = None,
    eps: float = 1e-6,
    is_fused: bool = True,
    with_comm: bool = True,
    write_pairs: bool = False,
    out_padded32: bool = True,
) -> list[int]:
    """Pack 24 ``uint64`` descriptor words for ``dsv41_vocab_top1_mx4_mb``."""
    b_i, n_i, rank_i = int(num_tokens), int(n_local), int(rank)
    if not 1 <= b_i <= VOCAB_MAX_B:
        raise ValueError(f"num_tokens={b_i} out of [1, {VOCAB_MAX_B}]")
    if n_i < 32 or (n_i % 32) != 0:
        raise ValueError(f"n_local must be a multiple of 32 >= 32, got {n_i}")
    if with_comm and not 0 <= rank_i < DSV41_WORLD:
        raise ValueError(f"rank={rank_i} out of [0, {DSV41_WORLD})")
    norm_ptr = abi4.ptr_of(norm_w_bf16)
    if is_fused and norm_ptr == 0:
        raise ValueError("is_fused=True requires non-null norm_w_bf16 pointer")
    win_ptrs = abi4.norm_windows(windows, required=bool(with_comm))
    b_flags = (b_i & 0xFF) | (0x100 if out_padded32 else 0)
    mode_flags = (
        (VOCAB_MODE_FUSED if is_fused else 0)
        | (VOCAB_MODE_WITH_COMM if with_comm else 0)
        | (VOCAB_MODE_WRITE_PAIRS if write_pairs else 0)
    )
    words = [
        norm_ptr, abi4.ptr_of(b_mx4), abi4.ptr_of(w_bf16), *win_ptrs,
        abi4.as_u64(b_flags), abi4.as_u64(n_i), abi4.as_u64(int(vocab_offset)),
        abi4.as_u64(rank_i), abi4.as_u64(abi4.f32_to_u32(eps)), abi4.as_u64(mode_flags),
        0, 0, 0, 0, 0, 0, 0,
    ]
    assert len(words) == VOCAB_DESC_WORDS
    return words


def build_vocab_top1_mx4_mb_desc(*, device: Any = None, **kwargs: Any):
    """Build contiguous ``[24]`` INT64 descriptor tensor for ``dsv41_vocab_top1_mx4_mb``."""
    return abi4.desc_u64_to_tensor(pack_vocab_top1_mx4_mb_desc_words(**kwargs), device=device)


def build_vocab_top1_mx4_mb_manifest(
    *, num_tokens: int, blocks: int = TARGET_AUX_DEFAULT_BLOCKS, sync_all: bool = True, no_dcci: bool = True
) -> dict[str, Any]:
    b_i = int(num_tokens)
    if not 1 <= b_i <= VOCAB_MAX_B:
        raise ValueError(f"num_tokens={b_i} out of [1, {VOCAB_MAX_B}]")
    return abi4.make_mix_manifest(
        VOCAB_KERNEL_NAME,
        VOCAB_INPUT_NAMES,
        (("out_ids_i64", "int64", [b_i]), ("out_pairs_f32", "float32", [b_i, 2])),
        blocks=blocks,
        workspace_sizes=(VOCAB_WS_BYTES,),
        sync_all=sync_all,
        no_dcci=no_dcci,
    )


# ---------------------------------------------------------------------------
# 4. dsv41_dspark_seed_mx8_mb
# ---------------------------------------------------------------------------

def pack_dspark_seed_mx8_mb_desc_words(  # pylint: disable=too-many-arguments
    *,
    b_wm: Any,
    sb_wm: Any,
    mn_f32: Any,
    b_wk: Any,
    sb_wk: Any,
    kn_f32: Any,
    table_f32: Any,
    num_tokens: int,
    max_slots: int,
    eps_main: float = 1e-6,
    eps_kv: float = 1e-6,
) -> list[int]:
    """Pack 16 ``uint64`` descriptor words for ``dsv41_dspark_seed_mx8_mb``."""
    t_i, slots_i = int(num_tokens), int(max_slots)
    if not 1 <= t_i <= SEED_MAX_T:
        raise ValueError(f"num_tokens={t_i} out of [1, {SEED_MAX_T}]")
    if slots_i <= 0:
        raise ValueError(f"max_slots must be positive, got {slots_i}")
    words = [
        abi4.ptr_of(b_wm), abi4.ptr_of(sb_wm), abi4.ptr_of(mn_f32),
        abi4.ptr_of(b_wk), abi4.ptr_of(sb_wk), abi4.ptr_of(kn_f32), abi4.ptr_of(table_f32),
        abi4.as_u64(t_i), abi4.as_u64(abi4.f32_to_u32(eps_main)),
        abi4.as_u64(abi4.f32_to_u32(eps_kv)), abi4.as_u64(slots_i),
        0, 0, 0, 0, 0,
    ]
    assert len(words) == SEED_DESC_WORDS
    return words


def build_dspark_seed_mx8_mb_desc(*, device: Any = None, **kwargs: Any):
    """Build contiguous ``[16]`` INT64 descriptor tensor for ``dsv41_dspark_seed_mx8_mb``."""
    return abi4.desc_u64_to_tensor(pack_dspark_seed_mx8_mb_desc_words(**kwargs), device=device)


def build_dspark_seed_mx8_mb_manifest(
    *, max_slots: int, blocks: int = TARGET_AUX_DEFAULT_BLOCKS, sync_all: bool = True, no_dcci: bool = True
) -> dict[str, Any]:
    slots_i = int(max_slots)
    if slots_i <= 0:
        raise ValueError(f"max_slots must be positive, got {slots_i}")
    ori_shape = [slots_i, SEED_ORI_ROW_BYTES]
    return abi4.make_mix_manifest(
        SEED_KERNEL_NAME,
        SEED_INPUT_NAMES,
        (
            ("ori0_out", "uint8", ori_shape),
            ("ori1_out", "uint8", ori_shape),
            ("ori2_out", "uint8", ori_shape),
        ),
        blocks=blocks,
        workspace_sizes=(SEED_WS_BYTES,),
        sync_all=sync_all,
        no_dcci=no_dcci,
    )


# ---------------------------------------------------------------------------
# 5. dsv41_low_ratio_k_epilogue
# ---------------------------------------------------------------------------

def pack_low_ratio_k_epilogue_desc_words(  # pylint: disable=too-many-arguments
    *,
    kv_norm_w: Any,
    rope_table: Any,
    wk_bf16: Any,
    k_norm_w: Any,
    t_cmp: int,
    max_cmp_slots: int,
    max_idx_slots: int,
    kv_eps: float = 1e-6,
    k_norm_eps: float = 1e-6,
    cmp_loc_is_i64: bool = False,
    idx_loc_is_i64: bool = False,
) -> list[int]:
    """Pack 16 ``uint64`` descriptor words for ``dsv41_low_ratio_k_epilogue``."""
    t_i = int(t_cmp)
    if not 1 <= t_i <= LOW_RATIO_K_MAX_T:
        raise ValueError(f"t_cmp={t_i} out of [1, {LOW_RATIO_K_MAX_T}]")
    if int(max_cmp_slots) < 0 or int(max_idx_slots) < 0:
        raise ValueError("max_cmp_slots and max_idx_slots must be non-negative")
    flags = (
        (LOW_RATIO_K_FLAG_CMP_LOC_I64 if cmp_loc_is_i64 else 0)
        | (LOW_RATIO_K_FLAG_IDX_LOC_I64 if idx_loc_is_i64 else 0)
    )
    words = [
        abi4.ptr_of(kv_norm_w), abi4.ptr_of(rope_table), abi4.ptr_of(wk_bf16), abi4.ptr_of(k_norm_w),
        abi4.as_u64(t_i), abi4.as_u64(int(max_cmp_slots)), abi4.as_u64(int(max_idx_slots)),
        abi4.as_u64(abi4.f32_to_u32(kv_eps)), abi4.as_u64(abi4.f32_to_u32(k_norm_eps)),
        abi4.as_u64(flags),
        0, 0, 0, 0, 0, 0,
    ]
    assert len(words) == LOW_RATIO_K_DESC_WORDS
    return words


def build_low_ratio_k_epilogue_desc(*, device: Any = None, **kwargs: Any):
    """Build contiguous ``[16]`` INT64 descriptor tensor for ``dsv41_low_ratio_k_epilogue``."""
    return abi4.desc_u64_to_tensor(pack_low_ratio_k_epilogue_desc_words(**kwargs), device=device)


def build_low_ratio_k_epilogue_manifest(  # pylint: disable=too-many-arguments
    *,
    max_cmp_slots: int,
    max_idx_slots: int,
    blocks: int = TARGET_AUX_DEFAULT_BLOCKS,
    sync_all: bool = True,
    no_dcci: bool = True,
) -> dict[str, Any]:
    cmp_i, idx_i = int(max_cmp_slots), int(max_idx_slots)
    if cmp_i <= 0 or idx_i <= 0:
        raise ValueError(f"max_cmp_slots={cmp_i} and max_idx_slots={idx_i} must be positive")
    return abi4.make_mix_manifest(
        LOW_RATIO_K_KERNEL_NAME,
        LOW_RATIO_K_INPUT_NAMES,
        (
            ("cmp_kv_out", "uint8", [cmp_i, LOW_RATIO_K_CMP_ROW_BYTES]),
            ("index_k_out", "uint8", [idx_i, LOW_RATIO_K_IDX_K_BYTES]),
            ("index_scale_out", "uint8", [idx_i, LOW_RATIO_K_IDX_SCALE_BYTES]),
        ),
        blocks=blocks,
        workspace_sizes=(LOW_RATIO_K_WS_BYTES,),
        sync_all=sync_all,
        no_dcci=no_dcci,
    )


# ---------------------------------------------------------------------------
# 6. dsv41_head_input
# ---------------------------------------------------------------------------

def pack_head_input_desc_words(  # pylint: disable=too-many-arguments
    *,
    norm_f32: Any,
    num_tokens: int,
    ffn_slots: int = 1,
    x_is_fp32: bool = True,
    eps: float = 1e-6,
) -> list[int]:
    """Pack 16 ``uint64`` descriptor words for ``dsv41_head_input``."""
    b_i, slots_i = int(num_tokens), int(ffn_slots)
    if not 1 <= b_i <= HEAD_INPUT_MAX_B:
        raise ValueError(f"num_tokens={b_i} out of [1, {HEAD_INPUT_MAX_B}]")
    if slots_i not in (1, 7):
        raise ValueError(f"ffn_slots must be 1 or 7, got {slots_i}")
    norm_ptr = abi4.ptr_of(norm_f32)
    if norm_ptr == 0:
        raise ValueError("norm_f32 pointer must be non-null")
    w1 = abi4.pack_u32_pair(b_i, slots_i)
    w2 = abi4.pack_u32_pair(1 if x_is_fp32 else 0, abi4.f32_to_u32(eps))
    words = [norm_ptr, w1, w2] + [0] * (HEAD_INPUT_DESC_WORDS - 3)
    assert len(words) == HEAD_INPUT_DESC_WORDS
    return words


def build_head_input_desc(*, device: Any = None, **kwargs: Any):
    """Build contiguous ``[16]`` INT64 descriptor tensor for ``dsv41_head_input``."""
    return abi4.desc_u64_to_tensor(pack_head_input_desc_words(**kwargs), device=device)


def build_head_input_manifest(
    *, num_tokens: int, blocks: int = TARGET_AUX_DEFAULT_BLOCKS, sync_all: bool = True, no_dcci: bool = True
) -> dict[str, Any]:
    b_i = int(num_tokens)
    if not 1 <= b_i <= HEAD_INPUT_MAX_B:
        raise ValueError(f"num_tokens={b_i} out of [1, {HEAD_INPUT_MAX_B}]")
    return abi4.make_mix_manifest(
        HEAD_INPUT_KERNEL_NAME,
        HEAD_INPUT_INPUT_NAMES,
        (("out_f32", "float32", [b_i, DSV41_HIDDEN]),),
        blocks=blocks,
        workspace_sizes=(HEAD_INPUT_WS_BYTES,),
        sync_all=sync_all,
        no_dcci=no_dcci,
    )
