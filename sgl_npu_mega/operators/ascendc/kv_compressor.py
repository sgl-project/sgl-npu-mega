# SPDX-License-Identifier: Apache-2.0
"""``dsv41_kv_compressor`` — BladeRT ABI-4 MIX parameter & manifest helpers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from sgl_npu_mega.operators.ascendc import _dsv41_abi4 as abi4

KV_COMPRESSOR_KERNEL_NAME = "dsv41_kv_compressor"
KV_COMPRESSOR_MAX_BS = 8
KV_COMPRESSOR_MAX_T = 64
KV_COMPRESSOR_MAX_T_CMP = 64
KV_COMPRESSOR_HIDDEN = 5120
KV_COMPRESSOR_DIM = 512
KV_COMPRESSOR_STATE_WIDTH = 2 * KV_COMPRESSOR_DIM
KV_COMPRESSOR_WS_BYTES = KV_COMPRESSOR_MAX_T * KV_COMPRESSOR_STATE_WIDTH * 4  # 262,144 B

KV_COMPRESSOR_INPUT_NAMES = (
    "x",
    "wkv",
    "wgate",
    "state_cache_in",
    "state_block_table",
    "cu_seqlens",
    "seqused",
    "start_pos",
    "params_i32",
)


def pack_kv_compressor_params_list(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    num_tokens: int,
    bs: int,
    t_cmp: int,
    ring_size: int,
    num_banks: int,
    cmp_ratio: int = 2,
) -> list[int]:
    """Build 8-element INT32 parameter list for ``dsv41_kv_compressor``."""
    return [
        int(num_tokens),
        int(bs),
        int(t_cmp),
        int(ring_size),
        int(num_banks),
        int(cmp_ratio),
        0,
        0,
    ]


def build_kv_compressor_params(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    num_tokens: int,
    bs: int,
    t_cmp: int,
    ring_size: int,
    num_banks: int,
    cmp_ratio: int = 2,
    *,
    device: Any = None,
):
    """Build contiguous ``[8]`` INT32 device parameter vector for ABI-4 ``dsv41_kv_compressor``."""
    import torch  # pylint: disable=import-outside-toplevel

    vals = pack_kv_compressor_params_list(
        num_tokens, bs, t_cmp, ring_size, num_banks, cmp_ratio
    )
    return torch.tensor(vals, dtype=torch.int32, device=device).contiguous()


def build_kv_compressor_manifest(  # pylint: disable=too-many-arguments
    *,
    t_cmp: int,
    state_shape: Sequence[int],
    blocks: int = abi4.DEFAULT_BLOCKS,
    sync_all: bool = True,
    no_dcci: bool = True,
) -> dict[str, Any]:
    """Build BladeRT ABI-4 MIX manifest for ``dsv41_kv_compressor``."""
    tc = int(t_cmp)
    if not 1 <= tc <= KV_COMPRESSOR_MAX_T_CMP:
        raise ValueError(f"t_cmp={tc} out of supported [1, {KV_COMPRESSOR_MAX_T_CMP}] range")
    return abi4.make_mix_manifest(
        KV_COMPRESSOR_KERNEL_NAME,
        KV_COMPRESSOR_INPUT_NAMES,
        (
            ("out_kv", "bfloat16", [tc, KV_COMPRESSOR_DIM]),
            ("state_cache_out", "float32", list(state_shape)),
        ),
        blocks=blocks,
        workspace_sizes=(KV_COMPRESSOR_WS_BYTES,),
        sync_all=sync_all,
        no_dcci=no_dcci,
    )
