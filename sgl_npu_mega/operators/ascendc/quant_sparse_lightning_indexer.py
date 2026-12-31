# SPDX-License-Identifier: Apache-2.0
"""``dsv41_quant_sparse_lightning_indexer`` — BladeRT ABI-4 MIX parameter & manifest helpers."""

from __future__ import annotations

from typing import Any

from sgl_npu_mega.operators.ascendc import _dsv41_abi4 as abi4

QUANT_SPARSE_LIGHTNING_INDEXER_KERNEL_NAME = "dsv41_quant_sparse_lightning_indexer"
QUANT_SPARSE_LIGHTNING_INDEXER_MAX_BS = 8
QUANT_SPARSE_LIGHTNING_INDEXER_MAX_T = 64
QUANT_SPARSE_LIGHTNING_INDEXER_HEADS = 32
QUANT_SPARSE_LIGHTNING_INDEXER_DIM = 128
QUANT_SPARSE_LIGHTNING_INDEXER_PACKED_DIM_BYTES = 64
QUANT_SPARSE_LIGHTNING_INDEXER_SCALE_BYTES_PER_TOK = 4
QUANT_SPARSE_LIGHTNING_INDEXER_TOPK = 512
QUANT_SPARSE_LIGHTNING_INDEXER_CAND_BLOCK_SIZE = 8
QUANT_SPARSE_LIGHTNING_INDEXER_MAX_CAND_BLOCKS = 2048
QUANT_SPARSE_LIGHTNING_INDEXER_MAX_PAGES = 2048
QUANT_SPARSE_LIGHTNING_INDEXER_MODE_SEQUSED_K_I32 = 0
QUANT_SPARSE_LIGHTNING_INDEXER_MODE_POSITIONS_I64 = 1
QUANT_SPARSE_LIGHTNING_INDEXER_PARAMS_LEN = 16
# 8 KiB q_scale_nz + 512 KiB k_gather_fp4 + 32 KiB k_gather_sc + 512 KiB qk_handoff
# + 256 KiB shard_keys + 512 KiB shard_indices = 1,875,968 B.
QUANT_SPARSE_LIGHTNING_INDEXER_WS_BYTES = (
    8_192 + 524_288 + 32_768 + 524_288 + 262_144 + 524_288
)

QUANT_SPARSE_LIGHTNING_INDEXER_INPUT_NAMES = (
    "q",
    "descale_q",
    "w",
    "k",
    "descale_k",
    "block_tables",
    "candidate_block_indices",
    "candidate_block_lengths",
    "cu_seqlens_q",
    "seqused_q",
    "positions_or_seqk",
    "params_i32",
)


def pack_quant_sparse_lightning_indexer_params_list(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    num_tokens: int,
    bs: int,
    max_pages: int,
    max_idx_pages: int,
    *,
    topk: int = QUANT_SPARSE_LIGHTNING_INDEXER_TOPK,
    cand_block_size: int = QUANT_SPARSE_LIGHTNING_INDEXER_CAND_BLOCK_SIZE,
    max_cand_blocks: int = QUANT_SPARSE_LIGHTNING_INDEXER_MAX_CAND_BLOCKS,
    mode_flag: int = QUANT_SPARSE_LIGHTNING_INDEXER_MODE_POSITIONS_I64,
) -> list[int]:
    """Build 16-element INT32 parameter list for ``dsv41_quant_sparse_lightning_indexer``."""
    return [
        int(num_tokens),
        int(bs),
        int(max_pages),
        int(topk),
        int(cand_block_size),
        int(max_cand_blocks),
        int(mode_flag),
        int(max_idx_pages),
        0, 0, 0, 0, 0, 0, 0, 0,
    ]


def build_quant_sparse_lightning_indexer_params(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    num_tokens: int,
    bs: int,
    max_pages: int,
    max_idx_pages: int,
    *,
    topk: int = QUANT_SPARSE_LIGHTNING_INDEXER_TOPK,
    cand_block_size: int = QUANT_SPARSE_LIGHTNING_INDEXER_CAND_BLOCK_SIZE,
    max_cand_blocks: int = QUANT_SPARSE_LIGHTNING_INDEXER_MAX_CAND_BLOCKS,
    mode_flag: int = QUANT_SPARSE_LIGHTNING_INDEXER_MODE_POSITIONS_I64,
    device: Any = None,
):
    """Build contiguous ``[16]`` INT32 device parameter vector for ``dsv41_quant_sparse_lightning_indexer``."""
    import torch  # pylint: disable=import-outside-toplevel

    vals = pack_quant_sparse_lightning_indexer_params_list(
        num_tokens,
        bs,
        max_pages,
        max_idx_pages,
        topk=topk,
        cand_block_size=cand_block_size,
        max_cand_blocks=max_cand_blocks,
        mode_flag=mode_flag,
    )
    return torch.tensor(vals, dtype=torch.int32, device=device).contiguous()


def build_quant_sparse_lightning_indexer_manifest(  # pylint: disable=too-many-arguments
    *,
    num_tokens: int,
    topk: int = QUANT_SPARSE_LIGHTNING_INDEXER_TOPK,
    blocks: int = abi4.DEFAULT_BLOCKS,
    sync_all: bool = True,
    no_dcci: bool = True,
) -> dict[str, Any]:
    """Build BladeRT ABI-4 MIX manifest for ``dsv41_quant_sparse_lightning_indexer``."""
    t_i, topk_i = int(num_tokens), int(topk)
    if not 1 <= t_i <= QUANT_SPARSE_LIGHTNING_INDEXER_MAX_T:
        raise ValueError(
            f"num_tokens={t_i} out of supported [1, {QUANT_SPARSE_LIGHTNING_INDEXER_MAX_T}] range"
        )
    if not 1 <= topk_i <= QUANT_SPARSE_LIGHTNING_INDEXER_TOPK or (topk_i % 8) != 0:
        raise ValueError(
            f"topk={topk_i} must be a positive multiple of 8 in "
            f"[8, {QUANT_SPARSE_LIGHTNING_INDEXER_TOPK}]"
        )
    return abi4.make_mix_manifest(
        QUANT_SPARSE_LIGHTNING_INDEXER_KERNEL_NAME,
        QUANT_SPARSE_LIGHTNING_INDEXER_INPUT_NAMES,
        (("out_indices", "int32", [t_i, topk_i]),),
        blocks=blocks,
        workspace_sizes=(QUANT_SPARSE_LIGHTNING_INDEXER_WS_BYTES,),
        sync_all=sync_all,
        no_dcci=no_dcci,
    )
