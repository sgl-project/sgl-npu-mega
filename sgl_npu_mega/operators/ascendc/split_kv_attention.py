"""Split-KV sparse attention input sharding and online LSE merge kernels (1..8 rows, 2..16 parts)."""

import torch
from bladert.graph.ops import CaptureResult, KernelType, OpType, register

from sgl_npu_mega.operators._device import available_vector_cores, is_contig_tensor as _is_contig

from ._payload import CaptureOnlyAscendCOp


def split_kv_chunk_size(sparse_size: int, parts: int) -> int:
    """Compute per-part length for 64-element block-interleaved sharding (full SIMD copy, no scalar loop)."""
    total_blocks = (sparse_size + 63) // 64
    return ((total_blocks + parts - 1) // parts) * 64


def _valid_split_inputs(q, indices, pages, kv_lens, parts):
    return (
        type(parts) is int and 2 <= parts <= 16
        and _is_contig(q, torch.bfloat16, ndim=3) and _is_contig(indices, torch.int32, ndim=3)
        and _is_contig(pages, torch.int32, ndim=2) and _is_contig(kv_lens, torch.int32, ndim=1)
        and all(t.device == q.device for t in (indices, pages, kv_lens))
        and 1 <= q.size(0) <= 8 and 1 <= q.size(1) <= 16 and q.size(2) == 512
        and indices.shape[:2] == (q.size(0), 1) and 1 <= indices.size(2) <= 4096
        and pages.size(0) == 1 and 1 <= pages.size(1) <= 4096 and kv_lens.size(0) == 1
    )


@register("mk_ascendc", op_type=OpType.register("SPLIT_KV_PREPARE"), kernel_type=KernelType.AscendC_VEC)
class SplitKvPrepare(CaptureOnlyAscendCOp):
    """Expand single-batch query, 64-element block-interleaved sparse indices, page table, and KV lengths into virtual multi-batch inputs."""

    kernel = "split_kv_prepare"
    schema = (
        "split_kv_prepare(Tensor q, Tensor indices, Tensor pages, Tensor kv_lens, "
        "int parts, int chunk, int blocks, int skip_meta=0) -> (Tensor, Tensor, Tensor, Tensor)"
    )

    def capture(self, q, indices, pages, kv_lens, parts, chunk, blocks, skip_meta=0):
        if not (_valid_split_inputs(q, indices, pages, kv_lens, parts)
                and type(chunk) is int and chunk == split_kv_chunk_size(indices.size(2), parts) and chunk <= 1024
                and type(blocks) is int and 1 <= blocks <= 64 and type(skip_meta) is int and skip_meta in (0, 1)):
            raise ValueError("split_kv_prepare geometry, part count, or block count out of range")
        virt_rows, heads, dim, page_slots = q.size(0) * parts, q.size(1), q.size(2), pages.size(1)
        outputs = [
            torch.empty((virt_rows, heads, dim), dtype=torch.bfloat16, device=q.device),
            torch.empty((virt_rows, 1, chunk), dtype=torch.int32, device=q.device),
            torch.empty((parts, page_slots), dtype=torch.int32, device=q.device),
            torch.empty((parts,), dtype=torch.int32, device=q.device),
        ]
        return CaptureResult(
            inputs=[q, indices, pages, kv_lens], outputs=outputs,
            options={"attrs": {"parts": parts, "chunk": chunk, "blocks": blocks, "skip_meta": skip_meta}},
        )


@register("mk_ascendc", op_type=OpType.register("ATTENTION_LSE_MERGE"), kernel_type=KernelType.AscendC_VEC)
class AttentionLseMerge(CaptureOnlyAscendCOp):
    """Online-merge partial attention outputs using [1, P*T, H] LSE statistics (strictly skipping empty parts with sm <= 0)."""

    kernel = "attention_lse_merge"
    schema = (
        "attention_lse_merge(Tensor partial_out, Tensor softmax_max, Tensor softmax_sum, "
        "int rows, int parts, int blocks, int preload_weights=0) -> Tensor"
    )

    def capture(self, partial_out, softmax_max, softmax_sum, rows, parts, blocks, preload_weights=0):
        if not (_is_contig(partial_out, torch.bfloat16, ndim=3)
                and _is_contig(softmax_max, torch.float32, ndim=3)
                and _is_contig(softmax_sum, torch.float32, ndim=3)
                and softmax_max.device == partial_out.device == softmax_sum.device):
            raise ValueError("attention_lse_merge invalid input dtypes, ranks, or devices")
        virt_rows, heads, dim = partial_out.shape
        if not (type(rows) is int and 1 <= rows <= 8 and type(parts) is int and 2 <= parts <= 16
                and virt_rows == rows * parts and 1 <= heads <= 16 and dim == 512
                and tuple(softmax_max.shape) == (1, virt_rows, heads)
                and tuple(softmax_sum.shape) == (1, virt_rows, heads)
                and type(blocks) is int and 1 <= blocks <= min(64, rows * heads)):
            raise ValueError("attention_lse_merge geometry or block count out of range")
        attrs = {"rows": rows, "parts": parts, "blocks": blocks}
        if type(preload_weights) is not int or preload_weights not in (0, 1) or (preload_weights and parts not in (5, 8)):
            raise ValueError("preload_weights requires a five- or eight-part merge")
        if preload_weights:
            attrs["preload_weights"] = 1
        out = torch.empty((rows, heads, dim), dtype=torch.bfloat16, device=partial_out.device)
        return CaptureResult(
            inputs=[partial_out, softmax_max, softmax_sum], outputs=[out],
            options={"attrs": attrs},
        )


def try_split_kv_prepare(capture, query, indices, pages, kv_lengths, *, parts: int, cached_meta=None):
    """Expand sparse attention inputs across virtual partitions; returns (q_rep, idx_sp, pages_sp, kv_l_sp, merge_blocks) or None."""
    if capture is None or query.device.type != "npu" or not _valid_split_inputs(query, indices, pages, kv_lengths, parts):
        return None
    rows = query.size(0)
    cores = available_vector_cores(query.device, SplitKvPrepare.kernel, AttentionLseMerge.kernel)
    if cores <= 0:
        return None
    chunk = split_kv_chunk_size(indices.size(2), parts)
    if chunk > 1024:
        return None
    prep_blocks = min(cores, 64, max(rows * parts, 1))
    merge_blocks = min(cores, 64, rows * query.size(1))
    if cached_meta is None:
        q_rep, idx_sp, pages_sp, kv_l_sp = torch.ops.mk_ascendc.split_kv_prepare(
            query, indices, pages, kv_lengths, parts, chunk, prep_blocks, 0,
        )
    else:
        idx_sp, pages_sp, kv_l_sp = cached_meta
        q_rep, _, _, _ = torch.ops.mk_ascendc.split_kv_prepare(
            query, indices, pages, kv_lengths, parts, chunk, prep_blocks, 1,
        )
    return q_rep, idx_sp, pages_sp, kv_l_sp, merge_blocks


def attention_lse_merge(partial_out, softmax_max, softmax_sum, *, rows: int, parts: int, blocks: int, preload_weights: bool = False):
    """Merge virtual split-KV attention partitions using online log-sum-exp reduction."""
    op = torch.ops.mk_ascendc.attention_lse_merge
    if preload_weights and parts in (5, 8):
        return op(partial_out, softmax_max, softmax_sum, rows, parts, blocks, 1)
    return op(partial_out, softmax_max, softmax_sum, rows, parts, blocks)
