"""Capture-only DSA cache update with a replayed, storage-aliased output."""

import torch
from bladert.graph.ops import CaptureResult, KernelType, OpType, register

from sgl_npu_mega.operators._device import available_vector_cores, is_contig_tensor, is_valid_fp32_eps

from ._payload import CaptureOnlyAscendCOp, has_kernels, has_kernels_or_warn

_MAX_ROWS = 128
_MAX_ROW_BYTES = 4096


@register("mk_ascendc", op_type=OpType.register("DSA_MASKED_SCATTER"), kernel_type=KernelType.AscendC_VEC)
class DsaMaskedScatterOp(CaptureOnlyAscendCOp):
    """Expose the external table as a distinct output ID on the same storage."""

    kernel = "dsa_masked_scatter"
    schema = (
        "dsa_masked_scatter(Tensor(a) table, Tensor rows, Tensor mask, Tensor values, "
        "bool protect_zero=False) -> Tensor(a)"
    )

    def capture(self, table, rows, mask, values, protect_zero=False):
        # The dispatcher call is read-only. BladeRT schedules the deferred in-place
        # write using the input/output storage alias and the retained output ID.
        return CaptureResult(
            inputs=[table, rows, mask, values],
            outputs=[table.detach()],
            options={"attrs": {"protect_zero": int(protect_zero), "blocks": min(rows.numel(), 32)}},
        )


def _available():
    return has_kernels_or_warn(
        DsaMaskedScatterOp.kernel,
        message="[sgl_npu_mega] masked scatter payload missing, using the existing cache update",
    )


def _supported(table, rows, mask, values):
    n = rows.numel()
    return (
        table.ndim in (1, 2) and 0 < table.shape[0] <= 0xFFFFFFFF and 0 < n <= _MAX_ROWS
        and table.dtype in (torch.bfloat16, torch.float32, torch.float8_e4m3fn, torch.uint8) and values.dtype == table.dtype
        and 0 < (table.shape[1] if table.ndim == 2 else 1) * table.element_size() <= _MAX_ROW_BYTES
        and rows.shape == (n,) and rows.dtype in (torch.int32, torch.int64)
        and mask.shape in ((n,), (n, 1)) and mask.dtype in (torch.bool, torch.uint8)
        and values.shape == (n, *table.shape[1:])
        and all(t.is_contiguous() and t.device == table.device for t in (table, rows, mask, values))
    )


def try_dsa_masked_scatter(capture, table, rows, mask, values, *, protect_zero=False):
    if (capture is None or table.device.type != "npu" or not _available()
            or not _supported(table, rows, mask, values)
            or available_vector_cores(table.device, DsaMaskedScatterOp.kernel) <= 0):
        return None
    # Normalize rank and reinterpret the one-byte mask without a Cast node.
    table_2d = table.view(table.shape[0], -1)
    mask_bytes = mask.view(torch.uint8).view(-1) if mask.dtype == torch.bool else mask.view(-1)
    written = torch.ops.mk_ascendc.dsa_masked_scatter(
        table_2d, rows, mask_bytes, values.view(rows.numel(), -1), protect_zero,
    )
    capture.retain_output(written)
    return written.view_as(table)


@register("mk_ascendc", op_type=OpType.register("PACK_SCATTER_DSA_FP8_ROPE0"), kernel_type=KernelType.AscendC_VEC)
class PackScatterRope0Op(CaptureOnlyAscendCOp):
    kernel = "pack_scatter_dsa_fp8_rope0"
    schema = "pack_scatter_dsa_fp8_rope0(Tensor(a) table, Tensor rows, Tensor mask, Tensor values, Tensor scales) -> Tensor(a)"

    def capture(self, table, rows, mask, values, scales):
        return CaptureResult(inputs=[table, rows, mask, values, scales], outputs=[table.detach()],
                             options={"attrs": {"blocks": min(rows.numel(), 32)}})


def _rope0_available():
    return has_kernels_or_warn(
        PackScatterRope0Op.kernel,
        message="[sgl_npu_mega] pack_scatter_dsa_fp8_rope0 payload missing, falling back to generic FP8 KV write",
    )


def pack_scatter_rope0(capture, table, rows, mask, values, scales):
    if (capture is None or table.device.type != "npu" or not _rope0_available()
            or available_vector_cores(table.device, PackScatterRope0Op.kernel) <= 0):
        return None
    count = rows.numel()
    if (
        not 0 < count <= _MAX_ROWS or rows.shape != (count,) or rows.dtype not in (torch.int32, torch.int64)
        or mask.shape not in ((count,), (count, 1)) or mask.dtype not in (torch.uint8, torch.bool)
        or table.ndim != 2 or table.shape[1] != 528 or not 0 < table.shape[0] <= 0xFFFFFFFF
        or values.shape != (count, 512) or values.dtype != table.dtype or table.dtype != torch.float8_e4m3fn
        or scales.shape != (count, 4) or scales.dtype != torch.float32
        or any(not t.is_contiguous() or t.device != table.device for t in (table, rows, mask, values, scales))
    ):
        return None
    written = torch.ops.mk_ascendc.pack_scatter_dsa_fp8_rope0(table, rows, mask.view(torch.uint8).view(-1), values, scales)
    capture.retain_output(written)
    return written


def _span(t):
    start = t.storage_offset() * t.element_size()
    return t.untyped_storage()._cdata, start, start + t.numel() * t.element_size()


def _kpool_fused_supported(index_k, index_scale, tail_key, tail_score, key, score, ape,
                           tail_rows, active, pool_rows, cache_rows, completed):
    tensors = (index_k, index_scale, tail_key, tail_score, key, score, ape,
               tail_rows, active, pool_rows, cache_rows, completed)
    if not all(isinstance(t, torch.Tensor) for t in tensors):
        return False
    dev = index_k.device
    if any(t.device != dev or not t.is_contiguous() for t in tensors):
        return False
    spans = [_span(t) for t in tensors]
    for i, (storage, start, end) in enumerate(spans[:4]):
        if any(storage == other and start < hi and lo < end for other, lo, hi in spans[i + 1:]):
            return False
    if not (index_k.ndim == 2 and 0 < index_k.shape[0] <= 0xFFFFFFFF and index_k.shape[1] == 128
            and index_k.dtype == torch.float8_e4m3fn
            and index_scale.shape == (index_k.shape[0], 1) and index_scale.dtype == torch.float32
            and tail_key.ndim == 2 and 0 < tail_key.shape[0] <= 0xFFFFFFFF and tail_key.shape[1] == 128
            and tail_key.dtype == torch.bfloat16
            and tail_score.shape == tail_key.shape and tail_score.dtype == torch.bfloat16
            and key.ndim == 2 and 0 < key.shape[0] <= 128 and key.shape[1] == 128
            and key.dtype == torch.bfloat16
            and score.shape == key.shape and score.dtype == torch.bfloat16
            and ape.shape == (4, 128) and ape.dtype == torch.float32):
        return False
    total_tokens = key.shape[0]
    total_pools = cache_rows.shape[0] if cache_rows.ndim == 1 else 0
    return (
        0 < total_pools <= 64
        and tail_rows.shape == (total_tokens,) and tail_rows.dtype == torch.int64
        and active.shape in ((total_tokens,), (total_tokens, 1)) and active.dtype in (torch.bool, torch.uint8)
        and pool_rows.shape == (4 * total_pools,) and pool_rows.dtype == torch.int64
        and cache_rows.shape == (total_pools,) and cache_rows.dtype == torch.int64
        and completed.shape in ((total_pools,), (total_pools, 1)) and completed.dtype in (torch.bool, torch.uint8)
    )


@register("mk_ascendc", op_type=OpType.register("DSA_KPOOL_WRITE_FUSED"), kernel_type=KernelType.AscendC_VEC)
class KPoolWriteFused(CaptureOnlyAscendCOp):
    """Update the tail ring and compressed key pool in active row order, keeping the last active write for duplicate slots."""

    kernel = "dsa_kpool_write_fused"
    schema = (
        "dsa_kpool_write_fused(Tensor(a) index_k, Tensor(b) index_scale, "
        "Tensor(c) tail_key, Tensor(d) tail_score, "
        "Tensor key, Tensor score, Tensor ape, "
        "Tensor tail_rows, Tensor active, Tensor pool_rows, Tensor cache_rows, Tensor completed, "
        "int blocks) -> (Tensor(a), Tensor(b), Tensor(c), Tensor(d))"
    )

    def capture(self, index_k, index_scale, tail_key, tail_score, key, score, ape,
                tail_rows, active, pool_rows, cache_rows, completed, blocks):
        if (not _kpool_fused_supported(index_k, index_scale, tail_key, tail_score, key, score, ape,
                                       tail_rows, active, pool_rows, cache_rows, completed)
                or active.dtype != torch.uint8 or active.ndim != 1
                or completed.dtype != torch.uint8 or completed.ndim != 1
                or type(blocks) is not int or not 1 <= blocks <= 64):
            raise ValueError("dsa_kpool_write_fused capture arguments do not match contract")
        return CaptureResult(
            inputs=[index_k, index_scale, tail_key, tail_score, key, score, ape,
                    tail_rows, active, pool_rows, cache_rows, completed],
            outputs=[index_k.detach(), index_scale.detach(), tail_key.detach(), tail_score.detach()],
            options={"attrs": {"blocks": blocks}},
        )


def try_kpool_write_fused(capture, index_k, index_scale, tail_key, tail_score, key, score, ape,
                          tail_rows, active, pool_rows, cache_rows, completed):
    if (capture is None
            or not _kpool_fused_supported(index_k, index_scale, tail_key, tail_score, key, score, ape,
                                          tail_rows, active, pool_rows, cache_rows, completed)):
        return None
    cores = available_vector_cores(index_k.device, KPoolWriteFused.kernel)
    if cores <= 0:
        return None
    blocks = min(cores, 64, max(key.shape[0], cache_rows.shape[0]))
    written = torch.ops.mk_ascendc.dsa_kpool_write_fused(
        index_k, index_scale, tail_key, tail_score, key, score, ape,
        tail_rows, active.view(torch.uint8).view(-1), pool_rows,
        cache_rows, completed.view(torch.uint8).view(-1), blocks,
    )
    for table in written:
        capture.retain_output(table)
    return written


_MAX_DUAL_BRANCH_ROWS = 128


def _dual_branch_blocks(x, rows):
    if x.device.type != "npu":
        return 5 * rows if rows <= 8 else 64
    cores = available_vector_cores(x.device, DualBranchRms.kernel)
    if rows <= 8:
        if cores < 5 * rows:
            raise ValueError("dual-branch small-batch mode requires at least 5 * rows vector cores")
        return 5 * rows
    if cores < 8:
        raise ValueError("dual-branch large-batch mode requires at least 8 vector cores")
    return min(cores, 64)


def _validate_dual_branch(x, q_weight, kv_weight, table, slots, mask, q_eps, kv_eps):
    inputs = [x, q_weight, kv_weight, table, slots, mask]
    rows = slots.numel()
    if (not 1 <= rows <= _MAX_DUAL_BRANCH_ROWS
            or not is_contig_tensor(x, torch.bfloat16, shape=(rows, 2048))
            or not is_contig_tensor(q_weight, torch.bfloat16, shape=(1536,), device=x.device)
            or not is_contig_tensor(kv_weight, torch.bfloat16, shape=(512,), device=x.device)
            or table.ndim != 2 or table.shape[1] != 528 or not 0 < table.shape[0] <= 0xFFFFFFFF
            or table.dtype != torch.float8_e4m3fn or slots.shape != (rows,) or mask.shape != (rows,)
            or slots.dtype not in (torch.int32, torch.int64) or mask.dtype != torch.uint8
            or not is_valid_fp32_eps(q_eps) or not is_valid_fp32_eps(kv_eps)
            or any(t.device != x.device or not t.is_contiguous() for t in inputs[3:])
            or any(t.untyped_storage()._cdata == table.untyped_storage()._cdata for t in (x, q_weight, kv_weight, slots, mask))):
        raise ValueError("dual-branch requires contiguous 1..128-row inputs, valid norm eps, and an unaliased cache table")
    return inputs


@register("mk_ascendc", op_type=OpType.register("DUAL_BRANCH_RMS_MX_FP8_KV_SCATTER"), kernel_type=KernelType.AscendC_VEC)
class DualBranchRms(CaptureOnlyAscendCOp):
    kernel = "dual_branch_rms_mx_fp8_kv_scatter"
    schema = (kernel + "(Tensor x, Tensor q_weight, Tensor kv_weight, Tensor(a) table, Tensor slots, "
              "Tensor mask, float q_eps, float kv_eps) -> (Tensor, Tensor, Tensor, Tensor(a))")

    def capture(self, x, q_weight, kv_weight, table, slots, mask, q_eps, kv_eps):
        inputs = _validate_dual_branch(x, q_weight, kv_weight, table, slots, mask, q_eps, kv_eps)
        rows = slots.numel()
        blocks = _dual_branch_blocks(x, rows)
        outputs = [x.new_empty((rows, 1536)), x.new_empty((rows, 1536), dtype=torch.float8_e4m3fn),
                   x.new_empty((rows, 48), dtype=torch.float8_e8m0fnu), table.detach()]
        return CaptureResult(inputs=inputs, outputs=outputs,
                             options={"attrs": dict(blocks=blocks, q_eps=q_eps, kv_eps=kv_eps)})


def try_dual_branch_rms(capture, x, q_weight, kv_weight, kv, slots, mask, q_eps, kv_eps):
    """Validate the full contract before capture; errors raised after capture starts must propagate."""
    if (capture is None or x.device.type != "npu" or not has_kernels(DualBranchRms.kernel)
            or not isinstance(kv, torch.Tensor) or kv.ndim != 4 or kv.shape[2:] != (1, 528)
            or not kv.is_contiguous() or not isinstance(mask, torch.Tensor)
            or mask.dtype not in (torch.uint8, torch.bool) or not mask.is_contiguous()
            or mask.shape not in ((x.shape[0],), (x.shape[0], 1))):
        return None
    table = kv.view(-1, 528)
    mask = mask.view(torch.uint8).view(-1)
    args = (x, q_weight, kv_weight, table, slots, mask, q_eps, kv_eps)
    try:
        _validate_dual_branch(*args)
        _dual_branch_blocks(x, slots.numel())
    except ValueError:
        return None
    norm, q, scales, written = torch.ops.mk_ascendc.dual_branch_rms_mx_fp8_kv_scatter(*args)
    capture.retain_output(written)
    return norm, q, scales, written.view_as(kv)
