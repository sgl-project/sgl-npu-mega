"""mHC 前处理支持分支投影和共享投影，具体行数由调用者限制。"""

import torch
from bladert.graph.ops import CaptureResult, KernelType, OpType, register

from sgl_npu_mega.operators._device import (
    available_vector_cores,
    is_contig_tensor as _is_contig,
    is_valid_fp32_eps as _valid_eps,
)

from ._payload import CaptureOnlyAscendCOp


@register("mk_ascendc", op_type=OpType.register("MHC_PRE_PROJ"), kernel_type=KernelType.AscendC_VEC)
class MhcPreProj(CaptureOnlyAscendCOp):
    """K-dimension parallel projection and sum-of-squares reduction kernel supporting full 24-row, compact Pre4 (256 KiB), and side-branch Post20 slices."""

    kernel = "mhc_pre_proj"
    schema = kernel + "(Tensor x, Tensor phi, int blocks, int phi_start=0, int phi_rows=24, int out_width=32) -> Tensor"

    def capture(self, x, phi, blocks, phi_start=0, phi_rows=24, out_width=32):
        compact_pre = (phi_start == 0 and phi_rows == 4 and out_width == 8)
        post20_folded = (phi_start == 4 and phi_rows == 20 and out_width == 32 and blocks == 32)
        valid_slice = (
            compact_pre
            or (phi_start == 4 and phi_rows == 20 and out_width == 32)
            or (phi_start == 0 and phi_rows == 24 and out_width == 32)
        )
        if not (_is_contig(x, torch.bfloat16) and x.ndim == 3 and 1 <= x.size(0) <= 128
                and tuple(x.shape[1:]) == (4, 4096) and _is_contig(phi, torch.float32, shape=(24, 16384))
                and phi.device == x.device and type(blocks) is int and blocks in (16, 32, 64)
                and all(type(v) is int for v in (phi_start, phi_rows, out_width)) and valid_slice):
            raise ValueError("mhc_pre_proj invalid input shapes, block count, or projection slice")
        logic_blocks = 64 if post20_folded else blocks
        out = torch.empty((x.size(0), logic_blocks, out_width), dtype=torch.float32, device=x.device)
        return CaptureResult(
            inputs=[x, phi], outputs=[out],
            options={"attrs": {"blocks": blocks, "logic_blocks": logic_blocks,
                               "phi_start": phi_start, "phi_rows": phi_rows, "out_width": out_width}},
        )


def _valid_mhc_common(x, alpha, bias, gamma, norm_eps, hc_eps, rms_eps, *, max_rows=128):
    return (
        _is_contig(x, torch.bfloat16) and x.ndim == 3 and 1 <= x.size(0) <= max_rows
        and tuple(x.shape[1:]) == (4, 4096) and _is_contig(alpha, torch.float32, shape=(3,))
        and _is_contig(bias, torch.float32, shape=(24,)) and _is_contig(gamma, torch.bfloat16, shape=(4096,))
        and all(t.device == x.device for t in (alpha, bias, gamma))
        and _valid_eps(norm_eps) and _valid_eps(hc_eps) and _valid_eps(rms_eps, allow_zero=True)
    )


def _check_pre_inputs(x, partials, alpha, bias, gamma, norm_eps, hc_eps, rms_eps, blocks):
    if not (_valid_mhc_common(x, alpha, bias, gamma, norm_eps, hc_eps, rms_eps)
            and _is_contig(partials, torch.float32) and partials.ndim == 3 and partials.device == x.device
            and partials.size(0) == x.size(0) and partials.size(1) in (16, 32, 64) and partials.size(2) in (8, 32)
            and type(blocks) is int and 1 <= blocks <= 64 and blocks <= x.size(0)):
        raise ValueError("mhc_sinkhorn hot-path invalid input shapes, dtypes, or hyperparameters")


@register("mk_ascendc", op_type=OpType.register("MHC_SINKHORN_RMS_NORM"), kernel_type=KernelType.AscendC_VEC)
class MhcSinkhornRmsNorm(CaptureOnlyAscendCOp):
    """Critical-path hot kernel: h_pre reduction + stream mixing + optional on-chip RMSNorm(4096) without blocking on 20-step Sinkhorn."""

    kernel = "mhc_sinkhorn_rms_norm"
    schema = (kernel + "(Tensor x, Tensor partials, Tensor alpha, Tensor bias, Tensor gamma, "
              "float norm_eps, float hc_eps, float rms_eps, int blocks) -> Tensor")

    def capture(self, x, partials, alpha, bias, gamma, norm_eps, hc_eps, rms_eps, blocks):
        _check_pre_inputs(x, partials, alpha, bias, gamma, norm_eps, hc_eps, rms_eps, blocks)
        out = torch.empty((x.size(0), 4096), dtype=torch.bfloat16, device=x.device)
        return CaptureResult(
            inputs=[x, partials, alpha, bias, gamma], outputs=[out],
            options={"attrs": {"norm_eps": norm_eps, "hc_eps": hc_eps, "rms_eps": rms_eps, "blocks": blocks}},
        )


@register("mk_ascendc", op_type=OpType.register("MHC_POST_SINKHORN"), kernel_type=KernelType.AscendC_VEC)
class MhcPostSinkhorn(CaptureOnlyAscendCOp):
    """Independent side-branch kernel consuming partials to produce h_post and 20-step Sinkhorn h_res in parallel with Attention/MoE."""

    kernel = "mhc_post_sinkhorn"
    schema = (kernel + "(Tensor partials, Tensor alpha, Tensor bias, float norm_eps, float hc_eps, int blocks) "
              "-> (Tensor, Tensor)")

    def capture(self, partials, alpha, bias, norm_eps, hc_eps, blocks):
        if not (_is_contig(partials, torch.float32) and partials.ndim == 3
                and 1 <= partials.size(0) <= 128 and partials.size(1) in (16, 32, 64) and partials.size(2) == 32
                and _is_contig(alpha, torch.float32, shape=(3,)) and _is_contig(bias, torch.float32, shape=(24,))
                and alpha.device == partials.device and bias.device == partials.device
                and _valid_eps(norm_eps) and _valid_eps(hc_eps)
                and type(blocks) is int and 1 <= blocks <= 64 and blocks <= partials.size(0)):
            raise ValueError("mhc_post_sinkhorn invalid input shapes, dtypes, or hyperparameters")
        rows = partials.size(0)
        outputs = [
            torch.empty((rows, 4), dtype=torch.float32, device=partials.device),
            torch.empty((rows, 4, 4), dtype=torch.float32, device=partials.device),
        ]
        return CaptureResult(
            inputs=[partials, alpha, bias], outputs=outputs,
            options={"attrs": {"norm_eps": norm_eps, "hc_eps": hc_eps, "blocks": blocks}},
        )


def _proj_blocks(cores: int, cap: int = 64) -> int:
    for limit in (64, 32, 16):
        if limit <= cap and cores >= limit:
            return limit
    return 0


_MHC_HW_MAX_ROWS = 128
_MHC_PRE_KERNELS = (MhcPreProj.kernel, MhcSinkhornRmsNorm.kernel, MhcPostSinkhorn.kernel)


def mhc_pre_fused_available(device) -> bool:
    """Check whether the device has the mHC hot-path and side-branch kernels for cross-layer fusion."""
    cores = available_vector_cores(device, *_MHC_PRE_KERNELS)
    return _proj_blocks(cores, 64) > 0 and _proj_blocks(cores, 32) > 0


def try_mhc_pre_rms_norm(
    x, phi, alpha, bias, gamma, *, norm_eps, hc_eps, rms_eps, max_rows: int = _MHC_HW_MAX_ROWS, capture=None,
):
    """混合四路残差，按需执行 RMSNorm，旁路计算 Post 和 Sinkhorn。"""
    from sgl_npu_mega.operators._device import in_native_capture

    if not in_native_capture(capture):
        return None
    if not (_valid_mhc_common(x, alpha, bias, gamma, norm_eps, hc_eps, rms_eps,
                              max_rows=min(_MHC_HW_MAX_ROWS, int(max_rows)))
            and _is_contig(phi, torch.float32, shape=(24, 16384)) and phi.device == x.device):
        return None
    cores = available_vector_cores(x.device, *_MHC_PRE_KERNELS)
    proj_blocks, post_blocks = _proj_blocks(cores, 64), _proj_blocks(cores, 32)
    if proj_blocks == 0 or post_blocks == 0:
        return None
    # 6 行时一次读入 x，两个消费者共享相同的 64 路 K256 部分和。
    if x.size(0) == 6 and proj_blocks == 64 and rms_eps > 0:
        pre_partials = torch.ops.mk_ascendc.mhc_pre_proj(x, phi, 64, 0, 24, 32)
    else:
        pre_partials = torch.ops.mk_ascendc.mhc_pre_proj(x, phi, proj_blocks, 0, 4, 8)
    apply_blocks = min(cores, 64, x.size(0))
    norm = torch.ops.mk_ascendc.mhc_sinkhorn_rms_norm(
        x, pre_partials, alpha, bias, gamma, float(norm_eps), float(hc_eps), float(rms_eps), apply_blocks,
    )
    post_partials = (
        torch.ops.mk_ascendc.mhc_pre_proj(x, phi, post_blocks, 4, 20, 32)
        if pre_partials.size(2) == 8 else pre_partials
    )
    h_post, h_res = torch.ops.mk_ascendc.mhc_post_sinkhorn(
        post_partials, alpha, bias, float(norm_eps), float(hc_eps), apply_blocks,
    )
    return norm, h_post, h_res
