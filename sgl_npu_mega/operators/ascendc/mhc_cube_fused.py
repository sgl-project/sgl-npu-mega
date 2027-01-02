"""32-AIC Hi+Lo Dual-BF16 Split-K 与 64-AIV 融合的 mHC 前处理超级核注册与纯张量入口。"""

import torch
from bladert.graph.ops import CaptureResult, KernelType, OpType, register

from sgl_npu_mega.operators._device import (
    available_vector_cores,
    in_native_capture,
    is_contig_tensor as _is_contig,
    is_valid_fp32_eps as _valid_eps,
)

from ._payload import CaptureOnlyAscendCOp, has_kernels

_MHC_CUBE_MIN_CORES = 64
_MHC_CUBE_MAX_ROWS = 128


def pack_mhc_phi_hilo(phi: torch.Tensor) -> torch.Tensor:
    """将 FP32 权重 ``phi[24, 16384]`` 离线拆分为 32 核 Split-K Hi+Lo Dual-BF16 布局 ``[32, 48, 512]``。"""
    if not _is_contig(phi, torch.float32, shape=(24, 16384)):
        raise ValueError("pack_mhc_phi_hilo requires contiguous FP32 tensor of shape (24, 16384)")
    phi_hi = phi.to(torch.bfloat16)
    phi_lo = (phi - phi_hi.float()).to(torch.bfloat16)
    return torch.cat([phi_hi, phi_lo], dim=0).view(48, 32, 512).transpose(0, 1).contiguous()


def _valid_cube_inputs(x, phi_hilo, alpha, bias, gamma, norm_eps, hc_eps, rms_eps) -> bool:
    return (
        _is_contig(x, torch.bfloat16) and x.ndim == 3 and 1 <= x.size(0) <= _MHC_CUBE_MAX_ROWS
        and tuple(x.shape[1:]) == (4, 4096)
        and _is_contig(phi_hilo, torch.bfloat16, shape=(32, 48, 512))
        and _is_contig(alpha, torch.float32, shape=(3,))
        and _is_contig(bias, torch.float32, shape=(24,))
        and _is_contig(gamma, torch.bfloat16, shape=(4096,))
        and len({x.device, phi_hilo.device, alpha.device, bias.device, gamma.device}) == 1
        and _valid_eps(norm_eps) and _valid_eps(hc_eps)
        and _valid_eps(rms_eps)
    )


@register("mk_ascendc", op_type=OpType.register("MHC_CUBE_DUAL_MX"), kernel_type=KernelType.AscendC_MIX)
class MhcCubeDualMx(CaptureOnlyAscendCOp):
    """32-AIC Hi+Lo Dual-BF16 Split-K + 64-AIV 融合 mHC + Sinkhorn + RMSNorm + 单/双路 MXFP8 量化算子。"""

    kernel = "mhc_cube_dual_mx"
    schema = (
        kernel + "(Tensor x, Tensor phi_hilo, Tensor alpha, Tensor bias, Tensor gamma, "
        "float norm_eps, float hc_eps, float rms_eps, int dual_mx) "
        "-> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)"
    )

    def capture(self, x, phi_hilo, alpha, bias, gamma, norm_eps, hc_eps, rms_eps, dual_mx):
        if (not _valid_cube_inputs(x, phi_hilo, alpha, bias, gamma, norm_eps, hc_eps, rms_eps)
                or type(dual_mx) is not int or dual_mx not in (0, 1)):
            raise ValueError("mhc_cube_dual_mx invalid input shapes, dtypes, or hyperparameters")
        rows = x.size(0)
        outputs = [
            torch.empty((rows, 4096), dtype=torch.bfloat16, device=x.device),
            torch.empty((rows, 4096), dtype=torch.float8_e4m3fn, device=x.device),
            torch.empty((rows, 128), dtype=torch.float8_e8m0fnu, device=x.device),
            torch.empty((rows, 4096), dtype=torch.float8_e4m3fn, device=x.device),
            torch.empty((rows, 128), dtype=torch.float8_e8m0fnu, device=x.device),
            torch.empty((rows, 4), dtype=torch.float32, device=x.device),
            torch.empty((rows, 4, 4), dtype=torch.float32, device=x.device),
        ]
        return CaptureResult(
            inputs=[x, phi_hilo, alpha, bias, gamma],
            outputs=outputs,
            options={"attrs": {"norm_eps": float(norm_eps), "hc_eps": float(hc_eps),
                               "rms_eps": float(rms_eps), "dual_mx": int(dual_mx)}},
        )


def mhc_cube_fused_available(device) -> bool:
    """检查当前设备是否具备 32-AIC / 64-AIV 融合 mHC 超级核二进制与核心数条件。"""
    kernel = MhcCubeDualMx.kernel
    return has_kernels(kernel) and available_vector_cores(device, kernel) >= _MHC_CUBE_MIN_CORES


def try_mhc_cube_dual_mx(
    x, phi_hilo, alpha, bias, gamma, *, norm_eps, hc_eps, rms_eps, single_mx: bool = False, capture=None,
):
    """在活跃捕获上下文中发射 32-AIC 融合 mHC + RMSNorm + 单/双路 MXFP8 算子，不满足契约返回 None 回退。"""
    if (not in_native_capture(capture)
            or not _valid_cube_inputs(x, phi_hilo, alpha, bias, gamma, norm_eps, hc_eps, rms_eps)
            or not mhc_cube_fused_available(x.device)):
        return None
    norm, q0, s0, q1, s1, h_post, h_res = torch.ops.mk_ascendc.mhc_cube_dual_mx(
        x, phi_hilo, alpha, bias, gamma, float(norm_eps), float(hc_eps), float(rms_eps),
        0 if single_mx else 1,
    )
    if single_mx:
        return norm, q0, s0, None, None, h_post, h_res
    return norm, q0, s0, q1, s1, h_post, h_res
