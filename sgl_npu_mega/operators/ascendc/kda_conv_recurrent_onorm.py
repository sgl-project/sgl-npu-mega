"""Capture-only Target Verify convolution, recurrence and gated O-Norm."""

import torch
from bladert.graph.ops import CaptureResult, KernelType, OpType, register

from sgl_npu_mega.operators._device import available_vector_cores, is_contig_tensor

from ._payload import CaptureOnlyAscendCOp, has_kernels_or_warn


@register("mk_ascendc", op_type=OpType.register("KDA_FG_CONV_RECURRENT_ONORM"), kernel_type=KernelType.AscendC_MIX)
class KdaFgConvRecurrentOnormOp(CaptureOnlyAscendCOp):
    """Capture-only MIX kernel fusing f_b/g_b BF16 projections (L0C->UB) with KDA conv/recurrence/O-Norm."""

    kernel = "kda_fg_conv_recurrent_onorm"
    schema = (
        "kda_fg_conv_recurrent_onorm(Tensor packed, Tensor aux, Tensor g_b_w, Tensor weight, "
        "Tensor norm, Tensor a_log, Tensor bias, Tensor slots, Tensor accepted, Tensor bounds, "
        "Tensor indices, Tensor invalid, Tensor(a) conv, Tensor(b) state, Tensor temporal, "
        "Tensor source_slots, int phase=0) -> (Tensor, Tensor(a), Tensor(b))"
    )

    def capture(self, packed, aux, g_b_w, weight, norm, a_log, bias, slots, accepted, bounds,
                indices, invalid, conv, state, temporal, source_slots, phase=0) -> CaptureResult:
        inputs = (packed, aux, g_b_w, weight, norm, a_log, bias, slots, accepted, bounds,
                  indices, invalid, conv, state, temporal, source_slots)
        if type(phase) is not int or phase not in (0, 1, 2) or not _supported_fg(inputs, phase=phase):
            raise ValueError("kda_fg_conv_recurrent_onorm capture arguments do not match contract")
        tokens = packed.shape[0]
        return CaptureResult(
            inputs=list(inputs),
            outputs=[
                torch.empty((tokens, 8, 128), dtype=torch.bfloat16, device=packed.device),
                conv.detach(),
                state.detach(),
            ],
            options={"attrs": {"phase": phase}},
        )


def kda_fg_payload_available():
    return has_kernels_or_warn(
        KdaFgConvRecurrentOnormOp.kernel,
        message="[sgl_npu_mega] kda_fg_conv_recurrent_onorm payload missing, declining Verify capture",
    )


def _supported_fg(inputs, *, phase: int = 0):
    (packed, aux, g_b_w, weight, norm, a_log, bias, slots, accepted, bounds,
     indices, invalid, conv, state, temporal, source_slots) = inputs
    tokens, batch = packed.shape[0], slots.numel()
    if batch < 1 or batch > 16 or tokens % batch or not 2 <= (width := tokens // batch) <= 8:
        return False
    if phase != 0 and batch != 1:
        return False
    bf, fp, i32 = torch.bfloat16, torch.float32, torch.int32
    aux_shape = (tokens, 1024) if phase == 2 else (1024, 128)
    specs = (
        (packed, bf, (tokens, 3336)), (aux, bf, aux_shape), (g_b_w, bf, (1024, 128)),
        (weight, bf, (4, 3072)), (norm, bf, (128,)), (a_log, fp, (8,)), (bias, fp, (1024,)),
        (slots, torch.int64, (batch,)), (accepted, i32, (batch,)), (bounds, i32, (batch + 1,)),
        (indices, i32, (tokens,)), (invalid, torch.bool, (batch,)),
        (conv, bf, (conv.shape[0], width + 2, 3072)), (state, fp, (state.shape[0], 8, 128, 128)),
        (temporal, fp, (conv.shape[0], 8, 128, 128)), (source_slots, torch.int64, (batch,)),
    )
    return state.shape[0] >= tokens and conv.shape[0] > 0 and all(
        isinstance(x, torch.Tensor) and x.device == packed.device and x.dtype == dtype
        and x.shape == shape and x.is_contiguous()
        for x, dtype, shape in specs
    )


def prepare_kda_fg_inputs(capture, packed, aux, g_b_w, *params, source, phase: int = 0):
    if capture is None or packed.device.type != "npu":
        return None
    if available_vector_cores(packed.device, KdaFgConvRecurrentOnormOp.kernel) < 64:
        return None
    if not isinstance(source, tuple) or len(source) != 2:
        return None
    aux_arg = aux.view(packed.shape[0], 1024) if (phase == 2 and aux.ndim == 3 and aux.is_contiguous()) else aux
    inputs = (packed, aux_arg, g_b_w, *params, *source)
    if not _supported_fg(inputs, phase=phase):
        return None
    return inputs


_SUPPORTED_KDA_PROJ_GEOMS = frozenset(((4096, 3336), (1024, 4096), (8192, 4096), (4096, 19360)))


@register("mk_ascendc", op_type=OpType.register("KDA_QKVBFG_PROJ"), kernel_type=KernelType.AscendC_CUBE)
class KdaQkvbfgProjOp(CaptureOnlyAscendCOp):
    """Capture-only 32-AIC BF16 projection kernel for KDA/Draft/lm_head geometries."""

    kernel = "kda_qkvbfg_proj"
    schema = "kda_qkvbfg_proj(Tensor x, Tensor weight) -> Tensor"

    def capture(self, x, weight) -> CaptureResult:
        if not _supported_qkvbfg_proj(x, weight):
            raise ValueError("kda_qkvbfg_proj capture arguments do not match contract")
        return CaptureResult(
            inputs=[x, weight],
            outputs=[torch.empty((x.shape[0], weight.shape[0]), dtype=torch.bfloat16, device=x.device)],
        )


def _supported_qkvbfg_proj(x, weight) -> bool:
    if not (
        is_contig_tensor(x, torch.bfloat16, ndim=2)
        and is_contig_tensor(weight, torch.bfloat16, ndim=2, device=x.device)
        and weight.shape[1] == x.shape[1]
    ):
        return False
    geom = (int(x.shape[1]), int(weight.shape[0]))
    if geom not in _SUPPORTED_KDA_PROJ_GEOMS:
        return False
    max_rows = 16 if geom == (4096, 19360) else 128
    return 1 <= int(x.shape[0]) <= max_rows


def kda_qkvbfg_proj_payload_available():
    return has_kernels_or_warn(
        KdaQkvbfgProjOp.kernel,
        message="[sgl_npu_mega] kda_qkvbfg_proj payload missing, falling back to native MatMul",
    )


def try_kda_qkvbfg_proj(capture, x, weight):
    """在静态图捕获期间优先路由至 32-AIC 高带宽 BF16 投影核，不满足契约或缺核时返回 None。"""
    if capture is None or not isinstance(x, torch.Tensor) or x.device.type != "npu":
        return None
    if (not _supported_qkvbfg_proj(x, weight)
            or not kda_qkvbfg_proj_payload_available()
            or available_vector_cores(x.device, KdaQkvbfgProjOp.kernel) < 64):
        return None
    return torch.ops.mk_ascendc.kda_qkvbfg_proj(x, weight)
