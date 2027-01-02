"""AscendC MXFP8 quantization, fused grouped MLP, and linear CUBE operators."""

import torch
from bladert.graph.ops import CaptureResult, KernelType, OpType, register

from sgl_npu_mega.operators._device import available_vector_cores, is_contig_tensor

from ._payload import CaptureOnlyAscendCOp, has_kernels

_SCALE_DTYPES = (torch.uint8, torch.float8_e8m0fnu)


def _swiglu_valid(x, blocks):
    return (is_contig_tensor(x, torch.bfloat16, ndim=2) and 1 <= x.shape[0] <= 1024 and x.shape[1] == 512
            and type(blocks) is int and 1 <= blocks <= 64 and blocks <= x.size(0))


@register("mk_ascendc", op_type=OpType.register("CLIPPED_SWIGLU_MX_QUANT"), kernel_type=KernelType.AscendC_VEC)
class ClippedSwigluMx(CaptureOnlyAscendCOp):
    """Fused clipped SwiGLU and OCP MXFP8 quantization kernel across 1..1024 rows."""

    kernel = "clipped_swiglu_mx_quant"
    schema = kernel + "(Tensor x, int blocks) -> (Tensor, Tensor)"

    def capture(self, x, blocks):
        if not _swiglu_valid(x, blocks):
            raise ValueError("clipped_swiglu_mx_quant requires contiguous [1..1024, 512] BF16 input and valid block count")
        outputs = [
            torch.empty((x.size(0), 256), dtype=torch.float8_e4m3fn, device=x.device),
            torch.empty((x.size(0), 4, 2), dtype=torch.float8_e8m0fnu, device=x.device),
        ]
        return CaptureResult(inputs=[x], outputs=outputs, options={"attrs": {"blocks": blocks}})


def try_clipped_swiglu_mx(x, *, capture=None):
    from sgl_npu_mega.operators._device import in_native_capture

    if not in_native_capture(capture) or not (
        is_contig_tensor(x, torch.bfloat16, ndim=2) and 1 <= x.shape[0] <= 1024 and x.shape[1] == 512
    ):
        return None
    cores = available_vector_cores(x.device, ClippedSwigluMx.kernel)
    if cores <= 0:
        return None
    return torch.ops.mk_ascendc.clipped_swiglu_mx_quant(x, min(cores, 64, x.size(0)))


@register("mk_ascendc", op_type=OpType.register("MX_GROUPED_MLP"), kernel_type=KernelType.AscendC_MIX)
class MxGroupedMlpOp(CaptureOnlyAscendCOp):
    """Capture-only single-kernel MIX fused grouped W13 + ClippedSwiGLU(10.0) + MXFP8 + W2 operator."""

    kernel = "mx_grouped_mlp"
    schema = (
        "mx_grouped_mlp(Tensor x, Tensor sc, Tensor w13, Tensor ws13, "
        "Tensor w2, Tensor ws2, Tensor cnt, int sparse) -> Tensor"
    )

    def capture(self, x, sc, w13, ws13, w2, ws2, cnt, sparse):
        if (not is_contig_tensor(x, torch.float8_e4m3fn, ndim=2) or x.shape[1] != 4096
                or type(sparse) is not int or sparse not in (0, 1)
                or not (8 <= x.shape[0] <= (64 if sparse else 1024) and x.shape[0] % 8 == 0)
                or not is_contig_tensor(cnt, torch.int64, ndim=1, device=x.device)):
            raise ValueError("mx_grouped_mlp capture arguments do not match contract")
        rows = int(x.shape[0])
        experts = int(w13.shape[0]) if isinstance(w13, torch.Tensor) and w13.ndim == 3 else 0
        expected_cnt = experts * 2 if sparse else experts
        if (
            experts <= 0
            or cnt.shape != (expected_cnt,)
            or not is_contig_tensor(sc, _SCALE_DTYPES, shape=(rows, 64, 2), device=x.device)
            or not isinstance(w13, torch.Tensor) or w13.dtype != torch.float8_e4m3fn or w13.device != x.device
            or tuple(w13.shape) != (experts, 512, 4096)
            or not isinstance(ws13, torch.Tensor) or ws13.dtype not in _SCALE_DTYPES or ws13.device != x.device
            or tuple(ws13.shape) != (experts, 512, 64, 2)
            or not isinstance(w2, torch.Tensor) or w2.dtype != torch.float8_e4m3fn or w2.device != x.device
            or tuple(w2.shape) != (experts, 4096, 256)
            or not isinstance(ws2, torch.Tensor) or ws2.dtype not in _SCALE_DTYPES or ws2.device != x.device
            or tuple(ws2.shape) != (experts, 4096, 4, 2)
        ):
            raise ValueError("mx_grouped_mlp capture arguments do not match contract")
        y = torch.empty((rows, 4096), dtype=torch.bfloat16, device=x.device)
        return CaptureResult(
            inputs=[x, sc, w13, ws13, w2, ws2, cnt],
            outputs=[y],
            options={"attrs": {"sparse": int(sparse)}},
        )


@register("mk_ascendc", op_type=OpType.register("MX_GROUPED_MLP_DENSE"), kernel_type=KernelType.AscendC_MIX)
class MxGroupedMlpDenseOp(MxGroupedMlpOp):
    """仅在已验证的大批次计数表上复用当前核的任务列表。"""

    kernel = "mx_grouped_mlp_dense"
    schema = MxGroupedMlpOp.schema.replace(MxGroupedMlpOp.kernel, kernel)

    def capture(self, x, sc, w13, ws13, w2, ws2, cnt, sparse):
        if (type(sparse) is not int or sparse != 0 or not isinstance(x, torch.Tensor)
                or x.ndim != 2 or x.size(0) not in (384, 768, 1024)
                or not is_contig_tensor(cnt, torch.int64, shape=(288,), device=x.device)):
            raise ValueError("mx_grouped_mlp_dense requires 288 counts and 384, 768, or 1024 routes")
        return super().capture(x, sc, w13, ws13, w2, ws2, cnt, sparse)


def try_grouped_mlp(capture, x, scale, w13, ws13, w2, ws2, groups):
    """Capture zero-barrier single-kernel MIX W13 + ClippedSwiGLU + MXFP8 + W2 when shape and payload contracts match."""
    if capture is None or x.device.type != "npu" or not is_contig_tensor(x, torch.float8_e4m3fn, ndim=2):
        return None
    rows, k = x.shape
    if k != 4096 or groups is None or not is_contig_tensor(groups, torch.int64, device=x.device):
        return None
    if groups.ndim == 2 and groups.shape[1] == 2:
        sparse = True
    elif groups.ndim == 1:
        sparse = False
    else:
        return None
    if rows % 8 != 0 or not (8 <= rows <= (64 if sparse else 1024)):
        return None
    experts = groups.shape[0]
    if experts <= 0:
        return None
    if (
        not is_contig_tensor(scale, _SCALE_DTYPES, shape=(rows, 64, 2), device=x.device)
        or w13 is None or w13.shape != (experts, 4096, 512) or w13.dtype != x.dtype
        or w13.storage_offset() != 0 or w13.stride() != (4096 * 512, 1, 4096)
        or ws13 is None or ws13.shape != (experts, 64, 512, 2) or ws13.dtype not in _SCALE_DTYPES
        or ws13.storage_offset() != 0 or ws13.stride() != (512 * 128, 2, 128, 1)
        or w2 is None or w2.shape != (experts, 256, 4096) or w2.dtype != x.dtype
        or w2.storage_offset() != 0 or w2.stride() != (256 * 4096, 1, 256)
        or ws2 is None or ws2.shape != (experts, 4, 4096, 2) or ws2.dtype not in _SCALE_DTYPES
        or ws2.storage_offset() != 0 or ws2.stride() != (4096 * 8, 2, 8, 1)
        or len({x.device, w13.device, ws13.device, w2.device, ws2.device}) != 1
    ):
        return None
    if available_vector_cores(x.device, MxGroupedMlpOp.kernel) < 64:
        return None

    import torch_npu

    if torch_npu.get_npu_format(w13) != 29 or torch_npu.get_npu_format(w2) != 29:
        return None
    with torch._C._DisableTorchDispatch():
        w13_view = w13.transpose(1, 2)
        ws13_view = ws13.transpose(1, 2)
        w2_view = w2.transpose(1, 2)
        ws2_view = ws2.transpose(1, 2)
        cnt_view = groups.view(-1)
    op = torch.ops.mk_ascendc.mx_grouped_mlp
    if not sparse and experts == 288 and rows in (384, 768, 1024) and has_kernels(MxGroupedMlpDenseOp.kernel):
        op = torch.ops.mk_ascendc.mx_grouped_mlp_dense
    return op(
        x, scale, w13_view, ws13_view, w2_view, ws2_view, cnt_view, int(sparse),
    )


_MX_LINEAR_CUBE_GEOMS = {
    (4096, 3336): (3344, 128),
    (8192, 4096): (4096, 16),
    (4096, 19360): (19360, 16),
}


def pack_mx_linear_cube_weight(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int]:
    """将只读连续 BF16 权重 [N, K] 离线量化并打包为 FRACTAL_NZ FP8 E4M3 + E8M0 scale（零修改原权重）。"""
    import torch_npu

    if not is_contig_tensor(weight, torch.bfloat16, ndim=2):
        raise ValueError("pack_mx_linear_cube_weight requires contiguous 2D BF16 weight")
    n, k = int(weight.shape[0]), int(weight.shape[1])
    spec = _MX_LINEAR_CUBE_GEOMS.get((k, n))
    if spec is None:
        raise ValueError(f"Unsupported mx_linear_cube weight shape {(n, k)}")
    n_pad, _ = spec
    src = weight
    if n_pad != n:
        src = torch.zeros((n_pad, k), dtype=torch.bfloat16, device=weight.device)
        src[:n].copy_(weight)
    q, s = torch.ops.npu.npu_dynamic_mx_quant(src, dst_type=torch.float8_e4m3fn, scale_alg=1)
    nz = torch_npu.npu_format_cast(q, 29)
    return nz, s.view(torch.float8_e8m0fnu).reshape(n_pad, k // 64, 2).contiguous(), n


@register("mk_ascendc", op_type=OpType.register("MX_LINEAR_CUBE"), kernel_type=KernelType.AscendC_CUBE)
class MxLinearCubeOp(CaptureOnlyAscendCOp):
    """静态图专用的 32-AIC 零 Workspace MXFP8 投影核。"""

    kernel = "mx_linear_cube"
    schema = "mx_linear_cube(Tensor x, Tensor xs, Tensor w, Tensor ws, int n) -> Tensor"

    def capture(self, x, xs, w, ws, n) -> CaptureResult:
        if not _mx_linear_cube_valid(x, xs, w, ws, n):
            raise ValueError("mx_linear_cube capture arguments do not match contract")
        return CaptureResult(
            inputs=[x, xs, w, ws],
            outputs=[torch.empty((x.shape[0], int(n)), dtype=torch.bfloat16, device=x.device)],
            options={"attrs": {"n": int(n)}},
        )


def _mx_linear_cube_valid(x, xs, w, ws, n) -> bool:
    if (not is_contig_tensor(x, torch.float8_e4m3fn, ndim=2)
            or type(n) is not int or not isinstance(w, torch.Tensor) or w.ndim != 2
            or w.dtype != torch.float8_e4m3fn or w.device != x.device or w.storage_offset() != 0):
        return False
    rows, k = int(x.shape[0]), int(x.shape[1])
    spec = _MX_LINEAR_CUBE_GEOMS.get((k, n))
    if spec is None:
        return False
    n_pad, max_rows = spec
    return (
        1 <= rows <= max_rows
        and tuple(w.shape) == (n_pad, k)
        and is_contig_tensor(xs, _SCALE_DTYPES, shape=(rows, k // 64, 2), device=x.device)
        and is_contig_tensor(ws, _SCALE_DTYPES, shape=(n_pad, k // 64, 2), device=x.device)
    )


def mx_linear_cube_available(device=None) -> bool:
    if device is not None:
        return available_vector_cores(device, MxLinearCubeOp.kernel) >= 64
    return has_kernels(MxLinearCubeOp.kernel)


def try_mx_linear_cube(capture, x, xs, w, ws, n: int):
    """在静态图捕获期间优先路由至 32-AIC 零 Workspace MXFP8 投影核，不满足契约或缺核时返回 None。"""
    if capture is None or not isinstance(x, torch.Tensor) or x.device.type != "npu":
        return None
    if not _mx_linear_cube_valid(x, xs, w, ws, n) or not mx_linear_cube_available(x.device):
        return None
    import torch_npu

    if torch_npu.get_npu_format(w) != 29:
        return None
    return torch.ops.mk_ascendc.mx_linear_cube(x, xs, w, ws, int(n))
