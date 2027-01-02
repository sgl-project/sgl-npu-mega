"""``moe_init_routing`` — AscendC expert routing for small static A5 captures.

The kernel ranks every route (token, top-k slot) by expert id, scatters the
already MX-quantized activation and E8M0 scale rows, and emits the token-major
inverse map plus per-expert token counts. ``try_direct_route`` is the capture
entry point: it narrows the operator to the small-batch window where direct
ranking beats the generic SDK routing, and falls back otherwise. When the
window is hit but the payload is missing, it warns once and falls back — the
service keeps running, but the fallback must not be invisible.
"""

from __future__ import annotations

import logging

import torch
from torch import Tensor

from bladert.graph.ops import AscendCOp, CaptureResult, KernelType, OpType, register

from sgl_npu_mega.operators.ascendc._payload import ASCENDC_OPS, has_kernels

logger = logging.getLogger(__name__)

_ROUTING = OpType.register("MOE_INIT_ROUTING")

# Keep the default direct-route ceiling at 128 to preserve existing small-batch behavior;
# the shared-row path defaults to 512 and callers may opt in up to the 1024 kernel ceiling.
DIRECT_ROUTE_MAX_ROUTES = 128
SHARE_ROWS_MAX_ROUTES = 512
SHARE_ROWS_KERNEL_MAX_ROUTES = 1024
_DIRECT_ROUTE_GROUP = 4
_DIRECT_ROUTE_DMA_ALIGN = 32
_SHARED_UB_BUDGET = 240 * 1024

#: One warning per process: the check runs on every MoE layer of every step.
_payload_warning_emitted = False


@register("mk_ascendc", op_type=_ROUTING, kernel_type=KernelType.AscendC_VEC)
class MoeInitRoutingOp(AscendCOp):
    """Expert-sort MX-quantized activations and emit routing metadata."""

    schema = (
        "moe_init_routing(Tensor x, Tensor scale, Tensor expert_ids, "
        "int num_experts, int blocks, int share_rows=0) -> (Tensor, Tensor, Tensor, Tensor)"
    )
    kernel = "moe_init_routing"

    def capture(
        self,
        x: Tensor,
        scale: Tensor,
        expert_ids: Tensor,
        num_experts: int,
        blocks: int,
        share_rows: int = 0,
    ) -> CaptureResult:
        """Allocate the expert-sorted activation, scale, inverse and count outputs."""
        routes = x.shape[0] * expert_ids.shape[1]
        expanded_x = torch.empty(
            (routes, x.shape[1]), dtype=x.dtype, device=x.device
        )
        expanded_scale = torch.empty(
            (routes, *scale.shape[1:]), dtype=scale.dtype, device=x.device
        )
        expanded_row_idx = torch.empty(
            (routes,), dtype=torch.int32, device=x.device
        )
        expert_counts = torch.empty(
            (num_experts,), dtype=torch.int64, device=x.device
        )
        return CaptureResult(
            inputs=[x, scale, expert_ids],
            outputs=[expanded_x, expanded_scale, expanded_row_idx, expert_counts],
            options={
                "attrs": {"num_experts": int(num_experts), "blocks": int(blocks), "share_rows": int(share_rows)}
            },
        )

    def eager(  # pylint: disable=unused-argument
        self,
        x: Tensor,
        scale: Tensor,
        expert_ids: Tensor,
        num_experts: int,
        blocks: int,
        share_rows: int = 0,
    ):
        """Reject eager calls; the model only records this op under capture."""
        raise NotImplementedError(
            "moe_init_routing is capture-only; "
            "eager MoE routing uses npu_moe_init_routing_v2"
        )


def _shared_ub_bytes(routes: int, experts: int, width: int) -> int:
    """Return per-core UB bytes for the shared-row SIMD routing kernel (mirrors register_moe_init_routing.cpp)."""
    keys_bytes = (4 * routes + 255) // 256 * 256
    simd_scratch_bytes = 768 + 64 * 256
    return keys_bytes + 4 * routes + simd_scratch_bytes + 8 * experts + 2 * (width + width // 32)


def _shared_simd_fits(rows: int, topk: int, experts: int, blocks: int) -> bool:
    """Verify per-core SIMD queries stay within 64 (kMoeSimdMaxQueries; inverse and route share the budget)."""
    eff_blocks = min(max(1, int(blocks)), 72)
    routes = rows * topk
    max_route_q = (routes + eff_blocks - 1) // eff_blocks
    exp_groups = experts // _DIRECT_ROUTE_GROUP
    max_count_q = ((exp_groups + eff_blocks - 1) // eff_blocks) * _DIRECT_ROUTE_GROUP
    return max_route_q + max_count_q <= 64


def _within_direct_window(
    hidden: Tensor,
    expert_ids: Tensor,
    experts: int,
    capture,
    *,
    share_rows: bool = False,
    max_routes: int = DIRECT_ROUTE_MAX_ROUTES,
) -> bool:
    """Whether the direct kernel covers this routing shape during capture."""
    if not bool(getattr(capture, "_release_intermediate_storage", False)):
        return False
    if hidden.device.type != "npu" or hidden.dtype != torch.bfloat16:
        return False
    if not hidden.is_contiguous() or hidden.ndim != 2:
        return False
    if (
        expert_ids.dtype != torch.int32
        or expert_ids.ndim != 2
        or not expert_ids.is_contiguous()
        or expert_ids.device != hidden.device
        or expert_ids.shape[0] != hidden.shape[0]
    ):
        return False
    rows, width = hidden.shape
    topk = expert_ids.shape[1]
    routes = rows * topk
    shared = share_rows and topk == _DIRECT_ROUTE_DMA_ALIGN // 4
    limit = min(int(max_routes), SHARE_ROWS_KERNEL_MAX_ROUTES if shared else DIRECT_ROUTE_MAX_ROUTES)
    if shared and (width <= 0 or _shared_ub_bytes(routes, experts, width) > _SHARED_UB_BUDGET):
        return False
    return (
        0 < routes <= limit
        and routes % (_DIRECT_ROUTE_DMA_ALIGN // 4) == 0
        and width % 1024 == 0
        and experts > 0
        and experts % _DIRECT_ROUTE_GROUP == 0
    )


def _vector_blocks(device) -> int:
    """Number of AIV lanes used as repeated tiles."""
    from sgl_npu_mega.operators._device import safe_vector_core_count  # pylint: disable=import-outside-toplevel

    return safe_vector_core_count(device, default=1)


def _warn_missing_payload() -> None:
    """Make an eligible-but-fallen-back direct route visible once per process."""
    global _payload_warning_emitted

    if _payload_warning_emitted:
        return
    _payload_warning_emitted = True
    logger.warning(
        "[sgl_npu_mega] AscendC direct routing was eligible but the operator payload is "
        "missing; using the generic SDK routing for the rest of this process. "
        "Install the platform wheel or rebuild with scripts/build.sh to get "
        "the direct path."
    )


def _routing_payload_ready() -> bool:
    """Check that the registered library and moe_init_routing device object are available."""
    if ASCENDC_OPS is None:
        return False
    return has_kernels(MoeInitRoutingOp.kernel)


def try_direct_route(
    hidden: Tensor,
    expert_ids: Tensor,
    experts: int,
    capture,
    *,
    share_rows: bool = False,
    max_routes: int = DIRECT_ROUTE_MAX_ROUTES,
    pre_quant=None,
    sparse_groups: bool = False,
) -> tuple[Tensor, ...] | None:
    """Return expanded activations, inverse map, expert counts/groups, and scales."""
    if not _within_direct_window(
        hidden, expert_ids, experts, capture, share_rows=share_rows, max_routes=max_routes
    ):
        return None

    if not _routing_payload_ready():
        _warn_missing_payload()
        return None

    import torch_npu  # pylint: disable=import-outside-toplevel

    blocks = _vector_blocks(hidden.device)
    rows, width = hidden.shape
    routes = rows * expert_ids.shape[1]
    effective_share_rows = share_rows and routes > DIRECT_ROUTE_MAX_ROUTES
    if effective_share_rows and not _shared_simd_fits(rows, expert_ids.shape[1], experts, blocks):
        return None
    # Defer graph recording until all direct-route gates pass so fallbacks leave no orphan quant nodes.
    prepared = pre_quant() if pre_quant is not None else None
    if prepared is not None:
        quant, scale = prepared
    else:
        try:
            quant, scale = torch_npu.npu_dynamic_mx_quant(
                hidden, dst_type=torch.float8_e4m3fn, scale_alg=1
            )
        except Exception as error:  # pylint: disable=broad-exception-caught
            from sgl_npu_mega.operators._device import is_fatal_device_error  # pylint: disable=import-outside-toplevel

            if is_fatal_device_error(error):
                raise
            msg = str(error).lower()
            if share_rows and not (isinstance(error, (AttributeError, NotImplementedError))
                    or (isinstance(error, RuntimeError) and any(tok in msg for tok in ("unsupported", "not implemented", "not supported")))):
                raise
            logger.warning("[sgl_npu_mega] AscendC direct routing quant unsupported (%s); falling back to SDK", error)
            return None
    # A successful quantization has already appended a node to the capture.
    # Propagate subsequent failures so SDK fallback cannot leave orphan nodes.
    # Route packed MX scale bytes in the [rows, width / 64, 2] layout required by grouped matmul.
    if scale.dtype != torch.uint8:
        scale = scale.view(torch.uint8)
    scale = scale.reshape(rows, width // 64, 2)
    if (sparse_groups and share_rows and experts == 288 and 1 <= rows <= 8 and width == 4096
            and scale.is_contiguous()):
        fused = try_sparse_route(quant, scale.view(rows, 128), expert_ids, capture=capture)
        if fused is not None:
            expanded, expanded_scale, inverse, pairs = fused
            capture.retain_output(inverse)
            return (expanded, inverse, pairs, expanded_scale.view(-1, 64, 2))
    expanded, expanded_scale, inverse, counts = torch.ops.mk_ascendc.moe_init_routing(
        quant, scale, expert_ids, int(experts), blocks, int(effective_share_rows)
    )
    # FinalizeRouting consumes the inverse map later, after intermediate storage can be recycled.
    capture.retain_output(inverse)
    return expanded, inverse, counts, expanded_scale.view(torch.float8_e8m0fnu)


def _sparse_compatible(x, scale, expert_ids, max_blocks=64):
    from sgl_npu_mega.operators._device import is_contig_tensor

    if not (is_contig_tensor(x, torch.float8_e4m3fn, ndim=2) and 1 <= x.size(0) <= 8 and x.size(1) == 4096):
        return False
    rows = x.size(0)
    return (is_contig_tensor(scale, (torch.uint8, torch.float8_e8m0fnu), shape=(rows, 128), device=x.device)
            and is_contig_tensor(expert_ids, torch.int32, shape=(rows, 8), device=x.device)
            and type(max_blocks) is int and rows + 1 <= max_blocks <= 64)


@register("mk_ascendc", op_type=OpType.register("MOE_INIT_ROUTING_SPARSE"), kernel_type=KernelType.AscendC_VEC)
class MoeInitRoutingSparse(AscendCOp):
    """Small-batch fused sparse expert routing and group metadata kernel (1..8 tokens / 8..64 routes)."""

    kernel = "moe_init_routing_sparse"
    schema = kernel + "(Tensor x, Tensor scale, Tensor expert_ids, int max_blocks=64) -> (Tensor, Tensor, Tensor, Tensor)"

    def capture(self, x, scale, expert_ids, max_blocks=64):
        if not _sparse_compatible(x, scale, expert_ids, max_blocks):
            raise ValueError("moe_init_routing_sparse requires contiguous [1..8, 4096] FP8 input, 128 scales/row, 8 INT32 expert IDs, and max_blocks in [tokens+1, 64]")
        routes = expert_ids.numel()
        outputs = [x.new_empty((routes, 4096)), x.new_empty((routes, 128), dtype=torch.float8_e8m0fnu),
                   expert_ids.new_empty((routes,)), expert_ids.new_empty((288, 2), dtype=torch.int64)]
        return CaptureResult(inputs=[x, scale, expert_ids], outputs=outputs,
                             options={"attrs": {"max_blocks": max_blocks}})

    def eager(self, *args, **kwargs):
        raise NotImplementedError("moe_init_routing_sparse is capture-only")


def try_sparse_route(x, scale, expert_ids, *, capture=None):
    from sgl_npu_mega.operators._device import available_vector_cores, in_native_capture

    if not in_native_capture(capture):
        return None
    kernel = MoeInitRoutingSparse.kernel
    if not _sparse_compatible(x, scale, expert_ids):
        return None
    cores = available_vector_cores(x.device, kernel)
    if cores < x.size(0) + 1:
        return None
    return getattr(torch.ops.mk_ascendc, kernel)(x, scale, expert_ids, min(cores, 64))
