"""GLM-5.3-Flash MXFP8 projections, local experts and native MoE capture."""

from functools import cache
from typing import NamedTuple

import torch

from sgl_npu_mega.layers.quant_linear import mxfp8_projection

from .glm53_flash_bridge import ModelArgsGLM5_3Flash
from .glm53_flash_cache import cast_tensor
from .glm53_flash_ops import MAX_SERVING_BATCH_SIZE, MAX_VERIFY_TOKENS, mx_linear, native_mx_linear_weights


def native_mxfp8_expert_weights(
    experts,
    tp_size: int,
    *,
    hidden_size: int,
    moe_intermediate_size: int,
    num_experts: int,
):
    """Validate and return post-load MXFP8 routed expert E4M3 weights and paired E8M0 scales."""
    if tp_size not in (1, 2, 4, 8):
        raise ValueError("Native MXFP8 experts require TP1, TP2, TP4 or TP8")
    inner = moe_intermediate_size // tp_size
    tensors = []
    device = experts.w13_weight.device
    for prefix, k, n in (("w13", hidden_size, 2 * inner), ("w2", inner, hidden_size)):
        weight = getattr(experts, f"{prefix}_weight")
        scale = getattr(experts, f"{prefix}_weight_scale")
        if (
            weight.shape != (num_experts, k, n) or weight.dtype != torch.float8_e4m3fn
            or scale.shape != (num_experts, k // 64, n, 2)
            or scale.dtype not in (torch.uint8, getattr(torch, "float8_e8m0fnu", None))
            or weight.device != device or scale.device != device
            or weight.stride(1) != 1 or scale.stride(1) != 2 or scale.stride(3) != 1
        ):
            raise ValueError("Native MXFP8 MoE requires E4M3 transpose views and paired E8M0 scales")
        tensors.extend((weight, scale))
    return tuple(tensors)


def extract_glm53_flash_mx_mlp_weights(mlp):
    gate_up, down = getattr(mlp, "gate_up_proj", None), getattr(mlp, "down_proj", None)
    if getattr(mlp, "swiglu_limit", None) != 10.0 or gate_up is None or down is None or getattr(gate_up, "bias", None) is not None or getattr(down, "bias", None) is not None:
        return None
    try:
        w_gu, s_gu = native_mx_linear_weights(gate_up)
        w_down, s_down = native_mx_linear_weights(down)
    except (AttributeError, ValueError):
        return None
    if w_gu.device != w_down.device or w_gu.shape[1] % 128 != 0 or w_down.shape[0] * 2 != w_gu.shape[1]:
        return None
    return (gate_up, down, gate_up.weight, gate_up.weight_scale_inv, down.weight, down.weight_scale_inv, w_gu, s_gu, w_down, s_down)


def forward_glm53_flash_fused_mx_mlp(capture, mlp, hidden, *, extracted=None, pre_quant=None):
    from sgl_npu_mega.operators.native.swiglu_mx_quant import record_swiglu_mx_quant, supports_swiglu_mx_quant

    extracted = extract_glm53_flash_mx_mlp_weights(mlp) if extracted is None else extracted
    if extracted is None:
        return None
    *_, w_gu, s_gu, w_dn, s_dn = extracted
    if (
        not isinstance(hidden, torch.Tensor) or hidden.device.type != "npu" or hidden.device != w_gu.device
        or hidden.dtype != torch.bfloat16 or hidden.ndim != 2 or not 1 <= hidden.shape[0] <= MAX_VERIFY_TOKENS
        or hidden.shape[1] != w_gu.shape[0] or not hidden.is_contiguous()
        or (pre_quant is None and not supports_swiglu_mx_quant())
    ):
        return None
    if pre_quant is not None:
        x_q, x_s = pre_quant
        if x_q.device != w_gu.device or x_s.device != w_gu.device or x_q.dtype != torch.float8_e4m3fn or x_q.shape != hidden.shape or x_s.shape != (hidden.shape[0], hidden.shape[1] // 64, 2):
            return None
        gate_up = mxfp8_projection(x_q, w_gu, x_s, s_gu, torch.bfloat16)
    else:
        gate_up = mx_linear(hidden, w_gu, s_gu)
    act_q, act_s = record_swiglu_mx_quant(capture, gate_up, clamp_limit=float(mlp.swiglu_limit))
    return mxfp8_projection(act_q, w_dn, act_s, s_dn, torch.bfloat16)


def _unquantized_gate(gate):
    if any(getattr(gate, name, None) is not None for name in ("weight_scale", "weight_scale_inv", "input_scale", "scale")):
        return False
    method = getattr(gate, "quant_method", None)
    if method is None:
        return True
    try:
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
    except ImportError:
        return False
    return type(method) is UnquantizedLinearMethod


def _router_logits(gate, hidden, num_experts, *, bf16_output: bool = False):
    # Draft and large-batch Verify (rows>=96, i.e. BS>=16) match Native BF16 linear + FP32 cast
    # to eliminate 42-layer routing drift and run faster at rows=96; BS=1/8 Verify keeps direct FP32 output to avoid extra Cast overhead and jitter.
    weight = getattr(gate, "weight", None)
    if (
        hidden.device.type == "npu" and hidden.ndim == 2 and getattr(gate, "bias", None) is None
        and isinstance(weight, torch.Tensor) and weight.ndim == 2 and weight.is_contiguous()
        and weight.device == hidden.device and weight.dtype == hidden.dtype == torch.bfloat16
        and weight.shape == (num_experts, hidden.shape[-1]) and _unquantized_gate(gate)
    ):
        if bf16_output:
            return cast_tensor(torch.nn.functional.linear(hidden, weight), torch.float32)
        if hasattr(torch.ops.aten.mm, "dtype"):
            return torch.ops.aten.mm.dtype(hidden, weight.t(), out_dtype=torch.float32)
    return cast_tensor(gate(hidden, None), torch.float32)


def _finalize_routed_experts(routed, weights, inverse, ids, shared, scale):
    # Native Ascend standard dispatch rounds routing weights to BF16 before weighted combine, then rounds scaling and shared-branch addition separately.
    routed_out = torch.ops.npu.npu_moe_finalize_routing(
        routed.contiguous(), skip1=None, skip2=None, bias=None,
        scales=cast_tensor(weights, routed.dtype).contiguous(),
        expanded_src_to_dst_row=inverse, export_for_source_row=ids, drop_pad_mode=2,
    )
    return routed_out * float(scale) + shared.contiguous()


def _grouped_projections(core, quant_info, expanded, scale, groups, group_list_type, *, sgq=False, expert_capture=None):
    # Run W13 -> ClippedSwiGLU(+MX) -> W2 via validated MXFP8 expert kernels, supporting both sparse pair tables (2) and count tables (1).
    # Fuse all 3 stages into the zero-barrier single MIX kernel on measured net-win windows:
    #   - sparse Verify (group_list_type==2, 32 <= routes <= 64: BS=1 MTP=3/5/7)
    #   - dense high-load Verify (group_list_type==1, 256 < routes <= 1024: BS=8/16)
    # Very small sparse batches (routes<=24) and BS=4 dense (routes<=256) remain on 3-op to prevent regression.
    routes = expanded.size(0)
    use_fused_mlp = (
        expert_capture is not None
        and ((group_list_type == 2 and 32 <= routes <= 64)
             or (group_list_type == 1 and 256 < routes <= 1024))
    )
    if use_fused_mlp:
        from sgl_npu_mega.operators.ascendc.mx_ops import try_grouped_mlp

        fused = try_grouped_mlp(
            expert_capture, expanded, scale,
            quant_info.w13_weight, quant_info.w13_weight_scale,
            quant_info.w2_weight, quant_info.w2_weight_scale, groups,
        )
        if fused is not None:
            return fused
    layer = core.config.layer
    gate_up = layer.w13_kernel.apply(
        quant_info, expanded, groups, pertoken_scale=scale, output_dtype=torch.bfloat16,
        weight_prefix="w13", group_list_type=group_list_type,
    )
    activation = None
    if sgq:
        from sgl_npu_mega.operators.ascendc.mx_ops import try_clipped_swiglu_mx

        activation = try_clipped_swiglu_mx(gate_up, capture=expert_capture)
    if activation is None:
        counts = groups if group_list_type == 1 else _activation_rows(expanded.device, expanded.size(0))
        activation = core.activation._apply_activation(gate_up, group_list=counts, group_list_type=1)
    hidden, scale = activation
    return layer.w2_kernel.apply(
        quant_info, hidden, groups, pertoken_scale=scale, output_dtype=torch.bfloat16,
        weight_prefix="w2", group_list_type=group_list_type,
    )


def _sparse_method_types():
    from sglang.srt.hardware_backend.npu.moe.activation import NPUSwigluMxfp8Quant
    from sglang.srt.hardware_backend.npu.quantization.moe_methods import NPUMXFP8MoEMethod

    return NPUSwigluMxfp8Quant, NPUMXFP8MoEMethod


def _sparse_core_supported(core):
    activation_type, method_type = _sparse_method_types()
    layer = getattr(getattr(core, "config", None), "layer", None)
    activation = getattr(core, "activation", None)
    return (type(activation) is activation_type and activation._limit == 10.0
            and type(getattr(layer, "w13_kernel", None)) is method_type
            and type(getattr(layer, "w2_kernel", None)) is method_type)


def _can_fuse_routing(core, hidden):
    from .glm53_flash_ops import sparse_groups_enabled

    return (hidden.ndim == 2 and hidden.shape[1] == 4096
            and sparse_groups_enabled(hidden.size(0)) and _sparse_core_supported(core))


@cache
def _cached_activation_rows(device, routes):
    # The fixed-row adapter passes a null pointer; the native MX activation fallback sums counts only, and invalid routes still occupy a row.
    # Build one read-only constant per (device, routes) without adding replay nodes or per-layer count writebacks.
    with torch._C._DisableTorchDispatch():
        return torch.tensor([routes] + [0] * 287, device=device, dtype=torch.int64)


def _activation_rows(device, routes):
    from .glm53_flash_session import record_captured_constant

    tensor = _cached_activation_rows(device, routes)
    record_captured_constant(tensor)
    return tensor


def clear_activation_rows_cache() -> None:
    """Clear the module-level activation-row constant device tensor cache during backend cleanup."""
    _cached_activation_rows.cache_clear()


class DeferredMoeFinalize(NamedTuple):
    """Verify/Draft 稀疏 MoE 延迟 Finalize 载荷，供下游融合 P2P 核在 UB 内直接完成加权归约。"""

    routed: torch.Tensor
    shared: torch.Tensor
    topk_weights: torch.Tensor
    inverse: torch.Tensor
    topk_ids: torch.Tensor

    def finalize(self) -> torch.Tensor:
        return torch.ops.npu.npu_moe_finalize_routing(
            self.routed, skip1=self.shared, skip2=None, bias=None,
            scales=self.topk_weights, expanded_src_to_dst_row=self.inverse,
            export_for_source_row=self.topk_ids, drop_pad_mode=2,
        )


class Glm53FlashLocalMoE:
    """Execute local expert compute over read-only borrowed host MoE weights; outer Decoder handles TP reduction."""

    def __init__(self, moe, *, max_rows=MAX_SERVING_BATCH_SIZE):
        weights = self.validate_weights(moe)
        self.moe, self.max_rows, self.device = moe, max_rows, weights[0].device
        raw_bias = getattr(getattr(getattr(moe, "topk", None), "topk_config", None), "correction_bias", None)
        self._correction_bias_fp32 = (
            (raw_bias.detach() if raw_bias.dtype == torch.float32 else raw_bias.detach().to(torch.float32).contiguous())
            if isinstance(raw_bias, torch.Tensor) else None
        )
        self.borrowed = (*moe.parameters(), *moe.buffers(), *((self._correction_bias_fp32,) if self._correction_bias_fp32 is not None else ()))
        self._shared_mx_weights = extract_glm53_flash_mx_mlp_weights(moe.shared_experts)

    @staticmethod
    def validate_weights(moe):
        from sglang.srt.layers.moe import get_moe_a2a_backend

        if (
            not get_moe_a2a_backend().is_none() or moe.reduce_results or moe.tp_size not in (1, 2, 4, 8)
            or moe.shared_experts is None or (moe.tp_size > 1 and moe._shared_expert_tp1)
            or moe._fuse_shared_experts_inside_sbo or moe.num_fused_shared_experts != 0 or getattr(moe, "is_hash", False)
        ):
            raise ValueError("GLM-5.3-Flash requires local routed and TP-sharded shared experts")
        cfg = ModelArgsGLM5_3Flash
        return native_mxfp8_expert_weights(
            moe.experts, moe.tp_size, hidden_size=cfg.hidden_size,
            moe_intermediate_size=cfg.moe_intermediate_size, num_experts=cfg.n_routed_experts,
        )

    @property
    def supports_shared_mx(self):
        return self._shared_mx_weights is not None and self.moe.tp_size == 8

    @staticmethod
    def _dual_inputs(rms_quant):
        # After direct-routing preflight passes, reuse both quantized pairs produced by the fused RMS+dual-quant kernel.
        return (None, None) if rms_quant is None else (rms_quant[:2], rms_quant[2:])

    def _forward_shared(self, capture, hidden, pre_quant=None):
        if capture is not None and hidden.device.type == "npu":
            if (fused := forward_glm53_flash_fused_mx_mlp(capture, self.moe.shared_experts, hidden, extracted=self._shared_mx_weights, pre_quant=pre_quant)) is not None:
                return fused
        return self.moe._forward_shared_experts(hidden)

    def _forward_fused_finalize(self, hidden, *, capture, allow_direct=True, allow_sparse=False, draft=False,
                                rms_quant=None, small_ops=False, defer_finalize=False, allow_fused_mlp=False, after_topk=None):
        """Fold routed_scaling_factor into MoeGatingTopK and fuse shared_experts via MoeFinalizeRoutingV2 skip1."""
        moe = self.moe
        scale, gate, topk, experts = (getattr(moe, n, None) for n in ("routed_scaling_factor", "gate", "topk", "experts"))
        topk_cfg = getattr(topk, "topk_config", None)
        if (
            isinstance(scale, bool) or not isinstance(scale, (int, float)) or gate is None or topk_cfg is None or experts is None
            or getattr(topk_cfg, "scoring_func", None) != "sigmoid" or getattr(topk_cfg, "top_k", None) != 8
            or getattr(topk_cfg, "num_shared_topk_slots", 0) != 0 or getattr(experts, "expert_location_dispatch_info", None) is not None
            or getattr(experts, "_dwdp_bound", False) or getattr(experts, "moe_ep_size", 1) != 1
        ):
            return None
        from bladert.graph.capture import UnsupportedNativeCapture
        from sglang.srt.hardware_backend.npu.moe import standard_dispatch as ascend_dispatch
        from sglang.srt.layers.moe.moe_runner.ascend import AscendQuantInfo
        from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatcher
        from sglang.srt.layers.moe.topk import routing_simulation_enabled

        if routing_simulation_enabled() or type(getattr(experts, "dispatcher", None)) is not StandardDispatcher:
            return None
        runner = getattr(getattr(experts, "quant_method", None), "runner", None)
        runner_core = getattr(runner, "runner_core", None)
        if runner is None or runner_core is None or getattr(runner, "lora_enabled", False) or not getattr(runner, "runner_backend", None) or not runner.runner_backend.is_ascend():
            return None
        quant_mode, tp_all_gather, group_list_type = ascend_dispatch.get_routing(experts)
        bias = topk_cfg.correction_bias
        num_experts = experts.moe_runner_config.num_experts
        if tp_all_gather or bias is None or quant_mode != 3 or group_list_type != 1 or num_experts != ModelArgsGLM5_3Flash.n_routed_experts:
            return None
        bias = self._correction_bias_fp32 if (self._correction_bias_fp32 is not None and self._correction_bias_fp32.device == bias.device) else cast_tensor(bias, torch.float32)
        shared = shared_quant = routed_quant = None
        use_dual = (
            allow_direct and rms_quant is not None and self.supports_shared_mx
            and hidden.ndim == 2 and 1 <= hidden.shape[0] <= 128 and hidden.shape[1] == 4096
        )
        router_logits = _router_logits(gate, hidden, num_experts, bf16_output=draft or hidden.shape[0] >= 96)
        if use_dual and not draft and hidden.shape[0] > 64:
            shared_quant, routed_quant = self._dual_inputs(rms_quant)
            shared = self._forward_shared(capture, hidden, pre_quant=shared_quant)
        use_grouped = bool(topk_cfg.use_grouped_topk)
        topk_weights, topk_ids, _ = torch.ops.npu.npu_moe_gating_top_k(
            router_logits, topk_cfg.top_k, bias=bias,
            k_group=topk_cfg.topk_group if use_grouped else 1, group_count=topk_cfg.num_expert_group if use_grouped else 1,
            group_select_mode=1 if use_grouped else 0, renorm=0, norm_type=1, out_flag=False,
            routed_scaling_factor=1.0 if draft else float(scale), eps=1e-20,
        )
        if after_topk is not None:
            after_topk()
        if use_dual and 1 <= hidden.shape[0] <= 64:
            shared_quant, routed_quant = self._dual_inputs(rms_quant)
            shared = self._forward_shared(capture, hidden, pre_quant=shared_quant)
        from sgl_npu_mega.operators.ascendc.moe_init_routing import SHARE_ROWS_KERNEL_MAX_ROUTES, try_direct_route

        options = {"pre_quant": (lambda q=routed_quant: q)} if routed_quant is not None else {}
        if allow_sparse and moe.tp_size == 8 and _can_fuse_routing(runner_core, hidden):
            options["sparse_groups"] = True
        direct = (
            try_direct_route(hidden, topk_ids, num_experts, capture, share_rows=True, max_routes=SHARE_ROWS_KERNEL_MAX_ROUTES, **options)
            if (allow_direct and 0 < topk_ids.numel() <= 1024 and topk_ids.shape == (hidden.shape[0], 8)) else None
        )
        if direct is None:
            raise UnsupportedNativeCapture("GLM-5.3-Flash static MoE requires fused direct routing kernel")
        expanded, inverse, groups, expanded_scale = direct
        pairs = groups if (options.get("sparse_groups") and groups.shape == (288, 2)) else None
        if shared is None:
            shared = self._forward_shared(capture, hidden, pre_quant=shared_quant)
        quant_info = AscendQuantInfo(
            w13_weight=experts.w13_weight, w2_weight=experts.w2_weight,
            w13_weight_scale=experts.w13_weight_scale, w2_weight_scale=experts.w2_weight_scale,
            **{k: getattr(experts, k, None) for k in ("w13_weight_offset", "w2_weight_offset", "w13_scale_bias", "w2_scale_bias", "w2_weight_bias")},
        )
        use_expert_cap = (not draft) or allow_fused_mlp
        if pairs is not None:
            routed_hidden = _grouped_projections(
                runner_core, quant_info, expanded, expanded_scale, pairs, 2, sgq=small_ops or not draft,
                expert_capture=capture if use_expert_cap and 8 <= expanded.size(0) <= 64 else None,
            )
        elif moe.tp_size == 8 and _sparse_core_supported(runner_core):
            routes = expanded.size(0)
            if 512 < routes <= 1024:
                routed_hidden = _grouped_projections(
                    runner_core, quant_info, expanded, expanded_scale, groups, 1,
                    expert_capture=capture if use_expert_cap else None,
                )
            else:
                routed_hidden = _grouped_projections(
                    runner_core, quant_info, expanded, expanded_scale, groups, 1, sgq=True,
                    expert_capture=capture if use_expert_cap and 64 < routes <= 512 else None,
                )
        else:
            raise UnsupportedNativeCapture("GLM-5.3-Flash static MoE requires TP8 Ascend MXFP8 expert kernels")
        if defer_finalize:
            return DeferredMoeFinalize(
                routed_hidden.contiguous(), shared.contiguous(), topk_weights.contiguous(), inverse.contiguous(), topk_ids,
            )
        if draft:
            return _finalize_routed_experts(
                routed_hidden, topk_weights, inverse, topk_ids, shared, scale,
            )
        return torch.ops.npu.npu_moe_finalize_routing(
            routed_hidden.contiguous(), skip1=shared.contiguous(), skip2=None, bias=None,
            scales=topk_weights.contiguous(), expanded_src_to_dst_row=inverse,
            export_for_source_row=topk_ids, drop_pad_mode=2,
        )

    def __call__(self, hidden, *, allow_direct=True, allow_sparse=False, draft=False,
                 rms_quant=None, small_ops=False, defer_finalize=False, allow_fused_mlp=False, after_topk=None):
        if hidden.ndim != 2 or not 1 <= hidden.shape[0] <= self.max_rows or hidden.shape[1] != ModelArgsGLM5_3Flash.hidden_size or hidden.dtype != torch.bfloat16 or hidden.device != self.device:
            raise ValueError("GLM-5.3-Flash local MoE received an incompatible BF16 token batch")
        try:
            from bladert.graph.capture import current_capture
            capture = current_capture()
        except ImportError:
            capture = None
        if capture is not None and hidden.device.type == "npu":
            if (fused := self._forward_fused_finalize(
                hidden, capture=capture, allow_direct=allow_direct, allow_sparse=allow_sparse, draft=draft,
                rms_quant=rms_quant, small_ops=small_ops, defer_finalize=defer_finalize, allow_fused_mlp=allow_fused_mlp,
                after_topk=after_topk,
            )) is not None:
                return fused
            from bladert.graph.capture import UnsupportedNativeCapture

            raise UnsupportedNativeCapture("GLM-5.3-Flash static MoE capture requires fused Ascend finalize path")
        return self.moe.experts(hidden, self.moe.gate_and_topk(hidden, None, None, False)) * self.moe.routed_scaling_factor + self._forward_shared(capture, hidden)


def dense_rms_mx_quant_core_num(rows: int, device=None, *, vector_cores: int | None = None) -> int | None:
    """Derive balanced core count satisfying mTailCores==0 from the device's actual VectorCore count."""
    if rows <= 0:
        return None
    cores = vector_cores
    if cores is None:
        from sgl_npu_mega.operators._device import safe_vector_core_count

        dev_index = device if isinstance(device, int) else getattr(device, "index", None)
        cores = safe_vector_core_count(dev_index, default=0)
    if cores <= 0:
        return None
    if rows <= cores:
        return rows
    if rows % cores == 0:
        return cores
    # Generalized even core split: pick the largest usable core count with mTailCores==0 and at most 8 rows/core across arbitrary core counts and divisible batches.
    return next((rows // r for r in range(2, 9) if rows % r == 0 and rows // r <= cores), None)


def glm53_flash_verify_moe_ops(rows, *, device=None, vector_cores: int | None = None):
    from sgl_npu_mega.operators.native.clipped_swiglu import LazyClippedSwiglu
    from sgl_npu_mega.operators.native.matmul_v3 import MatMulV3

    from .glm53_flash_ops import (
        Glm53FlashMoeGatingTopK,
        Glm53FlashRoute,
        Glm53FlashRouterMatMul,
        Glm53FlashVerifyMatMul,
        glm53_flash_shared_capture_ops,
    )

    linear = [*Glm53FlashRouterMatMul, Glm53FlashVerifyMatMul, *MatMulV3[1:]]
    ops = {
        **glm53_flash_shared_capture_ops(rows),
        "npu::npu_clipped_swiglu": LazyClippedSwiglu(max_gate_up=24576),
        "npu::npu_moe_init_routing_v2": Glm53FlashRoute,
        "npu::npu_moe_gating_top_k": Glm53FlashMoeGatingTopK,
        **{n: linear.copy() for n in ("aten::linear", "aten::matmul", "aten::mm", "aten::mm.dtype")},
    }
    if (core_num := dense_rms_mx_quant_core_num(rows, device=device, vector_cores=vector_cores)) is not None:
        from sgl_npu_mega.operators.native.rms_norm_dynamic_mx_quant import RmsNormDynamicMxQuant

        ops["npu::npu_rms_norm_dynamic_mx_quant"] = RmsNormDynamicMxQuant.derive(core_num=core_num)
    return ops
