"""DeepSeek-V4.1-Flash host bridge and zero-copy weight admission for SGLang."""

from __future__ import annotations

import logging
import os
from contextlib import nullcontext
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class Dsv41FlashRuntime:
    """Lightweight handle owned by Binding; SGLang's host model stays authoritative."""

    model: object
    draft: bool = False


class Dsv41FlashBridge:
    """ModelBridge implementation delegating graph capture/replay to Dsv41FlashGraphStrategy."""

    def __init__(self, *, draft: bool):
        self.draft = draft

    def graph_strategy(self, runner, npu_binding):
        from .graph_strategy import Dsv41FlashGraphStrategy

        return Dsv41FlashGraphStrategy(runner, npu_binding, draft=self.draft)

    def supports_batch_layout(self, batch, mode, *, steps, capture=False) -> bool:
        return batch is not None and getattr(batch, "batch_size", 0) > 0

    def can_use_short_context(
        self, batch, mode, *, steps, capture=False, seq_lens=None
    ) -> bool:
        return False

    def stage_capture_batch(self, batch, *, mode, steps, borrow_kv):
        return nullcontext(batch)

    def make_capture_recorder(self, runtime, batch, *, mode, variant, steps):
        return None

    def replay(self, unit, batch, *, mode, variant, steps, shape_key, copy_output):
        return unit.replay()


_SUPPORTED_MODEL_TYPES = frozenset({"deepseek_v41", "deepseek_v41_text"})
_TARGET_NUM_LAYERS = 40
_DRAFT_NUM_STAGES = 3
_HIDDEN_SIZE = 5120
_MOE_INTERMEDIATE_SIZE = 2304
_TARGET_NUM_EXPERTS = 384
_DRAFT_NUM_EXPERTS = 128
_HC_MULT = 4


def _cfg_get(cfg: object, name: str, default=None):
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        val = cfg.get(name)
        if val is not None:
            return val
        tc = cfg.get("text_config")
        return tc.get(name, default) if isinstance(tc, dict) else default
    val = getattr(cfg, name, None)
    if val is not None:
        return val
    tc = getattr(cfg, "text_config", None)
    if tc is not None:
        val = getattr(tc, name, None)
        if val is not None:
            return val
    return default


def _tensor_shape(obj: object) -> tuple[int, ...] | None:
    if obj is None:
        return None
    data = getattr(obj, "data", obj)
    shape = getattr(data, "shape", None)
    if shape is None:
        return None
    return tuple(int(dim) for dim in shape)


def _tensor_numel(obj: object) -> int | None:
    shape = _tensor_shape(obj)
    if shape is None:
        return None
    total = 1
    for dim in shape:
        total *= dim
    return total


def _validate_dsv41_model(model: object, *, draft: bool) -> list[str]:
    """Validate DeepSeek-V4.1-Flash checkpoint geometry and host module layout before admission."""
    reasons: list[str] = []
    base_model = getattr(model, "model", None)
    cfg = getattr(model, "config", None) or getattr(base_model, "config", None)
    if cfg is None:
        return ["missing model.config; cannot validate DeepSeek-V4.1-Flash geometry"]

    outer_mt = getattr(cfg, "model_type", None)
    text_cfg = getattr(cfg, "text_config", None)
    inner_mt = getattr(text_cfg, "model_type", None) if text_cfg is not None else None
    model_types = [mt for mt in (outer_mt, inner_mt) if mt is not None]
    if not model_types or not any(mt in _SUPPORTED_MODEL_TYPES for mt in model_types):
        reasons.append(
            f"unsupported model_type={model_types or None!r} "
            f"(expected one of {sorted(_SUPPORTED_MODEL_TYPES)})"
        )

    def _expect_int(name: str, expected: int, *, required: bool = True) -> None:
        val = _cfg_get(cfg, name)
        if val is None:
            if required:
                reasons.append(f"config missing {name} (expected {expected})")
        elif int(val) != expected:
            reasons.append(f"config {name}={val} != {expected}")

    _expect_int("hidden_size", _HIDDEN_SIZE, required=True)
    _expect_int("moe_intermediate_size", _MOE_INTERMEDIATE_SIZE, required=True)
    _expect_int("n_shared_experts", 1, required=False)
    _expect_int("num_attention_heads", 64, required=False)
    _expect_int("head_dim", 512, required=False)
    _expect_int("qk_rope_head_dim", 64, required=False)
    _expect_int("q_lora_rank", 1280, required=False)
    _expect_int("o_lora_rank", 1024, required=False)
    _expect_int("o_groups", 8, required=False)
    _expect_int("hc_mult", _HC_MULT, required=False)
    _expect_int("sliding_window", 128, required=False)

    qcfg = getattr(cfg, "quantization_config", None)
    if qcfg is not None:
        qmethod = _cfg_get(qcfg, "quant_method")
        if qmethod is not None and qmethod != "fp8":
            reasons.append(f"quantization_config.quant_method={qmethod!r} != 'fp8'")
        edtype = _cfg_get(qcfg, "expert_dtype")
        if edtype is not None and edtype != "fp4":
            reasons.append(f"quantization_config.expert_dtype={edtype!r} != 'fp4'")
        sfmt = _cfg_get(qcfg, "scale_fmt")
        if sfmt is not None and sfmt != "ue8m0":
            reasons.append(f"quantization_config.scale_fmt={sfmt!r} != 'ue8m0'")

    if not draft:
        _expect_int("num_hidden_layers", _TARGET_NUM_LAYERS, required=True)
        _expect_int("n_routed_experts", _TARGET_NUM_EXPERTS, required=True)
        _expect_int("num_experts_per_tok", 6, required=False)
        _expect_int("index_n_heads", 32, required=False)
        _expect_int("index_head_dim", 128, required=False)
        _expect_int("index_topk", 512, required=False)

        layers = getattr(base_model, "layers", None)
        if layers is None:
            reasons.append("target model missing model.layers")
        elif len(layers) != _TARGET_NUM_LAYERS:
            reasons.append(f"target layer count {len(layers)} != {_TARGET_NUM_LAYERS}")
        else:
            layer0 = layers[0]
            mlp = getattr(layer0, "mlp", None)
            gate = getattr(mlp, "gate", None)
            experts = getattr(mlp, "experts", None)
            shared = getattr(mlp, "shared_experts", None)
            sa = getattr(layer0, "self_attn", None)
            if gate is None or experts is None or shared is None:
                reasons.append("target layer 0 missing mlp.{gate,experts,shared_experts}")
            else:
                gate_shape = _tensor_shape(getattr(gate, "weight", None))
                if gate_shape != (_TARGET_NUM_EXPERTS, _HIDDEN_SIZE):
                    reasons.append(
                        f"target gate.weight shape {gate_shape} != {(_TARGET_NUM_EXPERTS, _HIDDEN_SIZE)}"
                    )
                bias_n = _tensor_numel(getattr(gate, "e_score_correction_bias", None))
                if bias_n is None or bias_n < _TARGET_NUM_EXPERTS:
                    reasons.append(
                        f"target gate.e_score_correction_bias numel {bias_n} < {_TARGET_NUM_EXPERTS}"
                    )
                for attr in ("w13_weight", "w2_weight", "w13_weight_scale_inv", "w2_weight_scale_inv"):
                    tensor = getattr(experts, attr, None)
                    if tensor is None:
                        reasons.append(f"target experts missing {attr}")
                w13_shape = _tensor_shape(getattr(experts, "w13_weight", None))
                if w13_shape is not None and (not w13_shape or w13_shape[0] != _TARGET_NUM_EXPERTS):
                    reasons.append(
                        f"target experts.w13_weight dim0 {w13_shape} != {_TARGET_NUM_EXPERTS}"
                    )
                for proj_name in ("gate_up_proj", "down_proj"):
                    proj = getattr(shared, proj_name, None)
                    if (
                        proj is None
                        or getattr(proj, "weight", None) is None
                        or getattr(proj, "weight_scale_inv", None) is None
                    ):
                        reasons.append(
                            f"target shared_experts.{proj_name} missing MXFP8 weight/scale_inv"
                        )
            for fn_attr in ("hc_ffn_fn", "hc_attn_fn"):
                fn_shape = _tensor_shape(getattr(layer0, fn_attr, None))
                if fn_shape != (24, _HC_MULT * _HIDDEN_SIZE):
                    reasons.append(
                        f"target layer 0 {fn_attr} shape {fn_shape} != {(24, _HC_MULT * _HIDDEN_SIZE)}"
                    )
            if (
                sa is None
                or getattr(sa, "q_norm", None) is None
                or getattr(sa, "kv_norm", None) is None
                or getattr(sa, "attn_sink", None) is None
            ):
                reasons.append("target layer 0 self_attn missing q_norm/kv_norm/attn_sink")
    else:
        _expect_int("dspark_n_routed_experts", _DRAFT_NUM_EXPERTS, required=False)
        _expect_int("dspark_num_experts_per_tok", 3, required=False)
        _expect_int("dspark_block_size", 5, required=False)
        _expect_int("num_nextn_predict_layers", _DRAFT_NUM_STAGES, required=False)
        gamma = getattr(model, "gamma", None)
        if gamma is not None and int(gamma) != 5:
            reasons.append(f"draft gamma={gamma} != 5")

        stages = getattr(model, "stages", None)
        if stages is None:
            reasons.append("draft model missing stages")
        elif len(stages) != _DRAFT_NUM_STAGES:
            reasons.append(f"draft stage count {len(stages)} != {_DRAFT_NUM_STAGES}")
        else:
            stage0 = stages[0]
            gate = getattr(getattr(stage0, "mlp", None), "gate", None)
            sa = getattr(stage0, "self_attn", None)
            if gate is None:
                reasons.append("draft stage 0 missing mlp.gate")
            else:
                gate_shape = _tensor_shape(getattr(gate, "weight", None))
                if gate_shape != (_DRAFT_NUM_EXPERTS, _HIDDEN_SIZE):
                    reasons.append(
                        f"draft gate.weight shape {gate_shape} != {(_DRAFT_NUM_EXPERTS, _HIDDEN_SIZE)}"
                    )
            for fn_attr in ("hc_ffn_fn", "hc_attn_fn"):
                fn_shape = _tensor_shape(getattr(stage0, fn_attr, None))
                if fn_shape != (24, _HC_MULT * _HIDDEN_SIZE):
                    reasons.append(
                        f"draft stage 0 {fn_attr} shape {fn_shape} != {(24, _HC_MULT * _HIDDEN_SIZE)}"
                    )
            if (
                sa is None
                or getattr(sa, "q_norm", None) is None
                or getattr(sa, "kv_norm", None) is None
                or getattr(sa, "attn_sink", None) is None
            ):
                reasons.append("draft stage 0 self_attn missing q_norm/kv_norm/attn_sink")

    return reasons


def accept(model, token_to_kv_pool, *, draft: bool = False, steps: int = 0):
    """Validate that the host model is DeepSeek-V4.1-Flash Target or DSpark Draft."""
    del steps
    reasons: list[str] = []
    cls_name = type(model).__name__
    expected = "DeepseekV4ForCausalLMDSpark" if draft else "DeepseekV4ForCausalLM"
    if cls_name != expected:
        reasons.append(f"model class {cls_name!r} != {expected!r}")
    else:
        reasons.extend(_validate_dsv41_model(model, draft=draft))
    if token_to_kv_pool is None:
        reasons.append("token_to_kv_pool is None")
    elif (
        getattr(token_to_kv_pool, "request_window", None) is not None
        or getattr(token_to_kv_pool, "swa_req_ring_size", None) is not None
    ):
        reasons.append(
            "bounded SWA replay (request_window) is unsupported by DeepSeek-V4.1-Flash PA kernels"
        )
    if os.environ.get("SGLANG_NPU_SHARE_DSPARK_GRAPH_POOL", "0") == "1":
        reasons.append("SGLANG_NPU_SHARE_DSPARK_GRAPH_POOL=1 reverses Target/Draft capture order")
    if reasons:
        return reasons, None
    return [], Dsv41FlashBridge(draft=draft)


def build_runtime(model, *, draft: bool = False):
    """Construct runtime without mutating any host weight storage."""
    return Dsv41FlashRuntime(model=model, draft=draft)
