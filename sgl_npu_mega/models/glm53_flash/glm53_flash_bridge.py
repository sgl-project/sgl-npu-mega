"""GLM-5.3-Flash checkpoint constraints, runtime bindings and SGLang admission."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import cache, partial
from pathlib import Path
from typing import List, Optional

import torch
from torch.nn import functional as F

from .glm53_flash_cache import valid_padding, validate_kv, validate_target_pool
from .glm53_flash_ops import MAX_SERVING_BATCH_SIZE

logger = logging.getLogger(__name__)

_NATIVE_FIELDS = (
    "num_hidden_layers", "hidden_size", "vocab_size", "n_routed_experts",
    "n_shared_experts", "num_experts_per_tok", "first_k_dense_replace",
    "moe_intermediate_size", "intermediate_size", "rms_norm_eps", "swiglu_limit",
    "num_attention_heads", "q_lora_rank", "kv_lora_rank", "qk_nope_head_dim",
    "qk_rope_head_dim", "v_head_dim", "mhc", "hc_mult", "hc_sinkhorn_iters",
    "hc_eps", "routed_scaling_factor", "scoring_func", "norm_topk_prob",
    "index_head_dim", "index_n_heads", "index_topk", "index_kpool",
    "index_kpool_compress",
)


class ModelArgsGLM5_3Flash:
    """Core GLM-5.3-Flash text-backbone architecture hyperparameters (matching config.json ``text_config``)."""

    num_hidden_layers: int = 45
    hidden_size: int = 4096
    vocab_size: int = 154880
    n_routed_experts: int = 288
    n_shared_experts: int = 1
    num_experts_per_tok: int = 8
    first_k_dense_replace: int = 3
    moe_intermediate_size: int = 2048
    intermediate_size: int = 12288
    rms_norm_eps: float = 1e-05
    swiglu_limit: float = 10.0
    num_attention_heads: int = 64
    q_lora_rank: int = 1536
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 256
    qk_rope_head_dim: int = 0
    v_head_dim: int = 256
    mhc: bool = True
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-06
    routed_scaling_factor: float = 2.5
    scoring_func: str = "sigmoid"
    norm_topk_prob: bool = True
    index_head_dim: int = 128
    index_n_heads: int = 32
    index_topk: int = 2048
    index_kpool: int = 4
    index_kpool_compress: bool = True
    linear_num_heads: int = 64
    linear_head_dim: int = 128
    linear_conv_kernel_size: int = 4

    def __init__(self, *, num_hidden_layers: Optional[int] = None):
        if num_hidden_layers is not None:
            self.num_hidden_layers = num_hidden_layers
        n = self.num_hidden_layers
        self.layer_types: List[str] = [
            "deepseek_sparse_attention" if i % 4 == 3 else "linear_attention" for i in range(n)
        ]
        self.mlp_layer_types: List[str] = [
            "dense" if i < self.first_k_dense_replace else "sparse" for i in range(n)
        ]

    @property
    def linear_layer_ids(self) -> List[int]:
        return [i for i, t in enumerate(self.layer_types) if t == "linear_attention"]

    @property
    def full_attention_layer_ids(self) -> List[int]:
        return [i for i, t in enumerate(self.layer_types) if t != "linear_attention"]


def validate_native_config(native, mk):
    """Validate that the host model configuration strictly matches the GLM-5.3-Flash MK contract."""
    def equal(field, actual, expected):
        if actual != expected:
            raise ValueError(f"Native/MK configuration mismatch: {field}: {actual!r}, expected {expected!r}")

    for name in _NATIVE_FIELDS:
        equal(name, getattr(native, name, None), getattr(mk, name))
    for label, attr in (("KDA layer ids", "linear_layer_ids"), ("MLA layer ids", "full_attention_layer_ids")):
        equal(label, list(getattr(native, attr, ())), getattr(mk, attr))
    linear = getattr(native, "linear_attn_config", None) or {}
    for k, attr in (("num_heads", "linear_num_heads"), ("head_dim", "linear_head_dim"), ("short_conv_kernel_size", "linear_conv_kernel_size")):
        equal(f"linear_attn_config.{k}", linear.get(k), getattr(mk, attr))
    for name in ("layer_types", "mlp_layer_types"):
        if (value := getattr(native, name, None)) is not None:
            if name == "layer_types":
                value = ["deepseek_sparse_attention" if kind == "indexed_attention" else kind for kind in value]
            equal(name, list(value), getattr(mk, name))


def native_serving_config(native):
    depth = native.num_hidden_layers
    if not 4 <= depth <= 45:
        raise ValueError("shared GLM-5.3-Flash requires a 4- to 45-layer checkpoint")
    config = ModelArgsGLM5_3Flash(num_hidden_layers=depth)
    validate_native_config(native, config)
    for name in ("indexer_native_weight_rounding", "mxfp8_native_swiglu_rounding"):
        if not isinstance(getattr(native, name, False), bool):
            raise ValueError(f"{name} must be a boolean")
    return config


class ReplicatedEmbedding:
    """Borrow the full host table without a shard map or a TP reduction."""

    def __init__(self, embedding):
        weight = getattr(embedding, "weight", None)
        if (
            getattr(embedding, "tp_size", None) != 1 or not isinstance(weight, torch.Tensor)
            or weight.shape != (ModelArgsGLM5_3Flash.vocab_size, ModelArgsGLM5_3Flash.hidden_size)
            or weight.dtype != torch.bfloat16 or not weight.is_contiguous()
            or getattr(embedding, "output_dtype", None) not in (None, torch.bfloat16)
            or type(getattr(embedding, "quant_method", None)).__name__ != "UnquantizedEmbeddingMethod"
        ):
            raise ValueError("require a replicated unquantized BF16 embedding, set SGLANG_ENABLE_EMBED_REPLICATION=1")
        self.weight = weight.detach()

    @property
    def borrowed(self):
        return (self.weight,)

    def __call__(self, tokens):
        if tokens.ndim == 1:
            return F.embedding(tokens, self.weight)
        return F.embedding(tokens.reshape(-1), self.weight).reshape(*tokens.shape, self.weight.shape[-1])


def _validate_rmsnorm(norm, hidden_size: int, label: str) -> None:
    weight = getattr(norm, "weight", None)
    eps = getattr(norm, "variance_epsilon", None)
    if (
        not isinstance(weight, torch.Tensor) or tuple(weight.shape) != (hidden_size,)
        or weight.dtype != torch.bfloat16 or not isinstance(eps, (int, float))
    ):
        raise ValueError(f"incompatible RMSNorm at {label}")


def target_head_weight(model):
    weight = model.lm_head.weight
    if not isinstance(weight, torch.Tensor) or weight.ndim != 2 or weight.dtype != torch.bfloat16 or not weight.is_contiguous():
        raise ValueError("GLM-5.3-Flash MegaModel requires contiguous BF16 lm_head.weight")
    return weight.detach()


def validate_target_weights(model, config):
    """Check all layers without constructing the runtime or preparing fused copies."""
    if target_head_weight(model).shape[1] != config.hidden_size:
        raise ValueError("incompatible lm_head width")
    _validate_rmsnorm(getattr(model.model, "norm", None), config.hidden_size, "model.norm")
    layers = model.model.layers
    if len(layers) != config.num_hidden_layers:
        raise ValueError("incomplete target decoder")
    from .glm53_flash_model import Glm53FlashDenseMLP, Glm53FlashKDA, Glm53FlashMhc, Glm53FlashMLA
    from .glm53_flash_moe import Glm53FlashLocalMoE

    for i, layer in enumerate(layers):
        for attr in ("input_layernorm", "post_attention_layernorm"):
            _validate_rmsnorm(getattr(layer, attr, None), config.hidden_size, f"layer[{i}].{attr}")
        for st in ("attn", "ffn"):
            Glm53FlashMhc._extract_stage_weights(layer, st)
        if layer.is_linear_attn != (i in config.linear_layer_ids):
            raise ValueError(f"incompatible attention type at layer {i}")
        (Glm53FlashKDA if layer.is_linear_attn else Glm53FlashMLA).validate_weights(layer.self_attn, i)
        Glm53FlashLocalMoE.validate_weights(layer.mlp) if layer.is_layer_sparse else Glm53FlashDenseMLP(layer.mlp, layer_id=i)


class _FlashRuntime:
    """Keep host weight storages separate from runtime-owned fused weights."""

    def __init__(self, *, role: str, decode_mode: bool = False):
        self.role, self.decode_mode, self.mega_model = role, decode_mode, None

    def mark_host_owned_storages(self, pointers):
        self._host_owned_storages = frozenset(pointers)

    def bind_embedding(self, model):
        host = model.model.embed_tokens
        self.embedding = ReplicatedEmbedding(host)
        weight = self.embedding.weight
        if weight.data_ptr() != host.weight.data_ptr() or weight.untyped_storage().data_ptr() not in self._host_owned_storages:
            raise RuntimeError("GLM-5.3-Flash must borrow the host embedding")

    def build(self, model):
        from .glm53_flash_model import Glm53FlashMegaModel

        self.mega_model = Glm53FlashMegaModel.from_sglang_model(model, decode_mode=self.decode_mode)


def build_runtime(model, *, draft: bool, decode_mode: bool):
    from bladert.graph.native import load_native

    from sgl_npu_mega.paths import ensure_operator_home

    ensure_operator_home()
    load_native()
    runtime = _FlashRuntime(role="nextn" if draft else "target", decode_mode=decode_mode)
    runtime.mark_host_owned_storages(
        storage.data_ptr() for tensor in (*model.parameters(), *model.buffers())
        if (storage := tensor.untyped_storage()).nbytes()
    )
    runtime.bind_embedding(model)
    if not draft:
        runtime.build(model)
    return runtime


# Inclusive OneShot ceiling for Verify, including TP8 BS4 at width six.
_P2P_MAX_BYTES = 192 * 1024
_P2P_TWOSHOT_MAX_BYTES = 2 * 1024 * 1024


def _oneshot_limit(suffix_device):
    if suffix_device is None:
        return _P2P_MAX_BYTES
    from sgl_npu_mega.operators._device import _vector_core_count

    # The 128 KiB TP8 Draft suffix divides evenly across 64 fixed lanes.
    return 64 * 1024 if _vector_core_count(suffix_device) == 64 else _P2P_MAX_BYTES


def _flash_p2p_limits(suffix_device):
    from bladert.graph.compile.scheduling import SCHEDULING_MODE

    if SCHEDULING_MODE != "static":
        return 0, 0, False
    return _oneshot_limit(suffix_device), _P2P_TWOSHOT_MAX_BYTES, True


def flash_p2p_policy(suffix_device=None):
    """Apply GLM-5.3-Flash BF16 P2P OneShot/TwoShot payload ceilings during collective preflight."""
    from sgl_npu_mega.operators.collectives.provider import override_p2p_max_bytes

    oneshot, twoshot, _ = _flash_p2p_limits(suffix_device)
    return override_p2p_max_bytes(oneshot, p2p_twoshot_max_bytes=twoshot)


def use_flash_prepared_collectives(suffix_device=None):
    """Pin P2P Vector lanes and apply GLM-5.3-Flash P2P byte ceilings for graph capture."""
    from sgl_npu_mega.operators.collectives.provider import use_prepared_collectives

    oneshot, twoshot, fixed = _flash_p2p_limits(suffix_device)
    return use_prepared_collectives(p2p_fixed_lanes=fixed, p2p_max_bytes=oneshot, p2p_twoshot_max_bytes=twoshot)


def standard_cann_status(toolkit_path: str | None = None) -> dict[str, object]:
    """Collect standard CANN compatibility status for startup diagnostics and audit reports."""
    if toolkit_path is None:
        from sgl_npu_mega.operators.native.toolkit import active_toolkit_root

        toolkit_path = active_toolkit_root()
    root = Path(toolkit_path).expanduser() if toolkit_path else None
    if root is None or not root.is_dir():
        return dict.fromkeys(("cann_root", "standard_cann_only", "pki_flag_drain_required", "pki_flag_drain_status",
                              "clamped_gmm1_swiglu_supported", "clamped_swiglu_mx_quant_supported",
                              "fused_recurrent_kda_supported"))

    from sgl_npu_mega.operators.native.pool_key_indexer import pki_flag_drain_status
    from sgl_npu_mega.operators.native.swiglu_mx_quant import supports_swiglu_mx_quant
    from sgl_npu_mega.operators.native.toolkit import toolkit_op_supports

    from .glm53_flash_ops import _toolkit_supports_fused_recurrent_kda

    path = str(root)
    pki = pki_flag_drain_status(path)
    return {
        "cann_root": pki["cann_root"] or path,
        "standard_cann_only": pki["status"] == "clean",
        "pki_flag_drain_required": pki["required"],
        "pki_flag_drain_status": pki["status"],
        "clamped_gmm1_swiglu_supported": toolkit_op_supports(
            path, "GroupedMatmulSwigluQuantV2", cfg_glob="aic-ascend950-ops-info-transformer.json",
            attrs=("swiglu_mode", "clamp_limit", "glu_alpha", "glu_bias", "round_mode", "scale_alg", "dst_type_max"),
        ),
        "clamped_swiglu_mx_quant_supported": supports_swiglu_mx_quant(path),
        "fused_recurrent_kda_supported": _toolkit_supports_fused_recurrent_kda(path),
    }


def target_shape_ok(batch, steps: int) -> bool:
    """Return valid Target replay width: non-MTP Decode (steps=0) or Verify (steps+1)."""
    mode = batch.forward_mode
    numel, size = batch.input_ids.numel(), batch.batch_size
    if size < 1 or getattr(batch, "ragged_verify_layout", None) is not None:
        return False
    if mode.is_decode():
        return steps == 0 and batch.spec_info is None and numel == size
    return mode.is_target_verify() and steps > 0 and numel == size * (steps + 1)


def short_host_mirror(seq_lens):
    """Validate host mirror types only, rejecting device tensors and nested scalar tensors (supports batch size 1..MAX_SERVING_BATCH_SIZE)."""
    if type(seq_lens) is torch.Tensor:
        return (seq_lens.device.type == "cpu" and seq_lens.layout == torch.strided
                and seq_lens.dtype in (torch.int32, torch.int64)
                and seq_lens.ndim == 1 and 1 <= seq_lens.shape[0] <= MAX_SERVING_BATCH_SIZE)
    return (type(seq_lens) in (tuple, list) and 1 <= len(seq_lens) <= MAX_SERVING_BATCH_SIZE
            and all(type(v) is int for v in seq_lens))


@cache
def _lazy_mod(name: str):
    from importlib import import_module

    return import_module(f".{name}", __package__)


def _target_graph():
    return _lazy_mod("glm53_flash_target_graph")


def _mtp_runtime():
    return _lazy_mod("glm53_flash_mtp_runtime")


class _FlashBridge:
    model: object
    pool: object
    cann_status: dict | None

    def binding_layout(self, runtime):
        """Report exact borrowed views without reading tensor contents."""
        layout = lambda t: {
            "data_ptr": t.data_ptr(), "shape": list(t.shape), "stride": list(t.stride()),
            "dtype": str(t.dtype), "device": str(t.device), "storage_offset": t.storage_offset(),
        }
        mk = {"embed_tokens.weight": layout(runtime.embedding.weight)}
        if runtime.role == "target":
            weights = runtime.mega_model.borrowed_tensors
            layers = self.model.model.config.full_attention_layer_ids
            names = ("kv", "index", "tail_key", "tail_score", "index_scale", "hadamard")
            shared = {str(l): dict(zip(names, map(layout, bufs))) for l, bufs in zip(layers, validate_target_pool(self.pool, layers), strict=True)}
        elif isinstance(self, Glm53FlashNextNBridge):
            weights = self.projection.borrowed
            layer = self.model.model.decoder.self_attn.layer_id
            shared = {str(layer): {"kv": layout(validate_kv(self.pool, layer))}}
        else:
            raise ValueError("Draft binding audit requires a NextN bridge")
        mk.update({f"borrowed.{i}": layout(t) for i, t in enumerate(weights)})
        return {
            "role": runtime.role, "admitted": True, "host": {n: layout(t) for n, t in self.model.named_parameters()},
            "blockrt": mk, "shared_kv": shared,
            "cann_status": self.cann_status if self.cann_status is not None else standard_cann_status(),
        }

    def can_use_short_context(self, batch, mode, *, steps, capture=False, seq_lens=None):
        return False


@dataclass
class Glm53FlashTargetBridge(_FlashBridge):
    """Target bridge handle passed between ``open_role`` and ``build_runtime``."""

    supports_host_sampling = True
    skip_host_load_batch = False
    short_capture_first = False
    supports_padded_verify = True

    model: object
    decode_mode: bool
    width: int
    pool: object = field(default=None, repr=False)
    cann_status: dict | None = None

    def supports_batch_layout(self, batch, mode, *, steps, capture=False) -> bool:
        expected = "target_decode" if self.decode_mode else "target_verify"
        if mode != expected or steps + 1 != self.width or not target_shape_ok(batch, steps):
            return False
        out_cache_loc = getattr(batch, "out_cache_loc", None)
        if out_cache_loc is None:
            return False
        bs = getattr(batch, "batch_size", 0)
        rows = batch.input_ids.numel()
        if capture or self.decode_mode:
            return out_cache_loc.numel() == rows
        num_padding = getattr(batch, "num_padding", 0)
        live_tokens = (
            (rows // bs) * (bs - num_padding)
            if (type(num_padding) is int and 0 < num_padding < bs and rows % bs == 0)
            else rows
        )
        return out_cache_loc.numel() in (rows, live_tokens)

    def _short_verify_layout(self, batch, mode, steps, capture):
        if (self.decode_mode or mode != "target_verify"
                or not 1 <= steps <= 7 or self.width != steps + 1
                or not 1 <= batch.batch_size <= MAX_SERVING_BATCH_SIZE
                or not valid_padding(getattr(batch, "num_padding", 0), batch.batch_size)
                or getattr(batch, "max_seq_len_override", None) is not None
                or not target_shape_ok(batch, steps) or not batch.forward_mode.is_target_verify()):
            return False
        if capture:
            return self.pool is None or bool(getattr(self.pool, "dsa_kv_cache_store_fp8", False))
        actual = getattr(batch, "actual_forward_mode", None)
        if actual is not None and not actual.is_target_verify():
            return False
        spec = getattr(batch, "spec_info", None)
        return all(type(v := getattr(spec, n, None)) is int and v == exp
                   for n, exp in (("draft_token_num", self.width), ("spec_steps", steps), ("topk", 1)))

    def can_use_short_context(self, batch, mode, *, steps, capture=False, seq_lens=None):
        if capture:
            return self._short_verify_layout(batch, mode, steps, True)
        if seq_lens is None or not self._short_verify_layout(batch, mode, steps, False) or not short_host_mirror(seq_lens):
            return False
        lengths = seq_lens.tolist() if type(seq_lens) is torch.Tensor else seq_lens
        num_padding = getattr(batch, "num_padding", 0)
        live = batch.batch_size - num_padding
        if len(lengths) not in (batch.batch_size, live):
            return False
        live_lengths = lengths[:live]
        # CANN 9.2.0 enters score-based selection at the 512th full pool; if any live sequence exceeds the threshold, fall back to the generic graph.
        if not live_lengths or min(live_lengths) < 0 or max(live_lengths) + self.width >= 2048:
            return False
        total = getattr(batch.spec_info, "seq_lens_sum", None)
        upper = getattr(batch, "max_seq_len_host", None)
        return (total is None or (type(total) is int and total == sum(live_lengths))) and (upper is None or (type(upper) is int and 0 <= upper < 2048))

    def prepare_capture(self, backend, shape_key, batch, *, mode, route, runner=None):
        return _target_graph().prepare_target_capture(self, backend, shape_key, batch, mode=mode, route=route, runner=runner)

    def capture_session(self, backend, shape_key, batch, **kwargs):
        return _target_graph().capture_target_session(self, backend, shape_key, batch, **kwargs)

    def before_host_load_batch(self, backend, runner, forward_batch):
        _target_graph().before_target_host_load_batch(self, backend, runner, forward_batch)

    def prepare_replay(self, backend, shape_key, batch, **kwargs):
        return _target_graph().prepare_target_replay(self, backend, shape_key, batch, **kwargs)

    def on_cleanup(self, backend):
        _target_graph().cleanup_target_caches(self, backend=backend)

    @contextmanager
    def stage_capture_batch(self, batch, *, mode, steps, borrow_kv):
        runner, capture_batch, synchronize, *rest = batch
        with _target_graph().stage_target_capture(
            runner, capture_batch, decode_mode=self.decode_mode, borrow_kv=borrow_kv,
            synchronize=synchronize, admit=rest[0] if rest else None,
        ) as prepared:
            yield prepared

    def make_capture_recorder(self, runtime, batch, *, mode, variant, steps):
        return partial(runtime.mega_model.forward, batch)

    def replay(self, unit, batch, *, mode, variant, steps, shape_key, copy_output):
        return _target_graph().replay_target(unit, shape_key, copy_output)


@dataclass
class DraftCapture:
    runner: object
    batch: object
    suffix_device: object = None
    p2p_top1: object = None


@dataclass
class Glm53FlashNextNBridge(_FlashBridge):
    """NextN Draft bridge handle passed between ``open_role`` and ``build_runtime``."""

    supports_draft_padding = True

    model: object
    projection: object
    pool: object = field(default=None, repr=False)
    cann_status: dict | None = None

    def supports_batch_layout(self, batch, mode, *, steps, capture=False) -> bool:
        size = getattr(batch, "batch_size", 0)
        if not 2 <= steps <= 7 or not 1 <= size <= MAX_SERVING_BATCH_SIZE or not valid_padding(getattr(batch, "num_padding", 0), size):
            return False
        if mode == "draft_decode":
            return True
        if mode != "draft_decode_step":
            return False
        if capture:
            return True
        if getattr(batch, "attn_cp_metadata", None) is not None or not getattr(batch, "out_cache_loc_is_physical", False):
            return False
        positions = getattr(batch, "positions", None)
        if not isinstance(positions, torch.Tensor) or positions.shape != (size,):
            return False
        dev, seed = positions.device, getattr(batch, "spec_info", None)
        int_dt = (torch.int32, torch.int64)
        carry_w = ModelArgsGLM5_3Flash.index_topk + ModelArgsGLM5_3Flash.index_kpool - 1
        checks = (
            (getattr(batch, "out_cache_loc", None), (size * steps,), int_dt, True),
            (getattr(batch, "req_pool_indices", None), (size,), int_dt, False),
            (getattr(batch, "seq_lens", None), (size,), int_dt, False),
            (getattr(seed, "topk_index", None), (size, 1), None, False),
            (getattr(seed, "hidden_states", None), (size, ModelArgsGLM5_3Flash.hidden_size), (torch.bfloat16,), False),
            (carry := getattr(seed, "dsa_topk_indices", None), (size, carry_w), (torch.int32,), True),
        )
        if any(
            not isinstance(t, torch.Tensor) or t.shape != shp or t.device != dev
            or (dts is not None and t.dtype not in dts) or (contig and not t.is_contiguous())
            for t, shp, dts, contig in checks
        ):
            return False
        native_attn = getattr(getattr(getattr(self.model, "model", None), "decoder", None), "self_attn", None)
        should_run = getattr(native_attn, "should_run_indexer", None)
        return not (callable(should_run) and should_run(carry))

    def fused_draft_admission(self, worker, binding):
        return _mtp_runtime().FlashDraftAdmission(worker, binding)

    def supports_fused_metadata_deferral(self, runner, shape_key, batch, suffix):
        return _mtp_runtime().supports_draft_metadata_deferral(runner.backend.npu_binding, runner, shape_key, batch, suffix)

    def prepare_fused(self, runner, shape_key, batch, suffix, *, materialize=None):
        return _mtp_runtime().prepare_draft_fused(
            runner.backend.npu_binding, runner, shape_key, batch, suffix, materialize=materialize,
        )

    def prepare_capture(self, backend, shape_key, batch, **kwargs):
        return _mtp_runtime().prepare_draft_capture(self, backend, shape_key, batch, **kwargs)

    def capture_session(self, backend, shape_key, batch, *, generic=None, short_shapes=(), **kwargs):
        del generic, short_shapes
        return _mtp_runtime().capture_draft_session(self, backend, shape_key, batch, **kwargs)

    def prepare_replay(self, backend, shape_key, batch, *, runner=None, generic=None, short=None):
        del generic, short
        return _mtp_runtime().prepare_draft_replay(self, backend, shape_key, batch, runner=runner)

    def on_cleanup(self, backend):
        _mtp_runtime().cleanup_draft_caches(backend)

    @staticmethod
    @contextmanager
    def stage_capture_batch(batch, *, mode, steps, borrow_kv):
        with _mtp_runtime()._draft_capture_scope(batch.suffix_device):
            yield batch

    def make_capture_recorder(self, runtime, batch, *, mode, variant, steps):
        del runtime, variant, steps
        rt, worker = _mtp_runtime(), batch.runner.eagle_worker
        if mode == "draft_decode_step":
            return partial(
                rt.Glm53FlashDraftStepSession.capture_native_carried,
                worker, batch.batch, self.projection, runner=batch.runner,
            )
        return partial(
            rt.Glm53FlashDraftSuffixSession.capture_native_carried,
            worker, batch.batch, self.projection, runner=batch.runner,
            p2p_top1=batch.p2p_top1,
        )

    def replay(self, unit, batch, *, mode, variant, steps, shape_key, copy_output):
        del variant
        rt = _mtp_runtime()
        if mode == "draft_decode_step":
            return rt.replay_draft_step(unit, batch, copy_output=copy_output, shape_key=shape_key)
        return rt.replay_draft(unit, batch, steps=steps)


def accept(model, pool, *, draft: bool, steps: int = 0):
    """Validate the host GLM-5.3-Flash model and build the role-specific bridge."""
    if draft and steps < 2:
        return ["Draft requires at least 2 speculative steps to capture a recurrent suffix"], None
    if not draft:
        from bladert.graph.compile.scheduling import SCHEDULING_MODE

        if SCHEDULING_MODE != "static":
            return ["GLM-5.3-Flash Target TP8 requires SCHEDULING_MODE=static for fused P2P collectives"], None
    inner = getattr(model, "model", None)
    if inner is None:
        return ["SGLang model is missing inner model.model"], None
    if draft and not callable(getattr(inner, "_project_with_target_hidden", None)):
        return ["missing Native NextN projection entry"], None
    decode_mode = steps <= 0
    try:
        if draft:
            if pool is None:
                raise ValueError("NextN requires a KV pool")
            validate_kv(pool, inner.decoder.self_attn.layer_id)
            ReplicatedEmbedding(getattr(inner, "embed_tokens", None))
            from .glm53_flash_mtp import MtpInputProjection

            return [], Glm53FlashNextNBridge(model=model, projection=MtpInputProjection(inner), pool=pool)
        config = native_serving_config(inner.config)
        validate_target_pool(pool, config.full_attention_layer_ids)
        ReplicatedEmbedding(getattr(inner, "embed_tokens", None))
        from .glm53_flash_target_graph import validate_target_logits

        validate_target_weights(model, config)
        validate_target_logits(model, config)
    except (AttributeError, ImportError, LookupError, TypeError, ValueError) as exc:
        return [f"{'NextN' if draft else 'Target'} layout declined: {exc}"], None
    except RuntimeError as exc:
        from sgl_npu_mega.operators._device import is_fatal_device_error

        if is_fatal_device_error(exc):
            raise
        return [f"{'NextN' if draft else 'Target'} layout declined: {exc}"], None
    status = None
    try:
        status = standard_cann_status()
        logger.info("[sgl_npu_mega] GLM-5.3-Flash CANN runtime status: %s", status)
    except Exception as exc:
        logger.warning("[sgl_npu_mega] GLM-5.3-Flash CANN runtime status probe failed: %s", exc)
    return [], Glm53FlashTargetBridge(
        model=model, decode_mode=decode_mode, width=1 if decode_mode else steps + 1, pool=pool, cann_status=status,
    )
