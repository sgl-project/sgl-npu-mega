"""GLM-5.3-Flash NextN Draft tensor path, MLA projections, paged attention, and KPool indexer."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial

import torch
from torch.nn import functional as F

from sgl_npu_mega.layers.quant_linear import mxfp8_projection

from .glm53_flash_bridge import ModelArgsGLM5_3Flash
from .glm53_flash_cache import (
    FP8,
    WrittenKV,
    cast_tensor,
    fp8_sparse_mla,
    masked_write,
    write_bf16_masked_kv,
    write_fp8_kv,
)
from .glm53_flash_model import _dense_rms_mx_quant_tile_supported, _npu_sparse_mla, rms_norm
from .glm53_flash_model import _rms_norm as _biased_rms_norm
from .glm53_flash_ops import MAX_SERVING_BATCH_SIZE, apply_linear, effective_norm_bias, native_mx_linear_weights
from .glm53_flash_session import tp_sum as _glm53_flash_draft_sum

_DRAFT_CAPTURE: ContextVar[tuple[object, dict[int, torch.Tensor]] | None] = ContextVar(
    "glm53_flash_draft_capture", default=None,
)


@contextmanager
def _draft_capture_context(capture):
    """Propagate the Blade capture handle and maintain the multi-step KV-write SSA dependency chain during Draft suffix static-graph capture."""
    token = _DRAFT_CAPTURE.set((capture, {}))
    try:
        yield
    finally:
        _DRAFT_CAPTURE.reset(token)


def add_rms_norm(
    value: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused residual add + RMSNorm on NPU (``npu_add_rms_norm``)."""
    import torch_npu

    normalized, _, updated = torch_npu.npu_add_rms_norm(residual, value, weight, epsilon)
    return normalized, updated


class MtpInputProjection:
    """Borrow bias-free BF16 MTP/NextN prefix weights (enorm, hnorm, optional rotation, eh_proj)."""

    def __init__(self, model):
        embed_norm, hidden_norm = model.enorm, model.hnorm
        projection = model.eh_proj
        weight = projection.weight.detach()
        hidden_size = embed_norm.weight.numel()
        tensors = (embed_norm.weight, hidden_norm.weight, weight)
        if (
            not isinstance(projection, torch.nn.Linear)
            or projection.bias is not None
            or embed_norm.weight.shape != (hidden_size,)
            or hidden_norm.weight.shape != (hidden_size,)
            or weight.shape != (hidden_size, 2 * hidden_size)
            or any(
                t.dtype != torch.bfloat16 or t.device != weight.device or not t.is_contiguous()
                for t in tensors
            )
        ):
            raise ValueError("MTP draft input projection requires a bias-free BF16 NextN prefix")
        self.weight = weight
        self.embed_norm = embed_norm.weight.detach()
        self.hidden_norm = hidden_norm.weight.detach()
        self.embed_epsilon = float(embed_norm.variance_epsilon)
        self.hidden_epsilon = float(hidden_norm.variance_epsilon)
        rotation = getattr(model, "rot_weight", None)
        if rotation is not None and (
            rotation.shape != (hidden_size, hidden_size)
            or rotation.dtype != weight.dtype
            or rotation.device != weight.device
        ):
            raise ValueError("incompatible MTP draft rotation weight")
        self.rotation = None if rotation is None else rotation.detach()

    @property
    def borrowed(self) -> tuple[torch.Tensor, ...]:
        weights = (self.weight, self.embed_norm, self.hidden_norm, self.rotation)
        return tuple(weight for weight in weights if weight is not None)

    def __call__(self, embedding: torch.Tensor, previous_hidden: torch.Tensor, *, capture=None, mx_weight=None) -> torch.Tensor:
        if capture is None and (state := _DRAFT_CAPTURE.get()) is not None:
            capture = state[0]
        if self.rotation is not None:
            previous_hidden = previous_hidden @ self.rotation
        normalized = torch.cat(
            (
                rms_norm(embedding, self.embed_norm, self.embed_epsilon),
                rms_norm(previous_hidden, self.hidden_norm, self.hidden_epsilon),
            ),
            dim=-1,
        )
        if mx_weight is not None:
            if len(mx_weight) == 3 and capture is not None and normalized.device.type == "npu":
                from sgl_npu_mega.operators.ascendc.mx_ops import try_mx_linear_cube

                q, s = torch.ops.npu.npu_dynamic_mx_quant(normalized, dst_type=torch.float8_e4m3fn)
                if (proj := try_mx_linear_cube(capture, q, s, *mx_weight)) is not None:
                    return proj
            elif len(mx_weight) == 2:
                from .glm53_flash_ops import mx_linear

                return mx_linear(normalized, *mx_weight)
        if capture is not None and normalized.device.type == "npu":
            from sgl_npu_mega.operators.ascendc.kda_conv_recurrent_onorm import try_kda_qkvbfg_proj

            if (proj := try_kda_qkvbfg_proj(capture, normalized, self.weight)) is not None:
                return proj
        return F.linear(normalized, self.weight)


class Glm53FlashDraftDecoder:
    """Run the Native NextN attention and MoE with separate TP reductions."""

    small_ops = False
    allow_fused_mlp = False
    return_lm_mx = False

    def __init__(
        self, native, attention, moe_local, attention_sum, moe_sum,
        *, attn_group_name: str | None = None, moe_group_name: str | None = None,
    ):
        layer = native.decoder
        if not layer.is_nextn or not layer.is_layer_sparse:
            raise ValueError("GLM-5.3-Flash Draft requires the Native NextN MoE decoder")
        norms = (layer.input_layernorm, layer.post_attention_layernorm, native.shared_head.norm)
        self.weights = tuple(norm.weight.detach() for norm in norms)
        if any(
            weight.shape != (ModelArgsGLM5_3Flash.hidden_size,)
            or weight.dtype != torch.bfloat16
            or weight.device != self.weights[0].device
            or not weight.is_contiguous()
            for weight in self.weights
        ):
            raise ValueError("GLM-5.3-Flash Draft requires three contiguous BF16 RMSNorm weights")
        self.epsilons = tuple(float(norm.variance_epsilon) for norm in norms)
        self.attention, self.mlp = attention, moe_local
        self.attention_sum, self.moe_sum = attention_sum, moe_sum
        self.attn_group_name = attn_group_name
        self.moe_group_name = moe_group_name

    @property
    def borrowed(self) -> tuple[torch.Tensor, ...]:
        return (*self.weights, *getattr(self.mlp, "borrowed", ()))

    def __call__(self, hidden: torch.Tensor, slots, pages, q_len, kv_len, carry, *, return_lm_mx: bool = False):
        attn_in = rms_norm(hidden, self.weights[0], self.epsilons[0])
        return self._finish(
            hidden, self.attention(attn_in, slots, pages, q_len, kv_len, carry),
            return_lm_mx=return_lm_mx,
        )

    def _finish(self, hidden: torch.Tensor, attn_partial: torch.Tensor, *, return_lm_mx: bool = False):
        from sgl_npu_mega.operators.collectives import try_record_all_reduce_add_rms

        from .glm53_flash_moe import DeferredMoeFinalize
        from .glm53_flash_ops import sparse_groups_enabled

        _, gamma_mlp, gamma_out = self.weights
        _, eps_mlp, eps_out = self.epsilons
        cap_state = _DRAFT_CAPTURE.get()
        capture = None if cap_state is None else cap_state[0]
        rows = int(hidden.shape[0])

        # Attention 尾融合：1 核合并 AllReduce + Residual Add + RMSNorm + DualMxQuant (alg0 & alg1)
        rms_quant = None
        fused_attn = None
        if (
            capture is not None and self.attn_group_name is not None
            and attn_partial.device.type == "npu" and getattr(self.mlp, "supports_shared_mx", False)
        ):
            fused_attn = try_record_all_reduce_add_rms(
                capture, attn_partial, hidden, gamma_mlp, eps_mlp, self.attn_group_name, tail_mode="dmx",
            )
        if fused_attn is not None:
            residual, mlp_in, q0, s0, q1, s1 = fused_attn
            rms_quant = (q0, s0.view(rows, 64, 2), q1, s1.view(rows, 64, 2))
        else:
            mlp_in, residual = add_rms_norm(
                self.attention_sum(attn_partial), hidden, gamma_mlp, eps_mlp
            )

        # Static Draft suffix always uses draft=True to match Native NextN rounding order, enabling sparse groups and fused SwiGLU+MX for small batches.
        options = {"small_ops": True} if getattr(self, "small_ops", False) else {}
        if getattr(self, "allow_fused_mlp", False):
            options["allow_fused_mlp"] = True
        if rms_quant is not None:
            options["rms_quant"] = rms_quant
        want_moe_p2p = (
            capture is not None and self.moe_group_name is not None
            and return_lm_mx and mlp_in.device.type == "npu" and 1 <= rows <= 16
            and getattr(self.mlp, "moe", None) is not None
        )
        if capture is not None:
            allow_sparse = self.mlp.moe.tp_size == 8 and sparse_groups_enabled(mlp_in.shape[0])
            mlp_partial = self.mlp(
                mlp_in, allow_sparse=allow_sparse, draft=True, defer_finalize=want_moe_p2p, **options,
            )
        else:
            mlp_partial = self.mlp(mlp_in)

        if isinstance(mlp_partial, DeferredMoeFinalize):
            scale = float(self.mlp.moe.routed_scaling_factor)
            fused_moe = try_record_all_reduce_add_rms(
                capture, mlp_partial.shared, residual, gamma_out, eps_out, self.moe_group_name,
                moe_finalize=(
                    mlp_partial.routed, mlp_partial.shared, mlp_partial.topk_weights, mlp_partial.inverse, scale,
                ),
                tail_mode="smx",
            )
            if fused_moe is None:
                from bladert.graph.capture import UnsupportedNativeCapture

                raise UnsupportedNativeCapture("GLM-5.3-Flash Draft requires fused MoE AllReduce+Add+RMSNorm")
            result, q_lm, s_lm = fused_moe
            return result, (q_lm, s_lm.view(rows, 64, 2))

        result, _ = add_rms_norm(
            self.moe_sum(mlp_partial), residual, gamma_out, eps_out
        )
        return result

    @classmethod
    def from_native(cls, native, attention, *, max_rows=MAX_SERVING_BATCH_SIZE):
        from sglang.srt.layers.moe.utils import post_experts_reduction_group, post_experts_sum_is_one_all_reduce
        from sglang.srt.runtime_context import get_parallel

        from .glm53_flash_moe import Glm53FlashLocalMoE

        layer, parallel = native.decoder, get_parallel()
        moe = Glm53FlashLocalMoE(layer.mlp, max_rows=max_rows)
        if parallel.attn_tp_size == 1 and layer.mlp.tp_size == 1 and parallel.moe_ep_size == 1:
            return cls(native, attention, moe, lambda x: x, lambda x: x)
        if (
            parallel.attn_tp_size != layer.mlp.tp_size or parallel.moe_ep_size != 1
            or getattr(layer.self_attn, "defer_cp_decode_attn_tp", False) or not post_experts_sum_is_one_all_reduce()
        ):
            raise ValueError("GLM-5.3-Flash Draft requires full-width Native attention and MoE TP sums")
        from .glm53_flash_session import flash_tp_device_group

        attn_group_name = flash_tp_device_group(parallel.attn_tp_group).group_name
        moe_group_name = flash_tp_device_group(post_experts_reduction_group()).group_name
        return cls(
            native, attention, moe,
            partial(_glm53_flash_draft_sum, group_name=attn_group_name),
            partial(_glm53_flash_draft_sum, group_name=moe_group_name),
            attn_group_name=attn_group_name,
            moe_group_name=moe_group_name,
        )


def run_draft_suffix(embed, projection, decoder_step, select_token, tokens, hidden, write_slots, step_inputs, carry, retain):
    """Consume the host seed and select one token per remaining step."""
    candidate_rows = [tokens]
    want_lm_mx = bool(getattr(decoder_step, "return_lm_mx", False))
    for slots, (pages, q_len, kv_len) in zip(write_slots, step_inputs, strict=True):
        projected = projection(embed(tokens), hidden)
        if want_lm_mx:
            out = decoder_step(projected, slots, pages, q_len, kv_len, carry, return_lm_mx=True)
            if isinstance(out, tuple) and len(out) == 2:
                hidden, lm_mx = out
                tokens = cast_tensor(select_token(hidden, pre_quant=lm_mx), candidate_rows[0].dtype)
            else:
                hidden = out
                tokens = cast_tensor(select_token(hidden), candidate_rows[0].dtype)
        else:
            hidden = decoder_step(projected, slots, pages, q_len, kv_len, carry)
            tokens = cast_tensor(select_token(hidden), candidate_rows[0].dtype)
        retain(tokens)
        candidate_rows.append(tokens)
    return tuple(candidate_rows)


def glm53_flash_draft_capture_ops(rows=1, *, fp8=False, device=None):
    from sgl_npu_mega.operators.native.clipped_swiglu import LazyClippedSwiglu
    from sgl_npu_mega.operators.native.matmul_v3 import MatMulV3
    from sgl_npu_mega.operators.native.moe_gating_topk import MoeGatingTopK
    from sgl_npu_mega.operators.native.moe_init_routing_v3 import MoeInitRoutingV3
    from sgl_npu_mega.operators.native.sparse_flash_attention import sparse_flash_attention_rope0

    from .glm53_flash_ops import (
        Glm53FlashDraftBF16MatMul,
        Glm53FlashDraftPrefixMatMul,
        Glm53FlashDraftVocabMatMul,
        Glm53FlashMoeGatingTopK,
        Glm53FlashRoute,
        Glm53FlashRouterMatMul,
        glm53_flash_shared_capture_ops,
    )

    matmuls = [Glm53FlashDraftPrefixMatMul, *Glm53FlashDraftBF16MatMul,
               *Glm53FlashRouterMatMul, *Glm53FlashDraftVocabMatMul, *MatMulV3]
    ops = {
        **glm53_flash_shared_capture_ops(rows),
        **{name: matmuls for name in ("aten::linear", "aten::matmul", "aten::mm", "aten::mm.dtype")},
        **({} if fp8 else {"npu::npu_sparse_flash_attention": sparse_flash_attention_rope0()}),
        "npu::npu_clipped_swiglu": LazyClippedSwiglu(max_gate_up=4096),
        "npu::npu_moe_gating_top_k": [Glm53FlashMoeGatingTopK, MoeGatingTopK],
        "npu::npu_moe_init_routing_v2": [Glm53FlashRoute, *MoeInitRoutingV3],
    }
    from .glm53_flash_moe import dense_rms_mx_quant_core_num

    if (core_num := dense_rms_mx_quant_core_num(rows, device=device)) is not None:
        from sgl_npu_mega.operators.native.rms_norm_dynamic_mx_quant import RmsNormDynamicMxQuant

        ops["npu::npu_rms_norm_dynamic_mx_quant"] = RmsNormDynamicMxQuant.derive(core_num=core_num)
    return ops


class Glm53FlashDraftMLA:
    """Use a caller-owned latent pool and already planned Native attention inputs."""

    def __init__(self, latent, q_rope, k_rope, *, scale, tp8_fp8=False):
        self.tp8_fp8 = tp8_fp8
        if latent.dtype == FP8:
            if (
                latent.ndim != 4 or not latent.shape[0] or latent.shape[1] not in (128, 512)
                or latent.shape[2:] != (1, 528) or not latent.is_contiguous()
                or not isinstance(q_rope, torch.Tensor) or q_rope.ndim != 3 or q_rope.shape[-1] not in (0, 64)
            ):
                raise ValueError("GLM-5.3-Flash Draft requires paged FP8 KV528")
            # Reuse the zero RoPE buffer required by the static-graph adapter instead of allocating K RoPE for the entire pool.
            q_rope = torch.zeros((*q_rope.shape[:2], 64), device=latent.device, dtype=torch.bfloat16)
            k_rope = None
        elif (
            latent.dtype != torch.bfloat16 or latent.ndim != 4 or not latent.shape[0]
            or latent.shape[1] not in (128, 512) or latent.shape[2:] != (1, 512) or not latent.is_contiguous()
            or k_rope.shape != (*latent.shape[:-1], 64) or q_rope.ndim != 3 or q_rope.shape[-1] != 64
            or any(t.dtype != latent.dtype or t.device != latent.device or not t.is_contiguous() for t in (q_rope, k_rope))
        ):
            raise ValueError("GLM-5.3-Flash Draft needs contiguous BF16 RoPE0 MLA storage")
        self.latent, self.slots, self.q_rope, self.k_rope, self.scale = latent, latent.view(-1, 1, latent.shape[-1]), q_rope, k_rope, scale
        # All-ones mask for in-graph dsa_masked_scatter(protect_zero=True), skipping KV writes inside the kernel for slot<=0 or out-of-bounds rows.
        self._kv_mask = torch.ones((q_rope.shape[0],), dtype=torch.uint8, device=latent.device)

    @property
    def borrowed(self):
        if self.latent.dtype == FP8:
            return self.slots, self.q_rope, self._kv_mask
        return self.slots, self.q_rope, self.k_rope, self._kv_mask

    @property
    def cache_writes(self):
        return (self.slots,)

    def __call__(self, query, update, write_slots, indices, pages, query_lengths, lengths):
        if query.ndim != 3:
            raise ValueError("GLM-5.3-Flash Draft MLA expects token-major queries")
        rows = query.shape[0]
        written = isinstance(update, WrittenKV)
        if written:
            kv = update.cache
            if (self.latent.dtype != FP8 or kv.shape != self.latent.shape or kv.dtype != FP8
                    or kv.data_ptr() != self.latent.data_ptr() or not kv.is_contiguous()):
                raise ValueError("Draft dual-branch KV writeback is not bound to the original cache")
        value = kv if written else update
        if (
            not 1 <= rows <= MAX_SERVING_BATCH_SIZE or query.shape != (*self.q_rope.shape[:-1], 512)
            or (not written and update.shape != (rows, 1, 512)) or write_slots.shape != (rows,) or write_slots.dtype not in (torch.int32, torch.int64)
            or indices.ndim != 3 or indices.shape[:2] != (rows, 1) or not indices.shape[2]
            or pages.ndim != 2 or pages.shape[0] != rows or not pages.shape[1] or query_lengths.shape != (rows,) or lengths.shape != (rows,)
            or any(t.device != self.latent.device for t in (query, value, write_slots, indices, pages, query_lengths, lengths))
            or query.dtype != torch.bfloat16 or (not written and update.dtype != torch.bfloat16)
            or any(t.dtype != torch.int32 for t in (indices, pages, query_lengths, lengths))
        ):
            raise ValueError("GLM-5.3-Flash Draft MLA input does not match its cache or attention metadata")
        if self.latent.dtype == FP8:
            capture, chain = _DRAFT_CAPTURE.get() or (None, {})
            if not written:
                kv = write_fp8_kv(capture, chain.get(id(self), self.latent), write_slots, self._kv_mask, update)
            chain[id(self)] = kv
            return fp8_sparse_mla(capture, query, kv, indices, pages, query_lengths, lengths,
                                  scale=self.scale, zero_rope=self.q_rope)
        if query.device.type != "npu":
            from bladert.graph.capture import UnsupportedNativeCapture

            raise UnsupportedNativeCapture("GLM-5.3-Flash Draft MLA requires NPU execution")
        capture_state = _DRAFT_CAPTURE.get()
        if capture_state is not None:
            capture, slot_chain = capture_state
            table_2d = slot_chain.get(id(self), self.slots.view(-1, 512))
            written_kv = write_bf16_masked_kv(
                capture, table_2d, write_slots, self._kv_mask, update.view(rows, 512),
                context="GLM-5.3-Flash Draft MLA",
            )
            slot_chain[id(self)] = written_kv
            return _npu_sparse_mla(query, written_kv.view_as(self.latent), indices, pages, query_lengths, lengths, self.q_rope, self.k_rope, scale=self.scale)
        cache = masked_write(
            self.slots.view(-1, 512), write_slots, self._kv_mask, update.view(rows, 512), protect_zero=True,
        )
        return _npu_sparse_mla(query, cache.view_as(self.latent), indices, pages, query_lengths, lengths, self.q_rope, self.k_rope, scale=self.scale)


class Glm53FlashDraftAttention:
    """Compose local NextN MLA projection and sparse read/write using Draft Extend seeded TopK indices."""

    def __init__(self, projections, mla):
        self.projections, self.mla = projections, mla

    def __call__(self, hidden, write_slots, pages, query_lengths, kv_lengths, carried_indices):
        width = ModelArgsGLM5_3Flash.index_topk + ModelArgsGLM5_3Flash.index_kpool - 1
        if (
            carried_indices is None or carried_indices.shape != (hidden.shape[0], width)
            or carried_indices.dtype != torch.int32 or carried_indices.device != hidden.device or not carried_indices.is_contiguous()
        ):
            raise ValueError("GLM-5.3-Flash Draft needs a packed Native KPool carry")
        prepare = {}
        state = _DRAFT_CAPTURE.get()
        if state is not None and self.projections.fused_qkv_split and self.mla.latent.dtype == FP8:
            capture, chain = state
            previous = chain.get(id(self.mla), self.mla.latent)
            prepare.update(capture=capture, kv_target=(previous, write_slots, self.mla._kv_mask))
        _, query, update = self.projections.prepare(hidden, need_index_query=False, **prepare)
        attn_out = self.mla(
            query, update, write_slots, carried_indices.unsqueeze(1), pages, query_lengths, kv_lengths,
        )
        return self.projections.finish_local(attn_out)


def _weight(module, shape, device, name, *, allow_bias=False):
    w, biased = getattr(module, "weight", None), getattr(module, "bias", None) is not None
    if w is None or w.shape != shape or w.dtype != torch.bfloat16 or w.device != device or not w.is_contiguous() or (biased and not allow_bias):
        raise ValueError(f"GLM-5.3-Flash NextN {name} expected contiguous BF16 {shape} on {device}; bias={biased}")
    return w.detach()


def _norm_parameters(module, width, device, name):
    weight, bias = _weight(module, (width,), device, name, allow_bias=True), getattr(module, "bias", None)
    if bias is not None and (bias.shape != weight.shape or bias.device != device or bias.dtype not in (torch.bfloat16, torch.float32)):
        raise ValueError(f"GLM-5.3-Flash NextN {name} has an incompatible ModelSlim bias")
    return weight, effective_norm_bias(module), float(module.variance_epsilon)


def _head_projection(value, weight, *, transpose_weight=False):
    if value.device.type != "npu":
        from bladert.graph.capture import UnsupportedNativeCapture

        raise UnsupportedNativeCapture("GLM-5.3-Flash MLA head projection requires NPU execution")
    import torch_npu

    return torch_npu.npu_transpose_batchmatmul(
        value, weight, perm_x1=(1, 0, 2), perm_x2=(0, 2, 1) if transpose_weight else (0, 1, 2), perm_y=(1, 0, 2),
    )


def _linear_weights(module, out, inner, device, name):
    if module.weight.dtype == torch.bfloat16:
        return _weight(module, (out, inner), device, name), None
    weight, scale = native_mx_linear_weights(module)
    if weight.shape != (inner, out) or weight.device != device or getattr(module, "bias", None) is not None:
        raise ValueError("GLM-5.3-Flash NextN MXFP8 linear weights do not match their local slice")
    return weight, scale


def _rms_mx(value, gamma, epsilon):
    import torch_npu

    q, s, _ = torch_npu.npu_rms_norm_dynamic_mx_quant(value, gamma, epsilon=epsilon, dst_type=torch.float8_e4m3fn)
    return q, s


class Glm53FlashDraftMLAProjections:
    """Bind Native rank-local NextN weights and prepare the absorbed matrices."""

    @staticmethod
    def validate_weights(attention):
        heads = attention.num_local_heads
        if (
            heads not in (8, 16, 32, 64)
            or (attention.q_lora_rank, attention.kv_lora_rank, attention.qk_nope_head_dim, attention.qk_rope_head_dim, attention.v_head_dim) != (1536, 512, 256, 0, 256)
            or getattr(attention, "attention_output_gate", None) is not None
        ):
            raise ValueError("GLM-5.3-Flash NextN projection shape or output gate is unsupported")
        packed = attention.fused_qkv_a_proj_with_mqa
        device = packed.weight.device
        weight, scale = _linear_weights(packed, 2048, 4096, device, "Q-A/KV-A")
        q_b = _linear_weights(attention.q_b_proj, heads * 256, 1536, device, "Q-B")
        output = _linear_weights(attention.o_proj, 4096, heads * 256, device, "O")
        absorb_k, absorb_v = attention.w_kc, attention.w_vc
        if (
            absorb_k is None or absorb_v is None or absorb_k.shape != (heads, 256, 512) or absorb_v.shape != (heads, 512, 256)
            or any(w.dtype != torch.bfloat16 or w.device != device for w in (absorb_k, absorb_v))
        ):
            raise ValueError("GLM-5.3-Flash NextN KV-B absorption must use BF16 Native shards")
        return weight, scale, q_b, output

    def __init__(self, attention, *, max_rows=MAX_SERVING_BATCH_SIZE, fused_qkv_split=False):
        self.heads, self.max_rows, self.fused_qkv_split = attention.num_local_heads, max_rows, fused_qkv_split
        weight, scale, q_b, output = self.validate_weights(attention)
        device = weight.device
        self.qkv_a, self.qkv_a_scale = (weight, scale) if fused_qkv_split else (None, None)
        self.q_a, self.kv_a = weight.split((1536, 512), dim=int(scale is not None))
        self.q_a_scale, self.kv_a_scale = (None, None) if scale is None else scale.split((1536, 512), dim=1)
        # Fused QKV projection borrows the original weight directly; the split path needs a zero-offset KV tail slice.
        if not fused_qkv_split:
            if scale is not None:
                self.kv_a = self.kv_a.t().clone(memory_format=torch.contiguous_format).t()
                self.kv_a_scale = self.kv_a_scale.transpose(0, 1).clone(memory_format=torch.contiguous_format).transpose(0, 1)
            elif self.kv_a.storage_offset():
                self.kv_a = self.kv_a.clone(memory_format=torch.contiguous_format)
        self.q_b, self.q_b_scale = q_b
        self.o, self.o_scale = output
        self.q_norm, self.q_norm_bias, self.q_eps = _norm_parameters(attention.q_a_layernorm, 1536, device, "Q-A RMSNorm")
        self.kv_norm, self.kv_norm_bias, self.kv_eps = _norm_parameters(attention.kv_a_layernorm, 512, device, "KV-A RMSNorm")

        absorb_k, absorb_v = attention.w_kc, attention.w_vc
        physical_k = absorb_k.detach().transpose(1, 2)
        self.transpose_absorb_k = self.heads == 8 and physical_k.is_contiguous() and physical_k.storage_offset() == 0
        if self.transpose_absorb_k and device.type == "npu":
            import torch_npu

            self.transpose_absorb_k = torch_npu.get_npu_format(physical_k) == 2
        self.absorb_k = physical_k if self.transpose_absorb_k else absorb_k.detach().contiguous()
        self.absorb_v = absorb_v.detach().contiguous()

    @property
    def borrowed(self):
        base = (self.qkv_a,) if self.fused_qkv_split else (self.q_a, self.kv_a)
        opt = (self.qkv_a_scale,) if self.fused_qkv_split else (self.q_a_scale, self.kv_a_scale)
        opt = (*opt, self.q_b_scale, self.o_scale, self.q_norm_bias, self.kv_norm_bias)
        return (*base, self.q_b, self.o, self.q_norm, self.kv_norm, self.absorb_k, self.absorb_v, *(t for t in opt if t is not None))

    def prepare(self, hidden, *, need_index_query=True, capture=None, pre_quant=None, kv_target=None):
        if hidden.ndim != 2 or hidden.shape[1] != 4096 or not 1 <= hidden.shape[0] <= self.max_rows or hidden.dtype != torch.bfloat16 or hidden.device != self.q_a.device:
            raise ValueError(f"GLM-5.3-Flash NextN MLA requires 1..{self.max_rows} BF16 hidden rows")
        if self.fused_qkv_split:
            raw_qkv = (
                mxfp8_projection(pre_quant[0], self.qkv_a, pre_quant[1], self.qkv_a_scale, torch.bfloat16)
                if pre_quant is not None else apply_linear(hidden, self.qkv_a, self.qkv_a_scale)
            )
            if (kv_target is not None and self.q_b_scale is not None and self.heads == 8
                    and self.q_norm_bias is None and self.kv_norm_bias is None):
                from sgl_npu_mega.operators.ascendc.dsa_masked_scatter import try_dual_branch_rms

                if (result := try_dual_branch_rms(capture, raw_qkv, self.q_norm, self.kv_norm, *kv_target, self.q_eps, self.kv_eps)) is not None:
                    q_lora, q, s, written = result
                    return q_lora, self._absorb_query(mxfp8_projection(q, self.q_b, s, self.q_b_scale, torch.bfloat16)), WrittenKV(written)
            from .glm53_flash_ops import record_glm53_flash_verify_split

            raw_q, raw_kv = record_glm53_flash_verify_split(capture, raw_qkv, (1536, 512))
        else:
            raw_q, raw_kv = apply_linear(hidden, self.q_a, self.q_a_scale), apply_linear(hidden, self.kv_a, self.kv_a_scale)
        update = _biased_rms_norm(raw_kv, self.kv_norm, self.kv_eps, self.kv_norm_bias).unsqueeze(1)
        if (
            hidden.device.type == "npu" and self.q_b_scale is not None
            and self.q_norm_bias is None and not need_index_query and _dense_rms_mx_quant_tile_supported(hidden.shape[0], hidden.device)
        ):
            q_lora = None
            quantized, scale = _rms_mx(raw_q, self.q_norm, self.q_eps)
            query = mxfp8_projection(quantized, self.q_b, scale, self.q_b_scale, torch.bfloat16)
        else:
            q_lora = _biased_rms_norm(raw_q, self.q_norm, self.q_eps, self.q_norm_bias)
            query = apply_linear(q_lora, self.q_b, self.q_b_scale)
        return q_lora, self._absorb_query(query), update

    def _absorb_query(self, query):
        return _head_projection(query.view(query.shape[0], self.heads, 256), self.absorb_k,
                                transpose_weight=self.transpose_absorb_k)

    def finish_local(self, latent_output):
        if latent_output.ndim != 3 or latent_output.shape[1:] != (self.heads, 512) or latent_output.dtype != torch.bfloat16 or latent_output.device != self.o.device:
            raise ValueError("GLM-5.3-Flash NextN MLA output does not match its local heads")
        projected = _head_projection(latent_output, self.absorb_v)
        flat = projected.reshape(latent_output.shape[0], -1)
        return apply_linear(flat, self.o, self.o_scale)
