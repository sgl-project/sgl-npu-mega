"""GLM-5.3-Flash decoder layers and target model over borrowed host weights."""

from __future__ import annotations

import math
from functools import cache as memoize, partial

import torch
import torch.nn.functional as F

from .glm53_flash_cache import (
    FP8,
    AscendDecodeKDALayer,
    AscendVerifyKDALayer,
    WrittenKV,
    apply_glm53_flash_kpool_write,
    cast_tensor,
    fp8_sparse_mla,
    mask_glm53_flash_kda,
    write_bf16_masked_kv,
    write_fp8_kv,
)
from .glm53_flash_moe import (
    DeferredMoeFinalize,
    Glm53FlashLocalMoE,
    dense_rms_mx_quant_core_num,
    extract_glm53_flash_mx_mlp_weights,
    forward_glm53_flash_fused_mx_mlp,
)
from .glm53_flash_ops import (
    MAX_SERVING_BATCH_SIZE,
    MAX_VERIFY_TOKENS,
    apply_linear,
    effective_norm_bias as _effective_norm_bias,
    extract_linear_weights as _extract_linear_weights,
)

_SUPPORTED_KDA_QKV_B = frozenset(((3072, 8),))


def record_glm53_flash_mhc_pre_sinkhorn(capture, residual, phi, alpha, bias, *, norm_eps, hc_eps):
    from sgl_npu_mega.operators.native.mhc_pre_sinkhorn import MhcPreSinkhorn

    inputs = (residual.view(-1, 4, 4096), phi, alpha, bias)
    attrs = {"hc_mult": 4, "num_iters": 20, "hc_eps": hc_eps, "norm_eps": norm_eps, "need_backward": False}
    return MhcPreSinkhorn.capture_inputs(capture, inputs, attributes=attrs)[:3]


def _dense_rms_mx_quant_tile_supported(rows, device):
    return dense_rms_mx_quant_core_num(rows, device) is not None


def _npu_sparse_mla(query, latent, indices, pages, query_lengths, kv_lengths, q_rope, k_rope, *, scale, capture=None):
    import torch_npu

    arguments = dict(
        query=query, key=latent, value=latent, sparse_indices=indices, block_table=pages,
        actual_seq_lengths_query=query_lengths, actual_seq_lengths_kv=kv_lengths, query_rope=q_rope, key_rope=k_rope,
        scale_value=scale, sparse_block_size=1, layout_query="TND", layout_kv="PA_BSND",
        sparse_mode=3, attention_mode=2, return_softmax_lse=False,
    )
    if capture is None:
        return torch_npu.npu_sparse_flash_attention(**arguments)[0]
    from bladert.graph.capture import UnsupportedNativeCapture

    from sgl_npu_mega.operators.native.sparse_flash_attention import sparse_flash_attention_rope0

    try:
        return sparse_flash_attention_rope0().capture_torch(capture, torch.ops.npu.npu_sparse_flash_attention.default, (), arguments)[0]
    except UnsupportedNativeCapture as exc:
        detail = ", ".join(f"{n}={tuple(t.shape)}/{t.stride()}/{t.dtype}" for n, t in (
            ("query", query), ("latent", latent), ("indices", indices), ("pages", pages), ("query_lengths", query_lengths), ("kv_lengths", kv_lengths),
        ))
        raise UnsupportedNativeCapture(f"{exc}; {detail}, scale={scale}") from exc


def detach_zero_offset(tensor: torch.Tensor) -> torch.Tensor:
    """Break ``_base`` view chains over multi-layer pools so Blade does not fold non-zero offsets to layer 0."""
    return tensor.detach() if isinstance(getattr(tensor, "_base", None), torch.Tensor) and tensor.storage_offset() != 0 else tensor


def rms_norm(value: torch.Tensor, weight: torch.Tensor, epsilon: float) -> torch.Tensor:
    """Apply RMSNorm on NPU (``npu_rms_norm``) with a CPU PyTorch fallback."""
    if value.device.type == "npu":
        import torch_npu

        return torch_npu.npu_rms_norm(value, weight, epsilon=epsilon)[0]
    return F.rms_norm(value, weight.shape, weight, epsilon)


def _rms_norm(hidden: torch.Tensor, weight: torch.Tensor, eps: float, bias: torch.Tensor | None = None) -> torch.Tensor:
    out = rms_norm(hidden, weight, eps)
    if bias is None:
        return out
    # Cast before Add dispatch so the capture mode records both conversions.
    dtype = torch.promote_types(out.dtype, bias.dtype)
    return cast_tensor(cast_tensor(out, dtype) + cast_tensor(bias, dtype), hidden.dtype)


def _index_cast(bindings, tensor, dtype):
    if tensor.dtype == dtype:
        return tensor
    cache = getattr(bindings, "_index_cast_cache", None)
    if cache is None:
        return cast_tensor(tensor, dtype)
    # Runner slots can return a fresh view of the same static prefix per layer.
    key = (tensor.data_ptr(), tensor.shape, tensor.stride(), tensor.dtype, dtype)
    if key not in cache:
        cache[key] = cast_tensor(tensor, dtype)
    return cache[key]


class Glm53FlashMhc:
    """Per-layer 4-stream mHC hyper-connection module with explicit residual/coefficient flow."""

    def __init__(self, layer, *, layer_id: int, is_sparse_mlp: bool):
        self.layer_id, self.is_sparse_mlp = layer_id, is_sparse_mlp
        cfg = getattr(layer, "config", None)
        self.norm_eps, self.hc_eps = float(getattr(cfg, "rms_norm_eps", 1e-5)), float(getattr(cfg, "hc_eps", 1e-6))
        self.hc_mult, self.hc_sinkhorn_iters = int(getattr(cfg, "hc_mult", 4)), int(getattr(cfg, "hc_sinkhorn_iters", 20))
        if (self.hc_mult, self.hc_sinkhorn_iters) != (4, 20):
            raise ValueError(f"GLM-5.3-Flash mHC requires hc_mult=4, hc_sinkhorn_iters=20, got ({self.hc_mult}, {self.hc_sinkhorn_iters})")
        self.attn_weights = self._extract_stage_weights(layer, "attn")
        self.ffn_weights = self._extract_stage_weights(layer, "ffn")
        # 仅在捕获 9..64 行（BS=4/8）大图时按需缓存 Hi+Lo Dual-BF16 权重，BS=1 零额外显存占用。
        self._phi_hilo_cache: dict[int, torch.Tensor] = {}
        in_norm, post_norm = layer.input_layernorm, layer.post_attention_layernorm
        self.in_norm_weight, self.in_norm_eps, self.in_norm_bias = in_norm.weight.detach(), float(in_norm.variance_epsilon), _effective_norm_bias(in_norm)
        self.post_norm_weight, self.post_norm_eps, self.post_norm_bias = post_norm.weight.detach(), float(post_norm.variance_epsilon), _effective_norm_bias(post_norm)
        self._dense_rms_mx_enabled = (
            not is_sparse_mlp and self.post_norm_bias is None
            and self.post_norm_weight.dtype == torch.bfloat16 and self.post_norm_weight.shape == (4096,)
            and self.post_norm_weight.is_contiguous() and self.post_norm_eps == self.norm_eps
        )

    @staticmethod
    def _extract_stage_weights(layer, stage: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        weights = tuple(getattr(layer, f"hc_{stage}_{s}") for s in ("fn", "scale", "base"))
        if any(
            not isinstance(w, torch.Tensor) or w.dtype != torch.float32 or not w.is_contiguous() or tuple(w.shape) != shape
            for w, shape in zip(weights, ((24, 16384), (3,), (24,)), strict=True)
        ):
            raise ValueError(f"GLM-5.3-Flash mHC {stage} weights do not match expected FP32 layout")
        return tuple(w.detach() for w in weights)

    @property
    def borrowed_tensors(self) -> tuple[torch.Tensor, ...]:
        return (
            *self.attn_weights, *self.ffn_weights, self.in_norm_weight, self.post_norm_weight,
            *(opt for opt in (self.in_norm_bias, self.post_norm_bias) if opt is not None),
        )

    @staticmethod
    def expand_streams(hidden: torch.Tensor) -> torch.Tensor:
        return hidden.repeat(1, 4)

    @staticmethod
    def contract_streams(residual: torch.Tensor) -> torch.Tensor:
        return residual.view(residual.shape[0], 4, 4096).mean(dim=1)

    @staticmethod
    def apply_post(capture, hidden: torch.Tensor, residual: torch.Tensor, h_res: torch.Tensor, h_post: torch.Tensor) -> torch.Tensor:
        from sgl_npu_mega.operators.native.mhc_post import MhcPost

        rows = hidden.shape[0]
        return MhcPost.capture_inputs(
            capture, (residual.view(rows, 4, 4096), h_res.view(rows, 4, 4), hidden, h_post.view(rows, 4)),
        )[0].view(rows, 16384)

    # Hardware AIV vs. AIC crossover: fused saves sync for rows<=8, whereas 32-AIC Hi+Lo Dual-BF16 MIX fused kernel dominates for 9<=rows<=128 (BS=2..16).
    _FUSED_MHC_MAX_ROWS = 8
    _CUBE_MHC_MIN_ROWS = 9
    _CUBE_MHC_MAX_ROWS = 128

    def _get_phi_hilo(self, phi: torch.Tensor) -> torch.Tensor:
        """按需离线拆分并缓存当前层 phi 的 Hi+Lo Dual-BF16 权重，同时向当前静态捕获登记保活。"""
        from sgl_npu_mega.operators.ascendc.mhc_cube_fused import pack_mhc_phi_hilo

        from .glm53_flash_session import record_captured_constant

        key = id(phi)
        packed = self._phi_hilo_cache.get(key)
        if packed is None or packed.device != phi.device:
            with torch._C._DisableTorchDispatch():
                packed = pack_mhc_phi_hilo(phi)
            self._phi_hilo_cache[key] = packed
        record_captured_constant(packed)
        return packed

    def _try_cube_mhc(self, capture, residual: torch.Tensor, stage_weights, norm_w, rms_eps: float, *,
                      single_mx: bool = False):
        """在 9<=rows<=64 优先发射 32-AIC Hi+Lo Dual-BF16 融合 mHC+RMSNorm+MX 超级核，消除 CANN sync_all。"""
        rows = int(residual.shape[0])
        if not (self._CUBE_MHC_MIN_ROWS <= rows <= self._CUBE_MHC_MAX_ROWS):
            return None
        from sgl_npu_mega.operators.ascendc import mhc_cube_fused as cube_ops

        if not cube_ops.mhc_cube_fused_available(residual.device):
            return None
        phi, alpha, bias = stage_weights
        phi_hilo = self._get_phi_hilo(phi)
        fused = cube_ops.try_mhc_cube_dual_mx(
            residual.view(rows, 4, 4096), phi_hilo, alpha, bias, norm_w,
            norm_eps=self.norm_eps, hc_eps=self.hc_eps, rms_eps=rms_eps, single_mx=single_mx, capture=capture,
        )
        if fused is None:
            return None
        norm, q0, s0, q1, s1, post, mix = fused
        quant = self._pack_mx(rows, q0, s0, None if single_mx else q1, None if single_mx else s1)
        return norm, mix.flatten(1), post, quant

    @staticmethod
    def _pack_mx(rows: int, q0, s0, q1=None, s1=None):
        return (q0, s0.view(rows, 64, 2)) if q1 is None else (q0, s0.view(rows, 64, 2), q1, s1.view(rows, 64, 2))

    def _try_fused_mhc(self, capture, residual: torch.Tensor, stage_weights, norm_w, rms_eps: float):
        from sgl_npu_mega.operators.ascendc import mhc_pre_sinkhorn as mhc_ops

        x = residual.view(-1, 4, 4096)
        fused = mhc_ops.try_mhc_pre_rms_norm(
            x, *stage_weights, norm_w,
            norm_eps=self.norm_eps, hc_eps=self.hc_eps, rms_eps=rms_eps,
            max_rows=self._FUSED_MHC_MAX_ROWS, capture=capture,
        )
        if fused is None:
            return None
        normed, post, mix = fused
        return normed, mix.flatten(1), post

    def _plan_post_side_branch(self, capture, residual: torch.Tensor, stage_weights):
        """预检尾融合后的纯旁路 Post20 + Sinkhorn 计划，支持与 MoE 主干按需重排录制顺序。"""
        from sgl_npu_mega.operators._device import available_vector_cores, in_native_capture
        from sgl_npu_mega.operators.ascendc import mhc_pre_sinkhorn as mhc_ops

        if not in_native_capture(capture):
            return None
        x = residual.view(-1, 4, 4096)
        rows = int(x.size(0))
        if not (1 <= rows <= self._FUSED_MHC_MAX_ROWS):
            return None
        cores = available_vector_cores(x.device, mhc_ops.MhcPreProj.kernel, mhc_ops.MhcPostSinkhorn.kernel)
        post_blocks = mhc_ops._proj_blocks(cores, 32)
        apply_blocks = min(cores, 64, rows)
        if post_blocks == 0 or apply_blocks == 0:
            return None
        return x, stage_weights, post_blocks, apply_blocks

    def _emit_post_side_branch(self, plan):
        x, (phi, alpha, bias), post_blocks, apply_blocks = plan
        post_partials = torch.ops.mk_ascendc.mhc_pre_proj(x, phi, post_blocks, 4, 20, 32)
        h_post, h_res = torch.ops.mk_ascendc.mhc_post_sinkhorn(
            post_partials, alpha, bias, float(self.norm_eps), float(self.hc_eps), apply_blocks,
        )
        return h_post, h_res.flatten(1)

    def _run_post_side_branch(self, capture, residual: torch.Tensor, stage_weights):
        """尾融合已完成热路径 norm/MX 时，仅发射纯旁路 mhc_pre_proj(Post20) + mhc_post_sinkhorn。"""
        plan = self._plan_post_side_branch(capture, residual, stage_weights)
        if plan is None:
            return None, None
        return self._emit_post_side_branch(plan)

    def _run_mhc_pre(
        self, capture, residual: torch.Tensor, stage_weights, norm_w, norm_eps: float, norm_bias, *,
        pre_fused=None, dual_mode: str = "none", allow_dense_mx: bool = False,
    ):
        """Unified mHC-Pre -> RMSNorm -> optional MXFP8 quantization stage shared by attention and FFN pre-paths."""
        from sgl_npu_mega.operators._device import capture_releases_intermediate

        use_mhc = capture is not None and norm_bias is None and residual.device.type == "npu"
        if pre_fused is not None and use_mhc:
            post, h_res = self._run_post_side_branch(capture, residual, stage_weights)
            if post is not None:
                norm, quant = pre_fused
                return norm, h_res, post, quant
        release_mid = capture_releases_intermediate(capture)
        if use_mhc and release_mid and (dual_mode in ("single", "dual") or allow_dense_mx):
            cube = self._try_cube_mhc(
                capture, residual, stage_weights, norm_w, norm_eps, single_mx=(dual_mode != "dual"),
            )
            if cube is not None:
                return cube
        if use_mhc and not (
            allow_dense_mx and _dense_rms_mx_quant_tile_supported(residual.shape[0], residual.device)
        ):
            fused = self._try_fused_mhc(capture, residual, stage_weights, norm_w, norm_eps)
            if fused is not None:
                return (*fused, None)
        fused_raw = (
            self._try_fused_mhc(capture, residual, stage_weights, norm_w, 0.0)
            if (use_mhc and allow_dense_mx) else None
        )
        if fused_raw is not None:
            hidden, h_res, post = fused_raw
        else:
            hidden, post, mix = record_glm53_flash_mhc_pre_sinkhorn(
                capture, residual, *stage_weights, norm_eps=self.norm_eps, hc_eps=self.hc_eps,
            )
            h_res = mix.flatten(1)
        if allow_dense_mx and _dense_rms_mx_quant_tile_supported(hidden.shape[0], hidden.device):
            import torch_npu

            y_q, y_s, _ = torch_npu.npu_rms_norm_dynamic_mx_quant(
                hidden, norm_w, epsilon=norm_eps, dst_type=torch.float8_e4m3fn,
            )
            return hidden, h_res, post, (y_q, y_s)
        return _rms_norm(hidden, norm_w, norm_eps, bias=norm_bias), h_res, post, None

    def attn_pre(
        self, capture, residual: torch.Tensor, *, pre_fused: tuple | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        norm, h_res, post, _ = self._run_mhc_pre(
            capture, residual, self.attn_weights, self.in_norm_weight, self.in_norm_eps, self.in_norm_bias,
            pre_fused=pre_fused,
        )
        return norm, h_res, post

    def attn_pre_mx(
        self, capture, residual: torch.Tensor, *, pre_fused: tuple | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        """MLA input pre-fusion: P2P tail-fused SMX for BS<=1, 32-AIC MIX mhc_cube_dual_mx for 9..64 rows, native fallback otherwise."""
        return self._run_mhc_pre(
            capture, residual, self.attn_weights, self.in_norm_weight, self.in_norm_eps, self.in_norm_bias,
            pre_fused=pre_fused, dual_mode="single",
        )

    def attn_post_to_ffn_pre(
        self, capture, attn_out: torch.Tensor, residual: torch.Tensor,
        h_res_a: torch.Tensor, h_post_a: torch.Tensor, *, allow_dense_mxfp8: bool = False,
        updated: torch.Tensor | None = None, dual_mx: bool = False, pre_fused: tuple | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...] | None]:
        if updated is None:
            updated = self.apply_post(capture, attn_out, residual, h_res_a, h_post_a)
        want_sparse_dual = bool(dual_mx and self.is_sparse_mlp and not allow_dense_mxfp8)
        want_dense_mx = bool(allow_dense_mxfp8 and self._dense_rms_mx_enabled)
        norm, h_res_f, post, quant = self._run_mhc_pre(
            capture, updated, self.ffn_weights, self.post_norm_weight, self.post_norm_eps, self.post_norm_bias,
            pre_fused=pre_fused, dual_mode="dual" if want_sparse_dual else "none",
            allow_dense_mx=want_dense_mx,
        )
        return norm, updated, h_res_f, post, quant


class Glm53FlashKDA:
    """Standalone per-layer KDA linear attention module (34 layers, zero host mutation)."""

    @staticmethod
    def validate_geometry(attn, layer_id):
        core = attn.attn
        heads, dim = int(core.num_v_heads), int(core.head_v_dim)
        if (
            heads not in (8, 16, 32, 64) or dim != 128
            or (core.head_q_dim, core.head_k_dim) != (128, 128)
            or (core.num_q_heads, core.num_k_heads) != (heads, heads)
            or getattr(core, "bias", None) is not None
        ):
            raise ValueError(f"Unsupported GLM-5.3-Flash KDA geometry at layer={layer_id}")
        lb = getattr(core, "lower_bound", None)
        if not isinstance(lb, (int, float)) or not math.isfinite(lb) or float(lb) != -5.0:
            raise ValueError(f"Unsupported KDA lower_bound={lb!r} at layer={layer_id} (expected -5.0)")
        conv_w = core.conv_weights
        if not isinstance(conv_w, torch.Tensor) or conv_w.shape != (3 * heads * dim, 4):
            raise ValueError(f"Unsupported KDA conv_weights shape at layer={layer_id}")
        o_norm = attn.o_norm
        if (
            not isinstance(getattr(o_norm, "weight", None), torch.Tensor) or o_norm.weight.shape != (128,)
            or getattr(o_norm, "bias", None) is not None or getattr(o_norm, "activation", None) != "sigmoid"
            or getattr(o_norm, "eps", None) != 1e-5
        ):
            raise ValueError(f"Unsupported KDA o_norm at layer={layer_id}")

    @classmethod
    def validate_weights(cls, attn, layer_id):
        cls.validate_geometry(attn, layer_id)
        for name in cls.PROJECTIONS:
            _extract_linear_weights(getattr(attn, name + "_proj"))
        _extract_linear_weights(attn.o_proj)

    PROJECTIONS = ("qkv", "b", "f_a", "g_a", "f_b", "g_b")

    def __init__(self, attn, *, layer_id: int):
        self.layer_id, self.kda_core = layer_id, attn.attn
        self.validate_geometry(attn, layer_id)
        self.heads, self.dim = int(self.kda_core.num_v_heads), int(self.kda_core.head_v_dim)

        self.fused_qkvbfg_weight: torch.Tensor | None = None
        self._kda_mx_cache = None
        self.fused_split_sizes: tuple[int, int, int, int] | None = None
        self.borrowed_proj_weights: list[torch.Tensor] = []

        for attr in self.PROJECTIONS:
            w, s = _extract_linear_weights(getattr(attn, attr + "_proj"))
            setattr(self, f"{attr}_weight", w)
            setattr(self, f"{attr}_scale", s)
            self.borrowed_proj_weights.extend((w, s) if s is not None else (w,))
        projs = (attn.qkv_proj, attn.b_proj, attn.f_a_proj, attn.g_a_proj)
        weights = (self.qkv_weight, self.b_weight, self.f_a_weight, self.g_a_weight)
        scales = (self.qkv_scale, self.b_scale, self.f_a_scale, self.g_a_scale)
        if (
            all(s is None for s in scales) and all(getattr(p, "bias", None) is None for p in projs)
            and all(w.dtype == torch.bfloat16 and w.is_contiguous() and w.ndim == 2 and w.shape[1] == 4096 for w in weights)
            and len({w.device for w in weights}) == 1
        ):
            qkv_w, b_w, fa_w, ga_w = (int(w.shape[0]) for w in weights)
            if (qkv_w, b_w) in _SUPPORTED_KDA_QKV_B and (fa_w, ga_w) == (128, 128):
                self.fused_qkvbfg_weight = torch.cat([w.detach() for w in weights], dim=0).contiguous()
                self.fused_split_sizes = (qkv_w, b_w, fa_w, ga_w)

        conv_w = self.kda_core.conv_weights
        existing_conv_t = getattr(self.kda_core, "_conv_weights_t", None)
        self.conv_weight_t = (
            existing_conv_t.detach()
            if isinstance(existing_conv_t, torch.Tensor) and existing_conv_t.dtype == torch.bfloat16
            and existing_conv_t.shape == (4, 3 * self.heads * self.dim) and existing_conv_t.is_contiguous()
            else conv_w.detach().transpose(0, 1).to(torch.bfloat16).contiguous()
        )
        o_norm = attn.o_norm
        self.o_norm_weight_bf16 = o_norm.weight.detach().to(torch.bfloat16).contiguous()
        self.o_weight, self.o_scale = _extract_linear_weights(attn.o_proj)

    def prepare_mx_in_proj(self):
        """在首次捕获符合条件的 Target Verify 静态图前离线打包只读 KDA in_proj NZ MXFP8 权重。"""
        from sgl_npu_mega.operators.ascendc.mx_ops import mx_linear_cube_available, pack_mx_linear_cube_weight

        weight = self.fused_qkvbfg_weight
        if (
            weight is None or weight.shape != (3336, 4096)
            or self.fused_split_sizes != (3072, 8, 128, 128)
            or weight.device.type != "npu"
            or not mx_linear_cube_available(weight.device)
        ):
            return None
        if (
            self._kda_mx_cache is None
            or (self._kda_mx_cache[0].device.type == "npu" and self._kda_mx_cache[0].device != weight.device)
        ):
            with torch._C._DisableTorchDispatch():
                self._kda_mx_cache = pack_mx_linear_cube_weight(weight)
        return self._kda_mx_cache

    @staticmethod
    def _try_mx_in_proj(capture, bindings, pre_quant, packed_weight):
        if not (
            bindings.fp8_verify_tp8
            and 1 <= bindings.batch_size <= MAX_SERVING_BATCH_SIZE
            and 4 <= bindings.tokens <= MAX_VERIFY_TOKENS
        ):
            return None
        from sgl_npu_mega.operators.ascendc.mx_ops import try_mx_linear_cube

        return try_mx_linear_cube(capture, pre_quant[0], pre_quant[1], *packed_weight)

    @property
    def borrowed_tensors(self) -> tuple[torch.Tensor, ...]:
        return (
            *self.borrowed_proj_weights, self.conv_weight_t, self.o_norm_weight_bf16, self.o_weight,
            *(t for t in (self.fused_qkvbfg_weight, self.o_scale) if t is not None),
        )

    def _project_qkvbfg(self, capture, hidden: torch.Tensor):
        from .glm53_flash_ops import record_glm53_flash_kda_qkvbfg, record_glm53_flash_verify_split

        if self.fused_qkvbfg_weight is not None and self.fused_split_sizes is not None:
            fused = record_glm53_flash_kda_qkvbfg(capture, hidden, self.fused_qkvbfg_weight)
            qkv, beta, f_a, g_a = record_glm53_flash_verify_split(capture, fused, self.fused_split_sizes)
            return qkv, beta, apply_linear(f_a, self.f_b_weight, self.f_b_scale), apply_linear(g_a, self.g_b_weight, self.g_b_scale)
        return (
            apply_linear(hidden, self.qkv_weight, self.qkv_scale),
            apply_linear(hidden, self.b_weight, self.b_scale),
            apply_linear(apply_linear(hidden, self.f_a_weight, self.f_a_scale), self.f_b_weight, self.f_b_scale),
            apply_linear(apply_linear(hidden, self.g_a_weight, self.g_a_scale), self.g_b_weight, self.g_b_scale),
        )

    def forward(self, capture, hidden: torch.Tensor, bindings, tp_sum, *, pre_quant=None) -> torch.Tensor:
        from bladert.graph.capture import UnsupportedNativeCapture

        from .glm53_flash_ops import (
            record_glm53_flash_causal_conv,
            record_glm53_flash_kda_o_proj,
            record_glm53_flash_kda_onorm,
            record_glm53_flash_kda_qkvbfg,
            record_glm53_flash_recurrent_kda_fused,
            record_glm53_flash_verify_split,
            try_record_glm53_flash_kda_fg_chain,
        )

        packed_decode = bindings.decode_mode and bindings.batch_size > 1
        if packed_decode:
            hidden = F.embedding(bindings.kda.token_order, hidden)
        batch_size, tokens, heads, dim = bindings.batch_size, bindings.tokens, self.heads, self.dim
        width, metadata = tokens // batch_size, bindings.kda
        fused_params = bindings.kda_fused_params.get(self.layer_id)
        if fused_params is None:
            raise UnsupportedNativeCapture(f"Missing KDA fused parameters for layer={self.layer_id}")
        layer_cache = bindings.linear.state_layer_cache(self.layer_id)
        if not bindings.decode_mode:
            try:
                cache = AscendVerifyKDALayer.from_native_cache(layer_cache)
            except ValueError as exc:
                raise UnsupportedNativeCapture(str(exc)) from exc
            if (
                capture is None or hidden.device.type != "npu" or (heads, dim) != (8, 128)
                or not 2 <= width <= 8 or fused_params[2] != -5.0
                or self.fused_qkvbfg_weight is None or self.fused_split_sizes != (3072, 8, 128, 128)
                or self.f_b_scale is not None or self.g_b_scale is not None
            ):
                raise UnsupportedNativeCapture(f"Unsupported GLM-5.3-Flash Verify KDA at layer={self.layer_id}")
            kda_mx = getattr(bindings, "kda_mx", None)
            mx_in = kda_mx.get(self.layer_id) if isinstance(kda_mx, dict) else None
            packed = self._try_mx_in_proj(capture, bindings, pre_quant, mx_in) if (mx_in is not None and pre_quant is not None) else None
            if packed is None:
                packed = record_glm53_flash_kda_qkvbfg(capture, hidden, self.fused_qkvbfg_weight)
            normed = try_record_glm53_flash_kda_fg_chain(
                capture, packed, self.f_b_weight, self.g_b_weight, self.conv_weight_t, self.o_norm_weight_bf16,
                fused_params, metadata, detach_zero_offset(cache.conv), detach_zero_offset(cache.temporal_scratch.flatten(0, 1)),
                temporal=detach_zero_offset(cache.temporal),
            )
            if normed is None:
                raise UnsupportedNativeCapture(f"Fused GLM-5.3-Flash Verify KDA unavailable at layer={self.layer_id}")
            return tp_sum(record_glm53_flash_kda_o_proj(capture, normed.reshape(tokens, heads * dim), self.o_weight, self.o_scale))

        qkv, beta_in, a_in, g_in = self._project_qkvbfg(capture, hidden)
        try:
            cache = AscendDecodeKDALayer.from_native_cache(layer_cache)
        except ValueError as exc:
            raise UnsupportedNativeCapture(str(exc)) from exc
        conv_buf, state_pool = detach_zero_offset(cache.conv), detach_zero_offset(cache.temporal)
        a_3d, b_2d = a_in.reshape(tokens, heads, dim).contiguous(), beta_in.reshape(tokens, heads).contiguous()
        conv = record_glm53_flash_causal_conv(
            capture, qkv.contiguous(), self.conv_weight_t, conv_buf,
            metadata.query_start, metadata.conv_slots, metadata.accepted,
        )
        plane = heads * dim
        q, k, v = (p.reshape(tokens, heads, dim) for p in record_glm53_flash_verify_split(capture, conv, (plane, plane, plane)))
        if not (fused_params[2] == -5.0 and a_3d.dtype == torch.bfloat16 and b_2d.dtype in (torch.bfloat16, torch.float32) and a_3d.is_contiguous() and b_2d.is_contiguous()):
            raise UnsupportedNativeCapture(f"GLM-5.3-Flash fused RecurrentKda unavailable at layer={self.layer_id}")
        out = record_glm53_flash_recurrent_kda_fused(
            capture, q, k, v, a_3d, b_2d, state_pool, metadata.bounds, metadata.indices, fused_params[0], fused_params[1],
        ).reshape(batch_size, width, heads, dim)
        out = mask_glm53_flash_kda(out, metadata.invalid, bindings.kda_zero)
        normed = record_glm53_flash_kda_onorm(capture, out.reshape(tokens, heads, dim), g_in.reshape(tokens, heads, dim).contiguous(), self.o_norm_weight_bf16)
        if packed_decode:
            normed = F.embedding(metadata.inverse_order, normed.reshape(tokens, plane))
        return tp_sum(record_glm53_flash_kda_o_proj(capture, normed.reshape(tokens, plane), self.o_weight, self.o_scale))


class Glm53FlashMLA:
    """Standalone per-layer RoPE0 MLA + IndexerKPool module (11 layers, zero host mutation)."""

    @staticmethod
    def validate_indexer(attn, layer_id):
        indexer = getattr(attn, "indexer", None)
        if (
            indexer is None or getattr(indexer, "index_kpool", None) != 4 or getattr(indexer, "index_topk", None) != 2048
            or not getattr(indexer, "index_kpool_compress", False) or getattr(indexer, "head_dim", None) != 128
            or getattr(indexer, "n_heads", None) != 32 or (getattr(indexer, "rope_head_dim", 0) > 0 and not getattr(indexer, "skip_rope", False))
        ):
            raise ValueError(f"GLM-5.3-Flash MLA requires RoPE0 KPool4/TopK2048 Indexer at layer={layer_id}")
        return indexer

    @classmethod
    def validate_weights(cls, attn, layer_id):
        from .glm53_flash_mtp import Glm53FlashDraftMLAProjections

        indexer = cls.validate_indexer(attn, layer_id)
        _extract_linear_weights(indexer.wq_b)
        wk, wp = getattr(indexer, "wk", None), getattr(indexer, "weights_proj", None)
        gate_w, ape = getattr(indexer, "index_kpool_compress_gate", None), getattr(indexer, "index_kpool_compress_ape", None)
        k_norm_w = getattr(getattr(indexer, "k_norm", None), "weight", None)
        if (
            wk is None or getattr(wk, "bias", None) is not None or not isinstance(wk_w := getattr(wk, "weight", None), torch.Tensor)
            or tuple(wk_w.shape) != (128, 4096) or wk_w.dtype != torch.bfloat16 or not wk_w.is_contiguous()
            or wp is None or getattr(wp, "bias", None) is not None or not isinstance(wp_w := getattr(wp, "weight", None), torch.Tensor)
            or tuple(wp_w.shape) != (32, 4096) or wp_w.dtype != torch.float32
            or not isinstance(gate_w, torch.Tensor) or tuple(gate_w.shape) != (128, 4096) or gate_w.dtype != torch.bfloat16 or not gate_w.is_contiguous()
            or wk_w.device != gate_w.device
            or not isinstance(ape, torch.Tensor) or tuple(ape.shape) != (4, 128) or ape.dtype != torch.float32
            or not isinstance(k_norm_w, torch.Tensor) or tuple(k_norm_w.shape) != (128,)
        ):
            raise ValueError(f"Unsupported GLM-5.3-Flash MLA indexer weights at layer={layer_id}")
        Glm53FlashDraftMLAProjections.validate_weights(attn)

    def __init__(self, attn, *, layer_id: int):
        from .glm53_flash_mtp import Glm53FlashDraftMLAProjections

        self.layer_id, self.scaling = layer_id, float(attn.scaling)
        self.mla_projections = Glm53FlashDraftMLAProjections(attn, max_rows=MAX_VERIFY_TOKENS, fused_qkv_split=True)
        indexer = self.validate_indexer(attn, layer_id)
        self.indexer, self.index_n_heads, self.index_head_dim = indexer, int(indexer.n_heads), int(indexer.head_dim)
        self.wq_b_weight, self.wq_b_scale = _extract_linear_weights(indexer.wq_b)
        self.weights_proj_weight_scaled = (indexer.weights_proj.weight.detach() * float(self.index_n_heads**-0.5)).contiguous()
        self.k_norm_weight = indexer.k_norm.weight.detach().float().contiguous()
        bias = getattr(indexer.k_norm, "bias", None)
        self.k_norm_bias = bias.detach().float().contiguous() if bias is not None else None
        eps = getattr(indexer.k_norm, "variance_epsilon", None)
        self.k_norm_eps = float(getattr(indexer.k_norm, "eps", 1e-6) if eps is None else eps)
        self.ape = indexer.index_kpool_compress_ape.detach()
        self.ape_rows = tuple(self.ape[r:r + 1].detach().contiguous().clone() for r in range(self.ape.shape[0]))
        self.fused_wk_gate = torch.cat([indexer.wk.weight.detach(), indexer.index_kpool_compress_gate.detach()], dim=0).contiguous()

    @property
    def borrowed_tensors(self) -> tuple[torch.Tensor, ...]:
        return (
            *self.mla_projections.borrowed, *self.indexer.parameters(), *self.indexer.buffers(),
            self.wq_b_weight, self.weights_proj_weight_scaled, self.ape, *self.ape_rows, self.fused_wk_gate,
            *(t for t in (self.wq_b_scale, self.k_norm_weight, self.k_norm_bias) if t is not None),
        )

    def _normalize_key(self, key):
        shape = (self.index_head_dim,)
        weight, bias = self.k_norm_weight, self.k_norm_bias
        if key.device.type == "npu" and key.dtype == torch.bfloat16 and bias is not None and weight.shape == bias.shape == shape:
            return torch.native_layer_norm(key, shape, weight, bias, self.k_norm_eps)[0]
        return cast_tensor(F.layer_norm(cast_tensor(key, weight.dtype), shape, weight, bias, self.k_norm_eps), key.dtype)

    def _project_key_gate(self, capture, hidden):
        from .glm53_flash_ops import record_glm53_flash_verify_split

        return record_glm53_flash_verify_split(capture, F.linear(hidden, self.fused_wk_gate), (128, 128))

    def _index_weights(self, capture, hidden):
        scaled = self.weights_proj_weight_scaled
        weights = F.linear(cast_tensor(hidden, scaled.dtype), scaled)
        return cast_tensor(weights, torch.bfloat16).contiguous()

    def forward(self, capture, hidden: torch.Tensor, bindings, tp_sum, *, pre_quant=None):
        from .glm53_flash_ops import record_glm53_flash_kpool_read

        tokens = bindings.tokens
        options = {"pre_quant": pre_quant} if pre_quant is not None else {}
        pool = bindings.full.token_to_kv_pool
        kv_cache, _ = pool.get_kv_buffer(self.layer_id)
        kv_cache_clean = detach_zero_offset(kv_cache)
        output_slots = bindings._output_slots()
        allow_fp8_write = (kv_cache_clean.dtype == FP8 and not bindings.decode_mode and 1 <= tokens <= 128
                           and bool(getattr(bindings, "fp8_tp8", False) or getattr(bindings, "fp8_verify_tp8", False)))
        if capture is not None and allow_fp8_write:
            options["kv_target"] = (kv_cache_clean, output_slots, bindings.dsa_kv_mask)
        topk_indices = getattr(bindings, "short_indices", None)
        q_lora, query, kv_update = self.mla_projections.prepare(
            hidden, need_index_query=topk_indices is None, capture=capture, **options,
        )
        router = getattr(pool, "layer_router", None)
        if router is not None:
            route = router.read(self.layer_id)
            index_view, index_layer = route.view, route.view_layer_id
        else:
            index_view, index_layer = pool, self.layer_id
        index_k_cache = detach_zero_offset(index_view.get_index_k_buffer(index_layer))
        tail_key, tail_score = (detach_zero_offset(t) for t in index_view.get_compress_tail_buffers(index_layer))
        quant = {}
        if index_k_cache.dtype == FP8:
            quant = dict(index_scale=detach_zero_offset(index_view.get_index_k_scale_buffer(index_layer)),
                         hadamard=index_view.indexer_hadamard_128)

        def _write_kpool():
            key, gate_score = self._project_key_gate(capture, hidden)
            norm_key = self._normalize_key(key)
            written_k = apply_glm53_flash_kpool_write(
                index_k_cache, norm_key, gate_score, tail_key, tail_score, self.ape, bindings.kpool,
                capture=capture, ape_rows=self.ape_rows, **quant,
            )
            if quant:
                written_k, quant["index_scale"] = written_k
            return written_k

        # 非 SHORT 模式需先落盘 KPool 再读 QLI 打分；SHORT 模式不读本层 KPool，后置到 Attention/o_proj 旁并发隐藏写延迟。
        if topk_indices is None:
            weights = self._index_weights(capture, hidden)
            idx_query = apply_linear(q_lora, self.wq_b_weight, self.wq_b_scale).view(tokens, self.index_n_heads, self.index_head_dim)
            written_index_k = _write_kpool()
            topk_indices = record_glm53_flash_kpool_read(
                capture, idx_query, weights, written_index_k, bindings.kpool_read.state,
                query_zero=bindings.kpool_read.query_zero, weights_zero=bindings.kpool_read.weights_zero, **quant,
            )
        written_kv = None
        if isinstance(kv_update, WrittenKV):
            written_kv = kv_update.cache
        elif kv_cache_clean.dtype == FP8:
            written_kv = write_fp8_kv(capture, kv_cache_clean, output_slots, bindings.dsa_kv_mask, kv_update)
        else:
            kv_mask = getattr(bindings, "dsa_kv_mask", None)
            if kv_mask is None:
                from bladert.graph.capture import UnsupportedNativeCapture

                raise UnsupportedNativeCapture(
                    f"GLM-5.3-Flash BF16 KV write requires dsa_kv_mask (layer={self.layer_id})"
                )
            written_kv = write_bf16_masked_kv(
                capture, kv_cache_clean.view(-1, 512), output_slots, kv_mask, kv_update.view(tokens, 512),
                context=f"GLM-5.3-Flash Verify (layer={self.layer_id})",
            )
        latent = self._sparse_attention(capture, bindings, query, written_kv.view_as(kv_cache_clean), topk_indices)
        local_out = self.mla_projections.finish_local(latent)
        if getattr(bindings, "short_indices", None) is not None:
            _write_kpool()
        return tp_sum(local_out)

    def _sparse_attention(self, capture, bindings, query, kv, indices):
        rows, heads, _ = query.shape
        md = bindings.full.forward_metadata
        short_3d = getattr(bindings, "short_indices_3d", None)
        indices_3d = short_3d if (short_3d is not None and indices is getattr(bindings, "short_indices", None)) else indices.unsqueeze(1)
        actual_q = _index_cast(bindings, md.actual_seq_lengths_q, torch.int32)
        if kv.dtype == FP8:
            zrope = getattr(bindings, "fp8_q_rope", None)
            return fp8_sparse_mla(
                capture, query, kv, indices_3d, md.block_tables,
                actual_q,
                _index_cast(bindings, md.seq_lens, torch.int32),
                scale=self.scaling, zero_rope=zrope,
                split_meta_cache=getattr(bindings, "_split_meta_cache", None),
                preload_weights=getattr(bindings, "single_request_schedule", False),
            )
        return _npu_sparse_mla(
            query, kv, indices_3d, md.block_tables,
            actual_q,
            _index_cast(bindings, md.seq_lens, torch.int32),
            bindings.full._a5_zero_rope(kv, (rows, heads, 64)),
            bindings.full._a5_zero_rope(kv, (*kv.shape[:-1], 64)),
            scale=self.scaling, capture=capture,
        )


class Glm53FlashDenseMLP:
    """GLM-5.3-Flash Dense MLP module (layers 0/1/2) accepting optional MXFP8 pre-quantized input."""

    def __init__(self, mlp, *, layer_id: int):
        self.layer_id, self.mlp, self.extracted = layer_id, mlp, extract_glm53_flash_mx_mlp_weights(mlp)
        if self.extracted is None:
            raise ValueError(f"GLM-5.3-Flash Dense MLP requires MXFP8 weights at layer={layer_id}")

    @property
    def borrowed_tensors(self) -> tuple[torch.Tensor, ...]:
        return self.extracted[2:]

    def forward(self, capture, hidden: torch.Tensor, tp_sum, *, pre_quant: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
        if (fused := forward_glm53_flash_fused_mx_mlp(capture, self.mlp, hidden, extracted=self.extracted, pre_quant=pre_quant)) is not None:
            return tp_sum(fused)
        from bladert.graph.capture import UnsupportedNativeCapture

        raise UnsupportedNativeCapture(f"GLM-5.3-Flash Dense layer={self.layer_id} requires fused MXFP8 MLP")


class Glm53FlashMoE:
    """GLM-5.3-Flash Sparse MoE module (layers 3..44) backed by zero-patch Glm53FlashLocalMoE."""

    def __init__(self, mlp, *, layer_id: int):
        self.layer_id = layer_id
        self.local_moe = Glm53FlashLocalMoE(mlp, max_rows=MAX_VERIFY_TOKENS)

    @property
    def borrowed_tensors(self) -> tuple[torch.Tensor, ...]:
        return self.local_moe.borrowed

    def forward(self, capture, hidden: torch.Tensor, tp_sum, *, allow_direct=True, allow_sparse=False,
                rms_quant=None, defer_finalize: bool = False, after_topk=None):
        del capture
        from sglang.srt.layers.moe.moe_runner.base import moe_output_buffer_ctx

        with moe_output_buffer_ctx(None):
            result = self.local_moe(
                hidden, allow_direct=allow_direct, allow_sparse=allow_sparse,
                rms_quant=rms_quant, defer_finalize=defer_finalize, after_topk=after_topk,
            )
        if defer_finalize and isinstance(result, DeferredMoeFinalize):
            return result
        return tp_sum(result)


class Glm53FlashDecoderLayer:
    """Per-layer DecoderLayer combining mHC + (KDA | MLA) + (DenseMLP | MoE)."""

    def __init__(self, layer, *, layer_id: int):
        self.layer_id = layer_id
        self.is_linear_attn = bool(getattr(layer, "is_linear_attn", False))
        self.is_sparse_mlp = bool(getattr(layer, "is_layer_sparse", True))
        self.mhc = Glm53FlashMhc(layer, layer_id=layer_id, is_sparse_mlp=self.is_sparse_mlp)
        self.attention = Glm53FlashKDA(layer.self_attn, layer_id=layer_id) if self.is_linear_attn else Glm53FlashMLA(layer.self_attn, layer_id=layer_id)
        self.mlp = Glm53FlashMoE(layer.mlp, layer_id=layer_id) if self.is_sparse_mlp else Glm53FlashDenseMLP(layer.mlp, layer_id=layer_id)
        self.uses_mla_mx = (
            type(self.attention) is Glm53FlashMLA
            and self.attention.mla_projections.qkv_a_scale is not None
            and self.attention.mla_projections.fused_qkv_split
        )

    @property
    def borrowed_tensors(self) -> tuple[torch.Tensor, ...]:
        return (*self.mhc.borrowed_tensors, *self.attention.borrowed_tensors, *self.mlp.borrowed_tensors)


class Glm53FlashMegaModel:
    """45-layer Target MegaModel captured and replayed directly by ``MegaGraphBackend``."""

    def __init__(
        self, *, layers: tuple[Glm53FlashDecoderLayer, ...], final_norm_weight: torch.Tensor,
        final_norm_eps: float, final_norm_bias: torch.Tensor | None, lm_head_weight: torch.Tensor,
        tp_sum, tp_size: int, tp_group_name: str | None, decode_mode: bool = False, valid_vocab_size=None,
    ):
        self.layers, self.final_norm_weight, self.final_norm_eps, self.final_norm_bias = layers, final_norm_weight, final_norm_eps, final_norm_bias
        self.lm_head_weight, self.tp_sum, self.tp_size, self.tp_group_name = lm_head_weight, tp_sum, tp_size, tp_group_name
        self.decode_mode, self.valid_vocab_size = decode_mode, valid_vocab_size
        seen, borrowed = set(), []
        for tensor in (*(t for layer in layers for t in layer.borrowed_tensors), final_norm_weight, final_norm_bias, lm_head_weight):
            if isinstance(tensor, torch.Tensor) and id(tensor) not in seen:
                seen.add(id(tensor)); borrowed.append(tensor)
        self.borrowed_tensors = tuple(borrowed)

    def clear_derived_caches(self) -> None:
        """在后端 cleanup 时释放各层按需派生的 KDA MX / Hi+Lo Dual-BF16 常量查找缓存（不影响已保活 Session 持有的张量）。"""
        for layer in self.layers:
            if isinstance(getattr(layer, "attention", None), Glm53FlashKDA):
                layer.attention._kda_mx_cache = None
            cache = getattr(getattr(layer, "mhc", None), "_phi_hilo_cache", None)
            if isinstance(cache, dict):
                cache.clear()

    @classmethod
    def from_sglang_model(cls, model, *, decode_mode: bool = False) -> Glm53FlashMegaModel:
        inner = getattr(model, "model", None)
        if inner is None or not (raw_layers := getattr(inner, "layers", None)):
            raise ValueError("GLM-5.3-Flash MegaModel requires non-empty model.model.layers")
        decoder_layers = tuple(Glm53FlashDecoderLayer(layer, layer_id=int(getattr(layer, "layer_id", idx))) for idx, layer in enumerate(raw_layers))
        from .glm53_flash_bridge import target_head_weight

        final_norm, lm_head_weight = inner.norm, target_head_weight(model)

        from sglang.srt.runtime_context import get_parallel

        from .glm53_flash_session import flash_tp_device_group
        from .glm53_flash_session import tp_sum as functional_tp_sum

        parallel = get_parallel()
        tp_group = parallel.tp_group
        tp_size = int(tp_group.world_size)
        tp_group_name = None if tp_size <= 1 else flash_tp_device_group(tp_group).group_name
        tp_sum_fn = (lambda v: v) if tp_size <= 1 else partial(functional_tp_sum, group_name=tp_group_name)
        return cls(
            layers=decoder_layers, final_norm_weight=final_norm.weight.detach(), final_norm_eps=float(final_norm.variance_epsilon),
            final_norm_bias=_effective_norm_bias(final_norm), lm_head_weight=lm_head_weight,
            tp_sum=tp_sum_fn, tp_size=tp_size, tp_group_name=tp_group_name, decode_mode=decode_mode,
            valid_vocab_size=getattr(getattr(model, "logits_processor", None), "valid_vocab_size", None),
        )

    def _embed(self, capture, bindings, input_ids: torch.Tensor) -> torch.Tensor:
        if (embedding := bindings.embedding) is None:
            raise RuntimeError("GLM-5.3-Flash MegaModel requires bindings.embedding")
        return embedding(input_ids)

    def _lm_head(self, capture, bindings, final_hidden: torch.Tensor):
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput

        from .glm53_flash_target_graph import pack_vocab_shards, vocab_gather

        retain_hidden = None if self.decode_mode else final_hidden
        if retain_hidden is not None and hasattr(capture, "retain_output"):
            capture.retain_output(retain_hidden)
        local_logits = None
        if capture is not None and final_hidden.device.type == "npu":
            from sgl_npu_mega.operators.ascendc.kda_conv_recurrent_onorm import try_kda_qkvbfg_proj

            local_logits = try_kda_qkvbfg_proj(capture, final_hidden, self.lm_head_weight)
        if local_logits is None:
            local_logits = F.linear(final_hidden, self.lm_head_weight)
        comm_log = getattr(bindings, "_recorded_comm_ops", None)
        agreed_p2p_vocab_ag = bool(getattr(bindings, "agreed_p2p_vocab_ag", False))
        valid_vocab_size = getattr(self, "valid_vocab_size", None)
        unpadded_vocab = valid_vocab_size is None or valid_vocab_size == self.tp_size * int(local_logits.shape[1])
        # TP8 Verify 优先走图内 64-AIV 纯 P2P 词表汇聚（<=2 MiB，覆盖 BS=1..8）；超 2 MiB 大批量（如 BS=16）走图内标准 vocab_gather。
        if capture is not None and self.tp_size > 1 and self.tp_group_name is not None and agreed_p2p_vocab_ag and unpadded_vocab:
            from sgl_npu_mega.operators.collectives import try_record_p2p_vocab_allgather_fp32

            p2p_full_fp32 = try_record_p2p_vocab_allgather_fp32(capture, local_logits, self.tp_group_name)
            if p2p_full_fp32 is not None:
                if comm_log is not None:
                    comm_log.append(("p2p_vocab_ag_fp32", tuple(local_logits.shape), str(local_logits.dtype)))
                return LogitsProcessorOutput(next_token_logits=p2p_full_fp32, hidden_states=retain_hidden)
        if self.tp_size > 1 and self.tp_group_name is not None:
            if comm_log is not None:
                comm_log.append(("vocab_gather", tuple(local_logits.shape), str(local_logits.dtype)))
            full_logits = pack_vocab_shards(local_logits, vocab_gather(local_logits, size=self.tp_size, group_name=self.tp_group_name), self.tp_size)
        else:
            full_logits = local_logits
        return LogitsProcessorOutput(next_token_logits=cast_tensor(full_logits, torch.float32), hidden_states=retain_hidden)

    def forward(self, bindings, capture):
        """Run the complete 45-layer forward pass inside an active Blade capture."""
        from bladert.graph.capture import layer_scope

        with layer_scope("embed"):
            hidden = self._embed(capture, bindings, bindings._runner_slot("input_ids"))
        residual = Glm53FlashMhc.expand_streams(hidden)
        kda_mx = getattr(bindings, "kda_mx", None) or {}
        with layer_scope(f"layer_{self.layers[0].layer_id}"):
            if self.layers[0].uses_mla_mx or self.layers[0].layer_id in kda_mx:
                attn_in, h_res_a, h_post_a, attn_quant = self.layers[0].mhc.attn_pre_mx(capture, residual)
            else:
                attn_quant = None
                attn_in, h_res_a, h_post_a = self.layers[0].mhc.attn_pre(capture, residual)
        last_idx = len(self.layers) - 1
        allow_direct_route = self.decode_mode or bindings.batch_size <= 16
        sparse_options = {}
        tp_size = getattr(self, "tp_size", 1)
        want_sparse_dual = (
            not self.decode_mode and 1 <= bindings.batch_size <= 16 and tp_size == 8
            and hidden.ndim == 2 and 1 <= hidden.shape[0] <= 128
            and hidden.shape[1] == 4096 and hidden.dtype == torch.bfloat16
        )
        if not self.decode_mode and 1 <= bindings.batch_size <= 16 and tp_size == 8:
            from .glm53_flash_ops import sparse_groups_enabled

            if sparse_groups_enabled(hidden.shape[0]):
                sparse_options["allow_sparse"] = True
        tp_group_name = getattr(self, "tp_group_name", None)
        use_fused_ar_post = (
            capture is not None and tp_size > 1 and tp_group_name is not None
            and hidden.device.type == "npu"
        )
        if use_fused_ar_post:
            from sgl_npu_mega.operators.ascendc.mhc_pre_sinkhorn import mhc_pre_fused_available
            from sgl_npu_mega.operators.collectives import try_record_all_reduce_mhc_post
            from .glm53_flash_session import mhc_row_align_enabled

            row_align = getattr(bindings, "agreed_row_align", None)
            if row_align is None:
                row_align = not self.decode_mode and mhc_row_align_enabled(hidden.shape, tp_size)
            pre4_ready = getattr(bindings, "agreed_pre4", None)
            if pre4_ready is None:
                pre4_ready = row_align and mhc_pre_fused_available(hidden.device)
            comm_log = getattr(bindings, "_recorded_comm_ops", None)
            from sgl_npu_mega.operators._device import capture_releases_intermediate

            release_mid = capture_releases_intermediate(capture)
            if comm_log is not None:
                comm_log.append(("release_mid", bool(release_mid)))

            identity_sum = lambda v: v  # noqa: E731
            use_fused_moe_ar = not self.decode_mode

            def _unpack_tail(fused_tuple, rows: int, tail_mode: str):
                if tail_mode == "rms":
                    return (fused_tuple[1], None)
                if tail_mode == "smx":
                    return (fused_tuple[1], Glm53FlashMhc._pack_mx(rows, fused_tuple[2], fused_tuple[3]))
                return (
                    fused_tuple[1],
                    Glm53FlashMhc._pack_mx(rows, fused_tuple[2], fused_tuple[3], fused_tuple[4], fused_tuple[5]),
                )

            def _reduce_and_post(local_out, res, h_res, h_post, *, next_phi=None, sinkhorn_tail=None):
                from bladert.graph.capture import UnsupportedNativeCapture

                is_moe = isinstance(local_out, DeferredMoeFinalize)
                src = local_out.shared if is_moe else local_out
                moe_payload = (local_out.routed, local_out.shared, local_out.topk_weights, local_out.inverse) if is_moe else None
                rows = src.shape[0]
                if sinkhorn_tail is not None and next_phi is not None:
                    fused_tail = try_record_all_reduce_mhc_post(
                        capture, src, res, h_res, h_post, tp_group_name,
                        row_align=row_align, next_phi=next_phi, moe_finalize=moe_payload,
                        sinkhorn_tail=sinkhorn_tail,
                    )
                    if isinstance(fused_tail, tuple):
                        tm = sinkhorn_tail[0]
                        if comm_log is not None:
                            comm_log.append((f"oneshot_row_pre4{'_moe' if is_moe else ''}_{tm}", tuple(src.shape), str(src.dtype)))
                        return fused_tail[0].view(rows, 16384), None, _unpack_tail(fused_tail, rows, tm)
                fused = try_record_all_reduce_mhc_post(
                    capture, src, res, h_res, h_post, tp_group_name,
                    row_align=row_align, moe_finalize=moe_payload,
                )
                if fused is not None:
                    if comm_log is not None:
                        tag = ("oneshot_row" if row_align else "p2p_mhc_post") + ("_moe" if is_moe else "")
                        comm_log.append((tag, tuple(src.shape), str(src.dtype)))
                    return fused.view(rows, 16384), None, None
                if is_moe:
                    # OneShot 中批量（如 BS=2/4）无 oneshot_moe 变体：先落盘原生 finalize 再走标准融合 AllReduce+MhcPost。
                    finalized = local_out.finalize()
                    fused = try_record_all_reduce_mhc_post(
                        capture, finalized, res, h_res, h_post, tp_group_name, row_align=row_align,
                    )
                    if fused is not None:
                        if comm_log is not None:
                            comm_log.append(("oneshot_row" if row_align else "p2p_mhc_post", tuple(src.shape), str(src.dtype)))
                        return fused.view(rows, 16384), None, None
                raise UnsupportedNativeCapture(
                    f"GLM-5.3-Flash TP8 requires fused AllReduce+MhcPost{'+MoEFinalize' if is_moe else ''}"
                )
        else:
            identity_sum = self.tp_sum
            _reduce_and_post = None
            pre4_ready = False
            release_mid = False
            use_fused_moe_ar = False

        def _post_step(
            local_out, res, h_res, h_post, next_mhc, weight_attr: str, norm_w_attr: str,
            eps_attr: str, bias_attr: str, *, dual_next: bool, tail_mode: str | None = None,
        ):
            if _reduce_and_post is None:
                return None, local_out, None
            if not (next_mhc is not None and getattr(next_mhc, bias_attr) is None and pre4_ready and (release_mid or not dual_next)):
                return _reduce_and_post(local_out, res, h_res, h_post)
            phi, alpha, bias = getattr(next_mhc, weight_attr)
            sinkhorn_tail = (
                (tail_mode, alpha, bias, getattr(next_mhc, norm_w_attr),
                 float(next_mhc.norm_eps), float(next_mhc.hc_eps), float(getattr(next_mhc, eps_attr)))
                if (row_align and tail_mode is not None) else None
            )
            return _reduce_and_post(local_out, res, h_res, h_post, next_phi=phi, sinkhorn_tail=sinkhorn_tail)

        for idx, layer in enumerate(self.layers):
            with layer_scope(f"layer_{layer.layer_id}"):
                attn_kwargs = (
                    {"pre_quant": attn_quant}
                    if (type(layer.attention) is Glm53FlashMLA or layer.layer_id in kda_mx) and attn_quant is not None
                    else {}
                )
                attn_local = layer.attention.forward(capture, attn_in, bindings, identity_sum, **attn_kwargs)
                use_sparse_dual = want_sparse_dual and layer.is_sparse_mlp and layer.mlp.local_moe.supports_shared_mx
                want_dense_mx = bool(not layer.is_sparse_mlp and getattr(layer.mhc, "_dense_rms_mx_enabled", False))
                ffn_tail_mode = "dmx" if use_sparse_dual else ("smx" if want_dense_mx else "rms")
                updated_a, attn_out, fused_a = _post_step(
                    attn_local, residual, h_res_a, h_post_a, layer.mhc,
                    "ffn_weights", "post_norm_weight", "post_norm_eps", "post_norm_bias",
                    dual_next=bool(use_sparse_dual or not layer.is_sparse_mlp),
                    tail_mode=ffn_tail_mode,
                )
                post_plan = None
                if (
                    getattr(bindings, "route_before_post", False) and use_sparse_dual
                    and fused_a is not None and updated_a is not None
                    and fused_a[1] is not None and len(fused_a[1]) == 4
                    and layer.mhc.post_norm_bias is None and updated_a.device.type == "npu"
                ):
                    post_plan = layer.mhc._plan_post_side_branch(capture, updated_a, layer.mhc.ffn_weights)
                if post_plan is not None:
                    emit_post = memoize(partial(layer.mhc._emit_post_side_branch, post_plan))
                    ffn_in, ffn_quant = fused_a
                    residual = updated_a
                else:
                    ffn_in, residual, h_res_f, h_post_f, ffn_quant = layer.mhc.attn_post_to_ffn_pre(
                        capture, attn_out, residual, h_res_a, h_post_a,
                        allow_dense_mxfp8=not layer.is_sparse_mlp, updated=updated_a,
                        pre_fused=fused_a, dual_mx=use_sparse_dual,
                    )
                if layer.is_sparse_mlp:
                    ffn_local = layer.mlp.forward(
                        capture, ffn_in, identity_sum, allow_direct=allow_direct_route,
                        defer_finalize=use_fused_moe_ar,
                        **({"after_topk": emit_post} if post_plan is not None else {}),
                        **sparse_options, **({"rms_quant": ffn_quant} if ffn_quant is not None else {}),
                    )
                else:
                    ffn_local = layer.mlp.forward(capture, ffn_in, identity_sum, pre_quant=ffn_quant)
                if post_plan is not None:
                    h_post_f, h_res_f = emit_post()
                next_layer = self.layers[idx + 1] if idx < last_idx else None
                next_attn_mx = bool(next_layer is not None and (next_layer.uses_mla_mx or next_layer.layer_id in kda_mx))
                updated_f, ffn_out, fused_f = _post_step(
                    ffn_local, residual, h_res_f, h_post_f,
                    None if next_layer is None else next_layer.mhc,
                    "attn_weights", "in_norm_weight", "in_norm_eps", "in_norm_bias",
                    dual_next=next_attn_mx,
                    tail_mode=("smx" if next_attn_mx else "rms") if next_layer is not None else None,
                )
                residual = updated_f if updated_f is not None else layer.mhc.apply_post(capture, ffn_out, residual, h_res_f, h_post_f)
                if next_layer is not None:
                    if next_attn_mx:
                        attn_in, h_res_a, h_post_a, attn_quant = next_layer.mhc.attn_pre_mx(
                            capture, residual, pre_fused=fused_f,
                        )
                    else:
                        attn_quant = None
                        attn_in, h_res_a, h_post_a = next_layer.mhc.attn_pre(
                            capture, residual, pre_fused=fused_f,
                        )
        with layer_scope("final_norm"):
            final_hidden = _rms_norm(Glm53FlashMhc.contract_streams(residual), self.final_norm_weight, self.final_norm_eps, bias=self.final_norm_bias)
        with layer_scope("lm_head"):
            return self._lm_head(capture, bindings, final_hidden)
