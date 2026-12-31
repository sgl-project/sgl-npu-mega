# SPDX-License-Identifier: Apache-2.0
"""Target model runtime for DeepSeek-V4.1-Flash BladeRT ABI-4 megakernels on Ascend 950 TP8."""

from __future__ import annotations

import ctypes as ct
import gc
import logging
import os
import time
import types
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F

from sgl_npu_mega.integration.env import env_flag

try:
    from sgl_npu_mega.integration.routing import all_admit as _routing_all_admit
except ImportError:
    _routing_all_admit = None

from .pack_cache import PackCache
from .weights import (
    D,
    E_TARGET,
    H_LOCAL,
    WORLD,
    _PTR,
    _OpCmdKeepalive,
    _SafetensorSliceReader,
    _alloc_aligned,
    _build_rope_table,
    _mx4_lut,
    _pack_fn_dual,
    _pack_head_mx4,
    _resolve_max_rope_len,
    get_or_init_direct_reduce,
    resolve_fused_ops_dir,
)

logger = logging.getLogger(__name__)

_ATTACHED_RUNTIME_ATTR = "_sgl_npu_mega_dsv41_rt"


def all_admit(local: bool) -> bool:
    """Collective TP8 admission vote; returns ``bool(local)`` when single-process."""
    if _routing_all_admit is not None and dist.is_initialized():
        return bool(_routing_all_admit(bool(local)))
    return bool(local)


def _collective_layer_cache_load(
    pack_cache: PackCache | None,
    layer_id: int,
    device: torch.device,
    required_keys: set[str],
) -> tuple[bool, dict[str, torch.Tensor] | None]:
    """Load one cached layer and vote across all TP ranks before MoE packing.

    Every rank enters ``all_admit`` (including ranks with caching disabled). On
    any rank miss, unused cached tensors are dropped before returning ``(False, None)``
    so all ranks enter collective MoE packing together.
    """
    cached = pack_cache.load_layer(layer_id, device) if pack_cache is not None else None
    local_hit = cached is not None and required_keys <= cached.keys()
    if not all_admit(local_hit):
        return False, None
    return True, cached


def _target_scratch_spec(t: int = 6) -> dict[str, tuple[torch.dtype, tuple[int, ...]]]:
    bf, fp, u8, i32 = torch.bfloat16, torch.float32, torch.uint8, torch.int32
    return dict(
        x=(bf, (t, D)),
        a=(u8, (1, D // 256, 4096)),
        sa=(u8, (1, D // 256, 128)),
        da=(u8, (6 * t, H_LOCAL * WORLD // 256, 4096)),
        dsa=(u8, (6 * t, H_LOCAL * WORLD // 256, 128)),
        ids=(i32, (2 * t, 8)),
        coeff=(fp, (t, 8)),
        up=(fp, (t, 6 * t, 2 * H_LOCAL * WORLD)),
        down=(fp, (t, 6 * t, D)),
        logits=(fp, (t, E_TARGET)),
        xq=(bf, (t, D)),
        shared_up=(fp, (t, 2 * H_LOCAL)),
        mid=(bf, (t, H_LOCAL)),
        shared=(fp, (t, D)),
        raw=(bf, (t, D)),
        tmp=(fp, (t, 40, 32)),
    )


class Dsv41TargetRuntime:
    """Packs all 40 DeepSeek-V4.1 Target layers and builds 1-segment BladeRT Verify GraphUnits."""

    def __init__(self, model: Any, model_path: str | Path, *, context_len: int | None = None):
        self.build_dir = resolve_fused_ops_dir()
        self.reducer = get_or_init_direct_reduce(self.build_dir)
        self.opcmd = self.reducer.opcmd
        self._opcmd_keep = _OpCmdKeepalive(4096)
        self.rank = self.reducer.rank
        self.device = self.reducer.device
        self._target_model = model
        self._last_capture_ctx: dict[str, Any] | None = None
        self._bladert_res_bufs: list[torch.Tensor] | None = None
        self._last_assign_draft_slice: Any = None

        # Multi-batch grouped-expert Target MoE (used for eager prefill, fallback, and native capture)
        u32, u64, i32, f32 = ct.c_uint32, ct.c_uint64, ct.c_int, ct.c_float
        moe_mb_so = (self.build_dir / "libmoe_mb.so").resolve(strict=True)
        mb_lib = ct.CDLL(str(moe_mb_so))
        mb_fn = mb_lib.project_ffn_tp8_mb
        mb_ws_fn = mb_lib.moe_mb_ws_misc_bytes
        mb_ws_fn.argtypes = []
        mb_ws_fn.restype = u64
        mb_fn.argtypes = [
            ct.POINTER(_PTR), u32, u32, u32, f32, f32, f32, f32, ct.POINTER(_PTR), _PTR,
        ]
        mb_fn.restype = i32
        ws_misc_bytes = int(mb_ws_fn())
        self.moe_mb_lib = mb_lib
        self.moe_mb_fn = mb_fn
        self.moe_mb_fn_ptr = ct.cast(mb_fn, _PTR).value

        dev = self.device
        self.mb_ws_misc = _alloc_aligned((ws_misc_bytes,), torch.uint8, dev, 64)
        self.mb_ws_a_task = _alloc_aligned((384, 20, 4096), torch.uint8, dev, 64)
        self.mb_ws_sa_task = _alloc_aligned((384, 20, 128), torch.uint8, dev, 64)
        self.mb_out_bf16 = _alloc_aligned((64, D), torch.bfloat16, dev, 64)
        self.mb_next_post = _alloc_aligned((64, 4), torch.float32, dev, 64)
        self.mb_next_comb = _alloc_aligned((64, 4, 4), torch.float32, dev, 64)
        self.mb_h_in = _alloc_aligned((64, 4, D), torch.bfloat16, dev, 64)
        self.mb_attn_bf16_in = _alloc_aligned((64, D), torch.bfloat16, dev, 64)
        self.mb_attn_f32_in = _alloc_aligned((64, D), torch.float32, dev, 64)
        self.mb_post_in = _alloc_aligned((64, 4), torch.float32, dev, 64)
        self.mb_comb_in = _alloc_aligned((64, 4, 4), torch.float32, dev, 64)
        self.mb_pre_in = _alloc_aligned((64, 4), torch.float32, dev, 64)
        self._moe_mb_logged = False

        # Out-of-graph 1-AIV extend cache-loc assignment helper
        bridge_so = self.build_dir / "libpa_kv_bridge.so"
        self.pa_bridge_lib = None
        self.pa_assign_extend_fn = None
        self.pa_assign_extend_ptr = 0
        if bridge_so.is_file():
            self.pa_bridge_lib = ct.CDLL(str(bridge_so.resolve(strict=True)))
            fn_ae = getattr(self.pa_bridge_lib, "run_pa_assign_extend_uniform", None)
            if fn_ae is not None:
                fn_ae.argtypes = [ct.POINTER(_PTR), u32, u32, u32, u32, u32, _PTR]
                fn_ae.restype = i32
                self.pa_assign_extend_fn = fn_ae
                self.pa_assign_extend_ptr = ct.cast(fn_ae, _PTR).value

        # Shared workspaces for BladeRT SB (BS=1) and MB (BS=2..8) Target Verify kernels
        from sgl_npu_mega.operators.ascendc import draft_native as dn

        self.attn_mb_ws = _alloc_aligned((dn.ATTN_MB_WS_BYTES,), torch.uint8, dev, 64)
        self.attn_mb_ws.zero_()
        self.hc_tmp = _alloc_aligned((106496,), torch.float32, dev, 64)
        self.engram_fused: dict[str, Any] | None = None
        self.fused_tap_layers: set[int] = set()
        self.head_norm_f32: torch.Tensor | None = None
        self.head_norm_bf16: torch.Tensor | None = None
        self.head_eps: float = 1e-6
        self.lm_b_mx4: torch.Tensor | None = None
        self.lm_w_bf16: torch.Tensor | None = None
        self.lm_n_local: int = 0
        self.lm_v_start: int = 0
        self.lm_top1_ids: torch.Tensor | None = None
        self._greedy_verify_epilogue_hooked = False
        self._pending_bladert_meta: dict[Any, tuple[Any, Any]] = {}
        self._active_bladert_meta: dict[Any, tuple[Any, Any]] = {}
        self.onehot_8 = _alloc_aligned((64, 4), torch.float32, dev, 64)
        self.onehot_8.zero_()
        self.onehot_8[:, 0] = 1.0
        self._vmeta_cmp_c2 = _alloc_aligned((16,), torch.int32, dev, 32)
        self._vmeta_res_c2 = _alloc_aligned((16,), torch.int32, dev, 32)

        base_model = model.model
        layers = base_model.layers
        n_layers = len(layers)

        lut_buf = _mx4_lut(dev)
        self.shared_scratch: dict[str, torch.Tensor] = {}
        for k, (dt, shp) in _target_scratch_spec(6).items():
            buf = _alloc_aligned(shp, dt, dev, 64)
            if k in ("a", "da"):
                buf.zero_()
            elif k in ("sa", "dsa"):
                buf.fill_(127)
            self.shared_scratch[k] = buf

        # Free SGLang's 320-padded MoE + shared_expert weights across all 40 layers first
        # so HBM has ~60 GiB headroom during sym-288 packing.
        freed_bytes = 0
        for layer in layers:
            mlp = getattr(layer, "mlp", None)
            if mlp is None:
                continue
            experts = getattr(mlp, "experts", None)
            if experts is not None:
                for attr in ("w13_weight", "w2_weight", "w13_weight_scale_inv", "w2_weight_scale_inv"):
                    param = getattr(experts, attr, None)
                    if param is not None and isinstance(param, torch.Tensor) and param.numel() > 0:
                        freed_bytes += param.numel() * param.element_size()
                        param.data = torch.empty(0, dtype=param.dtype, device=dev)
            shared = getattr(mlp, "shared_experts", None)
            if shared is not None:
                for proj_name in ("gate_up_proj", "down_proj"):
                    proj = getattr(shared, proj_name, None)
                    if proj is None:
                        continue
                    for attr in ("weight", "weight_scale_inv"):
                        param = getattr(proj, attr, None)
                        if param is not None and isinstance(param, torch.Tensor) and param.numel() > 0:
                            freed_bytes += param.numel() * param.element_size()
                            param.data = torch.empty(0, dtype=param.dtype, device=dev)
        gc.collect()
        torch.npu.empty_cache()
        if self.rank == 0:
            free_gb, total_gb = (x / (1024**3) for x in torch.npu.mem_get_info())
            logger.info(
                "[sgl_npu_mega][dsv41] Freed %.2f GiB SGLang MoE weights "
                "(HBM free=%.2f/%.2f GiB); packing 40 layers sym-288",
                freed_bytes / (1024**3), free_gb, total_gb,
            )

        self.pa_attn_layers: dict[int, dict[str, Any]] = {}
        hf_cfg = getattr(base_model, "config", None) or getattr(model, "config", None)
        if hasattr(hf_cfg, "text_config"):
            hf_cfg = hf_cfg.text_config
        raw_idx_ids = getattr(hf_cfg, "index_source_layer_ids", None)
        if raw_idx_ids is not None:
            index_source_ids = {int(i) for i in raw_idx_ids}
        else:
            index_source_ids = {
                i for i, lyr in enumerate(layers) if getattr(lyr.self_attn, "indexer", None) is not None
            }
        self.index_source_ids = index_source_ids
        self.idx_q_layers: dict[int, dict[str, Any]] = {}
        self._idx_rope_cache: dict[int, torch.Tensor] = {}

        self.pa_lut_fp8 = (
            torch.arange(256, dtype=torch.uint8, device="cpu")
            .view(torch.float8_e4m3fn)
            .float()
            .to(dev)
            .contiguous()
        )
        fp4_vals = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
        self.pa_lut_fp4 = _alloc_aligned((64,), torch.float32, dev, 64)
        self.pa_lut_fp4.zero_()
        self.pa_lut_fp4[:16].copy_(torch.tensor(fp4_vals, dtype=torch.float32))
        self.pa_ring = _alloc_aligned((128, 512), torch.bfloat16, dev, 64)
        self.pa_ring.zero_()
        self.pa_win_mask = _alloc_aligned((128,), torch.float32, dev, 64)
        self.pa_cp = _alloc_aligned((6, 512, 512), torch.bfloat16, dev, 64)
        self.pa_cp.zero_()
        self.pa_cmp_mask = _alloc_aligned((6, 512), torch.float32, dev, 64)
        self.pa_attn_ws = _alloc_aligned((6 * 1024 * 1024,), torch.uint8, dev, 64)
        self.pa_attn_ws.zero_()
        max_rope_len = _resolve_max_rope_len(hf_cfg, context_len)
        self.rope_uncomp = _build_rope_table(hf_cfg, False, max_rope_len, dev)
        self.rope_comp = _build_rope_table(hf_cfg, True, max_rope_len, dev)

        t_pack0 = time.perf_counter()
        pack_cache = PackCache.open(
            model_path,
            self.rank,
            world=WORLD,
            flags={
                "normal_attn_pa": True,
                "indexed_hybrid": True,
                "fused_index_q": True,
            },
        )
        if self.rank == 0:
            if pack_cache is None:
                logger.info("[sgl_npu_mega][dsv41] Pack cache disabled")
            else:
                logger.info("[sgl_npu_mega][dsv41] Pack cache %s", pack_cache.root)

        reader = _SafetensorSliceReader(model_path)
        self.moe_layers: list[dict[str, Any]] = []
        self.hc_layers: list[dict[str, Any]] = []
        cache_hits = 0
        moe_keys = {"b", "sb", "db", "dsb", "shup", "shdown"}
        attn_keys = ("b_in", "sb_in", "b_q", "sb_q", "b_a", "sb_a", "b_b", "sb_b")
        try:
            for idx, layer in enumerate(layers):
                sa = layer.self_attn
                idxer = getattr(sa, "indexer", None) if idx in index_source_ids else None
                needs_idx_q = (
                    idxer is not None
                    and int(getattr(idxer, "n_heads", 0)) == 32
                    and int(getattr(idxer, "index_head_dim", 0)) == 128
                    and int(getattr(idxer, "rope_head_dim", 0)) == 64
                )
                required_keys = moe_keys | set(attn_keys)
                if needs_idx_q:
                    required_keys = required_keys | {"b_idx_q", "sb_idx_q"}

                layer_from_cache, cached = _collective_layer_cache_load(
                    pack_cache, idx, dev, required_keys
                )

                if layer_from_cache:
                    b, sb, db, dsb = cached["b"], cached["sb"], cached["db"], cached["dsb"]
                    shup, shdown = cached["shup"], cached["shdown"]
                else:
                    b, sb, db, dsb, shup, shdown = reader.load_layer_tp8_moe(
                        idx, self.rank, dev, group=self.reducer.device_group
                    )

                gate = layer.mlp.gate
                gate_w = gate.weight.data.to(torch.bfloat16).contiguous()
                bias = _alloc_aligned((768,), torch.float32, dev, 64)
                bias.zero_()
                bias[:E_TARGET].copy_(gate.e_score_correction_bias.data.float())

                ffn_fn = _alloc_aligned((24, 4 * D), torch.float32, dev, 64)
                ffn_fn.copy_(layer.hc_ffn_fn.data.float())
                ffn_fn_dual = _pack_fn_dual(layer.hc_ffn_fn.data)
                ffn_base = _alloc_aligned((32,), torch.float32, dev, 64)
                ffn_base.zero_()
                ffn_base[:24].copy_(layer.hc_ffn_base.data.float())
                ffn_scale = _alloc_aligned((8,), torch.float32, dev, 64)
                ffn_scale.zero_()
                ffn_scale[:3].copy_(layer.hc_ffn_scale.data.float().flatten()[:3])
                ffn_norm = _alloc_aligned((D,), torch.float32, dev, 64)
                ffn_norm.copy_(layer.post_attention_layernorm.weight.data.float())

                v: dict[str, torch.Tensor] = dict(self.shared_scratch)
                v.update(
                    gate=gate_w, bias=bias, shup=shup, shdown=shdown,
                    b=b, sb=sb, db=db, dsb=dsb,
                    fn=ffn_fn, fn_dual=ffn_fn_dual, base=ffn_base, scale=ffn_scale, norm=ffn_norm,
                    table=lut_buf,
                )
                routed_scale = float(
                    getattr(layer.mlp, "routed_scaling_factor", None)
                    or getattr(gate, "routed_scaling_factor", 1.5)
                )
                hc_cfg = layer.hc_cfg
                scalars = (1.0, routed_scale, float(hc_cfg.eps), float(hc_cfg.rms_eps))
                mb_w_ptrs = (
                    v["gate"].data_ptr(), v["bias"].data_ptr(), v["shup"].data_ptr(), v["shdown"].data_ptr(),
                    v["b"].data_ptr(), v["sb"].data_ptr(), v["db"].data_ptr(), v["dsb"].data_ptr(),
                    v["table"].data_ptr(), v["fn_dual"].data_ptr(), v["base"].data_ptr(), v["scale"].data_ptr(),
                    v["norm"].data_ptr(),
                )
                self.moe_layers.append(dict(v=v, scalars=scalars, mb_w_ptrs=mb_w_ptrs))

                attn_base = _alloc_aligned((32,), torch.float32, dev, 64)
                attn_base.zero_()
                attn_base[:24].copy_(layer.hc_attn_base.data.float())
                attn_scale = _alloc_aligned((8,), torch.float32, dev, 64)
                attn_scale.zero_()
                attn_scale[:3].copy_(layer.hc_attn_scale.data.float().flatten()[:3])
                attn_norm = _alloc_aligned((D,), torch.float32, dev, 64)
                attn_norm.copy_(layer.input_layernorm.weight.data.float())
                hc_entry: dict[str, Any] = dict(
                    fn_dual=_pack_fn_dual(layer.hc_attn_fn.data),
                    base=attn_base,
                    scale=attn_scale,
                    norm=attn_norm,
                    eps=float(hc_cfg.eps),
                    rms_eps=float(hc_cfg.rms_eps),
                    rounds=int(hc_cfg.sinkhorn_iters),
                )
                if idx == 0:
                    hc_entry["y"] = _alloc_aligned((64, D), torch.bfloat16, dev, 64)
                self.hc_layers.append(hc_entry)

                packed_layer = {
                    "b": b, "sb": sb, "db": db, "dsb": dsb, "shup": shup, "shdown": shdown,
                }
                if layer_from_cache:
                    mxw = {name: cached[name] for name in attn_keys}
                else:
                    mxw = reader.load_layer_tp8_normal_attn(idx, self.rank, dev)
                packed_layer.update(mxw)
                c_ratio = int(getattr(sa, "compress_ratio", 0))
                sink_slice = getattr(sa, "_attn_sink_local_slice", slice(self.rank * 8, (self.rank + 1) * 8))
                sink_local = _alloc_aligned((8,), torch.float32, dev, 64)
                sink_local.copy_(sa.attn_sink.data[sink_slice].float())
                self.pa_attn_layers[idx] = dict(
                    **mxw,
                    qn=sa.q_norm.weight.data.to(torch.bfloat16).contiguous(),
                    kn=sa.kv_norm.weight.data.to(torch.bfloat16).contiguous(),
                    sink=sink_local,
                    table=self.rope_comp if c_ratio > 0 else self.rope_uncomp,
                    compress_ratio=c_ratio,
                    eps=float(getattr(sa, "eps", hc_cfg.rms_eps)),
                )
                if needs_idx_q:
                    if layer_from_cache:
                        b_iq, sb_iq = cached["b_idx_q"], cached["sb_idx_q"]
                    else:
                        b_iq, sb_iq = reader._load_proj_mx8_slice(
                            (f"layers.{idx}.attn.indexer.wq_b",), None, self.rank, 128, dev
                        )
                    packed_layer["b_idx_q"] = b_iq
                    packed_layer["sb_idx_q"] = sb_iq
                    w_proj = idxer.weights_proj.weight.data.to(torch.bfloat16).contiguous()
                    fc = getattr(sa, "freqs_cis", None)
                    if fc is not None and fc.is_complex() and int(fc.shape[-1]) == 32:
                        fcid = id(fc)
                        rtbl = self._idx_rope_cache.get(fcid)
                        if rtbl is None:
                            rtbl = torch.stack((fc.real.float(), fc.imag.float()), dim=1).contiguous().to(dev)
                            self._idx_rope_cache[fcid] = rtbl
                    else:
                        rtbl = self.pa_attn_layers[idx]["table"]
                    if (
                        getattr(idxer, "_dsv41_knorm_f32", None) is None
                        and getattr(idxer, "k_norm", None) is not None
                    ):
                        idxer._dsv41_knorm_f32 = idxer.k_norm.weight.data.to(torch.float32).contiguous()
                    self.idx_q_layers[idx] = dict(
                        b_idx_q=b_iq,
                        sb_idx_q=sb_iq,
                        w_proj=w_proj,
                        table=rtbl,
                        hw_scale=float(idxer.head_weight_scale),
                    )

                if layer_from_cache:
                    cache_hits += 1
                elif pack_cache is not None and pack_cache.writable:
                    try:
                        pack_cache.save_layer(idx, packed_layer)
                    except (OSError, RuntimeError) as exc:
                        if self.rank == 0:
                            logger.warning(
                                "[sgl_npu_mega][dsv41] Pack cache save failed for layer %d: %s",
                                idx, exc,
                            )
                        pack_cache.writable = False
                if self.rank == 0 and (idx + 1) % 10 == 0:
                    free_gb, total_gb = (x / (1024**3) for x in torch.npu.mem_get_info())
                    logger.info(
                        "[sgl_npu_mega][dsv41] Packed %d/%d layers in %.1fs "
                        "(HBM used=%.2f/%.2f GiB, cache hits=%d)",
                        idx + 1, n_layers, time.perf_counter() - t_pack0,
                        total_gb - free_gb, total_gb, cache_hits,
                    )
            self._init_fused_engram(model, reader)
            self._init_fused_tap(model)
        finally:
            reader.close()
        gc.collect()
        torch.npu.empty_cache()
        if self.rank == 0:
            free_gb, total_gb = (x / (1024**3) for x in torch.npu.mem_get_info())
            logger.info(
                "[sgl_npu_mega][dsv41] Packed 40 Target layers in %.1fs "
                "(sym-288 MoE + %dx PA-Attn%s) | HBM used=%.2f/%.2f GiB, cache hits=%d/%d",
                time.perf_counter() - t_pack0,
                len(self.pa_attn_layers),
                " + OpCommand" if self.opcmd.enabled else "",
                total_gb - free_gb, total_gb, cache_hits, n_layers,
            )

    def _init_fused_engram(self, model: Any, reader: _SafetensorSliceReader) -> bool:
        """Pack TP8-sharded L1+L14 Engram WKV and 4-gram hash tables for BladeRT."""
        base_model = model.model
        hasher = getattr(base_model, "engram_hasher", None)
        if hasher is None or getattr(base_model, "engram_gate_basis", None) is not None:
            return False
        if (
            int(getattr(hasher, "max_ngram_size", 0)) != 4
            or hasher.token_map.dtype != torch.int64
            or hasher.multipliers.dtype != torch.int64
            or hasher.primes.dtype != torch.int64
            or hasher.offsets.dtype != torch.int64
            or tuple(hasher.multipliers.shape) != (2, 4)
            or tuple(hasher.primes.shape) != (2, 3, 8)
            or tuple(hasher.offsets.shape) != (2, 24)
        ):
            return False
        elayers = [
            (i, lyr.engram)
            for i, lyr in enumerate(base_model.layers)
            if getattr(lyr, "engram", None) is not None
        ]
        if len(elayers) != 2:
            return False
        for _, eng in elayers:
            emb = eng.embed
            if (
                emb.mxfp4
                or emb.host_table is not None
                or emb.peer is not None
                or emb.dim != 256
                or emb.weight.dtype != torch.float8_e4m3fn
                or not emb.weight.is_contiguous()
                or not emb.scale.is_contiguous()
                or (emb.scale.data_ptr() & 31) != 0
            ):
                return False

        def _pack_wkv_3200x6144_nz(codes: torch.Tensor, s: torch.Tensor, block: int) -> torch.Tensor:
            rows_n, k_n = codes.shape
            if block == 32:
                scales_32 = s.unsqueeze(1).expand(rows_n // 32, 32, k_n // 32).reshape(rows_n, k_n // 32)
            elif block == 128:
                scales_32 = (
                    s.unsqueeze(1)
                    .unsqueeze(3)
                    .expand(rows_n // 128, 128, k_n // 128, 4)
                    .reshape(rows_n, k_n // 32)
                )
            else:
                raise ValueError(f"unsupported WKV block size {block}")

            def _pack_q(c_sl: torch.Tensor, s_sl: torch.Tensor, w_tn: int) -> torch.Tensor:
                w_nt = c_sl.shape[0] // w_tn
                w_n16 = w_tn // 16
                bt = (
                    c_sl.reshape(w_nt, w_n16, 16, 24, 8, 32)
                    .permute(0, 3, 4, 1, 2, 5)
                    .contiguous()
                    .view(w_nt, 4, 6 * w_tn * 256)
                )
                st = (
                    s_sl.reshape(w_nt, w_n16, 16, 24, 4, 2)
                    .permute(0, 3, 1, 4, 2, 5)
                    .contiguous()
                    .view(w_nt, 4, 6 * ((w_tn * 256) // 32))
                )
                wb_off = 4096 if w_tn == 80 else 3072
                st_pad = (
                    F.pad(st, (0, wb_off - st.shape[-1]), value=127)
                    if wb_off > st.shape[-1]
                    else st
                )
                return torch.cat([st_pad, bt], dim=-1).permute(1, 0, 2).contiguous()

            w0 = _pack_q(codes[0:1024], scales_32[0:1024], 64).view(-1)
            w1 = _pack_q(codes[1024:2048], scales_32[1024:2048], 64).view(-1)
            w2_80 = _pack_q(codes[2048:2688], scales_32[2048:2688], 80).view(4, -1)
            w2_64 = _pack_q(codes[2688:3200], scales_32[2688:3200], 64).view(4, -1)
            w2 = torch.cat([w2_80, w2_64], dim=1).contiguous().view(-1)
            return torch.cat([w0, w1, w2], dim=0).contiguous()

        dev = self.device
        b_banks: list[torch.Tensor] = []
        bounds_bufs: list[torch.Tensor] = []
        qk_bufs: list[torch.Tensor] = []
        tables: list[tuple[torch.Tensor, torch.Tensor]] = []
        layer_map: dict[int, int] = {}

        for eidx, (lid, eng) in enumerate(elayers):
            layer_map[lid] = eidx
            raw_w, _ = reader.get(f"layers.{lid}.engram.wkv.weight")
            raw_s, _ = reader.get(f"layers.{lid}.engram.wkv.scale")
            n_tot, k_tot = int(raw_w.shape[0]), int(raw_w.shape[1])
            block = k_tot // int(raw_s.shape[1])
            n_loc = n_tot // WORLD
            if n_loc != 3200 or k_tot != 6144:
                return False
            r0 = self.rank * n_loc
            codes = raw_w[r0 : r0 + n_loc].view(torch.uint8).contiguous()
            sc = raw_s[r0 // block : (r0 + n_loc) // block].view(torch.uint8).contiguous()
            b_banks.append(_pack_wkv_3200x6144_nz(codes, sc, block).to(dev).contiguous())
            del codes, sc

            local_pair = torch.tensor(
                [int(eng.embed.row_start), int(eng.embed.row_start + eng.embed.rows)],
                dtype=torch.int32,
                device=dev,
            )
            all_pairs = [torch.empty_like(local_pair) for _ in range(WORLD)]
            dist.all_gather(all_pairs, local_pair, group=self.reducer.device_group)
            b_host = [int(p[0].item()) for p in all_pairs] + [int(all_pairs[-1][1].item())]
            b_dev = _alloc_aligned((16,), torch.int32, dev, 64)
            b_dev.zero_()
            b_dev[: WORLD + 1].copy_(torch.tensor(b_host, dtype=torch.int32, device=dev))
            bounds_bufs.append(b_dev)

            qk = _alloc_aligned((4, D), torch.float32, dev, 64)
            qk.copy_((eng.q_weight.data.float() * eng.k_weight.data.float()).contiguous())
            qk_bufs.append(qk)
            tables.append((eng.embed.weight.data.view(torch.uint8), eng.embed.scale.data.view(torch.uint8)))

        from sglang.srt.managers.req_types import MM_PAD_SHIFT_VALUE

        tmap = hasher.token_map.contiguous()
        mult_c = _alloc_aligned((2, 4), torch.int64, dev, 64)
        mult_c.copy_(hasher.multipliers)
        pr_c = _alloc_aligned((2, 24), torch.int64, dev, 64)
        pr_c.copy_(hasher.primes.reshape(2, 24))
        off_c = _alloc_aligned((2, 24), torch.int64, dev, 64)
        off_c.copy_(hasher.offsets.reshape(2, 24))
        img_id = -1 if hasher.image_token_id is None else int(hasher.image_token_id)
        hash_cfg = dict(
            tmap=tmap,
            mult=mult_c,
            primes=pr_c,
            offsets=off_c,
            pad_id=int(hasher.pad_id),
            image_token_id=img_id,
            mm_pad_shift=int(MM_PAD_SHIFT_VALUE),
            vocab_size=int(tmap.numel()),
        )
        self.engram_fused = dict(
            hash_cfg=hash_cfg,
            b0=b_banks[0],
            b1=b_banks[1],
            bounds0=bounds_bufs[0],
            bounds1=bounds_bufs[1],
            t0=tables[0][0],
            s0=tables[0][1],
            t1=tables[1][0],
            s1=tables[1][1],
            qk=qk_bufs,
            layer_map=layer_map,
        )
        if self.rank == 0:
            logger.info("[sgl_npu_mega][dsv41] Packed Engram weights for layers %s", sorted(layer_map))
        return True

    def _init_fused_tap(self, model: Any) -> bool:
        """Record DSPARK aux hidden tap layers (L37/L38/L39) for BladeRT fusion."""
        base_model = model.model
        taps = list(getattr(base_model, "dspark_layers_to_capture", (37, 38, 39)) or ())
        if len(taps) != 3:
            return False
        for lid in taps:
            if lid <= 0 or lid not in self.pa_attn_layers or lid in self.index_source_ids:
                return False
        self.fused_tap_layers = set(taps)
        return True

    def _run_moe_mb_chunk(
        self,
        layer_id: int,
        h: torch.Tensor,
        attn: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        pre: torch.Tensor,
        out_res: torch.Tensor,
        out_pre: torch.Tensor,
    ) -> None:
        rows = int(h.shape[0])
        entry = self.moe_layers[layer_id]
        scalars = entry["scalars"]
        attn_is_bf16 = attn.dtype == torch.bfloat16

        if h.dtype == torch.bfloat16 and h.is_contiguous() and (h.data_ptr() & 31) == 0:
            h_t = h
        else:
            self.mb_h_in[:rows].copy_(h.reshape(rows, 4, D))
            h_t = self.mb_h_in[:rows]

        if attn_is_bf16:
            if attn.is_contiguous() and (attn.data_ptr() & 31) == 0:
                attn_t = attn
            else:
                self.mb_attn_bf16_in[:rows].copy_(attn.reshape(rows, D))
                attn_t = self.mb_attn_bf16_in[:rows]
        else:
            if attn.dtype == torch.float32 and attn.is_contiguous() and (attn.data_ptr() & 31) == 0:
                attn_t = attn
            else:
                self.mb_attn_f32_in[:rows].copy_(attn.reshape(rows, D))
                attn_t = self.mb_attn_f32_in[:rows]

        if post.dtype == torch.float32 and post.is_contiguous() and (post.data_ptr() & 31) == 0:
            post_t = post
        else:
            self.mb_post_in[:rows].copy_(post.reshape(rows, 4))
            post_t = self.mb_post_in[:rows]

        if comb.dtype == torch.float32 and comb.is_contiguous() and (comb.data_ptr() & 31) == 0:
            comb_t = comb
        else:
            self.mb_comb_in[:rows].copy_(comb.reshape(rows, 4, 4))
            comb_t = self.mb_comb_in[:rows]

        if pre.dtype == torch.float32 and pre.is_contiguous() and (pre.data_ptr() & 31) == 0:
            pre_t = pre
        else:
            self.mb_pre_in[:rows].copy_(pre.reshape(rows, 4))
            pre_t = self.mb_pre_in[:rows]

        use_mte64 = bool(getattr(self.reducer, "has_mb64", False))
        # AttnIsBf16 | FusePost | WithComm | [MTE64]
        flags = (1 if attn_is_bf16 else 0) | 2 | 4 | (8 if use_mte64 else 0)
        p26 = (_PTR * 26)(
            *entry["mb_w_ptrs"],
            h_t.data_ptr(), attn_t.data_ptr(), post_t.data_ptr(), comb_t.data_ptr(), pre_t.data_ptr(),
            out_res.data_ptr(), self.mb_out_bf16.data_ptr(),
            out_pre.data_ptr(), self.mb_next_post.data_ptr(), self.mb_next_comb.data_ptr(),
            self.mb_ws_misc.data_ptr(), self.mb_ws_a_task.data_ptr(), self.mb_ws_sa_task.data_ptr(),
        )
        rank, win_arr = self.reducer.windows()
        if self.opcmd.enabled:
            self._opcmd_keep.extend((h_t, attn_t, post_t, comb_t, pre_t, out_res, out_pre))
            rc = self.opcmd.lib.opcmd_moe_ffn_mb(
                self.moe_mb_fn_ptr, p26, rows, rank, flags, *scalars, win_arr
            )
        else:
            stream = int(torch.npu.current_stream(self.device).npu_stream)
            rc = self.moe_mb_fn(p26, rows, rank, flags, *scalars, win_arr, _PTR(stream))
        if rc != 0:
            raise RuntimeError(f"libmoe_mb.so failed at L{layer_id} rows={rows} (rc={rc})")
        if not self._moe_mb_logged and self.rank == 0:
            self._moe_mb_logged = True
            logger.info("[sgl_npu_mega][dsv41] Active sym-288 MoE prefill/eager kernel (rows=%d)", rows)

    def run_moe_fused_post(
        self,
        layer_id: int,
        h: torch.Tensor,
        attn: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        pre: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run sym-288 MoE + fused mHC post-merge for any T (chunked by 64)."""
        t = int(h.shape[0])
        out_res = torch.empty((t, 4, D), dtype=torch.bfloat16, device=self.device)
        out_pre = torch.empty((t, 4), dtype=torch.float32, device=self.device)
        if t == 0:
            return out_res, out_pre
        for lo in range(0, t, 64):
            hi = min(t, lo + 64)
            self._run_moe_mb_chunk(
                layer_id, h[lo:hi], attn[lo:hi], post[lo:hi], comb[lo:hi], pre[lo:hi],
                out_res[lo:hi], out_pre[lo:hi],
            )
        return out_res, out_pre

    def install_layer_hooks(self, model: Any) -> None:
        """Bind sym-288 MoE (``libmoe_mb.so``) onto all 40 layers for eager prefill & fallback."""
        from sglang.srt.models import deepseek_v4_mhc as mhc

        rt = self
        for idx, layer in enumerate(model.model.layers):
            def _make_forward(lid: int):
                def _forward_hc_dsv41(
                    self_layer,
                    positions,
                    state,
                    input_ids,
                    forward_batch,
                    input_ids_global,
                ):
                    del input_ids, input_ids_global
                    if isinstance(state.streams, mhc.HcPending):
                        state = state.materialized(self_layer.hc_cfg)
                    residual = state.residual
                    x = mhc.combine(self_layer.attn_hc, state, None)
                    pre_for_ffn, attn_post, attn_comb = mhc.mix_stats_from_state(
                        self_layer.attn_hc, residual, state, None
                    )
                    state.release()
                    with self_layer.self_attn.maybe_use_decode_attn_tp(forward_batch):
                        y_attn = self_layer.self_attn(
                            x=x,
                            positions=positions,
                            forward_batch=forward_batch,
                            x_quant=None,
                            defer_all_reduce=False,
                        )
                    out_residual, ffn_next_pre = rt.run_moe_fused_post(
                        lid, residual, y_attn, attn_post, attn_comb, pre_for_ffn
                    )
                    return mhc.HcState(out_residual, ffn_next_pre)

                return _forward_hc_dsv41

            layer.forward_hc_pre_from_prev = types.MethodType(_make_forward(idx), layer)

    @staticmethod
    def _install_eager_mirrorless_fix(attn_backend: Any, rank: int, role_label: str) -> bool:
        """Backfill eager mirrorless SWA page table and final KV lengths on pre-#60182 SGLang."""
        if attn_backend is None or getattr(attn_backend, "_dsv41_eager_ml_hooked", False):
            return False
        if getattr(attn_backend, "_dsv41_device_seq_lens", False):
            return False
        if (
            getattr(attn_backend, "needs_cpu_seq_lens", True)
            and os.environ.get("SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS", "1") != "0"
        ):
            return False
        orig_init_fm = getattr(attn_backend, "init_forward_metadata", None)
        if orig_init_fm is None:
            return False
        logged_eml = [False]

        def _dsv41_eager_mirrorless_init_fm(self_b, forward_batch):
            orig_init_fm(forward_batch)
            if (
                forward_batch is None
                or getattr(forward_batch, "seq_lens_cpu", None) is not None
                or forward_batch.forward_mode.is_idle()
                or getattr(forward_batch, "ragged_verify_layout", None) is not None
            ):
                return
            fm = getattr(self_b, "forward_metadata", None)
            if fm is None:
                return
            fixed_any = False
            if (
                getattr(self_b, "is_hybrid_swa", False)
                and getattr(fm, "block_tables_swa", None) is None
                and getattr(self_b, "full_to_swa_index_mapping", None) is not None
            ):
                req_to_tok = getattr(self_b, "req_to_token", None)
                if req_to_tok is None and getattr(self_b, "req_to_token_pool", None) is not None:
                    req_to_tok = self_b.req_to_token_pool.req_to_token
                if req_to_tok is not None:
                    full_locs = req_to_tok[forward_batch.req_pool_indices, :: self_b.page_size]
                    fm.block_tables_swa = (
                        (self_b.full_to_swa_index_mapping[full_locs] // self_b.page_size)
                        .to(torch.int32)
                        .contiguous()
                    )
                    fm.swa_page_table = fm.block_tables_swa
                    fixed_any = True
            if (
                forward_batch.forward_mode.is_target_verify()
                and getattr(forward_batch, "spec_info", None) is not None
                and getattr(fm, "seq_lens_cpu_int", None) is None
            ):
                n_draft = int(forward_batch.spec_info.draft_token_num)
                prefix = forward_batch.seq_lens.to(torch.int32)
                fm.actual_seq_lengths_kv = torch.where(prefix > 0, prefix + n_draft, prefix)
                if hasattr(self_b, "_compute_kernel_metadata"):
                    fm.kernel_metadata = self_b._compute_kernel_metadata(forward_batch)
                fixed_any = True
            if fixed_any and hasattr(self_b, "_inject_layer_split_live_pages"):
                self_b._inject_layer_split_live_pages(forward_batch, fm)
            if fixed_any and not logged_eml[0] and rank == 0:
                logged_eml[0] = True
                logger.info(
                    "[sgl_npu_mega][dsv41] Active eager mirrorless SWA+KVLen backfill (%s, bs=%d)",
                    role_label, int(getattr(forward_batch, "batch_size", 0)),
                )

        attn_backend.init_forward_metadata = types.MethodType(
            _dsv41_eager_mirrorless_init_fm, attn_backend
        )
        attn_backend._dsv41_eager_ml_hooked = True
        return True

    def attach_attn_backend(self, attn_backend: Any) -> bool:
        """Install BladeRT Target capture observer and zero-launch replay metadata fast return."""
        if attn_backend is None or getattr(attn_backend, "_dsv41_target_meta_hooked", False):
            return False

        rt = self
        orig_init_in_graph = getattr(attn_backend, "init_forward_metadata_in_graph", None)
        if orig_init_in_graph is not None:
            def _capture_init_forward_metadata_in_graph(self_b, forward_batch):
                orig_init_in_graph(forward_batch)
                if not torch.npu.is_current_stream_capturing():
                    return
                fm = getattr(self_b, "forward_metadata", None)
                if fm is None or not getattr(fm, "dsv41_verify_metadata_in_graph", False):
                    return
                bs = int(getattr(forward_batch, "batch_size", 0))
                positions = forward_batch.positions.reshape(-1)
                t_tok = int(positions.numel())
                pos_c2 = getattr(fm, "positions_cmp_padding_c2", None)
                if (
                    1 <= bs <= 8
                    and t_tok == bs * 6
                    and forward_batch.forward_mode.is_target_verify()
                    and getattr(forward_batch, "ragged_verify_layout", None) is None
                    and pos_c2 is not None
                ):
                    for ratio in (1, 2):
                        attr = f"dsv41_cmp_topk_length_c{ratio}"
                        tl = getattr(fm, attr, None)
                        if tl is None or int(tl.shape[0]) != t_tok:
                            setattr(fm, attr, torch.empty((t_tok, 1), dtype=torch.int32, device=positions.device))
                    rt._last_capture_ctx = dict(
                        attn_backend=self_b,
                        fm=fm,
                        pool=self_b.token_to_kv_pool,
                        forward_batch=forward_batch,
                        bs=bs,
                        t_tok=t_tok,
                        page_size=int(self_b.page_size),
                        cand_block=int(self_b._dsv41_candidate_block_size),
                        cand_topk_blocks=int(self_b._dsv41_candidate_topk_blocks),
                        index_topk=int(self_b._dsv4_index_topk),
                        cap_c2=int(pos_c2.shape[0]),
                    )

            attn_backend.init_forward_metadata_in_graph = types.MethodType(
                _capture_init_forward_metadata_in_graph, attn_backend
            )

        orig_apply = getattr(attn_backend, "_apply_dsv4_graph_metadata", None)
        if orig_apply is not None:
            logged_zero_launch = [False]

            def _fast_target_apply_meta(self_b, *, metadata_key, forward_batch, in_capture):
                bs = int(getattr(forward_batch, "batch_size", 0))
                if (
                    not in_capture
                    and not getattr(self_b, "is_draft_worker", False)
                    and 1 <= bs <= 8
                    and forward_batch.forward_mode.is_target_verify()
                    and getattr(forward_batch, "ragged_verify_layout", None) is None
                    and not (getattr(forward_batch, "actual_forward_mode", None) or forward_batch.forward_mode).is_idle()
                    and metadata_key in self_b.graph_metadata
                ):
                    metadata = self_b.graph_metadata[metadata_key]
                    if getattr(metadata, "_dsv41_in_graph_replay_meta", False):
                        seq_lens_cpu = forward_batch.seq_lens_cpu
                        if seq_lens_cpu is not None:
                            n_tok = int(self_b._dsv4_graph_tokens_per_req)
                            sl_c = seq_lens_cpu[:bs].to(torch.int32)
                            fin_c = torch.where(sl_c > 0, sl_c + n_tok, sl_c)
                            metadata.seq_lens_cpu_int = self_b._seq_lens_cpu_int_view(bs)
                            metadata.seq_lens_cpu_int.copy_(fin_c)
                        self_b.forward_metadata = metadata
                        self_b.graph_mode = True
                        if not logged_zero_launch[0] and rt.rank == 0:
                            logged_zero_launch[0] = True
                            logger.info(
                                "[sgl_npu_mega][dsv41] Active zero-launch Target replay metadata (bs=%d)",
                                bs,
                            )
                        return
                return orig_apply(
                    metadata_key=metadata_key,
                    forward_batch=forward_batch,
                    in_capture=in_capture,
                )

            attn_backend._apply_dsv4_graph_metadata = types.MethodType(
                _fast_target_apply_meta, attn_backend
            )

        attn_backend._dsv41_target_meta_hooked = True
        Dsv41TargetRuntime._install_eager_mirrorless_fix(attn_backend, self.rank, "Target")
        if self.rank == 0:
            logger.info("[sgl_npu_mega][dsv41] Hooked Target BladeRT metadata observer + zero-launch replay")
        return True

    def _init_target_lm_head(self, model: Any) -> bool:
        """Pack MXFP4 LM head weights for BladeRT ``dsv41_vocab_top1_mx4_mb`` (shared with Draft)."""
        lm_head = getattr(model, "lm_head", None)
        if lm_head is None:
            return False
        shard = getattr(lm_head, "shard_indices", None)
        w = getattr(lm_head, "weight", None)
        if shard is None or w is None or w.data.dtype != torch.bfloat16 or not w.data.is_contiguous():
            return False
        v_start = int(shard.org_vocab_start_index)
        v_end = int(shard.org_vocab_end_index)
        n_local = v_end - v_start
        if n_local < 32 or (n_local & 31) != 0 or int(w.shape[0]) != n_local or int(w.shape[1]) != D:
            return False

        self.lm_b_mx4 = _pack_head_mx4(w.data, n_local)
        # Share packed MXFP4 LM head with Draft tail to avoid duplicate HBM.
        lm_head._dsv41_lm_b_mx4 = self.lm_b_mx4
        self.lm_w_bf16 = w.data[:n_local]
        self.lm_n_local = n_local
        self.lm_v_start = v_start
        self.lm_top1_ids = _alloc_aligned((64,), torch.int64, self.device, 64)
        if self.rank == 0:
            logger.info(
                "[sgl_npu_mega][dsv41] Packed Target MXFP4 LM head (N=%d, offset=%d)",
                n_local, v_start,
            )
        return True

    def _init_fused_head(self, model: Any) -> bool:
        """Pack final RMSNorm weights in FP32 (SB) and BF16 (MB) for BladeRT Target head."""
        base_model = getattr(model, "model", None)
        norm_mod = getattr(base_model, "norm", None) if base_model is not None else None
        norm_w = getattr(norm_mod, "weight", None) if norm_mod is not None else None
        if norm_w is None or int(norm_w.numel()) != D:
            return False
        dev = self.device
        self.head_norm_f32 = _alloc_aligned((D,), torch.float32, dev, 64)
        self.head_norm_f32.copy_(norm_w.data.float())
        self.head_norm_bf16 = _alloc_aligned((D,), torch.bfloat16, dev, 64)
        self.head_norm_bf16.copy_(norm_w.data.to(torch.bfloat16))
        self.head_eps = float(getattr(norm_mod, "variance_epsilon", getattr(norm_mod, "eps", 1e-6)))
        return True

    def attach_verify_epilogue(self, epilogue: Any) -> bool:
        """Observe ``DsparkVerifyEpilogue._static_epilogue`` static buffers during capture for BladeRT."""
        if self.lm_b_mx4 is None or epilogue is None or not hasattr(epilogue, "_static_epilogue"):
            return False
        if getattr(epilogue, "_dsv41_static_epi_hooked", False):
            self._greedy_verify_epilogue_hooked = True
            return True

        rt = self
        orig_static_epi = epilogue._static_epilogue

        def _dsv41_capture_static_epilogue(self_e, out, forward_batch) -> None:
            if torch.npu.is_current_stream_capturing() and rt._last_capture_ctx is not None:
                bs = int(forward_batch.batch_size)
                t_cand = int(forward_batch.input_ids.numel())
                ctx = self_e.commit_ctx
                kv_inj = getattr(ctx, "kv_injector", None) if ctx is not None else None
                draft_model = getattr(ctx, "draft_model", None) if ctx is not None else None
                sd = getattr(draft_model, "_dsv41_draft_seed_state", None) if draft_model is not None else None
                if (
                    rt._last_capture_ctx.get("bs") == bs
                    and self_e.stride == 6
                    and t_cand == bs * 6
                    and not self_e.simulate_fold
                    and self_e.simulated_num_correct_drafts is None
                    and not self_e._draft_folds_static_commit
                    and self_e.folds_static_commit
                    and ctx is not None
                    and kv_inj is not None
                    and sd is not None
                    and getattr(kv_inj, "draft_kv_ring", None) is None
                    and getattr(kv_inj, "swa_ring_size", None) is None
                    and not (self_e._post_fold and self_e.future_relay is None)
                ):
                    draft_pool = ctx.resolve_pool()
                    full_to_swa = getattr(draft_pool, "full_to_swa_index_mapping", None)
                    engram_hist = self_e.engram_history()
                    if (
                        getattr(draft_pool, "swa_req_ring_size", None) is None
                        and full_to_swa is not None
                        and full_to_swa.is_contiguous()
                        and full_to_swa.dtype in (torch.int32, torch.int64)
                    ):
                        fr = self_e.future_relay if self_e._post_fold else None
                        rt._last_capture_ctx.update(
                            epilogue=self_e,
                            draft_model=draft_model,
                            draft_pool=draft_pool,
                            full_to_swa_epi=full_to_swa,
                            engram_hist=engram_hist,
                            main_hidden=out.hidden_states[:t_cand],
                            seed_state=sd,
                            future_relay=fr,
                            input_ids=forward_batch.input_ids,
                            positions=forward_batch.positions[:t_cand],
                            out_cache_loc=forward_batch.out_cache_loc,
                            seq_lens=forward_batch.seq_lens,
                            req_pool_indices=forward_batch.req_pool_indices,
                        )
            return orig_static_epi(out, forward_batch)

        epilogue._static_epilogue = types.MethodType(_dsv41_capture_static_epilogue, epilogue)
        epilogue._dsv41_static_epi_hooked = True
        self._greedy_verify_epilogue_hooked = True
        if self.rank == 0:
            logger.info("[sgl_npu_mega][dsv41] Hooked DsparkVerifyEpilogue capture observer")
        return True

    def attach_draft_seed_from_epilogue(self, epilogue: Any, model_path: str | Path) -> bool:
        """Pack DSPARK draft seed weights onto ``draft_model`` before Target graph capture."""
        ctx = getattr(epilogue, "commit_ctx", None)
        draft_model = getattr(ctx, "draft_model", None)
        if draft_model is None:
            return False
        from .draft import _attach_fused_draft_seed_to_model

        return _attach_fused_draft_seed_to_model(
            draft_model,
            model_path,
            device=self.device,
            rank=self.rank,
            fallback_rope=getattr(self, "rope_uncomp", None),
        )

    def _init_assign_extend_hook(self) -> bool:
        """Fuse ``assign_extend_cache_locs_uniform_func`` into 1 AIV and pre-materialize contiguous draft slices."""
        if self.pa_assign_extend_fn is None or (
            self.opcmd.enabled and not self.opcmd.has_pa_assign_extend_uniform
        ):
            return False
        try:
            from sglang.kernels.ops.speculative import cache_locs as cl_mod
        except Exception:  # pylint: disable=broad-exception-caught
            return False
        if getattr(cl_mod, "_dsv41_assign_ext_hooked", False):
            return True
        orig_fn = cl_mod.assign_extend_cache_locs_uniform_func
        rt = self
        logged_ae = [False]
        p9_buf = (_PTR * 9)()
        draft_loc_buf = _alloc_aligned((64 * 64,), torch.int32, self.device, 64)
        draft_pos_buf = _alloc_aligned((64 * 64,), torch.int64, self.device, 64)

        def _fast_assign_extend_uniform(
            req_pool_indices: torch.Tensor,
            req_to_token: torch.Tensor,
            start_offset: torch.Tensor,
            batch_size: int,
            draft_token_num: int,
            device,
            *,
            full_v2p=None,
            swa_v2p=None,
            full_out=None,
            swa_out=None,
            page_size: int = 1,
            positions_out=None,
            anchor_src=None,
            anchor_out=None,
        ):
            bs = int(batch_size)
            width = int(draft_token_num)
            if (
                full_v2p is None
                and 1 <= bs <= 64
                and 1 <= width <= 64
                and req_pool_indices.is_contiguous()
                and req_to_token.ndim == 2
                and req_to_token.is_contiguous()
                and start_offset.is_contiguous()
                and int(req_pool_indices.numel()) >= bs
                and int(start_offset.numel()) >= bs
                and (
                    positions_out is None
                    or (positions_out.is_contiguous() and int(positions_out.numel()) >= bs * width)
                )
                and (anchor_out is None) == (anchor_src is None)
                and (
                    anchor_src is None
                    or (
                        anchor_src.is_contiguous()
                        and int(anchor_src.numel()) >= bs
                        and anchor_out.ndim >= 2
                        and int(anchor_out.shape[0]) >= bs
                        and int(anchor_out.stride(1)) == 1
                    )
                )
            ):
                out_cache_loc = torch.empty((bs * width,), dtype=torch.int32, device=device)
                tensors7 = (
                    req_pool_indices,
                    req_to_token,
                    start_offset,
                    out_cache_loc,
                    positions_out,
                    anchor_src,
                    anchor_out,
                )
                dflags = 0
                ok = True
                for i7, t7 in enumerate(tensors7):
                    if t7 is None:
                        p9_buf[i7] = 0
                        continue
                    if t7.dtype == torch.int64:
                        dflags |= 1 << i7
                    elif t7.dtype != torch.int32:
                        ok = False
                        break
                    p9_buf[i7] = t7.data_ptr()
                if ok:
                    do_draft_slice = (
                        bs > 1
                        and width > 1
                        and positions_out is not None
                        and positions_out.dtype == torch.int64
                    )
                    if do_draft_slice:
                        d_len = bs * (width - 1)
                        d_loc_v = draft_loc_buf[:d_len]
                        d_pos_v = draft_pos_buf[:d_len]
                        p9_buf[7] = d_loc_v.data_ptr()
                        p9_buf[8] = d_pos_v.data_ptr()
                        dflags |= 1 << 7
                    else:
                        d_loc_v = d_pos_v = None
                        p9_buf[7] = 0
                        p9_buf[8] = 0
                    pool_len = int(req_to_token.shape[1])
                    a_stride = int(anchor_out.stride(0)) if anchor_out is not None else 0
                    if rt.opcmd.enabled:
                        rt._opcmd_keep.extend(
                            (req_pool_indices, start_offset, out_cache_loc, positions_out, anchor_src, anchor_out)
                        )
                        rc = rt.opcmd.lib.opcmd_pa_assign_extend_uniform(
                            rt.pa_assign_extend_ptr, p9_buf, bs, width, pool_len, a_stride, dflags
                        )
                    else:
                        stream = int(torch.npu.current_stream(rt.device).npu_stream)
                        rc = rt.pa_assign_extend_fn(
                            p9_buf, bs, width, pool_len, a_stride, dflags, _PTR(stream)
                        )
                    if rc == 0:
                        if do_draft_slice:
                            rt._last_assign_draft_slice = (
                                positions_out.data_ptr(),
                                out_cache_loc.data_ptr(),
                                bs,
                                width - 1,
                                d_pos_v.view(bs, width - 1),
                                d_loc_v.view(bs, width - 1),
                            )
                        else:
                            rt._last_assign_draft_slice = None
                        if not logged_ae[0] and rt.rank == 0:
                            logged_ae[0] = True
                            logger.info(
                                "[sgl_npu_mega][dsv41] Active 1-AIV assign_extend_cache_locs_uniform "
                                "(bs=%d, width=%d)",
                                bs, width,
                            )
                        return out_cache_loc
            rt._last_assign_draft_slice = None
            return orig_fn(
                req_pool_indices=req_pool_indices,
                req_to_token=req_to_token,
                start_offset=start_offset,
                batch_size=batch_size,
                draft_token_num=draft_token_num,
                device=device,
                full_v2p=full_v2p,
                swa_v2p=swa_v2p,
                full_out=full_out,
                swa_out=swa_out,
                page_size=page_size,
                positions_out=positions_out,
                anchor_src=anchor_src,
                anchor_out=anchor_out,
            )

        cl_mod.assign_extend_cache_locs_uniform_func = _fast_assign_extend_uniform
        cl_mod._dsv41_assign_ext_hooked = True
        try:
            import sglang.kernels.ops.speculative as spec_pkg

            if hasattr(spec_pkg, "assign_extend_cache_locs_uniform_func"):
                spec_pkg.assign_extend_cache_locs_uniform_func = _fast_assign_extend_uniform
        except Exception:  # pylint: disable=broad-exception-caught
            pass

        # Swap non-contiguous draft positions/cache-loc slices with reusable zero-alloc proxies.
        try:
            from sglang.srt.mem_cache.kv.alloc.iteration_ids import IdSpaceKind
            from sglang.srt.speculative.dspark_components import dspark_draft as dd_mod

            exec_cls = getattr(dd_mod, "DraftBlockProposer", None) or getattr(dd_mod, "DsparkDraftExecutor", None)
            if exec_cls is not None and not getattr(exec_cls, "_dsv41_contig_slice_hooked", False):
                orig_run_fwd = exec_cls._run_forward
                logged_ds = [False]
                enable_draft_decode = env_flag("SGLANG_NPU_MK_DRAFT_DECODE", default=True)

                class _ContigIterIdsProxy:
                    __slots__ = ("_orig", "_d_loc_1d", "_c_q", "_loc_ptr")

                    def __init__(self):
                        self._orig: Any = None
                        self._d_loc_1d: Any = None
                        self._c_q = 0
                        self._loc_ptr = 0

                    def reset(self, orig, d_loc_1d, c_q: int, loc_ptr: int):
                        self._orig = orig
                        self._d_loc_1d = d_loc_1d
                        self._c_q = c_q
                        self._loc_ptr = loc_ptr

                    def clear(self):
                        self._orig = None
                        self._d_loc_1d = None

                    def bind(self, batch, reader, *, cols=None):
                        wv = getattr(self._orig, "write_virtual", None)
                        full_sp = reader.space(IdSpaceKind.FULL)
                        if (
                            cols == slice(0, self._c_q)
                            and not self._orig.is_translated_for(reader)
                            and full_sp is not None
                            and full_sp.write is None
                            and wv is not None
                            and wv.data_ptr() == self._loc_ptr
                        ):
                            batch.iteration_ids = self._orig
                            batch.iteration_cols = cols
                            batch.out_cache_loc = self._d_loc_1d
                            batch.out_cache_loc_virtual = None
                            batch.out_cache_loc_is_physical = True
                            return
                        return self._orig.bind(batch, reader, cols=cols)

                    def __getattr__(self, name):
                        return getattr(self._orig, name)

                class _ContigVerifyWindowProxy:
                    __slots__ = ("_orig", "positions_2d", "verify_cache_loc_2d", "iteration_ids", "_drop_ring")

                    def __init__(self):
                        self._orig: Any = None
                        self.positions_2d: Any = None
                        self.verify_cache_loc_2d: Any = None
                        self.iteration_ids: Any = None
                        self._drop_ring = False

                    def reset(self, orig, pos_2d, loc_2d, iter_ids, drop_ring: bool):
                        self._orig = orig
                        self.positions_2d = pos_2d
                        self.verify_cache_loc_2d = loc_2d
                        self.iteration_ids = iter_ids
                        self._drop_ring = drop_ring

                    def clear(self):
                        self._orig = None
                        self.positions_2d = None
                        self.verify_cache_loc_2d = None
                        self.iteration_ids = None

                    def __getattr__(self, name):
                        if self._drop_ring and name == "draft_ring_locs":
                            return None
                        return getattr(self._orig, name)

                iter_proxy = _ContigIterIdsProxy()
                vw_proxy = _ContigVerifyWindowProxy()

                def _fast_draft_run_forward(self_e, *args, **kwargs):
                    vw = kwargs.get("verify_window")
                    bs_arg = kwargs.get("bs")
                    batch_arg = kwargs.get("batch")
                    cached = getattr(rt, "_last_assign_draft_slice", None)
                    cached_slice = cached if isinstance(cached, tuple) else ()
                    if vw is not None and bs_arg is not None and len(cached_slice) == 6:
                        pos_ptr, loc_ptr, c_bs, c_q, d_pos_2d, d_loc_2d = cached_slice
                        vw_pos = getattr(vw, "positions_2d", None)
                        if (
                            int(bs_arg) == c_bs
                            and int(getattr(self_e, "query_token_num", -1)) == c_q
                            and vw_pos is not None
                            and vw_pos.data_ptr() == pos_ptr
                        ):
                            vw_loc = getattr(vw, "verify_cache_loc_2d", None)
                            loc_match = vw_loc is not None and vw_loc.data_ptr() == loc_ptr
                            use_loc_2d = d_loc_2d if loc_match else vw_loc
                            vw_iter = getattr(vw, "iteration_ids", None)
                            if loc_match and vw_iter is not None:
                                iter_proxy.reset(vw_iter, d_loc_2d.reshape(-1), c_q, loc_ptr)
                                use_iter = iter_proxy
                            else:
                                use_iter = vw_iter
                            drop_ring = (
                                2 <= c_bs <= 8
                                and bool(getattr(batch_arg, "can_run_decode_cuda_graph", False))
                                and enable_draft_decode
                            )
                            vw_proxy.reset(vw, d_pos_2d, use_loc_2d, use_iter, drop_ring)
                            kwargs["verify_window"] = vw_proxy
                            if not logged_ds[0] and rt.rank == 0:
                                logged_ds[0] = True
                                logger.info(
                                    "[sgl_npu_mega][dsv41] Active contiguous draft window proxy "
                                    "(%s, bs=%d, q=%d, drop_ring=%s)",
                                    exec_cls.__name__, c_bs, c_q, drop_ring,
                                )
                            try:
                                return orig_run_fwd(self_e, *args, **kwargs)
                            finally:
                                vw_proxy.clear()
                                iter_proxy.clear()
                    return orig_run_fwd(self_e, *args, **kwargs)

                exec_cls._run_forward = _fast_draft_run_forward
                exec_cls._dsv41_contig_slice_hooked = True
                if self.rank == 0:
                    logger.info(
                        "[sgl_npu_mega][dsv41] Hooked %s._run_forward (contiguous draft window)",
                        exec_cls.__name__,
                    )
        except Exception as exc:  # pylint: disable=broad-exception-caught
            if self.rank == 0:
                logger.warning("[sgl_npu_mega][dsv41] Contiguous draft window hook skipped: %s", exc)
        if self.rank == 0:
            logger.info("[sgl_npu_mega][dsv41] Hooked 1-AIV assign_extend_cache_locs_uniform")
        return True

    def build_bladert_target_unit(  # pylint: disable=too-many-locals,too-many-branches,too-many-statements
        self, shape_key: Any
    ) -> tuple[Any, list[Any]] | None:
        """Build a 1-segment 40-layer BladeRT Target Verify GraphUnit from the last capture context."""
        ctx = self._last_capture_ctx
        self._last_capture_ctx = None

        def _skip(reason: str) -> None:
            if self.rank == 0:
                logger.info(
                    "[sgl_npu_mega][dsv41] Skipping BladeRT Target unit for shape=%s (%s)",
                    shape_key, reason,
                )

        if (
            ctx is None
            or "epilogue" not in ctx
            or "main_hidden" not in ctx
            or "seed_state" not in ctx
        ):
            _skip("incomplete capture context")
            return None

        bs = int(ctx["bs"])
        t = int(ctx["t_tok"])
        n_tok = 6
        if not (1 <= bs <= 8 and t == bs * n_tok):
            _skip(f"unsupported bs={bs}, T={t}")
            return None

        use_sb = bs == 1
        if use_sb:
            if (
                not (getattr(self.reducer, "has_all64", False) or getattr(self.reducer, "has_mb64", False))
                or self.engram_fused is None
                or self.lm_b_mx4 is None
                or self.lm_w_bf16 is None
                or self.head_norm_f32 is None
                or self.pa_attn_ws is None
            ):
                _skip("missing mte64/engram/mx4-lm-head/sb-ws prerequisites")
                return None
        elif (
            not getattr(self.reducer, "has_mb64", False)
            or self.engram_fused is None
            or self.lm_b_mx4 is None
            or self.lm_w_bf16 is None
            or self.head_norm_bf16 is None
            or self.attn_mb_ws is None
            or self.mb_ws_misc is None
        ):
            _skip("missing mte64/engram/mx4-lm-head/mb-ws prerequisites")
            return None

        min_bs = int(os.environ.get("SGLANG_NPU_DSV41_BLADERT_TARGET_MIN_BS", "1"))
        if bs < min_bs:
            return None

        from bladert.graph.capture.dag import MegaCapture
        from bladert.graph.native import load_native
        from sgl_npu_mega.operators.ascendc import draft_native as dn
        from sgl_npu_mega.operators.ascendc import target_aux_native as tax
        from sgl_npu_mega.operators.ascendc import target_verify_native as tvn
        from sgl_npu_mega.operators.ascendc.kv_compressor import build_kv_compressor_params
        from sgl_npu_mega.operators.ascendc.quant_lightning_indexer import (
            QUANT_LIGHTNING_INDEXER_MAX_PAGES,
            make_quant_lightning_indexer_params,
        )
        from sgl_npu_mega.operators.ascendc.quant_sparse_lightning_indexer import (
            QUANT_SPARSE_LIGHTNING_INDEXER_MODE_POSITIONS_I64,
            build_quant_sparse_lightning_indexer_params,
        )

        ef = self.engram_fused
        engram_layers = tuple(sorted(ef["layer_map"]))
        idx_layers = tuple(sorted(self.index_source_ids))
        tap_layers = tuple(sorted(self.fused_tap_layers))
        if (
            len(self.moe_layers) != tvn.TARGET_NUM_LAYERS
            or len(self.pa_attn_layers) != tvn.TARGET_NUM_LAYERS
            or engram_layers != tvn.TARGET_ENGRAM_LAYERS
            or idx_layers != tvn.TARGET_INDEX_SOURCE_LAYERS
            or tuple(sorted(self.idx_q_layers)) != tvn.TARGET_INDEX_SOURCE_LAYERS
            or tap_layers != tvn.TARGET_FUSED_TAP_LAYERS
        ):
            _skip("layer topology mismatch")
            return None

        attn_backend = ctx["attn_backend"]
        fm = ctx["fm"]
        pool = ctx["pool"]
        epilogue = ctx["epilogue"]
        draft_model = ctx["draft_model"]
        draft_pool = ctx["draft_pool"]
        full_to_swa_epi = ctx["full_to_swa_epi"]
        engram_hist = ctx["engram_hist"]
        main_hidden_tap = ctx["main_hidden"]
        sd = ctx["seed_state"]
        fr = ctx["future_relay"]

        base_model = getattr(self._target_model, "model", None)
        base_layers = getattr(base_model, "layers", None)
        embed_mod = getattr(base_model, "embed_tokens", None)
        w_embed_local = getattr(embed_mod, "weight", None)
        hasher = getattr(base_model, "engram_hasher", None)
        if (
            base_layers is None
            or len(base_layers) != tvn.TARGET_NUM_LAYERS
            or w_embed_local is None
            or w_embed_local.dtype != torch.bfloat16
            or not w_embed_local.is_contiguous()
            or (w_embed_local.data_ptr() & 31) != 0
            or int(w_embed_local.shape[1]) != D
            or hasher is None
            or engram_hist is None
            or hasher.history is None
            or engram_hist.data_ptr() != hasher.history.data_ptr()
            or engram_hist.ndim != 2
            or int(engram_hist.shape[1]) != 3
            or engram_hist.dtype != torch.int32
            or not engram_hist.is_contiguous()
        ):
            _skip("embed/engram history contract mismatch")
            return None

        input_ids = ctx["input_ids"].reshape(-1)[:t]
        pos_1d = ctx["positions"].reshape(-1)[:t]
        out_loc = ctx["out_cache_loc"].reshape(-1)[:t]
        seq_lens = ctx["seq_lens"].reshape(-1)[:bs]
        req_pool_indices = ctx["req_pool_indices"].reshape(-1)[:bs]

        bt_full = getattr(fm, "block_tables", None)
        swa_pt_full = getattr(fm, "swa_page_table", None)
        swa_loc_full = getattr(fm, "swa_loc", None)
        cu_q_full = getattr(fm, "actual_seq_lengths_q_pa", None)
        act_kv_full = getattr(fm, "actual_seq_lengths_kv", None)
        start_pos_full = getattr(fm, "start_pos", None)
        seqused_full = getattr(fm, "seqused", None)
        cycle_full = getattr(fm, "dsv4_cycle_state_block_table", None)
        pos_c1_full = getattr(fm, "positions_cmp_padding_c1", None)
        loc_c1_full = getattr(fm, "c1_loc", None)
        pos_c2_full = getattr(fm, "positions_cmp_padding_c2", None)
        loc_c2_full = getattr(fm, "c2_loc", None)
        tl1_full = getattr(fm, "dsv41_cmp_topk_length_c1", None)
        tl2_full = getattr(fm, "dsv41_cmp_topk_length_c2", None)
        if any(
            x is None
            for x in (
                bt_full, swa_pt_full, swa_loc_full, cu_q_full, act_kv_full,
                start_pos_full, seqused_full, cycle_full, pos_c1_full, loc_c1_full,
                pos_c2_full, loc_c2_full, tl1_full, tl2_full,
            )
        ):
            _skip("missing forward_metadata buffers")
            return None

        bt = bt_full[:bs]
        swa_pt = swa_pt_full[:bs]
        swa_loc = swa_loc_full.reshape(-1)[:t]
        cu_seqlens_q = cu_q_full.reshape(-1)[: bs + 1]
        actual_seq_lengths_kv = act_kv_full.reshape(-1)[:bs]
        start_pos = start_pos_full.reshape(-1)[:bs]
        seqused = seqused_full.reshape(-1)[:bs]
        cycle_tbl = cycle_full.reshape(-1)[:bs]
        cap_c2 = int(ctx["cap_c2"])
        pos_c1 = pos_c1_full.reshape(-1)[:t]
        loc_c1 = loc_c1_full.reshape(-1)[:t]
        pos_c2 = pos_c2_full.reshape(-1)[:cap_c2]
        loc_c2 = loc_c2_full.reshape(-1)[:cap_c2]
        tl1_1d = tl1_full.reshape(-1)[:t]
        tl2_1d = tl2_full.reshape(-1)[:t]
        cmp_lens_c2 = self._vmeta_cmp_c2[:bs]
        cmp_res_c2 = self._vmeta_res_c2[:bs]

        max_pages = int(bt.shape[1])
        page_size = int(ctx["page_size"])
        index_topk = int(ctx["index_topk"])
        cand_block = int(ctx["cand_block"])
        cand_topk_blocks = int(ctx["cand_topk_blocks"])
        if (
            page_size != 128
            or not (1 <= max_pages <= QUANT_LIGHTNING_INDEXER_MAX_PAGES)
            or index_topk != 512
            or cand_block != 8
            or not (1 <= cand_topk_blocks <= 2048)
            or int(pos_c1.numel()) != t
            or int(loc_c1.numel()) != t
            or int(pos_c2.numel()) != cap_c2
            or int(loc_c2.numel()) != cap_c2
            or int(tl1_1d.numel()) != t
            or int(tl2_1d.numel()) != t
            or input_ids.dtype not in (torch.int32, torch.int64)
            or not input_ids.is_contiguous()
            or pos_1d.dtype != torch.int64
            or not pos_1d.is_contiguous()
            or (pos_1d.data_ptr() & 31) != 0
            or out_loc.dtype not in (torch.int32, torch.int64)
            or not out_loc.is_contiguous()
            or seq_lens.dtype not in (torch.int32, torch.int64)
            or not seq_lens.is_contiguous()
            or req_pool_indices.dtype not in (torch.int32, torch.int64)
            or not req_pool_indices.is_contiguous()
            or bt.dtype != torch.int32
            or not bt.is_contiguous()
            or swa_pt.dtype != torch.int32
            or not swa_pt.is_contiguous()
            or int(swa_pt.shape[1]) != max_pages
            or swa_loc.dtype not in (torch.int32, torch.int64)
            or not swa_loc.is_contiguous()
            or cu_seqlens_q.dtype != torch.int32
            or not cu_seqlens_q.is_contiguous()
            or actual_seq_lengths_kv.dtype != torch.int32
            or not actual_seq_lengths_kv.is_contiguous()
            or start_pos.dtype != torch.int32
            or not start_pos.is_contiguous()
            or seqused.dtype != torch.int32
            or not seqused.is_contiguous()
            or cycle_tbl.dtype != torch.int32
            or not cycle_tbl.is_contiguous()
            or pos_c1.dtype != torch.int64
            or not pos_c1.is_contiguous()
            or pos_c2.dtype != torch.int64
            or not pos_c2.is_contiguous()
            or loc_c1.dtype not in (torch.int32, torch.int64)
            or not loc_c1.is_contiguous()
            or loc_c2.dtype not in (torch.int32, torch.int64)
            or not loc_c2.is_contiguous()
            or tl1_1d.dtype != torch.int32
            or not tl1_1d.is_contiguous()
            or tl2_1d.dtype != torch.int32
            or not tl2_1d.is_contiguous()
            or main_hidden_tap.dtype != torch.bfloat16
            or tuple(main_hidden_tap.shape) != (t, 3 * D)
            or not main_hidden_tap.is_contiguous()
            or (main_hidden_tap.data_ptr() & 31) != 0
        ):
            _skip("metadata/alignment/shape contract mismatch")
            return None

        # Draft seed SWA pools (3 stages, 608B rows)
        seed_ori_views: list[torch.Tensor] = []
        for stg in draft_model.stages:
            sbuf = draft_pool.get_swa_buffer(stg.self_attn.layer_id).view(torch.uint8)
            if not sbuf.is_contiguous() or int(sbuf.shape[-1]) != tax.SEED_ORI_ROW_BYTES:
                _skip("draft seed SWA pool layout mismatch")
                return None
            seed_ori_views.append(sbuf.reshape(-1, tax.SEED_ORI_ROW_BYTES))
        if len(seed_ori_views) != 3 or len({int(v.shape[0]) for v in seed_ori_views}) != 1:
            _skip("draft seed SWA pool count/slots mismatch")
            return None
        seed_ori_kv = (seed_ori_views[0], seed_ori_views[1], seed_ori_views[2])

        # Pre-allocated SGLang static epilogue outputs
        assert self.lm_top1_ids is not None
        pred_ids = self.lm_top1_ids[:t]
        ncd_out = epilogue.num_correct_drafts_buf[:bs]
        bonus_out = epilogue.bonus_buf[:bs]
        cap_trim_out = epilogue.cap_trim_lens_buf[:bs]
        accept_lens_out = epilogue.accept_lens_buf[:bs]
        new_seq_lens_out = epilogue.new_seq_lens_buf[:bs]
        out_tokens_out = epilogue.out_tokens_buf[:bs]
        committed_swa_loc = sd["loc_i32"][:t]

        fm_live_mask = getattr(fm, "dsv41_live_mask_buf", None)
        if fm_live_mask is not None:
            live_mask = fm_live_mask.reshape(-1)[:t]
            ignore_live_mask = False
        else:
            live_mask = torch.ones((t,), dtype=torch.uint8, device=self.device)
            ignore_live_mask = True

        load_native()
        rank, win_arr = self.reducer.windows()
        windows = [int(win_arr[i]) for i in range(WORLD)]

        keep_refs: list[Any] = [
            input_ids, pos_1d, out_loc, seq_lens, req_pool_indices,
            bt, swa_pt, swa_loc, cu_seqlens_q, actual_seq_lengths_kv,
            start_pos, seqused, cycle_tbl, live_mask,
            pos_c1, loc_c1, pos_c2, loc_c2, tl1_1d, tl2_1d, cmp_lens_c2, cmp_res_c2,
            main_hidden_tap, engram_hist, full_to_swa_epi,
            pred_ids, ncd_out, bonus_out, cap_trim_out, accept_lens_out,
            new_seq_lens_out, out_tokens_out, committed_swa_loc,
            *seed_ori_kv,
        ]

        # Optional in-graph replay_meta_batch (folds ALL host replay metadata into segment 0)
        replay_meta = None
        full_to_swa_ig = getattr(attn_backend, "full_to_swa_index_mapping", None)
        pool_map_ig = getattr(pool, "full_to_swa_index_mapping", None)
        req_to_token = getattr(attn_backend, "req_to_token", None)
        bt_swa_full = getattr(fm, "block_tables_swa", None)
        bt_swa = bt_swa_full[:bs] if bt_swa_full is not None else None
        if (
            getattr(attn_backend, "is_hybrid_swa", False)
            and not getattr(fm, "dsv4_explicit_state_block_tables", None)
            and full_to_swa_ig is not None
            and full_to_swa_ig.is_contiguous()
            and (pool_map_ig is None or pool_map_ig.data_ptr() == full_to_swa_ig.data_ptr())
            and req_to_token is not None
            and req_to_token.ndim == 2
            and req_to_token.stride(1) == 1
            and (bt_swa is None or (bt_swa.stride(1) == 1 and int(bt_swa.stride(0)) == int(bt.stride(0))))
            and int(swa_pt.stride(0)) == int(bt.stride(0))
        ):
            max_seq_pages = min(
                (int(req_to_token.shape[1]) + page_size - 1) // page_size,
                max_pages,
            )
            swa_loc_cap = int(swa_loc_full.numel())
            n_loc = min(t, swa_loc_cap)
            rm_dflags = dn.compute_replay_meta_dtype_flags(
                req_to_token=req_to_token,
                req_pool_indices=req_pool_indices,
                full_to_swa_mapping=full_to_swa_ig,
                swa_page_table=swa_pt,
                seq_lens_dev=seq_lens,
                out_cache_loc=out_loc if n_loc > 0 else None,
                block_tables=bt,
                block_tables_swa=bt_swa,
                cycle_tbl=cycle_tbl,
                actual_seq_lengths_kv=actual_seq_lengths_kv,
                start_pos=start_pos,
                seqused=seqused,
                live_mask_buf=fm_live_mask,
                swa_loc_out=swa_loc_full if swa_loc_cap > 0 else None,
            )
            rm_desc = dn.build_replay_meta_batch_desc_u64(
                bs=bs,
                req_stride=int(req_to_token.stride(0)),
                bt_stride=int(bt.stride(0)),
                page_size=page_size,
                max_seq_pages=max_seq_pages,
                clear_to_pages=max_pages,
                map_len=int(full_to_swa_ig.numel()),
                n_loc=n_loc,
                swa_loc_cap=swa_loc_cap,
                n_tok=n_tok,
                dtype_flags=rm_dflags,
                out_cache_loc=out_loc if n_loc > 0 else None,
                block_tables=bt,
                block_tables_swa=bt_swa,
                cycle_tbl=cycle_tbl,
                actual_seq_lengths_kv=actual_seq_lengths_kv,
                start_pos=start_pos,
                seqused=seqused,
                live_mask_buf=fm_live_mask,
                swa_loc_out=swa_loc_full if swa_loc_cap > 0 else None,
                device=self.device,
            )
            replay_meta = dn.ReplayMetaInputs(
                req_to_token=req_to_token,
                req_pool_indices=req_pool_indices,
                full_to_swa_mapping=full_to_swa_ig,
                seq_lens_dev=seq_lens,
                desc_u64=rm_desc,
            )
            keep_refs.extend((rm_desc, full_to_swa_ig))
            if bt_swa is not None:
                keep_refs.append(bt_swa)

        # Prologue descriptors
        vflags = tvn.compute_verify_meta_dtype_flags(
            positions=pos_1d, out_cache_loc=out_loc, live_mask=live_mask,
            block_tables=bt, actual_seq_lengths_kv=actual_seq_lengths_kv, seqused=seqused,
            pos_c1=pos_c1, loc_c1=loc_c1, pos_c2=pos_c2, loc_c2=loc_c2,
            ignore_live_mask=ignore_live_mask,
        )
        vmeta_desc = tvn.build_verify_in_graph_meta_desc_u64(
            num_tokens=t, bs=bs, cap_c2=cap_c2, page_size=page_size, max_pages=max_pages,
            index_topk=index_topk, cand_step=cand_block, cand_topk_blocks=cand_topk_blocks,
            dtype_flags=vflags, device=self.device,
        )
        embed_desc = dn.build_sharded_embed_desc_u64(
            n_tokens=t, rows_per_rank=int(w_embed_local.shape[0]), repeat_rows=4,
            id_is_i32=(input_ids.dtype == torch.int32), rank=rank, with_comm=True,
            windows=windows, device=self.device,
        )
        ehc = ef["hash_cfg"]
        engram_desc = tax.build_engram_hash_gather_desc(
            token_map=ehc["tmap"], mult=ehc["mult"], primes=ehc["primes"], offsets=ehc["offsets"],
            t0=ef["t0"], s0=ef["s0"], t1=ef["t1"], s1=ef["s1"],
            b0=ef["b0"], b1=ef["b1"], g0_bounds=ef["bounds0"], g1_bounds=ef["bounds1"],
            windows=windows, num_tokens=t, bs=bs, rank=rank, vocab_size=ehc["vocab_size"],
            ids_is_i32=(input_ids.dtype == torch.int32),
            slot_is_i32=(req_pool_indices.dtype == torch.int32),
            pad_id=ehc["pad_id"], image_token_id=ehc["image_token_id"], mm_pad_shift=ehc["mm_pad_shift"],
            device=self.device,
        )
        keep_refs.extend((vmeta_desc, embed_desc, engram_desc))

        # Engram mHC descriptors (L1, L14)
        mhc_descs: dict[int, torch.Tensor] = {}
        for elid, eidx in ef["layer_map"].items():
            hc_l = self.hc_layers[elid]
            m_d = tax.build_mhc_boundary_desc(
                fn_dual=hc_l["fn_dual"], base=hc_l["base"], scale=hc_l["scale"], norm=hc_l["norm"],
                qk=ef["qk"][eidx],
                mode=(tax.MHC_MODE_M2_ENGRAM_SB if use_sb else tax.MHC_MODE_M2_ENGRAM_MB),
                num_tokens=t, ffn_slots=1, x_is_fp32=use_sb,
                eps=hc_l["eps"], rms_eps=hc_l["rms_eps"], rounds=hc_l["rounds"], kv_slot=eidx,
                device=self.device,
            )
            mhc_descs[elid] = m_d
            keep_refs.append(m_d)

        # Index Q prologue + KV Compressor + LowRatioK + Quantized (Sparse) Lightning Indexer
        idx_q_descs: dict[int, torch.Tensor] = {}
        kv_cmp_weights: dict[int, tuple[Any, Any, Any, Any, Any]] = {}
        low_ratio_pools: dict[int, tuple[Any, Any, Any, Any]] = {}
        indexer_pools: dict[int, tuple[Any, Any, Any]] = {}
        sparse_indexer_pools: dict[int, tuple[Any, Any, Any]] = {}
        swa_loc_i64 = swa_loc.dtype == torch.int64
        use_qli_s8 = bool(
            getattr(self.reducer, "has_sent", False)
            and env_flag("SGLANG_NPU_DSV41_QLI_TP8_S8", default=True)
        )
        qli_tp_kwargs = (
            {"tp_rank": rank, "tp_world": WORLD, "windows": windows} if use_qli_s8 else {}
        )

        for lid in tvn.TARGET_INDEX_SOURCE_LAYERS:
            pa = self.pa_attn_layers[lid]
            hc_l = self.hc_layers[lid]
            iq = self.idx_q_layers[lid]
            if use_sb:
                idx_mm = 2 if lid in tvn.TARGET_ENGRAM_LAYERS else 1
                iq_d = tvn.build_indexed_q_prologue_sb_desc_u64(
                    b_in=pa["b_in"], sb_in=pa["sb_in"], qn=pa["qn"],
                    b_idx_q=iq["b_idx_q"], sb_idx_q=iq["sb_idx_q"],
                    w_proj=iq["w_proj"], rope_table=iq["table"],
                    ws=self.pa_attn_ws, merge_mode=idx_mm, x_is_fp32=True,
                    eps=pa["eps"], hc_eps=hc_l["eps"], hc_rms_eps=hc_l["rms_eps"],
                    hc_rounds=hc_l["rounds"], hw_scale=iq["hw_scale"],
                    fn_dual=hc_l["fn_dual"] if idx_mm < 2 else None,
                    hc_base=hc_l["base"] if idx_mm < 2 else None,
                    hc_scale=hc_l["scale"] if idx_mm < 2 else None,
                    hc_norm=hc_l["norm"] if idx_mm < 2 else None,
                    tmp_hc=self.hc_tmp if idx_mm < 2 else None,
                    device=self.device,
                )
            else:
                _, _, idx_with_hc = tvn.compute_target_layer_flags(lid, swa_loc_is_i64=swa_loc_i64)
                iq_d = tvn.build_indexed_q_prologue_mb_desc_u64(
                    b_in=pa["b_in"], sb_in=pa["sb_in"], qn=pa["qn"],
                    b_idx_q=iq["b_idx_q"], sb_idx_q=iq["sb_idx_q"],
                    w_proj=iq["w_proj"], rope_table=iq["table"],
                    num_tokens=t, with_hc=idx_with_hc,
                    eps=pa["eps"], hc_eps=hc_l["eps"], hc_rms_eps=hc_l["rms_eps"],
                    hc_rounds=hc_l["rounds"], hw_scale=iq["hw_scale"],
                    fn_dual=hc_l["fn_dual"] if idx_with_hc > 0 else None,
                    hc_base=hc_l["base"] if idx_with_hc > 0 else None,
                    hc_scale=hc_l["scale"] if idx_with_hc > 0 else None,
                    hc_norm=hc_l["norm"] if idx_with_hc > 0 else None,
                    device=self.device,
                )
            idx_q_descs[lid] = iq_d
            keep_refs.append(iq_d)

            sa_mod = base_layers[lid].self_attn
            idx_k_u8 = pool.get_index_k(lid).view(torch.uint8)
            idx_sc_u8 = pool.get_index_scale(lid).view(torch.uint8)
            if (
                not idx_k_u8.is_contiguous()
                or not idx_sc_u8.is_contiguous()
                or (idx_k_u8.numel() % 4096) != 0
                or (idx_sc_u8.numel() % 256) != 0
            ):
                _skip(f"index K/scale pool alignment mismatch at L{lid}")
                return None
            idx_k_2d = idx_k_u8.reshape(-1, tax.LOW_RATIO_K_IDX_K_BYTES)
            idx_sc_2d = idx_sc_u8.reshape(-1, tax.LOW_RATIO_K_IDX_SCALE_BYTES)
            max_idx_slots = int(idx_k_2d.shape[0])
            max_idx_pages = max_idx_slots // 64
            keep_refs.extend((idx_k_2d, idx_sc_2d))

            if lid in tvn.TARGET_KV_SOURCE_LAYERS:
                comp = getattr(sa_mod, "compressor", None)
                idxer = getattr(sa_mod, "indexer", None)
                if comp is None or idxer is None or not getattr(idxer, "owns_k", False):
                    _skip(f"missing compressor/indexer at KV source L{lid}")
                    return None
                wkv = comp.wkv.weight.contiguous()
                cmp_kv_u8 = pool.get_compress_buffer(lid, False).view(torch.uint8)
                if not cmp_kv_u8.is_contiguous() or int(cmp_kv_u8.shape[-1]) != tax.LOW_RATIO_K_CMP_ROW_BYTES:
                    _skip(f"compress KV pool layout mismatch at L{lid}")
                    return None
                cmp_kv_2d = cmp_kv_u8.reshape(-1, tax.LOW_RATIO_K_CMP_ROW_BYTES)
                knorm_f32 = getattr(idxer, "_dsv41_knorm_f32", None)
                if knorm_f32 is None:
                    knorm_f32 = idxer.k_norm.weight.data.to(torch.float32).contiguous()
                wk_w = idxer.wk.weight.contiguous()
                kv_norm_w = comp.norm.weight.contiguous()
                keep_refs.extend((wkv, cmp_kv_2d, knorm_f32, wk_w, kv_norm_w))

                if lid in tvn.TARGET_RATIO2_LAYERS:
                    wgate = comp.wgate.weight.contiguous()
                    state_cache = pool._get_state_pool(lid, False).state_cache_3d
                    if not state_cache.is_contiguous() or state_cache.dtype != torch.float32:
                        _skip(f"state_cache layout mismatch at L{lid}")
                        return None
                    cmp_params = build_kv_compressor_params(
                        t, bs, cap_c2, int(state_cache.shape[1]), int(state_cache.shape[0]),
                        cmp_ratio=2, device=self.device,
                    )
                    kv_cmp_weights[lid] = (wkv, wgate, state_cache, cycle_tbl, cmp_params)
                    loc_is_i64 = loc_c2.dtype == torch.int64
                    lrk_d = tax.build_low_ratio_k_epilogue_desc(
                        kv_norm_w=kv_norm_w, rope_table=iq["table"], wk_bf16=wk_w, k_norm_w=knorm_f32,
                        t_cmp=cap_c2, max_cmp_slots=int(cmp_kv_2d.shape[0]), max_idx_slots=max_idx_slots,
                        kv_eps=float(comp.norm.eps), k_norm_eps=float(idxer.k_norm.eps),
                        cmp_loc_is_i64=loc_is_i64, idx_loc_is_i64=loc_is_i64, device=self.device,
                    )
                    low_ratio_pools[lid] = (cmp_kv_2d, idx_k_2d, idx_sc_2d, lrk_d)
                    indexer_p = make_quant_lightning_indexer_params(
                        t=t, bs=bs, max_pages=max_pages, cmp_ratio=2, max_idx_pages=max_idx_pages,
                        topk=index_topk, emit_candidates=False, cand_block_size=cand_block,
                        cand_topk_blocks=cand_topk_blocks, use_positions=False, device=self.device,
                        **qli_tp_kwargs,
                    )
                    indexer_pools[lid] = (idx_k_2d, idx_sc_2d, indexer_p)
                    keep_refs.extend((wgate, state_cache, cmp_params, lrk_d, indexer_p))
                else:
                    # L20: cmp_ratio=1 direct projection (x @ wkv^T) -> low_ratio_k_epilogue -> indexer candidate source
                    dummy_sc = _alloc_aligned((1, 2, 1024), torch.float32, self.device, 64)
                    cmp_params = build_kv_compressor_params(t, bs, t, 2, 1, cmp_ratio=1, device=self.device)
                    kv_cmp_weights[lid] = (wkv, wkv, dummy_sc, cycle_tbl, cmp_params)
                    loc_is_i64 = loc_c1.dtype == torch.int64
                    lrk_d = tax.build_low_ratio_k_epilogue_desc(
                        kv_norm_w=kv_norm_w, rope_table=iq["table"], wk_bf16=wk_w, k_norm_w=knorm_f32,
                        t_cmp=t, max_cmp_slots=int(cmp_kv_2d.shape[0]), max_idx_slots=max_idx_slots,
                        kv_eps=float(comp.norm.eps), k_norm_eps=float(idxer.k_norm.eps),
                        cmp_loc_is_i64=loc_is_i64, idx_loc_is_i64=loc_is_i64, device=self.device,
                    )
                    low_ratio_pools[lid] = (cmp_kv_2d, idx_k_2d, idx_sc_2d, lrk_d)
                    indexer_p = make_quant_lightning_indexer_params(
                        t=t, bs=bs, max_pages=max_pages, cmp_ratio=1, max_idx_pages=max_idx_pages,
                        topk=index_topk, emit_candidates=True, cand_block_size=cand_block,
                        cand_topk_blocks=cand_topk_blocks, use_positions=True, device=self.device,
                        **qli_tp_kwargs,
                    )
                    indexer_pools[lid] = (idx_k_2d, idx_sc_2d, indexer_p)
                    keep_refs.extend((dummy_sc, cmp_params, lrk_d, indexer_p))
            else:
                sparse_indexer_p = build_quant_sparse_lightning_indexer_params(
                    t, bs, max_pages, max_idx_pages, topk=index_topk,
                    cand_block_size=cand_block, max_cand_blocks=cand_topk_blocks,
                    mode_flag=QUANT_SPARSE_LIGHTNING_INDEXER_MODE_POSITIONS_I64, device=self.device,
                )
                sparse_indexer_pools[lid] = (idx_k_2d, idx_sc_2d, sparse_indexer_p)
                keep_refs.append(sparse_indexer_p)

        # All 40 Attention + MoE descriptors
        ori_kv_layers: list[torch.Tensor] = []
        attn_descs: list[torch.Tensor] = []
        moe_descs: list[torch.Tensor] = []
        tap_slot_map = {tlid: s_i for s_i, tlid in enumerate(tap_layers)}
        for lid in range(tvn.TARGET_NUM_LAYERS):
            ori_kv = pool.get_swa_buffer(lid).view(torch.uint8)
            if not ori_kv.is_contiguous() or int(ori_kv.shape[-1]) != 544:
                _skip(f"ori_kv layout mismatch at L{lid}")
                return None
            ori_kv_layers.append(ori_kv)
            pa = self.pa_attn_layers[lid]
            hc_l = self.hc_layers[lid]
            c_ratio = int(pa["compress_ratio"])
            if c_ratio > 0:
                cmp_kv_l = pool.get_compress_buffer(lid, False).view(torch.uint8)
                if not cmp_kv_l.is_contiguous() or int(cmp_kv_l.shape[-1]) != 320:
                    _skip(f"cmp_kv layout mismatch at L{lid}")
                    return None
                cmp_pt_l = getattr(fm, f"c{c_ratio}_page_table")[:bs]
                if cmp_pt_l.dtype != torch.int32 or not cmp_pt_l.is_contiguous():
                    _skip(f"cmp_pt layout mismatch at L{lid}")
                    return None
                cmp_tl_l = tl2_1d if c_ratio == 2 else tl1_1d
                ncp = 512
                cmp_ps = int(cmp_kv_l.shape[1])
                cmp_pt_stride = int(cmp_pt_l.stride(0))
                cmp_mp = int(cmp_pt_l.shape[1])
                lut_fp4_l = self.pa_lut_fp4
                keep_refs.append(cmp_pt_l)
            else:
                cmp_kv_l = cmp_pt_l = cmp_tl_l = lut_fp4_l = None
                ncp = cmp_ps = cmp_pt_stride = cmp_mp = 0

            tap_ptr = (main_hidden_tap.data_ptr() + tap_slot_map[lid] * D * 2) if lid in tap_slot_map else None
            moe_ent = self.moe_layers[lid]
            temp, scale, ffn_eps, ffn_rms = moe_ent["scalars"]
            if use_sb:
                is_precomp = (lid in tvn.TARGET_ENGRAM_LAYERS) or (lid in tvn.TARGET_INDEX_SOURCE_LAYERS)
                inline_cmp = (lid in tvn.TARGET_INDEX_SOURCE_LAYERS) and (c_ratio > 0)
                a_d = tvn.build_target_attn_sb_desc_u64(
                    b_in=pa["b_in"], sb_in=pa["sb_in"], qn=pa["qn"], kn=pa["kn"],
                    b_q=pa["b_q"], sb_q=pa["sb_q"], b_a=pa["b_a"], sb_a=pa["sb_a"],
                    b_b=pa["b_b"], sb_b=pa["sb_b"],
                    pa_ring=self.pa_ring, pa_cp=self.pa_cp, rope_table=pa["table"], sink=pa["sink"],
                    win_mask=self.pa_win_mask, cmp_mask=self.pa_cmp_mask,
                    pa_lut_fp8=self.pa_lut_fp8, pa_swa_loc=swa_loc,
                    pa_max_pages=int(swa_pt.shape[1]), pa_max_slots=int(ori_kv.shape[0] * ori_kv.shape[1]),
                    pa_loc_is_i64=swa_loc_i64, ncp=ncp, cp_stride=(512 * 512 if c_ratio > 0 else 0),
                    num_tokens=t, eps=pa["eps"], rank=rank, with_comm=True,
                    merge_mode=(0 if lid == 0 else 1), x_is_fp32=True, inline_pa_cmp=inline_cmp,
                    fn_dual=(None if is_precomp else hc_l["fn_dual"]),
                    hc_base=(None if is_precomp else hc_l["base"]),
                    hc_scale=(None if is_precomp else hc_l["scale"]),
                    hc_norm=(None if is_precomp else hc_l["norm"]),
                    hc_eps=hc_l["eps"], hc_rms_eps=hc_l["rms_eps"], hc_rounds=hc_l["rounds"],
                    pa_cmp_kv=(cmp_kv_l if inline_cmp else None),
                    pa_cmp_pt=(cmp_pt_l if inline_cmp else None),
                    pa_lut_fp4=(lut_fp4_l if inline_cmp else None),
                    pa_cmp_page_size=(cmp_ps if inline_cmp else 0),
                    pa_cmp_max_pages=(cmp_mp if inline_cmp else 0),
                    tap_gm=(None if is_precomp else tap_ptr),
                    windows=windows, device=self.device,
                )
                fv = moe_ent["v"]
                m_d = dn.build_moe_sb_desc_u64(
                    gate=fv["gate"], bias=fv["bias"], shup=fv["shup"], shdown=fv["shdown"],
                    b=fv["b"], sb=fv["sb"], db=fv["db"], dsb=fv["dsb"], mx4_table=fv["table"],
                    fn=fv["fn"], hc_base=fv["base"], hc_scale=fv["scale"], hc_norm=fv["norm"],
                    x=fv["x"], a=fv["a"], sa=fv["sa"], da=fv["da"], dsa=fv["dsa"],
                    ids=fv["ids"], coeff=fv["coeff"], up=fv["up"], down=fv["down"],
                    logits=fv["logits"], xq=fv["xq"], shared_up=fv["shared_up"],
                    mid=fv["mid"], shared=fv["shared"], raw=fv["raw"], tmp=fv["tmp"],
                    rows=t, rank=rank, with_comm=True,
                    temp=temp, scale=scale, eps=ffn_eps, rms=ffn_rms,
                    windows=windows, device=self.device,
                )
            else:
                a_flags, m_flags, _ = tvn.compute_target_layer_flags(lid, swa_loc_is_i64=swa_loc_i64)
                a_d = dn.build_attn_normal_mb_hc_desc_u64(
                    b_in=pa["b_in"], sb_in=pa["sb_in"], qn=pa["qn"], kn=pa["kn"],
                    b_q=pa["b_q"], sb_q=pa["sb_q"], b_a=pa["b_a"], sb_a=pa["sb_a"],
                    b_b=pa["b_b"], sb_b=pa["sb_b"], rope_table=pa["table"], sink=pa["sink"],
                    lut_fp8=self.pa_lut_fp8, fn_dual=hc_l["fn_dual"], hc_base=hc_l["base"],
                    hc_scale=hc_l["scale"], hc_norm=hc_l["norm"],
                    bs=bs, n_tok=n_tok, swa_pt_stride=int(swa_pt.stride(0)), swa_max_pages=int(swa_pt.shape[1]),
                    max_ori_slots=int(ori_kv.shape[0] * ori_kv.shape[1]),
                    eps=pa["eps"], hc_eps=hc_l["eps"], hc_rms_eps=hc_l["rms_eps"], hc_rounds=hc_l["rounds"],
                    rank=rank, flags=a_flags, windows=windows,
                    swa_loc=swa_loc, cmp_kv=cmp_kv_l, cmp_pt=cmp_pt_l, cmp_topk=None,
                    cmp_topk_len=cmp_tl_l, lut_fp4=lut_fp4_l, tap_gm=tap_ptr,
                    ncp=ncp, cmp_page_size=cmp_ps, cmp_pt_stride=cmp_pt_stride, cmp_max_pages=cmp_mp,
                    device=self.device,
                )
                wp = moe_ent["mb_w_ptrs"]
                m_d = dn.build_moe_mb_desc_u64(
                    gate=wp[0], bias=wp[1], shup=wp[2], shdown=wp[3],
                    b=wp[4], sb=wp[5], db=wp[6], dsb=wp[7], mx4_table=wp[8],
                    fn_dual=wp[9], hc_base=wp[10], hc_scale=wp[11], hc_norm=wp[12],
                    out_bf16=self.mb_out_bf16, next_post=self.mb_next_post, next_comb=self.mb_next_comb,
                    ws_a_task=self.mb_ws_a_task, ws_sa_task=self.mb_ws_sa_task,
                    rows=t, rank=rank, flags=m_flags, temp=temp, scale=scale, eps=ffn_eps, rms=ffn_rms,
                    windows=windows, device=self.device,
                )
            attn_descs.append(a_d)
            moe_descs.append(m_d)
            keep_refs.extend((a_d, m_d))

        # Epilogue descriptors ([head_input ->] Vocab Top1 -> Static Epilogue -> DSPARK Seed)
        head_input_desc = None
        if use_sb:
            head_input_desc = tax.build_head_input_desc(
                norm_f32=self.head_norm_f32, num_tokens=t, ffn_slots=1, x_is_fp32=True,
                eps=self.head_eps, device=self.device,
            )
            keep_refs.append(head_input_desc)
        vocab_desc = tax.build_vocab_top1_mx4_mb_desc(
            norm_w_bf16=(None if use_sb else self.head_norm_bf16),
            b_mx4=self.lm_b_mx4, w_bf16=self.lm_w_bf16,
            windows=windows, num_tokens=t, n_local=self.lm_n_local, vocab_offset=self.lm_v_start,
            rank=rank, eps=self.head_eps,
            is_fused=(not use_sb), with_comm=True, write_pairs=False, out_padded32=True,
            device=self.device,
        )
        fr_sl = fr.new_seq_lens if fr is not None else None
        fr_tok = fr.output_tokens if fr is not None else None
        epi_dflags = tvn.compute_static_epilogue_dtype_flags(
            candidates=input_ids, target_predict=pred_ids, seq_lens=seq_lens,
            req_pool_indices=req_pool_indices, out_cache_loc=out_loc, full_to_swa=full_to_swa_epi,
            new_seq_lens_out=new_seq_lens_out, num_correct_drafts_out=ncd_out,
            engram_history=engram_hist, verify_lens=epilogue.verify_lens_buf,
            inject_gate=epilogue.inject_gate_buf, future_relay_new_seq_lens=fr_sl,
        )
        epi_desc = tvn.build_dspark_static_epilogue_desc_u64(
            bs=bs, hist_stride=int(engram_hist.stride(0)), hist_width=int(engram_hist.shape[1]),
            map_len=int(full_to_swa_epi.numel()), dtype_flags=epi_dflags, ctrl_flags=0,
            verify_lens=epilogue.verify_lens_buf, inject_gate=epilogue.inject_gate_buf,
            block_accept_lens_out=epilogue.block_accept_lens_buf,
            future_relay_new_seq_lens=fr_sl, future_relay_output_tokens=fr_tok,
            device=self.device,
        )
        seed_desc = tax.build_dspark_seed_mx8_mb_desc(
            b_wm=sd["b_wm"], sb_wm=sd["sb_wm"], mn_f32=sd["mn_f32"],
            b_wk=sd["b_wk"], sb_wk=sd["sb_wk"], kn_f32=sd["kn_f32"], table_f32=sd["table_f32"],
            num_tokens=t, max_slots=int(seed_ori_kv[0].shape[0]),
            eps_main=sd["eps_main"], eps_kv=sd["eps_kv"], device=self.device,
        )
        keep_refs.extend((vocab_desc, epi_desc, seed_desc, epilogue.verify_lens_buf, epilogue.inject_gate_buf))
        for opt_buf in (epilogue.block_accept_lens_buf, fr_sl, fr_tok):
            if opt_buf is not None:
                keep_refs.append(opt_buf)

        onehot_pre = self.onehot_8[:t]
        descs = {
            "verify_meta": vmeta_desc,
            "embed": embed_desc,
            "engram": engram_desc,
            "mhc": mhc_descs,
            "idx_q": idx_q_descs,
            "attn": attn_descs,
            "moe": moe_descs,
            "vocab": vocab_desc,
            "static_epilogue": epi_desc,
            "seed": seed_desc,
        }
        if head_input_desc is not None:
            descs["head_input"] = head_input_desc

        sync_all = os.environ.get("SGLANG_NPU_DSV41_BLADERT_SYNC_ALL", "1") != "0"
        if use_sb:
            keep_refs.extend((onehot_pre, self.pa_attn_ws, self.pa_ring, self.pa_cp, self.pa_win_mask, self.pa_cmp_mask))
            with MegaCapture() as cap:
                tvn.record_dsv41_target_40l_sb_skeleton(
                    capture=cap,
                    input_ids=input_ids, positions=pos_1d, out_cache_loc=out_loc,
                    live_mask=live_mask, block_tables=bt, actual_seq_lengths_kv=actual_seq_lengths_kv,
                    seqused=seqused, start_pos=start_pos, cu_seqlens_q=cu_seqlens_q,
                    seqused_q=seqused, seq_lens=seq_lens, req_pool_indices=req_pool_indices,
                    full_to_swa=full_to_swa_epi, swa_pt=swa_pt, engram_history=engram_hist,
                    w_embed_local=w_embed_local, onehot_pre=onehot_pre,
                    pa_attn_ws=self.pa_attn_ws, main_hidden_tap=main_hidden_tap,
                    ori_kv_layers=ori_kv_layers, seed_ori_kv=seed_ori_kv,
                    kv_cmp_weights=kv_cmp_weights, low_ratio_pools=low_ratio_pools,
                    indexer_pools=indexer_pools, sparse_indexer_pools=sparse_indexer_pools,
                    descs=descs, replay_meta=replay_meta, cap_c2=cap_c2, t_cmp=cap_c2,
                    topk=index_topk, cand_topk_blocks=cand_topk_blocks,
                    pos_c1=pos_c1, loc_c1=loc_c1, topk_len_c1=tl1_1d,
                    pos_c2=pos_c2, loc_c2=loc_c2, topk_len_c2=tl2_1d,
                    cmp_lens_c2=cmp_lens_c2, cmp_res_c2=cmp_res_c2,
                    target_predict=pred_ids, num_correct_drafts=ncd_out, bonus=bonus_out,
                    cap_trim_lens=cap_trim_out, accept_lens=accept_lens_out,
                    new_seq_lens=new_seq_lens_out, out_tokens=out_tokens_out,
                    committed_swa_loc=committed_swa_loc, sync_all=sync_all, tp_group=None,
                )
        else:
            if self._bladert_res_bufs is None:
                self._bladert_res_bufs = [
                    _alloc_aligned((64, 4, D), torch.bfloat16, self.device, 64),
                    _alloc_aligned((64, 4, D), torch.bfloat16, self.device, 64),
                ]
            res_bufs = (self._bladert_res_bufs[0][:t], self._bladert_res_bufs[1][:t])
            y_io_buf = self.hc_layers[0]["y"][:t]
            keep_refs.extend((res_bufs[0], res_bufs[1], onehot_pre, y_io_buf))
            with MegaCapture() as cap:
                tvn.record_dsv41_target_40l_skeleton(
                    capture=cap, bs=bs, n_tok=n_tok,
                    input_ids=input_ids, positions=pos_1d, out_cache_loc=out_loc,
                    live_mask=live_mask, block_tables=bt, actual_seq_lengths_kv=actual_seq_lengths_kv,
                    seqused=seqused, start_pos=start_pos, cu_seqlens_q=cu_seqlens_q,
                    seqused_q=seqused, seq_lens=seq_lens, req_pool_indices=req_pool_indices,
                    full_to_swa=full_to_swa_epi, swa_pt=swa_pt, engram_history=engram_hist,
                    w_embed_local=w_embed_local, onehot_pre=onehot_pre, res_bufs=res_bufs,
                    moe_ws_misc=self.mb_ws_misc, attn_ws=self.attn_mb_ws, y_io_buf=y_io_buf,
                    main_hidden_tap=main_hidden_tap, ori_kv_layers=ori_kv_layers,
                    seed_ori_kv=seed_ori_kv, kv_cmp_weights=kv_cmp_weights,
                    low_ratio_pools=low_ratio_pools, indexer_pools=indexer_pools, sparse_indexer_pools=sparse_indexer_pools,
                    descs=descs, replay_meta=replay_meta, cap_c2=cap_c2, t_cmp=cap_c2,
                    topk=index_topk, cand_topk_blocks=cand_topk_blocks,
                    pos_c1=pos_c1, loc_c1=loc_c1, topk_len_c1=tl1_1d,
                    pos_c2=pos_c2, loc_c2=loc_c2, topk_len_c2=tl2_1d,
                    cmp_lens_c2=cmp_lens_c2, cmp_res_c2=cmp_res_c2,
                    target_predict=pred_ids, num_correct_drafts=ncd_out, bonus=bonus_out,
                    cap_trim_lens=cap_trim_out, accept_lens=accept_lens_out,
                    new_seq_lens=new_seq_lens_out, out_tokens=out_tokens_out,
                    committed_swa_loc=committed_swa_loc, sync_all=sync_all, tp_group=None,
                )
        segs = cap.segments()
        if len(segs) != 1:
            raise RuntimeError(
                f"Expected 1 BladeRT Target segment for shape={shape_key}, got {len(segs)}"
            )
        dev_id = int(self.device.index) if self.device.index is not None else int(torch.npu.current_device())
        unit = cap.build(device_id=dev_id)
        self._pending_bladert_meta[shape_key] = (
            fm if replay_meta is not None else None,
            epilogue if engram_hist is not None else None,
        )
        if self.rank == 0:
            logger.info(
                "[sgl_npu_mega][dsv41] Built 1-segment BladeRT Target GraphUnit "
                "(shape=%s, bs=%d, T=%d, path=%s, nodes=%d, replay_meta=%s, sync_all=%s)",
                shape_key, bs, t, "sb" if use_sb else "mb", len(segs[0]), replay_meta is not None, sync_all,
            )
        return unit, keep_refs

    def activate_bladert_shape(self, shape_key: Any) -> None:
        """Enable deferred replay metadata flags after TP8 publish vote succeeds."""
        pending = self._pending_bladert_meta.pop(shape_key, None)
        if pending is None:
            return
        fm, epilogue = pending
        if fm is not None:
            fm._dsv41_in_graph_replay_meta = True
        if epilogue is not None:
            epilogue.folds_engram_commit = True
        self._active_bladert_meta[shape_key] = pending

    def deactivate_bladert_shape(self, shape_key: Any) -> None:
        """Clear pending/active replay metadata flags when a shape is replaced or declined."""
        self._pending_bladert_meta.pop(shape_key, None)
        prev = self._active_bladert_meta.pop(shape_key, None)
        if prev is None:
            return
        fm, epilogue = prev
        if fm is not None:
            fm._dsv41_in_graph_replay_meta = False
        if epilogue is not None and not any(
            other_epi is epilogue for _, other_epi in self._active_bladert_meta.values()
        ):
            epilogue.folds_engram_commit = False

    @classmethod
    def attach(
        cls, model: Any, model_path: str | Path, *, context_len: int | None = None
    ) -> Dsv41TargetRuntime:
        existing = getattr(model, _ATTACHED_RUNTIME_ATTR, None)
        if existing is not None:
            return existing
        rt = cls(model, model_path, context_len=context_len)
        rt.install_layer_hooks(model)
        rt._init_target_lm_head(model)
        rt._init_fused_head(model)
        rt._init_assign_extend_hook()
        setattr(model, _ATTACHED_RUNTIME_ATTR, rt)
        return rt
