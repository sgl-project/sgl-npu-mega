# SPDX-License-Identifier: Apache-2.0
"""DSPARK Draft model runtime for DeepSeek-V4.1-Flash BladeRT ABI-4 GraphUnits."""

from __future__ import annotations

import gc
import logging
import os
import time
import types
from pathlib import Path
from typing import Any

import torch

from sgl_npu_mega.operators.ascendc import draft_native as dn

from .target import Dsv41TargetRuntime
from .weights import (
    D,
    E_DRAFT,
    H_LOCAL,
    _OpCmdKeepalive,
    _SafetensorSliceReader,
    _alloc_aligned,
    _build_rope_table,
    _mx4_lut,
    _pack_fn_dual,
    _pack_head_mx4,
    _pack_head_mx8,
    _resolve_max_rope_len,
    get_or_init_direct_reduce,
    resolve_fused_ops_dir,
)

logger = logging.getLogger(__name__)

_ATTACHED_DRAFT_RUNTIME_ATTR = "_sgl_npu_mega_dsv41_draft_rt"


def _draft_scratch_spec(t: int = 5) -> dict[str, tuple[torch.dtype, tuple[int, ...]]]:
    bf, fp, u8, i32 = torch.bfloat16, torch.float32, torch.uint8, torch.int32
    return dict(
        x=(bf, (t, D)),
        a=(u8, (1, D // 256, 4096)),
        sa=(u8, (1, D // 256, 128)),
        da=(u8, (6 * t, 4096)),
        dsa=(u8, (6 * t, 128)),
        ids=(i32, (t, 8)),
        coeff=(fp, (t, 8)),
        up=(fp, (t, 3 * t, 1024)),
        down=(fp, (t, D)),
        logits=(fp, (max(t, 4), E_DRAFT)),
        xq=(bf, (t, D)),
        shared_up=(fp, (t, 2 * H_LOCAL)),
        mid=(bf, (t, H_LOCAL)),
        shared=(fp, (t, D)),
        raw=(bf, (t, D)),
        tmp=(fp, (t, 40, 32)),
    )


class Dsv41DraftRuntime:
    """Packs all 3 DSPARK Draft stages and builds 1-segment BladeRT Draft GraphUnits."""

    def __init__(self, model: Any, model_path: str | Path, *, context_len: int | None = None):
        self.build_dir = resolve_fused_ops_dir()
        self.reducer = get_or_init_direct_reduce(self.build_dir)
        self.opcmd = self.reducer.opcmd
        self._opcmd_keep = _OpCmdKeepalive(512)
        self.rank = self.reducer.rank
        self.device = self.reducer.device
        self._draft_model = model
        self._last_capture_ctx: dict[str, Any] | None = None
        self._pending_bladert_meta: dict[Any, Any] = {}
        self._active_bladert_meta: dict[Any, Any] = {}

        dev = self.device
        self.enable_draft_mb = bool(getattr(self.reducer, "has_mb64", False))
        if self.enable_draft_mb:
            self.mb_onehot_64 = _alloc_aligned((64, 4), torch.float32, dev, 64)
            self.mb_onehot_64.zero_()
            self.mb_onehot_64[:, 0] = 1.0
            self.mb_attn_ws = _alloc_aligned((dn.ATTN_MB_WS_BYTES,), torch.uint8, dev, 64)
            self.mb_attn_ws.zero_()
            self.mb_moe_ws_misc = _alloc_aligned((dn.MOE_MB_WS_MISC_BYTES,), torch.uint8, dev, 64)
            self.mb_moe_ws_a = _alloc_aligned((192, 20, 4096), torch.uint8, dev, 64)
            self.mb_moe_ws_sa = _alloc_aligned((192, 20, 128), torch.uint8, dev, 64)
            self.mb_moe_out_bf16 = _alloc_aligned((64, D), torch.bfloat16, dev, 64)
            self.mb_moe_next_post = _alloc_aligned((64, 4), torch.float32, dev, 64)
            self.mb_moe_next_comb = _alloc_aligned((64, 4, 4), torch.float32, dev, 64)
            self.mb_res_buf = [
                _alloc_aligned((64, 4, D), torch.bfloat16, dev, 64),
                _alloc_aligned((64, 4, D), torch.bfloat16, dev, 64),
            ]

        stages = model.stages
        hf_cfg = getattr(model, "config", None)
        if hasattr(hf_cfg, "text_config"):
            hf_cfg = hf_cfg.text_config
        max_rope_len = _resolve_max_rope_len(hf_cfg, context_len)
        self.rope_table = _build_rope_table(hf_cfg, False, max_rope_len, dev)
        self.max_rope_pos = max_rope_len

        self.pa_lut_fp8 = (
            torch.arange(256, dtype=torch.uint8, device="cpu")
            .view(torch.float8_e4m3fn)
            .float()
            .to(dev)
            .contiguous()
        )
        self.pa_ring = _alloc_aligned((128, 512), torch.bfloat16, dev, 64)
        self.pa_ring.zero_()
        self.pa_win_mask = _alloc_aligned((128,), torch.float32, dev, 64)
        self.onehot_5 = _alloc_aligned((5, 1, 4), torch.float32, dev, 64)
        self.onehot_5.zero_()
        self.onehot_5[:, :, 0] = 1.0

        lut_buf = _mx4_lut(dev)
        self.shared_ffn_scratch: dict[str, torch.Tensor] = {}
        for k, (dt, shp) in _draft_scratch_spec(5).items():
            buf = _alloc_aligned(shp, dt, dev, 64)
            if k in ("a", "da"):
                buf.zero_()
            elif k in ("sa", "dsa"):
                buf.fill_(127)
            self.shared_ffn_scratch[k] = buf

        self.attn_shared = dict(
            a_x=torch.zeros((20, 4096), dtype=torch.uint8, device=dev),
            sa_x=torch.full((20, 128), 127, dtype=torch.uint8, device=dev),
            both_f32=torch.empty((5, 1792), dtype=torch.float32, device=dev),
            a_qr=torch.zeros((5, 4096), dtype=torch.uint8, device=dev),
            sa_qr=torch.full((5, 128), 127, dtype=torch.uint8, device=dev),
            q_f32=torch.empty((5, 4096), dtype=torch.float32, device=dev),
            new_kv=torch.empty((5, 512), dtype=torch.bfloat16, device=dev),
            tmp_attn=torch.empty((320, 576), dtype=torch.float32, device=dev),
            a_mix=torch.zeros((16, 4096), dtype=torch.uint8, device=dev),
            sa_mix=torch.full((16, 128), 127, dtype=torch.uint8, device=dev),
            down_f32=torch.empty((5, 1024), dtype=torch.float32, device=dev),
            a_down=torch.zeros((4, 4096), dtype=torch.uint8, device=dev),
            sa_down=torch.full((4, 128), 127, dtype=torch.uint8, device=dev),
            tmp_hc=torch.empty((32768,), dtype=torch.float32, device=dev),
        )

        t0 = time.perf_counter()
        reader = _SafetensorSliceReader(model_path)
        self.stage_entries: list[dict[str, Any]] = []
        try:
            for s_idx, stage in enumerate(stages):
                moe_w, attn_w = reader.load_draft_stage_tp8(
                    s_idx, self.rank, dev, self.reducer.device_group
                )
                mb_moe_w = (
                    reader.load_draft_stage_sym288_mb(s_idx, self.rank, dev)
                    if self.enable_draft_mb
                    else None
                )
                ffn_fn_dual = _pack_fn_dual(stage.hc_ffn_fn.data) if self.enable_draft_mb else None
                gate = stage.mlp.gate
                gate_w = gate.weight.data.to(torch.bfloat16).contiguous()
                bias = _alloc_aligned((E_DRAFT,), torch.float32, dev, 64)
                bias.copy_(gate.e_score_correction_bias.data.float()[:E_DRAFT])

                ffn_fn = _alloc_aligned((24, 4 * D), torch.float32, dev, 64)
                ffn_fn.copy_(stage.hc_ffn_fn.data.float())
                ffn_base = _alloc_aligned((32,), torch.float32, dev, 64)
                ffn_base.zero_()
                ffn_base[:24].copy_(stage.hc_ffn_base.data.float())
                ffn_scale = _alloc_aligned((8,), torch.float32, dev, 64)
                ffn_scale.zero_()
                ffn_scale[:3].copy_(stage.hc_ffn_scale.data.float().flatten()[:3])
                ffn_norm = _alloc_aligned((D,), torch.float32, dev, 64)
                ffn_norm.copy_(stage.post_attention_layernorm.weight.data.float())

                v: dict[str, torch.Tensor] = dict(self.shared_ffn_scratch)
                v.update(
                    gate=gate_w, bias=bias, **moe_w,
                    fn=ffn_fn, base=ffn_base, scale=ffn_scale, norm=ffn_norm, table=lut_buf,
                )

                hc_cfg = stage.hc_cfg
                routed_scale = float(
                    getattr(stage.mlp, "routed_scaling_factor", None)
                    or getattr(gate, "routed_scaling_factor", 1.5)
                )
                sa = stage.self_attn
                sink_slice = getattr(sa, "_attn_sink_local_slice", slice(self.rank * 8, (self.rank + 1) * 8))
                sink_local = _alloc_aligned((8,), torch.float32, dev, 64)
                sink_local.copy_(sa.attn_sink.data[sink_slice].float())
                attn_base = _alloc_aligned((32,), torch.float32, dev, 64)
                attn_base.zero_()
                attn_base[:24].copy_(stage.hc_attn_base.data.float())
                attn_scale = _alloc_aligned((8,), torch.float32, dev, 64)
                attn_scale.zero_()
                attn_scale[:3].copy_(stage.hc_attn_scale.data.float().flatten()[:3])
                attn_norm = _alloc_aligned((D,), torch.float32, dev, 64)
                attn_norm.copy_(stage.input_layernorm.weight.data.float())

                mb_w_ptrs = None
                if mb_moe_w is not None and ffn_fn_dual is not None:
                    mb_w_ptrs = (
                        gate_w.data_ptr(), bias.data_ptr(), moe_w["shup"].data_ptr(), moe_w["shdown"].data_ptr(),
                        mb_moe_w["b"].data_ptr(), mb_moe_w["sb"].data_ptr(), mb_moe_w["db"].data_ptr(), mb_moe_w["dsb"].data_ptr(),
                        lut_buf.data_ptr(),
                        ffn_fn_dual.data_ptr(), ffn_base.data_ptr(), ffn_scale.data_ptr(), ffn_norm.data_ptr(),
                    )
                self.stage_entries.append(
                    dict(
                        layer_id=int(sa.layer_id),
                        ffn_v=v,
                        ffn_scalars=(1.0, routed_scale, float(hc_cfg.eps), float(hc_cfg.rms_eps)),
                        mb_moe_w=mb_moe_w,
                        ffn_fn_dual=ffn_fn_dual,
                        mb_w_ptrs=mb_w_ptrs,
                        attn_w=attn_w,
                        q_norm=sa.q_norm.weight.data.float().contiguous(),
                        kv_norm=sa.kv_norm.weight.data.float().contiguous(),
                        q_norm_bf16=sa.q_norm.weight.data.to(torch.bfloat16).contiguous(),
                        kv_norm_bf16=sa.kv_norm.weight.data.to(torch.bfloat16).contiguous(),
                        sink=sink_local,
                        fn_dual=_pack_fn_dual(stage.hc_attn_fn.data),
                        hc_base=attn_base,
                        hc_scale=attn_scale,
                        hc_norm=attn_norm,
                        eps=float(getattr(sa, "eps", hc_cfg.rms_eps)),
                        hc_eps=float(hc_cfg.eps),
                        hc_rms_eps=float(hc_cfg.rms_eps),
                        hc_rounds=int(hc_cfg.sinkhorn_iters),
                    )
                )
        finally:
            reader.close()

        self._tail_weights_ready = False
        self._tail_ready = False
        self.tail_lm_b_mx4: torch.Tensor | None = None
        self.tail_lm_w_bf16: torch.Tensor | None = None
        self._init_draft_tail(model)

        gc.collect()
        torch.npu.empty_cache()
        if self.rank == 0:
            free_gb, total_gb = (x / (1024**3) for x in torch.npu.mem_get_info())
            logger.info(
                "[sgl_npu_mega][dsv41] Packed 3 DSPARK Draft stages%s in %.1fs | HBM used=%.2f/%.2f GiB",
                " + FusedDraftTail" if self._tail_weights_ready else "",
                time.perf_counter() - t0,
                total_gb - free_gb,
                total_gb,
            )

    def _init_draft_tail(self, model: Any) -> None:
        lm_head = getattr(model, "lm_head", None)
        mh = getattr(model, "markov_head", None)
        if lm_head is None or mh is None or int(getattr(mh, "markov_rank", 0)) != 256:
            return
        shard = getattr(lm_head, "shard_indices", None)
        if shard is None:
            return
        v_start = int(shard.org_vocab_start_index)
        v_end = int(shard.org_vocab_end_index)
        n_local = v_end - v_start
        if n_local < 32 or (n_local & 31) != 0 or n_local > 16384:
            return

        dev = self.device
        self.tail_lm_b, self.tail_lm_sb = _pack_head_mx8(lm_head.weight.data, n_local)
        self.tail_markov_embed = mh.markov_w1.weight.data.contiguous()
        self.tail_embed_is_fp32 = 1 if self.tail_markov_embed.dtype == torch.float32 else 0
        # Pad markov_w2 local slice to 16384 rows (32 AIC * 512 rows/AIC) for safe preload.
        mh_bf16 = _alloc_aligned((16384, 256), torch.bfloat16, dev, 64)
        mh_bf16.zero_()
        mh_bf16[:n_local].copy_(mh.markov_w2.weight.data[v_start:v_end].to(torch.bfloat16))
        self.tail_markov_head_bf16 = mh_bf16

        self.tail_norm_f32 = _alloc_aligned((D,), torch.float32, dev, 64)
        self.tail_norm_f32.copy_(model.stages[-1].norm.weight.data.float())
        self.tail_n_local = n_local
        self.tail_offset = v_start
        self.tail_eps = float(getattr(model, "norm_eps", 1e-6))

        if lm_head.weight.data.dtype == torch.bfloat16 and lm_head.weight.data.is_contiguous():
            shared_mx4 = getattr(lm_head, "_dsv41_lm_b_mx4", None)
            if shared_mx4 is not None and shared_mx4.device == dev:
                self.tail_lm_b_mx4 = shared_mx4
            else:
                self.tail_lm_b_mx4 = _pack_head_mx4(lm_head.weight.data, n_local)
            self.tail_lm_w_bf16 = lm_head.weight.data[:n_local]
            if self.rank == 0:
                logger.info(
                    "[sgl_npu_mega][dsv41] Draft tail MXFP4 MB ready (%s, N=%d)",
                    "shared lm_b_mx4" if shared_mx4 is not None else "standalone",
                    n_local,
                )
        self._tail_weights_ready = True

    def attach_draft_sampler(self, sampler: Any) -> bool:
        """Observe ``DsparkDraftSampler`` static output buffers during capture for BladeRT."""
        if not self._tail_weights_ready:
            return False
        if getattr(sampler, "_dsv41_tail_hooked", False):
            self._tail_ready = True
            return True
        if (
            not getattr(sampler, "greedy_draft", False)
            or int(getattr(sampler, "gamma", 0)) != 5
            or getattr(sampler, "confidence_out", None) is not None
            or getattr(sampler, "acceptance_estimator", None) is not None
        ):
            if self.rank == 0:
                logger.info(
                    "[sgl_npu_mega][dsv41] Skipping BladeRT draft tail hook "
                    "(greedy_draft=%s, gamma=%s, has_conf=%s)",
                    getattr(sampler, "greedy_draft", None),
                    getattr(sampler, "gamma", None),
                    getattr(sampler, "confidence_out", None) is not None,
                )
            return False

        rt = self
        sampler_cls = type(sampler)
        if not getattr(sampler_cls, "_dsv41_call_wrapped", False):
            orig_cls_call = sampler_cls.__call__

            def _dispatch_cls_call(self_s, hidden_states, input_ids, req_pool_indices):
                obs_fn = getattr(self_s, "_dsv41_capture_observer", None)
                if obs_fn is not None:
                    obs_fn(hidden_states, input_ids, req_pool_indices)
                return orig_cls_call(self_s, hidden_states, input_ids, req_pool_indices)

            sampler_cls.__call__ = _dispatch_cls_call
            sampler_cls._dsv41_orig_call = orig_cls_call
            sampler_cls._dsv41_call_wrapped = True

        def _dsv41_capture_observer(hidden_states, input_ids, req_pool_indices):
            del input_ids, req_pool_indices
            if not torch.npu.is_current_stream_capturing() or rt._last_capture_ctx is None:
                return
            bs = int(hidden_states.shape[0]) // int(sampler.query_token_num)
            vids = sampler.verify_ids
            if (
                rt._last_capture_ctx.get("bs") == bs
                and vids is not None
                and vids.dtype == torch.int64
                and vids.is_contiguous()
                and int(vids.shape[0]) >= bs
                and int(vids.shape[1]) == 6
            ):
                rt._last_capture_ctx["proposed"] = sampler.out[: bs * 5].view(bs, 5)
                rt._last_capture_ctx["verify_ids"] = vids[:bs]

        sampler._dsv41_capture_observer = _dsv41_capture_observer
        sampler._dsv41_tail_hooked = True
        self._tail_ready = True
        if self.rank == 0:
            logger.info(
                "[sgl_npu_mega][dsv41] Hooked DraftSampler capture observer (N=%d, offset=%d)",
                self.tail_n_local, self.tail_offset,
            )
        return True

    def install_hooks(self, model: Any) -> None:
        """Observe Draft capture inputs for BladeRT while delegating native/eager forward untouched."""
        rt = self
        orig_forward_impl = model._forward_impl

        def _dsv41_draft_forward_impl(self_m, input_ids, positions, forward_batch, input_embeds):
            del self_m
            t = int(input_ids.shape[0]) if input_embeds is None else int(input_embeds.shape[0])
            bs = int(getattr(forward_batch, "batch_size", 0))
            if torch.npu.is_current_stream_capturing():
                rt._last_capture_ctx = None
                if (
                    input_embeds is None
                    and 1 <= bs <= 8
                    and t == 5 * bs
                    and forward_batch.forward_mode.is_target_verify()
                    and getattr(forward_batch, "ragged_verify_layout", None) is None
                    and not (getattr(forward_batch, "actual_forward_mode", None) or forward_batch.forward_mode).is_idle()
                ):
                    from sglang.srt.model_executor.forward_context import get_attn_backend, get_token_to_kv_pool

                    attn_be = get_attn_backend()
                    rt._last_capture_ctx = dict(
                        input_ids=input_ids,
                        positions=positions,
                        forward_batch=forward_batch,
                        bs=bs,
                        t=t,
                        attn_backend=attn_be,
                        fm=getattr(attn_be, "forward_metadata", None),
                        pool=get_token_to_kv_pool(),
                    )
            return orig_forward_impl(input_ids, positions, forward_batch, input_embeds)

        model._forward_impl = types.MethodType(_dsv41_draft_forward_impl, model)

    def attach_attn_backend(self, attn_backend: Any) -> bool:
        """Install zero-launch Draft replay metadata fast return when BladeRT folds replay_meta."""
        if attn_backend is None or getattr(attn_backend, "_dsv41_draft_meta_hooked", False):
            return False
        orig_apply = getattr(attn_backend, "_apply_dsv4_graph_metadata", None)
        if orig_apply is None:
            return False

        rt = self
        logged_zero_launch = [False]

        def _fast_draft_apply_meta(self_b, *, metadata_key, forward_batch, in_capture):
            bs = int(getattr(forward_batch, "batch_size", 0))
            if (
                not in_capture
                and getattr(self_b, "is_draft_worker", False)
                and getattr(self_b, "is_hybrid_swa", False)
                and 1 <= bs <= 8
                and forward_batch.forward_mode.is_target_verify()
                and getattr(forward_batch, "ragged_verify_layout", None) is None
                and not (getattr(forward_batch, "actual_forward_mode", None) or forward_batch.forward_mode).is_idle()
                and metadata_key in self_b.graph_metadata
            ):
                metadata = self_b.graph_metadata[metadata_key]
                if getattr(metadata, "_dsv41_draft_in_graph_replay_meta", False):
                    self_b.forward_metadata = metadata
                    self_b.graph_mode = True
                    if not logged_zero_launch[0] and rt.rank == 0:
                        logged_zero_launch[0] = True
                        logger.info(
                            "[sgl_npu_mega][dsv41] Active zero-launch Draft replay metadata (bs=%d)",
                            bs,
                        )
                    return
            return orig_apply(
                metadata_key=metadata_key,
                forward_batch=forward_batch,
                in_capture=in_capture,
            )

        attn_backend._apply_dsv4_graph_metadata = types.MethodType(
            _fast_draft_apply_meta, attn_backend
        )
        attn_backend._dsv41_draft_meta_hooked = True
        Dsv41TargetRuntime._install_eager_mirrorless_fix(attn_backend, self.rank, "Draft")
        if self.rank == 0:
            logger.info("[sgl_npu_mega][dsv41] Hooked Draft zero-launch replay metadata")
        return True

    def _init_draft_seed(self, model: Any, model_path: str | Path) -> bool:
        return _attach_fused_draft_seed_to_model(
            model,
            model_path,
            device=self.device,
            rank=self.rank,
            fallback_rope=getattr(self, "rope_table", None),
        )

    def build_bladert_draft_unit(self, shape_key: Any) -> tuple[Any, list[Any]] | None:
        """Build a 1-segment BladeRT GraphUnit from the most recent Draft capture context."""
        ctx = self._last_capture_ctx
        self._last_capture_ctx = None
        if ctx is None or "proposed" not in ctx or "verify_ids" not in ctx or not self._tail_ready:
            return None

        input_ids = ctx["input_ids"]
        pos_1d = ctx["positions"].reshape(-1)
        forward_batch = ctx["forward_batch"]
        bs = int(ctx["bs"])
        t = int(ctx["t"])
        steps = t // bs
        use_sb = bs == 1
        if use_sb:
            if not (hasattr(self, "tail_lm_b") and hasattr(self, "tail_lm_sb")):
                return None
        elif (
            not self.enable_draft_mb
            or self.tail_lm_b_mx4 is None
            or not getattr(self.reducer, "has_mb64", False)
        ):
            return None
        attn_backend = ctx["attn_backend"]
        fm = ctx["fm"]
        pool = ctx["pool"]
        proposed = ctx["proposed"]
        verify_ids = ctx["verify_ids"]

        embed = getattr(self._draft_model, "embed_tokens", None) or getattr(
            getattr(self._draft_model, "model", None), "embed_tokens", None
        )
        w_embed_param = getattr(embed, "weight", None)
        w_embed_local = w_embed_param.data if w_embed_param is not None else None
        swa_pt_full = getattr(fm, "swa_page_table", None)
        if (
            steps != 5
            or input_ids.ndim != 1
            or int(input_ids.shape[0]) != t
            or input_ids.dtype not in (torch.int32, torch.int64)
            or not input_ids.is_contiguous()
            or tuple(pos_1d.shape) != (t,)
            or pos_1d.dtype != torch.int64
            or not pos_1d.is_contiguous()
            or (pos_1d.data_ptr() & 31) != 0
            or w_embed_local is None
            or w_embed_local.dtype != torch.bfloat16
            or not w_embed_local.is_contiguous()
            or (w_embed_local.data_ptr() & 31) != 0
            or int(w_embed_local.shape[1]) != D
            or swa_pt_full is None
            or swa_pt_full.dtype != torch.int32
            or not swa_pt_full.is_contiguous()
            or int(swa_pt_full.shape[0]) < bs
            or pool is None
            or (not use_sb and any(ent.get("mb_w_ptrs") is None for ent in self.stage_entries))
        ):
            if self.rank == 0:
                logger.warning(
                    "[sgl_npu_mega][dsv41] Skipping BladeRT Draft GraphUnit shape=%s "
                    "(bs=%d, steps=%d, ids=%s/%s, pos=%s/%s, swa_pt=%s)",
                    shape_key, bs, steps, tuple(input_ids.shape), input_ids.dtype,
                    tuple(pos_1d.shape), pos_1d.dtype,
                    None if swa_pt_full is None else (tuple(swa_pt_full.shape), swa_pt_full.dtype),
                )
            return None

        min_bs = int(os.environ.get("SGLANG_NPU_DSV41_BLADERT_DRAFT_MIN_BS", "1"))
        if bs < min_bs:
            return None

        from bladert.graph.capture.dag import MegaCapture
        from bladert.graph.native import load_native

        load_native()
        rank, win_arr = self.reducer.windows()
        windows = [int(win_arr[i]) for i in range(8)]
        swa_pt = swa_pt_full[:bs]

        keep_refs: list[Any] = [input_ids, pos_1d, swa_pt, proposed, verify_ids]
        replay_meta = None
        full_to_swa = getattr(attn_backend, "full_to_swa_index_mapping", None)
        req_to_token = getattr(attn_backend, "req_to_token", None)
        req_pool_indices = getattr(forward_batch, "req_pool_indices", None)
        seq_lens = getattr(forward_batch, "seq_lens", None)
        if (
            full_to_swa is not None
            and req_to_token is not None
            and req_pool_indices is not None
            and seq_lens is not None
            and req_pool_indices[:bs].is_contiguous()
            and seq_lens[:bs].is_contiguous()
        ):
            rpi = req_pool_indices[:bs]
            sl = seq_lens[:bs]
            ps = int(attn_backend.page_size)
            cap_pg = int(swa_pt.shape[1])
            max_pg = min((int(req_to_token.shape[1]) + ps - 1) // ps, cap_pg)
            dt_flags = dn.compute_replay_meta_dtype_flags(
                req_to_token=req_to_token,
                req_pool_indices=rpi,
                full_to_swa_mapping=full_to_swa,
                swa_page_table=swa_pt,
                seq_lens_dev=sl,
            )
            rm_desc = dn.build_replay_meta_batch_desc_u64(
                bs=bs,
                req_stride=int(req_to_token.stride(0)),
                bt_stride=int(swa_pt.stride(0)),
                page_size=ps,
                max_seq_pages=max_pg,
                clear_to_pages=cap_pg,
                map_len=int(full_to_swa.numel()),
                n_tok=steps,
                dtype_flags=dt_flags,
                device=self.device,
            )
            replay_meta = dn.ReplayMetaInputs(
                req_to_token=req_to_token,
                req_pool_indices=rpi,
                full_to_swa_mapping=full_to_swa,
                seq_lens_dev=sl,
                desc_u64=rm_desc,
            )
            keep_refs.extend((rpi, sl, rm_desc))

        embed_desc = dn.build_sharded_embed_desc_u64(
            n_tokens=t,
            rows_per_rank=int(w_embed_local.shape[0]),
            repeat_rows=4,
            id_is_i32=(input_ids.dtype == torch.int32),
            rank=rank,
            with_comm=True,
            windows=windows,
            device=self.device,
        )
        keep_refs.append(embed_desc)

        sync_all = os.environ.get("SGLANG_NPU_DSV41_BLADERT_SYNC_ALL", "1") != "0"
        ori_kv_layers = []
        attn_descs = []
        moe_descs = []
        num_stages = len(self.stage_entries)

        if use_sb:
            sh = self.attn_shared
            for s_idx, ent in enumerate(self.stage_entries):
                ori_kv = pool.get_swa_buffer(ent["layer_id"]).view(torch.uint8)
                ori_kv_layers.append(ori_kv)
                aw = ent["attn_w"]
                a_desc = dn.build_draft_attn_sb_desc_u64(
                    b_in=aw["b_in"], sb_in=aw["sb_in"], q_norm=ent["q_norm"], kv_norm=ent["kv_norm"],
                    b_q=aw["b_q"], sb_q=aw["sb_q"], b_a=aw["b_a"], sb_a=aw["sb_a"],
                    b_b=aw["b_b"], sb_b=aw["sb_b"], rope_table=self.rope_table, sink=ent["sink"],
                    lut_fp8=self.pa_lut_fp8, fn_dual=ent["fn_dual"], hc_base=ent["hc_base"],
                    hc_scale=ent["hc_scale"], hc_norm=ent["hc_norm"],
                    pa_ring=self.pa_ring, win_mask=self.pa_win_mask,
                    a_x=sh["a_x"], sa_x=sh["sa_x"], both_f32=sh["both_f32"],
                    a_qr=sh["a_qr"], sa_qr=sh["sa_qr"], q_f32=sh["q_f32"],
                    new_kv=sh["new_kv"], tmp_attn=sh["tmp_attn"],
                    a_mix=sh["a_mix"], sa_mix=sh["sa_mix"], down_f32=sh["down_f32"],
                    a_down=sh["a_down"], sa_down=sh["sa_down"], tmp_hc=sh["tmp_hc"],
                    rows=steps, max_pos=self.max_rope_pos, max_pages=int(swa_pt.shape[1]),
                    merge_mode=(0 if s_idx == 0 else 1), with_comm=True, rank=rank,
                    eps=ent["eps"], hc_eps=ent["hc_eps"], hc_rms_eps=ent["hc_rms_eps"],
                    hc_rounds=ent["hc_rounds"], windows=windows, device=self.device,
                )
                fv = ent["ffn_v"]
                temp, scale, ffn_eps, ffn_rms = ent["ffn_scalars"]
                f_desc = dn.build_moe_sb_desc_u64(
                    gate=fv["gate"], bias=fv["bias"], shup=fv["shup"], shdown=fv["shdown"],
                    b=fv["b"], sb=fv["sb"], db=fv["db"], dsb=fv["dsb"], mx4_table=fv["table"],
                    fn=fv["fn"], hc_base=fv["base"], hc_scale=fv["scale"], hc_norm=fv["norm"],
                    x=fv["x"], a=fv["a"], sa=fv["sa"], da=fv["da"], dsa=fv["dsa"],
                    ids=fv["ids"], coeff=fv["coeff"], up=fv["up"], down=fv["down"],
                    logits=fv["logits"], xq=fv["xq"], shared_up=fv["shared_up"],
                    mid=fv["mid"], shared=fv["shared"], raw=fv["raw"], tmp=fv["tmp"],
                    rows=steps, rank=rank, with_comm=True,
                    temp=temp, scale=scale, eps=ffn_eps, rms=ffn_rms,
                    windows=windows, device=self.device,
                )
                attn_descs.append(a_desc)
                moe_descs.append(f_desc)
                keep_refs.extend((a_desc, f_desc))

            tail_desc = dn.build_draft_tail_sb_desc_u64(
                norm_f32=self.tail_norm_f32, b_mx=self.tail_lm_b, sb_mx=self.tail_lm_sb,
                markov_embed=self.tail_markov_embed, markov_head_bf16=self.tail_markov_head_bf16,
                b_in=steps, steps=steps, ffn_slots=1, n_local=self.tail_n_local,
                offset=self.tail_offset, eps=self.tail_eps, rank=rank, with_comm=True,
                x_is_fp32=True, embed_is_fp32=bool(self.tail_embed_is_fp32),
                write_verify_ids=True, anchor_is_i32=(input_ids.dtype == torch.int32),
                windows=windows, device=self.device,
            )
            onehot_pre = self.onehot_5.reshape(steps, 4)
            keep_refs.extend((tail_desc, onehot_pre, *ori_kv_layers))
            with MegaCapture() as cap:
                dn.record_dsv41_draft_sb_graph(
                    capture=cap, steps=steps, input_ids=input_ids, w_embed_local=w_embed_local,
                    embed_desc_u64=embed_desc, positions=pos_1d, ori_kv_layers=ori_kv_layers,
                    swa_pt=swa_pt, onehot_pre=onehot_pre, anchor=input_ids,
                    attn_descs=attn_descs, ffn_descs=moe_descs, tail_desc_u64=tail_desc,
                    replay_meta=replay_meta, proposed=proposed, verify_ids=verify_ids,
                    sync_all=sync_all,
                )
        else:
            for s_idx, ent in enumerate(self.stage_entries):
                ori_kv = pool.get_swa_buffer(ent["layer_id"]).view(torch.uint8)
                ori_kv_layers.append(ori_kv)
                af, mf = dn.compute_draft_stage_flags(s_idx, num_stages, with_comm=True, use_mte64=True)
                aw = ent["attn_w"]
                a_desc = dn.build_attn_normal_mb_hc_desc_u64(
                    b_in=aw["b_in"], sb_in=aw["sb_in"], qn=ent["q_norm_bf16"], kn=ent["kv_norm_bf16"],
                    b_q=aw["b_q"], sb_q=aw["sb_q"], b_a=aw["b_a"], sb_a=aw["sb_a"],
                    b_b=aw["b_b"], sb_b=aw["sb_b"], rope_table=self.rope_table, sink=ent["sink"],
                    lut_fp8=self.pa_lut_fp8, fn_dual=ent["fn_dual"], hc_base=ent["hc_base"],
                    hc_scale=ent["hc_scale"], hc_norm=ent["hc_norm"],
                    bs=bs, n_tok=steps, swa_pt_stride=int(swa_pt.stride(0)), swa_max_pages=int(swa_pt.shape[1]),
                    max_ori_slots=int(ori_kv.shape[0] * ori_kv.shape[1]),
                    eps=ent["eps"], hc_eps=ent["hc_eps"], hc_rms_eps=ent["hc_rms_eps"],
                    hc_rounds=ent["hc_rounds"], rank=rank, flags=af, windows=windows, device=self.device,
                )
                wp = ent["mb_w_ptrs"]
                temp, scale, ffn_eps, ffn_rms = ent["ffn_scalars"]
                m_desc = dn.build_moe_mb_desc_u64(
                    gate=wp[0], bias=wp[1], shup=wp[2], shdown=wp[3],
                    b=wp[4], sb=wp[5], db=wp[6], dsb=wp[7], mx4_table=wp[8],
                    fn_dual=wp[9], hc_base=wp[10], hc_scale=wp[11], hc_norm=wp[12],
                    out_bf16=self.mb_moe_out_bf16, next_post=self.mb_moe_next_post, next_comb=self.mb_moe_next_comb,
                    ws_a_task=self.mb_moe_ws_a, ws_sa_task=self.mb_moe_ws_sa,
                    rows=t, rank=rank, flags=mf, temp=temp, scale=scale, eps=ffn_eps, rms=ffn_rms,
                    windows=windows, device=self.device,
                )
                attn_descs.append(a_desc)
                moe_descs.append(m_desc)
                keep_refs.extend((a_desc, m_desc))

            tail_flags = (
                dn.TAIL_FLAG_WRITE_VERIFY_IDS
                | dn.TAIL_FLAG_ANCHOR_STRIDE_STEPS
                | dn.TAIL_FLAG_TOP16
            )
            if self.tail_embed_is_fp32:
                tail_flags |= dn.TAIL_FLAG_EMBED_FP32
            if input_ids.dtype == torch.int32:
                tail_flags |= dn.TAIL_FLAG_ANCHOR_I32
            tail_desc = dn.build_draft_tail_mx4_mb_desc_u64(
                norm=self.tail_norm_f32, b_mx4=self.tail_lm_b_mx4, w_bf16=self.tail_lm_w_bf16,
                markov_embed=self.tail_markov_embed, markov_head_bf16=self.tail_markov_head_bf16,
                bs=bs, steps=steps, n_local=self.tail_n_local, offset=self.tail_offset,
                eps=self.tail_eps, rank=rank, with_mte=True, flags=tail_flags,
                windows=windows, device=self.device,
            )
            keep_refs.append(tail_desc)

            res_bufs = (self.mb_res_buf[0][:t], self.mb_res_buf[1][:t])
            onehot_pre = self.mb_onehot_64[:t]
            keep_refs.extend((res_bufs[0], res_bufs[1], onehot_pre, *ori_kv_layers))
            with MegaCapture() as cap:
                dn.record_dsv41_draft_mb_graph(
                    capture=cap, bs=bs, steps=steps, input_ids=input_ids, w_embed_local=w_embed_local,
                    embed_desc_u64=embed_desc, positions=pos_1d, ori_kv_layers=ori_kv_layers,
                    swa_pt=swa_pt, onehot_pre=onehot_pre, anchor=input_ids, res_bufs=res_bufs,
                    moe_ws_misc=self.mb_moe_ws_misc, attn_ws=self.mb_attn_ws,
                    attn_descs=attn_descs, moe_descs=moe_descs, tail_desc_u64=tail_desc,
                    replay_meta=replay_meta, proposed=proposed, verify_ids=verify_ids,
                    sync_all=sync_all,
                )
        segs = cap.segments()
        if len(segs) != 1:
            raise RuntimeError(f"Expected 1 BladeRT Draft segment for shape={shape_key}, got {len(segs)}")
        dev_id = int(self.device.index) if self.device.index is not None else int(torch.npu.current_device())
        unit = cap.build(device_id=dev_id)
        if self.rank == 0:
            logger.info(
                "[sgl_npu_mega][dsv41] Built 1-segment BladeRT Draft GraphUnit "
                "(shape=%s, bs=%d, path=%s, nodes=%d, replay_meta=%s, sync_all=%s)",
                shape_key, bs, "sb" if use_sb else "mb", len(segs[0]), replay_meta is not None, sync_all,
            )
        self._pending_bladert_meta[shape_key] = fm if replay_meta is not None else None
        return unit, keep_refs

    def activate_bladert_shape(self, shape_key: Any) -> None:
        """Enable deferred Draft replay metadata flag after TP8 publish vote succeeds."""
        fm = self._pending_bladert_meta.pop(shape_key, None)
        if fm is None:
            return
        fm._dsv41_draft_in_graph_replay_meta = True
        self._active_bladert_meta[shape_key] = fm

    def deactivate_bladert_shape(self, shape_key: Any) -> None:
        """Clear pending/active Draft replay metadata flag when replaced or declined."""
        self._pending_bladert_meta.pop(shape_key, None)
        fm = self._active_bladert_meta.pop(shape_key, None)
        if fm is not None:
            fm._dsv41_draft_in_graph_replay_meta = False

    @classmethod
    def attach(
        cls, model: Any, model_path: str | Path, *, context_len: int | None = None
    ) -> Dsv41DraftRuntime:
        existing = getattr(model, _ATTACHED_DRAFT_RUNTIME_ATTR, None)
        if existing is not None:
            return existing
        rt = cls(model, model_path, context_len=context_len)
        rt.install_hooks(model)
        rt._init_draft_seed(model, model_path)
        setattr(model, _ATTACHED_DRAFT_RUNTIME_ATTR, rt)
        return rt


def _attach_fused_draft_seed_to_model(
    model: Any,
    model_path: str | Path,
    *,
    device: torch.device,
    rank: int,
    fallback_rope: torch.Tensor | None = None,
) -> bool:
    """Idempotently pack DSPARK draft seed MXFP8 weights onto ``model._dsv41_draft_seed_state``."""
    if getattr(model, "_dsv41_draft_seed_state", None) is not None:
        return True
    stages = getattr(model, "stages", None)
    if stages is None or len(stages) != 3:
        return False

    dev = device
    reader = _SafetensorSliceReader(model_path)
    try:
        b_wm, sb_wm = reader._load_proj_mx8_slice(("mtp.0.main_proj",), None, rank, 80, dev)
        b_wk, sb_wk = reader._load_proj_mx8_slice(
            ("mtp.0.attn.wkv", "mtp.1.attn.wkv", "mtp.2.attn.wkv"), None, rank, 48, dev
        )
    finally:
        reader.close()

    mn_f32 = _alloc_aligned((D,), torch.float32, dev, 64)
    mn_f32.copy_(stages[0].main_norm.weight.data.float())
    kn_f32 = _alloc_aligned((3, 512), torch.float32, dev, 64)
    for si, stg in enumerate(stages):
        kn_f32[si].copy_(stg.self_attn.kv_norm.weight.data.float())
    if fallback_rope is not None:
        table_f32 = fallback_rope
    else:
        fc0 = getattr(stages[0].self_attn, "freqs_cis", None)
        if fc0 is not None and fc0.is_complex() and int(fc0.shape[-1]) == 32:
            table_f32 = torch.stack((fc0.real.float(), fc0.imag.float()), dim=1).contiguous().to(dev)
        else:
            return False

    eps_main = float(
        getattr(stages[0].main_norm, "variance_epsilon", getattr(stages[0].main_norm, "eps", 1e-6))
    )
    eps_kv = float(getattr(stages[0].self_attn, "eps", 1e-6))
    loc_i32 = _alloc_aligned((64,), torch.int32, dev, 64)

    model._dsv41_draft_seed_state = dict(
        b_wm=b_wm, sb_wm=sb_wm, mn_f32=mn_f32,
        b_wk=b_wk, sb_wk=sb_wk, kn_f32=kn_f32, table_f32=table_f32,
        loc_i32=loc_i32, eps_main=eps_main, eps_kv=eps_kv,
    )
    if rank == 0:
        logger.info("[sgl_npu_mega][dsv41] Packed DSPARK draft seed state for BladeRT")
    return True
