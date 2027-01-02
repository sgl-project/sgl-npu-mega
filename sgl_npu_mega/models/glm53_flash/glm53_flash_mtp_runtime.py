"""GLM-5.3-Flash fused Draft capture, staging, and replay."""

import logging
from contextlib import contextmanager
from copy import copy
from functools import partial, wraps
from itertools import chain
from types import SimpleNamespace

import torch

from sgl_npu_mega.integration.tensor_bind import copy_into
from sgl_npu_mega.operators.ascendc._payload import make_tensor_layout_guard

from .glm53_flash_bridge import (
    MAX_SERVING_BATCH_SIZE,
    ModelArgsGLM5_3Flash,
    use_flash_prepared_collectives,
)
from .glm53_flash_cache import (
    _host_prefix, _rows, _spec, _spec_matches,
    valid_padding,
)
from .glm53_flash_session import (
    _dist_rank,
    _storage,
    _view,
    capture_draft_step,
    capture_draft_suffix,
    capture_npu_graph,
    capture_phase,
    clear_flash_runtime_caches,
    emit_capture_audit,
    install_method_hook,
    npu_graph_ready,
    npu_stream_id,
    restore_method_hook,
    safe_close_unit,
)

logger = logging.getLogger(__name__)
_LAZY_SYMBOLS = {
    "admit_replay": "sgl_npu_mega.integration.routing",
    "all_admit": "sgl_npu_mega.integration.routing",
    "has_tp_peers": "sgl_npu_mega.integration.routing",
}
_METADATA_METHOD = "init_forward_metadata_out_graph"
_DRAFT_MX_CACHE: dict[tuple, tuple] = {}


def clear_draft_mx_cache() -> None:
    """清空 Draft 共享 MXFP8/Cube-NZ 权重打包缓存，释放衍生显存。"""
    _DRAFT_MX_CACHE.clear()


class DraftMetadataTicket:
    """Single-use ticket tracking deferred native draft metadata for one replay round."""

    def __init__(self, runner, backend, attention_backend, batch):
        self.runner, self.backend, self.attention_backend = runner, backend, attention_backend
        self._batch_id, self._selection, self._seed, self._rows = id(batch), batch._npu_mk_draft_graph, batch.spec_info, batch.batch_size
        self.deferred, self._pending = False, None

    def belongs_to(self, runner, backend, attention_backend) -> bool:
        return self.runner is runner and self.backend is backend and self.attention_backend is attention_backend

    def matches_round(self, batch, selection) -> bool:
        return id(batch) == self._batch_id and selection is self._selection

    def defer(self, original_init, view) -> bool:
        rows, padding = getattr(view, "batch_size", None), getattr(view, "num_padding", 0)
        key = self._selection[1] if self._selection is not None else None
        if (
            self.deferred or self._pending is not None or self.runner is None or id(view) == self._batch_id
            or getattr(view, "_npu_mk_draft_graph", None) is not self._selection
            or getattr(view, "spec_info", None) is not self._seed
            or not valid_padding(padding, rows if type(rows) is int else 0, self._rows)
            or rows != getattr(key, "size", key) or vars(view).get("_npu_mk_draft_metadata") is not self
        ):
            return False
        del vars(view)["_npu_mk_draft_metadata"]
        self._pending, self.deferred = (original_init, view), True
        return True

    def materialize(self) -> None:
        if self._pending is not None:
            original_init, view = self._pending
            self._pending = None
            try:
                original_init(view)
            except BaseException:
                self.close()
                raise
            self.deferred = False

    def discard(self) -> None:
        self._pending, self.deferred = None, False

    def close(self) -> None:
        self._pending = self._selection = self._seed = self.runner = self.backend = self.attention_backend = None
        self.deferred = False


class _DraftMetadataAdapter:
    """Wrap ``draft_attn_backend.init_forward_metadata_out_graph`` to defer work when MK owns the round."""

    def __init__(self, attention, original):
        self.attention, self.owner = attention, None

        @wraps(original)
        def init_forward_metadata_out_graph(*args, **kwargs):
            if (
                len(args) == 1 and not kwargs and type(args[0]) is SimpleNamespace
                and isinstance(ticket := vars(args[0]).get("_npu_mk_draft_metadata"), DraftMetadataTicket)
                and self._try_defer(ticket, original, args[0])
            ):
                return None
            return original(*args, **kwargs)

        self.wrapper = init_forward_metadata_out_graph
        self.wrapper._npu_mk_metadata_adapter = self
        # 通过共享 install_method_hook 安装钩子并记录哨兵，确保 detach 恢复类方法时不覆写为非法对象。
        self._previous = install_method_hook(attention, _METADATA_METHOD, self.wrapper)

    def _owns(self, runner, backend) -> bool:
        return (
            self.owner is not None and self.owner[0] is runner and self.owner[1] is backend
            and getattr(runner, "backend", None) is backend and getattr(runner, "draft_attn_backend", None) is self.attention
            and getattr(self.attention, _METADATA_METHOD, None) is self.wrapper
        )

    def arm(self, runner, backend, batch, shape_key, unit) -> None:
        bridge = getattr(getattr(backend, "npu_binding", None), "bridge", None)
        if self._owns(runner, backend) and bridge is not None and bridge.supports_fused_metadata_deferral(runner, shape_key, batch, unit):
            batch._npu_mk_draft_metadata = DraftMetadataTicket(runner, backend, self.attention, batch)

    def _try_defer(self, ticket, original, view) -> bool:
        runner, backend = ticket.runner, ticket.backend
        if not self._owns(runner, backend) or not ticket.belongs_to(runner, backend, self.attention):
            return False
        draft_runner = getattr(getattr(runner, "eagle_worker", None), "draft_runner", self.owner[2])
        return (
            valid_padding(getattr(view, "num_padding", None), getattr(view, "batch_size", 0))
            and all(getattr(view, f, None) is not None for f in ("forward_mode", "positions", "seq_lens", "req_pool_indices", "out_cache_loc"))
            and getattr(draft_runner, "canary_manager", False) is None
            and not self.owner[3]() and ticket.defer(original, view)
        )

    def detach(self, backend=None) -> None:
        if backend is not None and (self.owner is None or self.owner[1] is not backend):
            return
        restore_method_hook(self.attention, _METADATA_METHOD, self.wrapper, self._previous)
        self.owner = self.wrapper = None


_DRAFT_METADATA_ADAPTERS: dict[int, _DraftMetadataAdapter] = {}


def release_draft_metadata_adapter(backend) -> None:
    if (adapter := _DRAFT_METADATA_ADAPTERS.pop(id(backend), None)) is not None:
        runner = adapter.owner[0] if adapter.owner is not None else None
        adapter.detach(backend)
        if runner is not None and vars(runner).get("_npu_mk_metadata_backend") is backend:
            del runner._npu_mk_metadata_backend


class FlashDraftAdmission:
    """Track fused Draft candidates and arm deferred metadata for GLM-5.3-Flash."""

    def __init__(self, worker, binding):
        self.worker, self.npu_binding = worker, binding
        self._prepared_batch = self._prepared_key = None

    def bind(self, runner, in_capture) -> None:
        backend, attention = getattr(runner, "backend", None), getattr(runner, "draft_attn_backend", None)
        if self.npu_binding.draft_mode != "fused" or getattr(backend, "npu_binding", None) is not self.npu_binding:
            return
        prev = vars(runner).get("_npu_mk_metadata_backend")
        if prev is backend and isinstance(ad := _DRAFT_METADATA_ADAPTERS.get(id(backend)), _DraftMetadataAdapter) and ad._owns(runner, backend):
            return
        if prev is not None:
            release_draft_metadata_adapter(prev)
        if not callable(original := getattr(attention, _METADATA_METHOD, None)):
            return
        adapter = getattr(original, "_npu_mk_metadata_adapter", None)
        if not isinstance(adapter, _DraftMetadataAdapter):
            adapter = _DraftMetadataAdapter(attention, original)
        elif adapter.owner is not None and (prev_backend := adapter.owner[1]) is not backend:
            if (prev_runner := adapter.owner[0]) is not None and vars(prev_runner).get("_npu_mk_metadata_backend") is prev_backend:
                del prev_runner._npu_mk_metadata_backend
            if _DRAFT_METADATA_ADAPTERS.get(id(prev_backend)) is adapter:
                _DRAFT_METADATA_ADAPTERS.pop(id(prev_backend), None)
        adapter.owner = (runner, backend, getattr(self.worker, "draft_runner", None), in_capture)
        _DRAFT_METADATA_ADAPTERS[id(backend)] = adapter
        runner._npu_mk_metadata_backend = backend

    @staticmethod
    def clear_candidate(forward_batch) -> None:
        fields = vars(forward_batch)
        if isinstance(ticket := fields.pop("_npu_mk_draft_metadata", None), DraftMetadataTicket):
            ticket.close()
        fields.pop("_npu_mk_draft_graph", None)
        fields.pop("_npu_mk_draft_error", None)

    def remember_candidate(self, runner, forward_batch) -> None:
        self._prepared_batch = forward_batch
        self._prepared_key = (id(runner), id(getattr(forward_batch, "spec_info", None)))

    def deliver_candidate(self, runner, batch, draft_input, active, select_fused) -> None:
        forward_batch = None
        if self._prepared_key == (id(runner), id(draft_input)):
            forward_batch, self._prepared_batch, self._prepared_key = self._prepared_batch, None, None
        binding, backend = self.npu_binding, getattr(runner, "backend", None)
        if binding.draft_mode != "fused" or getattr(backend, "npu_binding", None) is not binding:
            return
        try:
            shape_key, graph = select_fused(runner, backend, batch, draft_input, forward_batch, active)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            if forward_batch is None:
                logger.warning("[sgl_npu_mega] Draft candidate selection failed without forward_batch: %s", exc, exc_info=True)
                return
            forward_batch._npu_mk_draft_error = exc
            return
        if graph is not None:
            forward_batch._npu_mk_draft_graph = (backend, shape_key, graph)
            if (adapter := _DRAFT_METADATA_ADAPTERS.get(id(backend))) is not None:
                adapter.arm(runner, backend, forward_batch, shape_key, graph)


def _lazy_integration_symbol(name: str):
    """Resolve SGLang-backed admission helpers lazily so this module imports without SGLang."""
    if name in globals():
        return globals()[name]
    if (mod_name := _LAZY_SYMBOLS.get(name)) is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    sym = getattr(import_module(mod_name), name)
    globals()[name] = sym
    return sym


def __getattr__(name: str):
    return _lazy_integration_symbol(name)


def _glm53_flash_draft_inputs(batch, steps):
    from sglang.srt.speculative.eagle_utils import per_step_draft_out_cache_loc

    seed = batch.spec_info
    slots = per_step_draft_out_cache_loc(batch.out_cache_loc, batch.batch_size, 1, steps)
    return seed.topk_index.reshape(-1), seed.hidden_states, *slots.unbind()[:-1]


def _can_bind_draft_seed(worker, batch, *, runner=None):
    """Bind only the exact read-only views staged by the host Draft runner."""
    runner = runner or getattr(worker, "cuda_graph_runner", None)
    buffers = getattr(runner, "buffers", None)
    rows, seed = batch.batch_size, batch.spec_info
    for name, field in (("topk_index", "topk_index"), ("hidden_states", "hidden_states"), ("dsa_seed_topk", "dsa_topk_indices")):
        buf, live = getattr(buffers, name, None), getattr(seed, field, None)
        if (
            not isinstance(buf, torch.Tensor) or not isinstance(live, torch.Tensor)
            or not buf.ndim or buf.shape[0] < rows or not buf.is_contiguous() or buf.storage_offset()
            or _view(buf[:rows]) != _view(live)
        ):
            return False
    return True


def _suffix_p2p_device(worker, hidden):
    shape = getattr(hidden, "shape", None)
    if (
        isinstance(shape, tuple) and len(shape) == 2 and shape[1] == 4096
        and shape[0] * 4096 * 2 > 64 * 1024 and hidden.dtype == torch.bfloat16
        and hidden.device.type == "npu" and getattr(worker.draft_runner.model.lm_head, "tp_size", 1) == 8
    ):
        return hidden.device.index
    return None


def _prepare_glm53_flash_draft_collectives(worker, hidden, *, suffix_device=None, include_logits: bool = True, draft_capture=None):
    from .glm53_flash_bridge import flash_p2p_policy
    from .glm53_flash_session import prepare_collectives
    from .glm53_flash_target_graph import local_top1_eligible

    model, rows = worker.draft_runner.model, hidden.shape[0]
    head = model.lm_head
    if not include_logits:
        return prepare_collectives(
            head, hidden, hidden.shape, hidden.dtype, hidden.dtype, role="Draft",
            include_gather=False, extra_gather_shapes=(), p2p_policy=partial(flash_p2p_policy, suffix_device),
        )
    vocab_size = getattr(getattr(model, "logits_processor", None), "vocab_size", ModelArgsGLM5_3Flash.vocab_size)
    has_vocab_pad = bool(getattr(getattr(head, "shard_indices", None), "num_added_elements_padded", 0))
    use_local_top1 = (
        1 <= rows <= MAX_SERVING_BATCH_SIZE
        and not has_vocab_pad
        and local_top1_eligible(getattr(head, "tp_size", 1), getattr(head, "num_embeddings_per_partition", 0),
                                vocab_size, None)
    )
    extra = (((1, 5 * rows), torch.bfloat16),) if use_local_top1 else ()
    return prepare_collectives(
        head, hidden, hidden.shape, hidden.dtype, hidden.dtype, role="Draft",
        draft_capture=draft_capture if use_local_top1 else None,
        include_gather=not use_local_top1, extra_gather_shapes=extra, p2p_policy=partial(flash_p2p_policy, suffix_device),
    )


class Glm53FlashDraftCarriedAttentionInputs:
    """Prepare per-step attention metadata for Draft Suffix using Draft Extend carried TopK seeds."""

    def __init__(self, worker, native_attention, *, fixed_page_table_type=None):
        self.worker, self.native_attention = worker, native_attention
        self.fixed_page_table_type = fixed_page_table_type
        self._static_query_lengths, self._fast_step_offsets = {}, {}
        self._deferral_layout = None
        self._captured_backend = getattr(worker, "draft_attn_backend", None)
        steps = getattr(self._captured_backend, "speculative_num_steps", None)
        backends = getattr(self._captured_backend, "attn_backends", ())
        self._captured_steps = tuple(backends[:steps - 1]) if fixed_page_table_type and isinstance(steps, int) and steps >= 2 else ()

    def supports_independent_staging(self, runner, batch, *, bucket_rows: int | None = None, check_seed=False):
        """Read-only check of the linear-chain DSA contract without building page tables or native metadata."""
        worker, attention = self.worker, runner.draft_attn_backend
        steps = getattr(attention, "speculative_num_steps", None)
        inner_steps = (steps - 1) if isinstance(steps, int) else 0
        query_rows = batch.batch_size if bucket_rows is None else bucket_rows
        if (
            worker is not runner.eagle_worker or attention is not self._captured_backend or attention is not worker.draft_attn_backend
            or worker.draft_runner.model.model.decoder.self_attn is not self.native_attention
            or getattr(attention, "topk", None) != 1 or not isinstance(steps, int) or not _draft_worker_spec_ok(worker)
            or steps != worker.speculative_num_steps or len(self._captured_steps) != inner_steps or len(attention.attn_backends) < inner_steps
            or any(s is not attention.attn_backends[i] or getattr(s, "speculative_step_id", None) != i or getattr(s, "dsa_dcp_target", False)
                   for i, s in enumerate(self._captured_steps))
        ):
            return False
        rows, cache, matched = batch.batch_size, self._deferral_layout, False
        if check_seed:
            seed = batch.spec_info
            tensors = (
                getattr(seed, "topk_index", None), getattr(seed, "hidden_states", None),
                batch.out_cache_loc, batch.positions, getattr(seed, "dsa_topk_indices", None),
                getattr(batch, "req_pool_indices", None), getattr(batch, "seq_lens", None),
            )
            matched = bool(cache) and rows == cache[0] and steps == cache[1] and cache[2].check_layout(tensors)
            if not matched and not _inputs_ready(worker, batch):
                return False
        if matched:
            if not (worker.index_share_for_mtp_iteration and getattr(batch, "out_cache_loc_is_physical", False)
                    and worker.seed_dsa_topk_from_draft_extend and not self.native_attention.should_run_indexer(tensors[4])):
                return False
        elif not self.accepts(batch):
            return False
        if self.static_query_lengths(batch, rows=query_rows) is None or self._fast_linear_decode_context(
            batch, self._captured_steps, rows, batch.positions.device, validate_only=True, layout_checked=matched,
        ) is None:
            return False
        if check_seed and cache is None and type(rows) is int and type(steps) is int and all(
            type(t) is torch.Tensor and t.layout == torch.strided and not t.is_nested for t in tensors
        ):
            guard = make_tensor_layout_guard(tensors)
            self._deferral_layout = (rows, steps, guard) if hasattr(guard, "check_layout") else False
        return True

    def _fast_linear_decode_context(self, batch, backends, rows, device, *, validate_only=False, layout_checked=False):
        """Use live SGLang request rows without reading device indices back to the host."""
        mode = getattr(batch, "forward_mode", None)
        if (
            self.fixed_page_table_type is None or mode is None or not mode.is_decode()
            or getattr(batch, "spec_info", None) is None or getattr(batch, "attn_cp_metadata", None) is not None
            or any(type(b) is not self.fixed_page_table_type or getattr(b, "dense_mla_dcp_target", False)
                   or getattr(b, "use_quant_flash_attn", False) or getattr(b, "is_hybrid_swa", False)
                   or not isinstance(getattr(b, "speculative_step_id", None), int) for b in backends)
        ):
            return None
        first = backends[0]
        pool, page_size = getattr(first, "req_to_token_pool", None), getattr(first, "page_size", None)
        req_to_token = getattr(pool, "req_to_token", None)
        if req_to_token is None or not isinstance(page_size, int) or page_size <= 0 or any(b.req_to_token_pool is not pool or b.page_size != page_size for b in backends[1:]):
            return None
        req_pool_indices, seq_lens = getattr(batch, "req_pool_indices", None), getattr(batch, "seq_lens", None)
        if not layout_checked and any(
            not isinstance(t, torch.Tensor) or t.shape != (rows,) or t.device != device
            or t.dtype not in (torch.int32, torch.int64)
            for t in (req_pool_indices, seq_lens)
        ):
            return None
        # For a positive page size the strided page view is nonempty iff the 2-D table is nonempty.
        if (
            validate_only and type(req_to_token) is torch.Tensor and req_to_token.layout == torch.strided
            and not req_to_token.is_nested and req_to_token.ndim == 2
        ):
            return True if all(req_to_token.shape) and req_to_token.device == device else None
        token_pages = req_to_token[:, ::page_size]
        if token_pages.ndim != 2 or not all(token_pages.shape) or token_pages.device != device:
            return None
        return token_pages, page_size, req_pool_indices, seq_lens, tuple(b.speculative_step_id + 1 for b in backends)

    def _fast_linear_decode_metadata(self, batch, backends, rows, device):
        if (ctx := self._fast_linear_decode_context(batch, backends, rows, device)) is None:
            return None
        token_pages, page_size, req_pool_indices, seq_lens, offsets = ctx
        pages = token_pages[req_pool_indices] // page_size
        pages = pages if pages.dtype == torch.int32 else pages.to(torch.int32)
        q_len = self._get_or_create_query_lengths(rows, device)
        if (step_offsets := self._fast_step_offsets.get((offsets, device))) is None:
            step_offsets = self._fast_step_offsets[(offsets, device)] = torch.tensor(offsets, device=device, dtype=torch.int32).unsqueeze(1)
        base_kv = seq_lens if seq_lens.dtype == torch.int32 else seq_lens.to(torch.int32)
        return tuple((pages, q_len, kv_len) for kv_len in (base_kv.unsqueeze(0) + step_offsets).unbind(0))

    def _get_or_create_query_lengths(self, rows, device):
        if (q_len := self._static_query_lengths.get((rows, device))) is None:
            q_len = self._static_query_lengths[(rows, device)] = torch.arange(1, rows + 1, device=device, dtype=torch.int32)
        return q_len

    def static_query_lengths(self, batch, *, rows: int | None = None):
        return self._static_query_lengths.get((batch.batch_size if rows is None else rows, batch.positions.device))

    def accepts(self, batch, *, capture: bool = False):
        worker, rows = self.worker, batch.batch_size
        carry, slots = getattr(batch.spec_info, "dsa_topk_indices", None), batch.out_cache_loc
        width = ModelArgsGLM5_3Flash.index_topk + ModelArgsGLM5_3Flash.index_kpool - 1
        return (
            worker.index_share_for_mtp_iteration and (True if capture else bool(getattr(batch, "out_cache_loc_is_physical", False)))
            and slots is not None and slots.shape == (rows * worker.speculative_num_steps,)
            and slots.dtype in (torch.int32, torch.int64) and slots.device == batch.positions.device and slots.is_contiguous()
            and worker.seed_dsa_topk_from_draft_extend and carry is not None and carry.shape == (rows, width)
            and carry.dtype == torch.int32 and carry.device == slots.device and carry.is_contiguous()
            and not self.native_attention.should_run_indexer(carry)
        )

    def __call__(self, batch, *, capture: bool = False):
        if not self.accepts(batch, capture=capture):
            return None
        worker, rows, device = self.worker, batch.batch_size, batch.positions.device
        backends = worker.draft_attn_backend.attn_backends[:worker.speculative_num_steps - 1]
        if not backends or len(backends) != worker.speculative_num_steps - 1 or any(getattr(b, "dsa_dcp_target", False) for b in backends):
            return None
        return self._fast_linear_decode_metadata(batch, backends, rows, device)


def _assemble_glm53_flash_draft_components(outer, pool, attn_backend, rows: int, *, steps=None, need_logits: bool = True):
    from .glm53_flash_bridge import ReplicatedEmbedding
    from .glm53_flash_mtp import (
        Glm53FlashDraftAttention,
        Glm53FlashDraftDecoder,
        Glm53FlashDraftMLA,
        Glm53FlashDraftMLAProjections,
        glm53_flash_draft_capture_ops,
    )
    from .glm53_flash_target_graph import DraftLogits

    native = outer.model
    attention = native.decoder.self_attn
    from .glm53_flash_cache import validate_kv

    if getattr(attn_backend, "dsa_dcp_target", False):
        raise ValueError("GLM-5.3-Flash Draft requires Native MLA with local context")
    latent = validate_kv(pool, attention.layer_id)
    if latent.ndim != 4 or latent.shape[1] != attn_backend.page_size:
        raise ValueError("GLM-5.3-Flash Draft KV view must match the Native DSA page size")
    from .glm53_flash_ops import effective_norm_bias

    packed = False
    if (1 <= rows <= 16 and (steps is None or 2 <= steps <= 7) and latent.dtype == torch.float8_e4m3fn
            and getattr(outer.lm_head, "tp_size", None) == 8
            and attention.num_local_heads == 8
            and attention.q_b_proj.weight.dtype == torch.float8_e4m3fn
            and effective_norm_bias(attention.q_a_layernorm) is None
            and effective_norm_bias(attention.kv_a_layernorm) is None):
        from sgl_npu_mega.operators.ascendc._payload import has_kernels

        packed = has_kernels("dual_branch_rms_mx_fp8_kv_scatter")
    projections = Glm53FlashDraftMLAProjections(attention, fused_qkv_split=packed)
    if latent.dtype == torch.float8_e4m3fn:
        empty = latent.new_empty((rows, projections.heads, 0), dtype=torch.bfloat16)
        mla = Glm53FlashDraftMLA(
            latent, empty, None, scale=attention.scaling,
            tp8_fp8=getattr(outer.lm_head, "tp_size", None) == 8,
        )
    else:
        mla = Glm53FlashDraftMLA(latent, attn_backend._a5_zero_rope(latent, (rows, projections.heads, 64)), attn_backend._a5_zero_rope(latent, (*latent.shape[:-1], 64)), scale=attention.scaling)
    # Disable input_layernorm+MX fusion for Draft to stay 0-ULP aligned with Native NextN's separate BF16 RMSNorm+MX,
    # avoiding E8M0 scale boundary flips on ~10%-25% of rows and multi-step autoregressive accept_len drift.
    decoder = Glm53FlashDraftDecoder.from_native(native, Glm53FlashDraftAttention(projections, mla))
    logits = DraftLogits.from_native(outer, max_rows=MAX_SERVING_BATCH_SIZE) if need_logits else None
    embed = ReplicatedEmbedding(native.embed_tokens)
    operators = glm53_flash_draft_capture_ops(rows, fp8=latent.dtype == torch.float8_e4m3fn, device=latent.device)
    return attention, projections, mla, decoder, logits, embed, operators


class _DraftSessionBase:
    """Shared lifecycle, host-index validation, and capture assembly for Fused and Stepwise Draft sessions."""

    def __init__(self, session, steps, attention_inputs):
        self.session, self.steps = session, steps
        self.attention_inputs = attention_inputs
        self._reported_replay = False

    @classmethod
    def _assemble_native_carried(cls, worker, batch, *, need_logits: bool):
        from sglang.srt.hardware_backend.npu.attention.ascend_dsa_backend import AscendDSAAttnBackend

        from .glm53_flash_cache import DraftCacheGuard

        dr = worker.draft_runner
        attention, projections, mla, decoder, logits, embed, operators = _assemble_glm53_flash_draft_components(
            dr.model, dr.token_to_kv_pool, worker.draft_attn_backend.attn_backends[0], batch.batch_size,
            steps=worker.speculative_num_steps, need_logits=need_logits,
        )
        decoder.small_ops = 1 <= batch.batch_size <= 16 and mla.tp8_fp8 and mla.latent.dtype == torch.float8_e4m3fn
        # 4.6 真机 ABBA 实证：BS=1 (routes=8) 下 CANN 3-op 最快，BS>=4 (routes>=32) 走 mx_grouped_mlp 净省 +38.9us/4step (0-ULP)。
        decoder.allow_fused_mlp = decoder.small_ops and batch.batch_size >= 4
        guard = DraftCacheGuard(dr.token_to_kv_pool, attention.layer_id, mla.latent)
        attn_inputs = Glm53FlashDraftCarriedAttentionInputs(
            worker, attention, fixed_page_table_type=AscendDSAAttnBackend,
        )
        return attention, projections, mla, decoder, logits, embed, operators, guard, attn_inputs

    @staticmethod
    def _validate_host_req_indices(batch, rows: int, num_req_rows: int) -> None:
        """Reject out-of-bounds active rows upfront without D2H sync when host CPU request-pool indices are available."""
        host_req = getattr(batch, "req_pool_indices_cpu", None)
        if host_req is None:
            return
        if isinstance(host_req, torch.Tensor) and host_req.device.type != "cpu":
            return
        vals = _host_prefix(host_req, rows)
        if len(vals) < rows or any(int(idx) < 0 or int(idx) >= num_req_rows for idx in vals):
            raise IndexError(f"GLM-5.3-Flash Draft req_pool_indices_cpu out of bounds [0, {num_req_rows})")

    def close(self):
        if (device := self.session.inputs[0].device).type == "npu":
            torch.npu.synchronize(device)
        self.session.close()


def _weight_cache_key(weight):
    """基于底层存储元数据构造稳定缓存键，避免每次 .detach() 新包装对象导致跨 BS 桶失配。"""
    if isinstance(weight, torch.Tensor):
        return (_storage(weight), weight.storage_offset(), weight.shape, weight.stride(), weight.dtype, weight.device)
    dev = getattr(weight, "device", None)
    return (id(weight), getattr(weight, "shape", None), dev if isinstance(dev, torch.device) else str(dev))


def _draft_mx_weights(projection, logits, *, rows, steps, tp8_fp8):
    """按底层权重存储与打包路径复用 Draft 前置投影与词表打包权重，避免多 BS 桶重复占用 NZ 显存。"""
    if not (1 <= rows <= MAX_SERVING_BATCH_SIZE and 2 <= steps <= 7 and tp8_fp8 and logits.tp_size == 8
            and logits.local_top1_offset is not None and logits.weight.shape == (19360, 4096)
            and projection.weight.shape == (4096, 8192)
            and projection.weight.device == logits.weight.device):
        return None
    from sgl_npu_mega.operators.ascendc.mx_ops import mx_linear_cube_available, pack_mx_linear_cube_weight

    use_cube = bool(rows >= 2 and projection.weight.device.type == "npu" and mx_linear_cube_available(projection.weight.device))
    cache_key = (_weight_cache_key(projection.weight), _weight_cache_key(logits.weight), use_cube)
    if (cached := _DRAFT_MX_CACHE.get(cache_key)) is not None:
        return cached[2]

    if use_cube:
        with torch._C._DisableTorchDispatch():
            packed = (pack_mx_linear_cube_weight(projection.weight), pack_mx_linear_cube_weight(logits.weight))
    else:
        def pack(weight):
            q, scale = torch.ops.npu.npu_dynamic_mx_quant(weight, dst_type=torch.float8_e4m3fn, scale_alg=1)
            return q.t(), scale.transpose(0, 1)

        packed = (pack(projection.weight), pack(logits.weight))
    # 持有源权重视图引用直至 clear_draft_mx_cache()，确保缓存存活期间底层 storage 地址不会被 GC 复用。
    _DRAFT_MX_CACHE[cache_key] = (projection.weight, logits.weight, packed)
    return packed


class Glm53FlashDraftSuffixSession(_DraftSessionBase):
    """Single-bucket linear-chain Draft Suffix Blade session with entry NPUGraph staging cache."""

    def __init__(self, session, steps, attention_inputs):
        super().__init__(session, steps, attention_inputs)
        outputs = getattr(session, "outputs", None)
        self._token_buffers = self._allocate_tokens(outputs) if outputs else None
        self._token_index = 0
        self._stage_graph_disabled = False
        self._stage_graphs, self._stage_warmup_sigs = {}, {}
        self._stage_capture_count = self._full_bucket_capture_count = 0
        self._fast_stage_cache = self._last_stage_graph = self._i64_slot_owner = None

    @classmethod
    def capture(cls, batch, steps, *, embed, projection, decoder_step, select_token, attention_inputs, borrowed, cache_writes, extra_native_ops=None, bind_seed=False):
        tokens, hidden, *slots = _glm53_flash_draft_inputs(batch, steps)
        metadata = attention_inputs(batch, capture=True)
        if steps < 2 or metadata is None or len(metadata) != len(slots) or any(len(step) != 3 for step in metadata) or not cache_writes:
            raise ValueError("GLM-5.3-Flash Draft suffix requires attention inputs and cache writes for its decoder")
        from .glm53_flash_ops import glm53_flash_default_native_ops

        session = capture_draft_suffix(
            embed, projection, decoder_step, select_token, tokens, hidden, slots, step_inputs=metadata, borrowed=borrowed,
            extra_native_ops=extra_native_ops, default_native_ops=glm53_flash_default_native_ops(),
            carried_indices=batch.spec_info.dsa_topk_indices,
            static_query_lengths=attention_inputs.static_query_lengths(batch), bind_seed=bind_seed,
        )
        return cls(session, steps, attention_inputs)

    @classmethod
    def capture_native_carried(cls, worker, batch, projection, *, runner=None, p2p_top1=None):
        _, projections, mla, decoder, logits, embed, operators, guard, attn_inputs = cls._assemble_native_carried(
            worker, batch, need_logits=True,
        )
        prefix = projection
        select = partial(logits.select, p2p_top1=p2p_top1) if p2p_top1 is not None else logits.select
        packed = _draft_mx_weights(
            projection, logits, rows=batch.batch_size, steps=worker.speculative_num_steps, tp8_fp8=mla.tp8_fp8,
        )
        constants = ()
        if packed is not None:
            prefix = partial(projection, mx_weight=packed[0])
            select = partial(select, mx_weight=packed[1])
            decoder.return_lm_mx = True
            constants = tuple(t for entry in packed for t in entry if isinstance(t, torch.Tensor))
            logger.info("[sgl_npu_mega] Draft MXFP8 prefix and vocabulary projections, BS%d MTP%d", batch.batch_size, worker.speculative_num_steps)
        unit = cls.capture(
            batch, worker.speculative_num_steps, embed=embed, projection=prefix, decoder_step=decoder,
            select_token=select, attention_inputs=attn_inputs,
            borrowed=(*embed.borrowed, *projection.borrowed, *projections.borrowed, *mla.borrowed,
                      *decoder.borrowed, *logits.borrowed, *constants),
            cache_writes=mla.cache_writes, extra_native_ops=operators,
            bind_seed=_can_bind_draft_seed(worker, batch, runner=runner),
        )
        unit.cache_guard = guard
        return unit

    def inputs(self, batch):
        if (metadata := self.attention_inputs(batch)) is None or len(metadata) != self.steps - 1:
            return None
        inputs = (*_glm53_flash_draft_inputs(batch, self.steps), *chain.from_iterable(metadata), batch.spec_info.dsa_topk_indices)
        return inputs if self.session.accepts(*inputs) else None

    def verify_seed(self, batch):
        if 0 in self.session.bound_inputs:
            seed = batch.spec_info
            ids = getattr(seed, "topk_index", None)
            self.session.verify_bound(0, ids.reshape(-1) if isinstance(ids, torch.Tensor) else None)
            self.session.verify_bound(1, getattr(seed, "hidden_states", None))
            self.session.verify_bound(len(self.session.inputs) - 1, getattr(seed, "dsa_topk_indices", None))

    def fast_stage_plan(self, batch, *, capture: bool = False, live_rows: int | None = None):
        inner_steps, targets = self.steps - 1, self.session.inputs
        if not self.attention_inputs.accepts(batch, capture=capture):
            return None
        attn_in, rows, device = self.attention_inputs, batch.batch_size, batch.positions.device
        backends = attn_in.worker.draft_attn_backend.attn_backends[:inner_steps]
        if len(backends) != inner_steps or any(getattr(b, "dsa_dcp_target", False) for b in backends) or (ctx := attn_in._fast_linear_decode_context(batch, backends, rows, device)) is None:
            return None
        token_pages, page_size, req_pool_indices, seq_lens, offsets = ctx
        check_rows = rows if live_rows is None else min(rows, int(live_rows))
        self._validate_host_req_indices(batch, check_rows, int(token_pages.shape[0]))
        seed, bucket_rows = batch.spec_info, targets[0].shape[0]
        tokens, hidden, out_cache_loc, carry = seed.topk_index.reshape(-1), seed.hidden_states, batch.out_cache_loc, seed.dsa_topk_indices
        if rows != bucket_rows:
            return None
        if (
            (tokens.shape, tokens.dtype, tokens.device) != ((rows,), targets[0].dtype, targets[0].device)
            or (hidden.shape, hidden.dtype, hidden.device) != ((rows, targets[1].shape[1]), targets[1].dtype, targets[1].device)
            or (carry.shape, carry.dtype, carry.device) != ((rows, targets[-1].shape[1]), targets[-1].dtype, targets[-1].device)
            or out_cache_loc.dtype not in (torch.int32, torch.int64) or targets[2].dtype not in (torch.int32, torch.int64) or out_cache_loc.device != targets[2].device
            or (q_len := attn_in._static_query_lengths.get((bucket_rows, device))) is None
        ):
            return None
        # A supported input layout may still have moved since graph capture.
        self.verify_seed(batch)
        page_shape = (bucket_rows, token_pages.shape[1])
        for s in range(inner_steps):
            base = 2 + inner_steps + 3 * s
            slot_t, page_t, q_t, kv_t = targets[2 + s], targets[base], targets[base + 1], targets[base + 2]
            if (
                slot_t.shape != (bucket_rows,) or page_t.shape != page_shape or page_t.dtype != torch.int32 or page_t.device != device
                or kv_t.shape != (bucket_rows,) or kv_t.dtype != torch.int32 or kv_t.device != device
            ):
                return None
            self.session.verify_bound(base + 1, q_len)
            if q_t is not q_len and (q_len.shape, q_len.dtype, q_len.device) != (q_t.shape, q_t.dtype, q_t.device):
                return None
        return (rows, bucket_rows, device, token_pages, page_size, req_pool_indices, seq_lens, offsets, tokens, hidden, out_cache_loc, carry, q_len, check_rows)

    def _stage_seed_and_tail(self, tokens, hidden, q_len, carry, inner_steps):
        targets, bound = self.session.inputs, self.session.bound_inputs
        for idx, src in enumerate((tokens, hidden)):
            if idx not in bound and src is not targets[idx]:
                copy_into(targets[idx], src, str(idx), prefix="Draft seed")
        for s in range(inner_steps):
            if (q_idx := 2 + inner_steps + 3 * s + 1) not in bound:
                targets[q_idx].copy_(q_len)
        if (carry_idx := len(targets) - 1) not in bound:
            targets[carry_idx].copy_(carry)

    def _try_triton_stage(self, plan) -> bool:
        """Unpack Draft session input slots at the model layer, invoke the pure-tensor Triton staging kernel, and stage tail inputs."""
        from sgl_npu_mega.operators.triton.metadata_refresh import try_triton_stage_draft_fast

        (rows, _, _, token_pages, page_size, req_pool_indices, seq_lens,
         offsets, tokens, hidden, out_cache_loc, carry, q_len, check_rows) = plan
        inner_steps = self.steps - 1
        targets, bound = self.session.inputs, self.session.bound_inputs
        aliased = {idx for idx, _ in self.session.input_aliases}
        if (
            offsets != tuple(range(1, inner_steps + 1))
            or (2 + inner_steps) in bound
            or any((2 + s) in bound or (2 + inner_steps + 3 * s + 2) in bound for s in range(inner_steps))
            or any((2 + inner_steps + 3 * s) not in aliased and (2 + inner_steps + 3 * s) not in bound for s in range(1, inner_steps))
        ):
            return False
        slot_targets = tuple(targets[2 + s] for s in range(inner_steps))
        kv_targets = tuple(targets[2 + inner_steps + 3 * s + 2] for s in range(inner_steps))
        if not try_triton_stage_draft_fast(
            token_pages, req_pool_indices, seq_lens, out_cache_loc, targets[2 + inner_steps],
            slot_targets, kv_targets, rows=rows, steps=self.steps, page_size=int(page_size),
            live_rows=check_rows,
        ):
            return False
        self._stage_seed_and_tail(tokens, hidden, q_len, carry, inner_steps)
        return True

    def _stage_fast_eager(self, plan) -> bool:
        """优先走融合 Triton 刷新（返回 True 表示核内已清零 padding 行），失败时无损回退 PyTorch eager 刷新（返回 False）。"""
        if self._try_triton_stage(plan):
            return True
        (rows, _, device, token_pages, page_size, req_pool_indices, seq_lens,
         offsets, tokens, hidden, out_cache_loc, carry, q_len, check_rows) = plan
        inner_steps = self.steps - 1
        targets, bound = self.session.inputs, self.session.bound_inputs
        aliased = {idx for idx, _ in self.session.input_aliases}
        num_req_rows = int(token_pages.shape[0])
        req_i64 = req_pool_indices[:rows].to(torch.int64)
        row_ok = (req_i64 >= 0) & (req_i64 < num_req_rows)
        if check_rows < rows:
            row_ok = row_ok & (torch.arange(rows, device=device) < check_rows)
        safe_req = torch.where(row_ok, req_i64, 0)
        live_pages = torch.index_select(token_pages, 0, safe_req) // int(page_size)
        live_pages = live_pages if live_pages.dtype == torch.int32 else live_pages.to(torch.int32)
        live_pages = torch.where(row_ok.unsqueeze(1), live_pages, 0)
        slots_2d = out_cache_loc[:rows * self.steps].reshape(rows, self.steps)
        base_kv = seq_lens[:rows] if seq_lens.dtype == torch.int32 else seq_lens[:rows].to(torch.int32)
        for s in range(inner_steps):
            dst_slot = targets[2 + s]
            src_slot = slots_2d[:, s]
            if src_slot.dtype == torch.int64 and dst_slot.dtype == torch.int32:
                src_slot = _clamp_i64_slots(src_slot).to(torch.int32)
            else:
                src_slot = torch.where(src_slot > 0, src_slot, 0).to(dst_slot.dtype)
            dst_slot.copy_(torch.where(row_ok, src_slot, 0))
            page_idx = 2 + inner_steps + 3 * s
            if s == 0 or (page_idx not in aliased and page_idx not in bound):
                targets[page_idx].copy_(live_pages)
            kv_val = torch.where(row_ok, base_kv + int(offsets[s]), 1)
            targets[2 + inner_steps + 3 * s + 2].copy_(kv_val)
        self._stage_seed_and_tail(tokens, hidden, q_len, carry, inner_steps)
        return True

    def _log_first_replay(self, rows: int) -> None:
        if not self._reported_replay:
            logger.info("[sgl_npu_mega] GLM-5.3-Flash Draft suffix first replay queued rows=%d draft_tokens=%d graph_decoder_steps=%d seeded_index_share=True rank=%d", rows, self.steps, self.steps - 1, _dist_rank())
            self._reported_replay = True

    def _stage_signature(self, plan):
        rows, bucket_rows, device, token_pages, page_size, req_pool_indices, seq_lens, offsets, tokens, hidden, out_cache_loc, carry, q_len, check_rows = plan
        if not npu_graph_ready(device):
            return None
        tensors = (token_pages, req_pool_indices, seq_lens, tokens, hidden, out_cache_loc, carry, q_len)
        return (npu_stream_id(device), rows, bucket_rows, check_rows, page_size, offsets, tuple((t.data_ptr(), t.shape, t.stride(), t.dtype) for t in tensors))

    def _pin_i64_plan(self, plan):
        """Copy dynamic INT64 out_cache_loc into an MK-private static slot so staging graphs stay pinned without mutating host buffers."""
        rows, out_cache_loc = plan[0], plan[10]
        if (
            out_cache_loc.dtype == torch.int64
            and out_cache_loc.ndim == 1
            and out_cache_loc.is_contiguous()
            and out_cache_loc.shape == (rows * self.steps,)
        ):
            owner = self._i64_slot_owner
            if (
                owner is None
                or owner.shape != out_cache_loc.shape
                or owner.device != out_cache_loc.device
                or owner.dtype != torch.int64
            ):
                owner = self._i64_slot_owner = torch.empty_like(out_cache_loc)
            if out_cache_loc is not owner:
                owner.copy_(out_cache_loc)
            return (*plan[:10], owner, *plan[11:])
        return plan

    def _build_fast_stage_cache(self, runner, batch, plan, graph, stream_id):
        rows, bucket_rows, device, _, page_size, req_pool_indices, seq_lens, offsets, tokens, hidden, out_cache_loc, carry, q_len, _ = plan
        buffers = getattr(runner, "buffers", None)
        backends = tuple(self.attention_inputs.worker.draft_attn_backend.attn_backends[:self.steps - 1])
        pool = getattr(backends[0], "req_to_token_pool", None) if backends else None
        req_to_token = getattr(pool, "req_to_token", None)
        pos_buf = getattr(buffers, "positions", None) if buffers is not None else None
        if buffers is None or pos_buf is None or rows != bucket_rows or getattr(batch, "num_padding", 0) or req_to_token is None:
            return None
        names = ("topk_index", "hidden_states", "dsa_seed_topk", "seq_lens", "req_pool_indices", "out_cache_loc")
        vals = (tokens, hidden, carry, seq_lens, req_pool_indices, out_cache_loc)
        cur_bufs = tuple(getattr(buffers, n, None) for n in names)
        if any(b is None for b in cur_bufs):
            return None
        loc_buf = cur_bufs[-1]
        i64_owner = (
            out_cache_loc
            if (self._i64_slot_owner is not None and out_cache_loc is self._i64_slot_owner
                and loc_buf.dtype == torch.int32 and loc_buf.ndim == 1 and loc_buf.is_contiguous()
                and loc_buf.storage_offset() == 0 and loc_buf.shape[0] >= out_cache_loc.shape[0])
            else None
        )
        if any(v.data_ptr() != b.data_ptr() for v, b in zip(vals[:5], cur_bufs[:5])) or (i64_owner is None and out_cache_loc.data_ptr() != loc_buf.data_ptr()):
            return None
        static_tensors = (pos_buf, req_to_token, q_len, *cur_bufs, i64_owner)
        fixed_guard = make_tensor_layout_guard(static_tensors)
        topk = cur_bufs[0]
        if not hasattr(fixed_guard, "check_bound") or type(topk) is not torch.Tensor or not topk.ndim or topk.shape[0] < rows:
            return None
        topk_view = topk[:rows]
        if not topk_view.is_contiguous() or topk_view.numel() != rows or not _spec_matches(topk_view.view(-1), _spec(tokens)):
            return None
        live_targets = (topk_view, hidden, carry, seq_lens, req_pool_indices) + (() if i64_owner is not None else (out_cache_loc,))
        live_guard = make_tensor_layout_guard(live_targets)
        if not hasattr(live_guard, "check_staged"):
            return None
        loc_s = loc_buf.untyped_storage()
        loc_range = (loc_s.data_ptr(), loc_s.data_ptr() + loc_s.nbytes())
        return (
            graph, stream_id, device, rows, page_size, offsets, pool, req_to_token.shape[0],
            backends, buffers, pos_buf, q_len, i64_owner, loc_range, static_tensors, fixed_guard, live_guard,
        )

    def try_fast_stage_replay(self, runner, batch, *, indexer_checked: bool = False, live_rows: int | None = None) -> bool:
        """O(1) C++ layout-guard validation to replay the cached staging NPUGraph directly."""
        if (cache := self._fast_stage_cache) is None or self._stage_graph_disabled:
            return False
        (
            graph, stream_id, device, rows, page_size, offsets, pool, req_rows,
            backends, buffers, pos_buf, cached_q_len, i64_owner, loc_range, static_refs, fixed_guard, live_guard,
        ) = cache
        if live_rows is not None and int(live_rows) != rows:
            return False
        capturing = getattr(getattr(torch, "npu", None), "is_current_stream_capturing", None)
        mode, positions = getattr(batch, "forward_mode", None), getattr(batch, "positions", None)
        attn_in = self.attention_inputs
        worker = attn_in.worker
        cur_backends = worker.draft_attn_backend.attn_backends
        if (
            (capturing is not None and capturing())
            or getattr(batch, "batch_size", 0) != rows or getattr(batch, "num_padding", 0)
            or not getattr(batch, "out_cache_loc_is_physical", False) or getattr(runner, "buffers", None) is not buffers
            or getattr(batch, "attn_cp_metadata", None) is not None or mode is None or not mode.is_decode()
            or not isinstance(positions, torch.Tensor) or npu_stream_id(device) != stream_id
            or positions.device != device or positions.shape != (rows,) or positions.dtype != pos_buf.dtype
            or worker.speculative_num_steps != self.steps
            or not worker.index_share_for_mtp_iteration or not worker.seed_dsa_topk_from_draft_extend
            or len(cur_backends) < len(backends) or len(backends) != self.steps - 1
        ):
            return False
        if positions is not pos_buf and (
            positions.data_ptr() == pos_buf.data_ptr()
            and (positions.storage_offset() != pos_buf.storage_offset() or positions.stride() != pos_buf.stride())
        ):
            return False
        for i_b, exp_b in enumerate(backends):
            cur_b = cur_backends[i_b]
            if (
                cur_b is not exp_b or getattr(cur_b, "req_to_token_pool", None) is not pool
                or getattr(cur_b, "page_size", None) != page_size
                or getattr(cur_b, "speculative_step_id", None) != offsets[i_b] - 1
                or getattr(cur_b, "dsa_dcp_target", False) or getattr(cur_b, "dense_mla_dcp_target", False)
                or getattr(cur_b, "use_quant_flash_attn", False) or getattr(cur_b, "is_hybrid_swa", False)
            ):
                return False
        q_len = attn_in._static_query_lengths.get((rows, device))
        seed = getattr(batch, "spec_info", None)
        carry = getattr(seed, "dsa_topk_indices", None)
        if q_len is not cached_q_len or carry is None or (not indexer_checked and attn_in.native_attention.should_run_indexer(carry)):
            return False
        cur_bufs = (
            getattr(buffers, "topk_index", None), getattr(buffers, "hidden_states", None),
            getattr(buffers, "dsa_seed_topk", None), getattr(buffers, "seq_lens", None),
            getattr(buffers, "req_pool_indices", None), getattr(buffers, "out_cache_loc", None),
        )
        current = (
            getattr(buffers, "positions", None), getattr(pool, "req_to_token", None), q_len,
            *cur_bufs, self._i64_slot_owner if i64_owner is not None else None,
        )
        if fixed_guard.check_bound(current, static_refs) != 1:
            return False
        live_5 = (
            getattr(seed, "topk_index", None), getattr(seed, "hidden_states", None), carry,
            getattr(batch, "seq_lens", None), getattr(batch, "req_pool_indices", None),
        )
        live_loc = getattr(batch, "out_cache_loc", None)
        if i64_owner is None:
            if not live_guard.check_staged((*live_5, live_loc), cur_bufs):
                return False
        else:
            if (
                not live_guard.check_staged(live_5, cur_bufs[:5])
                or not isinstance(live_loc, torch.Tensor) or live_loc.device != device
                or live_loc.dtype != torch.int64 or live_loc.shape != i64_owner.shape or not live_loc.is_contiguous()
                or (live_loc is not i64_owner and loc_range[0] <= live_loc.data_ptr() < loc_range[1])
            ):
                return False
        self._validate_host_req_indices(batch, rows, int(req_rows))
        if i64_owner is not None and live_loc is not i64_owner:
            i64_owner.copy_(live_loc)
        graph.replay()
        return True

    def _stage_fast(self, plan) -> bool:
        self._last_stage_graph = None
        if self._stage_graph_disabled or (sig := self._stage_signature(plan)) is None:
            return self._stage_fast_eager(plan)
        if (entry := self._stage_graphs.get(sig)) is not None:
            self._stage_graphs[sig] = self._stage_graphs.pop(sig)
            graph, triton_zeroed = entry
            graph.replay()
            self._last_stage_graph = (graph, sig[0])
            return triton_zeroed
        is_full_bucket = sig[2] == sig[3]
        can_capture = self._stage_capture_count < 16 or (is_full_bucket and self._full_bucket_capture_count < 4)
        if sig in self._stage_warmup_sigs and can_capture:
            ok = [False]
            def _run():
                ok[0] = bool(self._stage_fast_eager(plan))
            graph = capture_npu_graph(_run, tag="Draft suffix staging")
            if graph is not None:
                if self._stage_capture_count < 16:
                    self._stage_capture_count += 1
                else:
                    self._full_bucket_capture_count += 1
                if len(self._stage_graphs) >= 8:
                    self._stage_graphs.pop(next(iter(self._stage_graphs)))
                self._stage_graphs[sig] = (graph, ok[0])
                self._last_stage_graph = (graph, sig[0])
                return ok[0]
            self._stage_graphs.clear()
            self._stage_warmup_sigs.clear()
            self._fast_stage_cache = self._last_stage_graph = None
            self._stage_graph_disabled = True
            return self._stage_fast_eager(plan)
        triton_zeroed = self._stage_fast_eager(plan)
        if can_capture:
            if len(self._stage_warmup_sigs) >= 16:
                self._stage_warmup_sigs.pop(next(iter(self._stage_warmup_sigs)))
            self._stage_warmup_sigs[sig] = None
        return bool(triton_zeroed)

    @staticmethod
    def _allocate_tokens(result):
        first = result[0]
        shape = (first.shape[0], len(result), *first.shape[1:])
        return first.new_empty(shape), first.new_empty(shape)

    def _stack_tokens(self, result):
        # Stack directly into alternating buffers. Backend.copy_output would copy the stack again.
        first = result[0]
        shape = (first.shape[0], len(result), *first.shape[1:])
        if self._token_buffers is None:
            self._token_buffers = self._allocate_tokens(result)
        out = self._token_buffers[self._token_index]
        if out.shape != shape or out.dtype != first.dtype or out.device != first.device:
            raise RuntimeError("Draft token output changed, rebuild the suffix session")
        torch.stack(result, dim=1, out=out)
        self._token_index ^= 1
        return out

    def replay_staged(self):
        tokens = self._stack_tokens(self.session.replay_staged())
        if not self._reported_replay:
            self._log_first_replay(tokens.shape[0])
        return tokens

    def close(self):
        try:
            super().close()
        finally:
            self._stage_graphs.clear()
            self._stage_warmup_sigs.clear()
            self._stage_capture_count = self._full_bucket_capture_count = 0
            self._fast_stage_cache = self._last_stage_graph = self._i64_slot_owner = self._token_buffers = None


class Glm53FlashDraftStepSession(_DraftSessionBase):
    """Single-bucket stepwise Draft Blade session (one decoder step, host sampler)."""

    def __init__(self, session, steps, attention_inputs):
        super().__init__(session, steps, attention_inputs)
        self.bucket_rows = int(session.inputs[0].shape[0])
        self._offset_scalars = {}

    @classmethod
    def capture(cls, batch, steps, *, embed, projection, decoder_step, attention_inputs, borrowed, cache_writes, extra_native_ops=None):
        tokens, hidden, *slots = _glm53_flash_draft_inputs(batch, steps)
        metadata = attention_inputs(batch, capture=True)
        if steps < 2 or metadata is None or not slots or not metadata or len(metadata[0]) != 3 or not cache_writes:
            raise ValueError("GLM-5.3-Flash stepwise Draft requires attention inputs and cache writes for its decoder")
        from .glm53_flash_ops import glm53_flash_default_native_ops

        session = capture_draft_step(
            embed, projection, decoder_step, tokens, hidden, slots[0],
            step_input=metadata[0], carried_indices=batch.spec_info.dsa_topk_indices,
            static_query_lengths=attention_inputs.static_query_lengths(batch),
            borrowed=borrowed, extra_native_ops=extra_native_ops,
            default_native_ops=glm53_flash_default_native_ops(),
        )
        return cls(session, steps, attention_inputs)

    @classmethod
    def capture_native_carried(cls, worker, batch, projection, *, runner=None):
        del runner
        _, projections, mla, decoder, _, embed, operators, guard, attn_inputs = cls._assemble_native_carried(
            worker, batch, need_logits=False,
        )
        unit = cls.capture(
            batch, worker.speculative_num_steps, embed=embed, projection=projection, decoder_step=decoder,
            attention_inputs=attn_inputs,
            borrowed=(*embed.borrowed, *projection.borrowed, *projections.borrowed, *mla.borrowed, *decoder.borrowed),
            cache_writes=mla.cache_writes, extra_native_ops=operators,
        )
        unit.cache_guard = guard
        return unit

    def _resolve_step_offset(self) -> int | None:
        try:
            from sglang.srt.model_executor.forward_context import get_forward_context

            step_id = getattr(getattr(get_forward_context(), "attn_backend", None), "speculative_step_id", None)
            if isinstance(step_id, int) and step_id >= 0:
                return step_id + 1
        except (ImportError, AttributeError, RuntimeError, AssertionError):
            pass
        return None

    def stage_step(self, batch, *, raw_bs: int, step_offset: int | None, capture: bool = False) -> None:
        """Stage one stepwise Draft iteration into the session's private input buffers."""
        if not 1 <= raw_bs <= self.bucket_rows:
            raise ValueError(f"GLM-5.3-Flash stepwise Draft batch {raw_bs} exceeds bucket {self.bucket_rows}")
        backends = getattr(getattr(self.attention_inputs.worker, "draft_attn_backend", None), "attn_backends", ())
        first = backends[0] if backends else None
        page_size = getattr(first, "page_size", None)
        req_to_token = getattr(getattr(first, "req_to_token_pool", None), "req_to_token", None)
        if first is None or getattr(first, "dsa_dcp_target", False) or req_to_token is None or not isinstance(page_size, int) or page_size <= 0:
            raise RuntimeError("GLM-5.3-Flash stepwise Draft requires a paged local draft attention backend")
        dst_tokens, dst_hidden, dst_slots, dst_pages, dst_q_len, dst_kv, dst_carry = self.session.inputs
        device = dst_tokens.device
        token_pages = req_to_token[:, ::page_size]
        if token_pages.ndim != 2 or token_pages.shape[1] != dst_pages.shape[1] or token_pages.device != device:
            raise RuntimeError("GLM-5.3-Flash stepwise Draft page table layout changed after capture")
        self._validate_host_req_indices(batch, raw_bs, int(token_pages.shape[0]))
        q_len = self.attention_inputs._get_or_create_query_lengths(self.bucket_rows, device)
        self.session.verify_bound(4, q_len)
        if 4 not in self.session.bound_inputs:
            dst_q_len.copy_(q_len)

        def req_t(tensor, name, *, ndim=None, cols=None, dtype=None):
            if (not isinstance(tensor, torch.Tensor) or tensor.device != device or (ndim is not None and tensor.ndim != ndim)
                    or tensor.shape[0] < raw_bs or (cols is not None and tensor.shape[1] != cols) or (dtype is not None and tensor.dtype != dtype)):
                raise ValueError(f"GLM-5.3-Flash stepwise Draft {name} mismatch")
            return tensor[:raw_bs]

        seed = batch.spec_info
        live_ids = getattr(batch, "input_ids", None)
        if live_ids is None and capture:
            live_ids = seed.topk_index.reshape(-1)
        dst_tokens[:raw_bs].copy_(req_t(live_ids, "input_ids", ndim=1))
        dst_hidden[:raw_bs].copy_(req_t(getattr(seed, "hidden_states", None), "hidden_states", ndim=2, cols=dst_hidden.shape[1], dtype=dst_hidden.dtype))
        live_slots = batch.out_cache_loc
        if not isinstance(live_slots, torch.Tensor) or live_slots.device != device:
            raise ValueError("GLM-5.3-Flash stepwise Draft requires device out_cache_loc")
        if live_slots.shape == (raw_bs,):
            slot_src = live_slots
        elif capture and live_slots.shape == (raw_bs * self.steps,):
            from sglang.srt.speculative.eagle_utils import per_step_draft_out_cache_loc

            slot_src = per_step_draft_out_cache_loc(live_slots, raw_bs, 1, self.steps)[0]
        else:
            raise ValueError(f"GLM-5.3-Flash stepwise Draft unexpected out_cache_loc shape {tuple(live_slots.shape)}")
        dst_slots[:raw_bs].copy_(_clamp_i64_slots(slot_src) if slot_src.dtype == torch.int64 and dst_slots.dtype == torch.int32 else slot_src)
        live_pages = torch.index_select(token_pages, 0, req_t(batch.req_pool_indices, "req_pool_indices").long()) // page_size
        dst_pages[:raw_bs].copy_(live_pages if live_pages.dtype == torch.int32 else live_pages.to(torch.int32))
        base_src, off_val = (batch.seq_lens, step_offset) if step_offset is not None else (batch.positions, 1)
        base_vec = req_t(base_src, "seq_lens" if step_offset is not None else "positions")
        base_vec = base_vec if base_vec.dtype == torch.int32 else base_vec.to(torch.int32)
        if (offset_t := self._offset_scalars.get((off_val, device))) is None:
            offset_t = self._offset_scalars[(off_val, device)] = torch.tensor((off_val,), device=device, dtype=torch.int32)
        torch.add(base_vec, offset_t, out=dst_kv[:raw_bs])
        dst_carry[:raw_bs].copy_(req_t(getattr(seed, "dsa_topk_indices", None), "dsa_topk_indices", ndim=2, cols=dst_carry.shape[1], dtype=dst_carry.dtype))
        if raw_bs < self.bucket_rows:
            for dst in (dst_tokens, dst_hidden, dst_slots, dst_pages):
                dst[raw_bs:].zero_()
            dst_kv[raw_bs:].fill_(1)
            dst_carry[raw_bs:].fill_(-1)

    def replay_step(self, batch, *, copy_output=None, shape_key=None):
        worker = self.attention_inputs.worker
        binding = getattr(self, "_npu_binding", None) or getattr(getattr(worker, "draft_runtime", None), "npu_binding", None)
        vote_mode = "always" if (binding is None or binding.pd_decode) else binding.vote_mode
        error = None
        try:
            if getattr(self, "cache_guard", None) is not None:
                self.cache_guard.verify(worker.draft_runner.token_to_kv_pool)
            raw_bs = int(batch.input_ids.shape[0])
            bucket_size = getattr(shape_key, "size", shape_key if isinstance(shape_key, int) else None)
            if isinstance(bucket_size, int) and bucket_size != self.bucket_rows:
                raise RuntimeError(
                    f"GLM-5.3-Flash stepwise Draft bucket mismatch: shape_key={bucket_size}, captured={self.bucket_rows}"
                )
            self.stage_step(batch, raw_bs=raw_bs, step_offset=self._resolve_step_offset())
        except Exception as exc:
            error = exc
        if not _lazy_integration_symbol("admit_replay")(vote_mode, error is None, error, fatal=True):
            raise RuntimeError("GLM-5.3-Flash stepwise Draft replay declined on a TP rank") from error
        hidden_out = self.session.replay_staged()[0]
        if not self._reported_replay:
            logger.info(
                "[sgl_npu_mega] GLM-5.3-Flash Draft step first replay queued raw_bs=%d bucket_rows=%d draft_tokens=%d rank=%d",
                raw_bs, self.bucket_rows, self.steps, _dist_rank(),
            )
            self._reported_replay = True
        if copy_output is not None:
            key = shape_key if shape_key is not None else id(self)
            hidden_out = copy_output(("draft_step_hidden", key, self.bucket_rows), hidden_out)
        return hidden_out[:raw_bs] if raw_bs < self.bucket_rows else hidden_out

    def close(self):
        super().close()
        self._offset_scalars.clear()


def _draft_worker_spec_ok(worker) -> bool:
    steps = getattr(worker, "speculative_num_steps", 0)
    return getattr(worker, "topk", None) == 1 and 2 <= steps <= 7 and getattr(worker, "speculative_num_draft_tokens", 0) == steps + 1 and getattr(worker, "hot_token_id", None) is None


def _clamp_i64_slots(src_i64: torch.Tensor) -> torch.Tensor:
    """Sanitize INT64 write slots without D2H sync, zeroing values outside (0, INT32_MAX] to prevent narrowing wraparound (N6)."""
    return torch.where((src_i64 > 0) & (src_i64 <= 0x7FFFFFFF), src_i64, 0)


def _host_staged_tensor(src, buf, size: int, *, live_size: int | None = None, cache_loc=False):
    if src is buf and isinstance(src, torch.Tensor):
        return src if src.ndim and src.shape[0] == size else None
    exp = size if live_size is None else live_size
    if (not isinstance(src, torch.Tensor) or not isinstance(buf, torch.Tensor) or not src.ndim or not buf.ndim
            or src.shape[0] != exp or buf.shape[0] < size or buf.device != src.device or buf.shape[1:] != src.shape[1:]):
        return None
    i64_narrow = (
        cache_loc and exp == size and src.dtype == torch.int64 and buf.dtype == torch.int32
        and src.shape == (size,) and buf.ndim == 1 and src.is_contiguous() and buf.is_contiguous() and buf.storage_offset() == 0
    )
    if src.dtype != buf.dtype and not i64_narrow:
        return None
    if exp == size and _storage(src) == _storage(buf):
        return src if (src.dtype == buf.dtype and src.storage_offset() == buf.storage_offset() and src.stride() == buf.stride()) else None
    return src if i64_narrow else buf[:size]


def _host_staged_draft_batch(runner, static_forward_batch, live_rows: int, bucket_rows: int, *, steps: int = 0):
    """Build a read-only static-address view reusing host EAGLEDraftCudaGraphRunner staging buffers."""
    buffers, seed = getattr(runner, "buffers", None), getattr(static_forward_batch, "spec_info", None)
    eff_steps = steps if steps > 0 else int(getattr(runner, "speculative_num_steps", 0))
    if (buffers is None or seed is None or eff_steps <= 0 or static_forward_batch.batch_size != bucket_rows
            or not valid_padding(getattr(static_forward_batch, "num_padding", 0), bucket_rows, live_rows)):
        return None
    topk, hidden, indices = (
        _host_staged_tensor(getattr(seed, sf, None), getattr(buffers, bf, None), bucket_rows, live_size=live_rows)
        for sf, bf in (("topk_index", "topk_index"), ("hidden_states", "hidden_states"), ("dsa_topk_indices", "dsa_seed_topk"))
    )
    if topk is None or hidden is None or indices is None:
        return None
    batch_vals, unchanged = {}, True
    for attr, size in (("seq_lens", bucket_rows), ("req_pool_indices", bucket_rows), ("positions", bucket_rows), ("out_cache_loc", bucket_rows * eff_steps)):
        src = getattr(static_forward_batch, attr, None)
        if (val := _host_staged_tensor(src, getattr(buffers, attr, None), size, cache_loc=attr == "out_cache_loc")) is None:
            return None
        batch_vals[attr], unchanged = val, unchanged and val is src
    if unchanged and live_rows == bucket_rows and topk is seed.topk_index and hidden is seed.hidden_states and indices is seed.dsa_topk_indices:
        return static_forward_batch
    return SimpleNamespace(**{**vars(static_forward_batch), **batch_vals, "spec_info": SimpleNamespace(topk_index=topk, hidden_states=hidden, dsa_topk_indices=indices), "num_padding": 0})


@contextmanager
def _draft_capture_scope(suffix_device=None):
    with use_flash_prepared_collectives(suffix_device), torch.no_grad():
        yield


def _record_draft(binding, capture, *, mode="draft_decode"):
    from sgl_npu_mega.integration.routing import TargetRoute

    bridge = binding.bridge
    with bridge.stage_capture_batch(capture, mode=mode, steps=binding.steps, borrow_kv=None) as prepared:
        record = bridge.make_capture_recorder(
            binding.runtime, prepared, mode=mode, variant=TargetRoute.GENERIC, steps=binding.steps,
        )
        return record()


@contextmanager
def _stage_draft_tuning(runner, worker, batch, stage, *, borrow_kv=None, synchronize=None):
    """Fill private Session slots from a temporary physical Draft request."""
    from .glm53_flash_cache import validate_kv
    from .glm53_flash_session import borrow_capture_rows, capture_phase

    all_admit = _lazy_integration_symbol("all_admit")
    dr = worker.draft_runner
    allocator = getattr(getattr(runner, "model_runner", None), "token_to_kv_pool_allocator", None)
    if not all_admit(callable(borrow_kv) and callable(getattr(allocator, "alloc", None))):
        yield False
        return

    rows, steps = batch.batch_size, worker.speculative_num_steps
    pool = worker.draft_attn_backend.attn_backends[0].req_to_token_pool
    with (
        capture_phase(all_admit, "Draft tuning isolation"),
        borrow_kv(rows, 1 + steps, admit=all_admit) as slots,
        borrow_capture_rows(pool, rows, synchronize, admit=all_admit) as request_rows,
    ):
        if slots is None or request_rows is None:
            yield False
            return
        table = pool.req_to_token
        indices = original = None
        try:
            with capture_phase(all_admit, "Draft tuning inputs"):
                indices = torch.tensor(request_rows, device=table.device, dtype=torch.long)
                original = table.index_select(0, indices)
                temp = torch.zeros_like(original)
                temp[:, :steps + 1].copy_(slots[:, :steps + 1])
                table.index_copy_(0, indices, temp)

                attn = dr.model.model.decoder.self_attn
                kv = validate_kv(dr.token_to_kv_pool, attn.layer_id)
                if kv.dtype == torch.float8_e4m3fn:
                    kv = kv.view(torch.uint8)
                kv.flatten(0, 1).index_fill_(0, slots[:, 0].long(), 0)
                prepared = copy(batch)
                prepared.req_pool_indices = indices.to(batch.req_pool_indices.dtype)
                if hasattr(batch, "req_pool_indices_cpu"):
                    prepared.req_pool_indices_cpu = list(request_rows)
                prepared.seq_lens = torch.ones_like(batch.seq_lens)
                prepared.positions = torch.ones_like(batch.positions)
                prepared.out_cache_loc = slots[:, 1:steps + 1].flatten().to(batch.out_cache_loc.dtype)
                prepared.out_cache_loc_is_physical = True
                staged = stage(prepared)
            yield all_admit(staged)
        finally:
            if original is not None:
                if callable(synchronize):
                    synchronize()
                table.index_copy_(0, indices, original)


def _stage_suffix_tuning(unit, batch):
    plan = unit.fast_stage_plan(batch, capture=True)
    if plan is None:
        return False
    unit._stage_fast_eager(plan)
    return True


def _stage_step_tuning(unit, batch):
    unit.stage_step(batch, raw_bs=batch.batch_size, step_offset=1, capture=True)
    return True


def can_precapture_draft(projection, worker, batch, shape_key, *, mode="draft_decode") -> bool:
    if projection is None or worker is None or batch is None or shape_key is None:
        return False
    variant = getattr(shape_key, "variant_label", None)
    if variant not in (None, "greedy"):
        return False
    bucket_size, rows = getattr(shape_key, "size", None), getattr(batch, "batch_size", 0)
    if (isinstance(bucket_size, int) and bucket_size > 0 and rows != bucket_size) or not 1 <= rows <= MAX_SERVING_BATCH_SIZE:
        return False
    if not _draft_worker_spec_ok(worker) or not getattr(worker, "seed_dsa_topk_from_draft_extend", False):
        return False
    hidden = getattr(getattr(batch, "spec_info", None), "hidden_states", None)
    if hidden is None or getattr(getattr(hidden, "device", None), "type", None) != "npu" or getattr(hidden, "shape", None) != (rows, ModelArgsGLM5_3Flash.hidden_size) or getattr(hidden, "dtype", None) != torch.bfloat16:
        return False
    attn = getattr(getattr(getattr(getattr(worker.draft_runner, "model", None), "model", None), "decoder", None), "self_attn", None)
    return attn is not None and Glm53FlashDraftCarriedAttentionInputs(worker, attn).accepts(batch, capture=True)


def prepare_draft_capture(bridge, backend, shape_key, batch, *, mode, route, runner=None) -> bool:
    del backend, route
    worker = getattr(runner, "eagle_worker", None)
    all_admit = _lazy_integration_symbol("all_admit")
    with capture_phase(all_admit, "Draft capture eligibility"):
        return bool(can_precapture_draft(bridge.projection, worker, batch, shape_key, mode=mode))


def capture_draft_session(
    bridge, backend, shape_key, batch, *, mode, variant, post_warmup_hook=None,
    runner=None, borrow_kv=None, synchronize=None,
):
    """Capture and statically tune one Draft Suffix or Step session hosted by ``MegaGraphBackend``."""
    del variant
    from bladert.graph.capture import UnsupportedNativeCapture

    from .glm53_flash_bridge import DraftCapture
    from .glm53_flash_session import (
        _static_tuning_config, agree_comm_sequence, is_fatal_device_error, run_static_tuning, verified_tp_control_group,
    )
    from .glm53_flash_target_graph import _extract_comm_nodes

    all_admit = _lazy_integration_symbol("all_admit")
    worker, binding, stepwise = getattr(runner, "eagle_worker", None), backend.npu_binding, mode == "draft_decode_step"
    label = "Draft step" if stepwise else "Draft suffix"
    unit = fatal_error = None
    ready = tuning_enabled = False
    hidden = batch.spec_info.hidden_states
    suffix_device = _suffix_p2p_device(worker, hidden)
    draft_capture = DraftCapture(runner, batch, suffix_device)
    if _prepare_glm53_flash_draft_collectives(
        worker, hidden, suffix_device=suffix_device, include_logits=not stepwise,
        draft_capture=None if stepwise else draft_capture,
    ):
        tuning_enabled = all_admit(_static_tuning_config(True, all_admit))
        try:
            unit = _record_draft(binding, draft_capture, mode=mode)
            if unit is not None:
                unit._npu_binding = binding
            ready = unit is not None and unit.steps == worker.speculative_num_steps
        except (UnsupportedNativeCapture, AttributeError, ImportError, NotImplementedError, ValueError, RuntimeError) as exc:
            if is_fatal_device_error(exc):
                fatal_error = exc
            else:
                logger.warning("[sgl_npu_mega] GLM-5.3-Flash %s startup pre-capture declined shape=%s: %s", label, shape_key, exc, exc_info=isinstance(exc, UnsupportedNativeCapture))
        except Exception as exc:
            fatal_error = exc
    if not all_admit(fatal_error is None):
        if unit is not None:
            unit.close()
        raise RuntimeError(f"GLM-5.3-Flash {label} capture failed on a TP rank for {shape_key}") from fatal_error
    admitted, ctrl_group, rank = all_admit(ready), None, _dist_rank()
    try:
        if admitted and unit is not None:
            ctrl_group = verified_tp_control_group()
            if not agree_comm_sequence(_extract_comm_nodes(getattr(getattr(unit, "session", None), "runtime", None)), ctrl_group=ctrl_group):
                logger.warning("[sgl_npu_mega] GLM-5.3-Flash %s recorded TP collective sequence mismatch, declining group shape=%s", label, shape_key)
                admitted = False
        if admitted:
            stage_fn = _stage_step_tuning if stepwise else _stage_suffix_tuning
            stage = partial(
                _stage_draft_tuning, runner, worker, batch, partial(stage_fn, unit),
                borrow_kv=borrow_kv, synchronize=synchronize,
            )

            def decline_staging():
                nonlocal admitted
                admitted = False

            if run_static_tuning(
                shape_key, unit.session.runtime, enabled=tuning_enabled, post_warmup_hook=post_warmup_hook,
                tag=label, stage=stage, ctrl_group=ctrl_group, on_stage_failed=decline_staging,
            ):
                logger.info("[sgl_npu_mega] GLM-5.3-Flash %s static tuning completed shape=%s rank=%d", label, shape_key, rank)
        if not admitted and unit is not None:
            safe_close_unit(unit, synchronize, label)
            unit = None
    except Exception:
        safe_close_unit(unit, synchronize, label)
        raise
    logger.info("[sgl_npu_mega] GLM-5.3-Flash %s pre-captured shape=%s rank=%d admitted=%s", label, shape_key, rank, admitted)
    emit_capture_audit(binding, route=mode, shape_key=shape_key, admitted=admitted,
                       runtime=getattr(getattr(unit, "session", None), "runtime", None) if unit is not None else None)
    return unit if admitted else None


def supports_draft_metadata_deferral(binding, runner, shape_key, batch, suffix) -> bool:
    """Allow published GLM-5.3-Flash linear-chain fused Draft graphs (MTP 2-7, TopK1) to defer preparation."""
    worker = runner.eagle_worker
    steps = worker.speculative_num_steps
    bucket_rows = getattr(shape_key, "size", shape_key)
    return (
        binding.steps == steps
        and _draft_worker_spec_ok(worker)
        and runner.backend.get_draft_graph(shape_key) is suffix
        and getattr(shape_key, "variant_label", None) in (None, "greedy")
        and getattr(shape_key, "attention_variant", None) is None
        and isinstance(bucket_rows, int) and 1 <= batch.batch_size <= bucket_rows
        and valid_padding(getattr(batch, "num_padding", 0), batch.batch_size)
        and isinstance(suffix, Glm53FlashDraftSuffixSession) and suffix.steps == steps
        and isinstance(suffix.attention_inputs, Glm53FlashDraftCarriedAttentionInputs)
        and suffix.attention_inputs.supports_independent_staging(runner, batch, bucket_rows=bucket_rows, check_seed=True)
    )


def _prepare_draft_local(binding, runner, batch, suffix, *, indexer_checked: bool = False):
    worker = runner.eagle_worker
    rows = batch.batch_size
    parents = getattr(worker, "_topk1_parents_prealloc", None)
    scores = getattr(worker, "_topk1_score_indices_prealloc", None)
    ready = (
        (indexer_checked or (_draft_worker_spec_ok(worker) and worker.seed_dsa_topk_from_draft_extend))
        and parents is not None and scores is not None and rows <= min(_rows(parents), _rows(scores))
    )
    if not ready:
        return None, None, False
    suffix.cache_guard.verify(worker.draft_runner.token_to_kv_pool)
    live_rows = getattr(runner, "raw_bs", rows)
    if suffix.try_fast_stage_replay(runner, batch, indexer_checked=indexer_checked, live_rows=live_rows):
        return suffix, None, False
    staged = _host_staged_draft_batch(runner, batch, live_rows, rows, steps=binding.steps)
    if staged is None and live_rows != rows:
        return None, None, False
    if staged is not None:
        if staged is not batch and suffix.try_fast_stage_replay(runner, staged, indexer_checked=indexer_checked, live_rows=live_rows):
            return suffix, None, False
        batch = staged
    plan = suffix.fast_stage_plan(batch, live_rows=live_rows)
    if plan is None:
        return None, batch, False
    plan = suffix._pin_i64_plan(plan)
    padding_zeroed = bool(suffix._stage_fast(plan))
    if live_rows == rows and staged is not None and suffix._last_stage_graph is not None:
        graph, stream_id = suffix._last_stage_graph
        suffix._fast_stage_cache = suffix._build_fast_stage_cache(runner, batch, plan, graph, stream_id)
    return suffix, None, padding_zeroed


def _prepare_draft_generic(worker, batch, suffix):
    if not _inputs_ready(worker, batch) or (inputs := suffix.inputs(batch)) is None:
        return None
    suffix.session.stage(*inputs)
    return suffix


def prepare_draft_fused(binding, runner, shape_key, batch, suffix, *, materialize=None):
    """Prepare local inputs after host buffer fill, sharing one final admission vote across all paths."""
    error = vars(batch).pop("_npu_mk_draft_error", None) if batch is not None else None
    prepared = generic_batch = None
    padding_zeroed = False
    try:
        if suffix is not None and error is None:
            rows = batch.batch_size
            raw_bs = getattr(runner, "raw_bs", rows)
            if rows == getattr(shape_key, "size", shape_key) and valid_padding(getattr(batch, "num_padding", 0), rows, raw_bs):
                worker = runner.eagle_worker
                attn_inputs = getattr(suffix, "attention_inputs", None)
                carry = batch.spec_info.dsa_topk_indices
                native_attn = getattr(attn_inputs, "native_attention", None)
                if (
                    carry is not None and getattr(batch, "out_cache_loc_is_physical", False)
                    and getattr(batch, "attn_cp_metadata", None) is None and _draft_worker_spec_ok(worker)
                    and getattr(worker, "index_share_for_mtp_iteration", False)
                    and getattr(worker, "seed_dsa_topk_from_draft_extend", False)
                    and (native_attn is None or not native_attn.should_run_indexer(carry))
                ):
                    prepared, generic_batch, padding_zeroed = _prepare_draft_local(
                        binding, runner, batch, suffix, indexer_checked=True,
                    )
    except Exception as exc:
        error = exc
    if generic_batch is not None:
        try:
            if materialize is not None:
                materialize()
            prepared = _prepare_draft_generic(runner.eagle_worker, generic_batch, suffix)
            padding_zeroed = False
        except Exception as exc:
            error = exc
    if prepared is not None and raw_bs < rows and not padding_zeroed:
        try:
            for slots in prepared.session.inputs[2:2 + prepared.steps - 1]:
                slots[raw_bs:].zero_()
        except Exception as exc:
            error = exc
            prepared = None
    if not _lazy_integration_symbol("admit_replay")(binding.vote_mode, prepared is not None, error, fatal=True):
        binding.hit("host_draft_decode", shape=shape_key)
        return None
    return prepared


def prepare_draft_replay(bridge, backend, shape_key, batch, *, runner=None):
    """Admit fused replay or finish deferred metadata materialization before Native fallback."""
    binding = backend.npu_binding
    if binding.draft_mode != "fused":
        return None
    from sgl_npu_mega.integration.routing import TargetRoute

    admit_replay = _lazy_integration_symbol("admit_replay")
    fields = vars(batch) if batch is not None else {}
    ticket = fields.pop("_npu_mk_draft_metadata", None)
    if not isinstance(ticket, DraftMetadataTicket):
        ticket = None
    try:
        selection = fields.pop("_npu_mk_draft_graph", None)
        selected = selection is not None and selection[0] is backend and selection[1] == shape_key
        suffix = selection[2] if selected else None
        if ticket is not None and ticket.deferred and not (
            ticket.belongs_to(runner, backend, getattr(runner, "draft_attn_backend", None))
            and ticket.matches_round(batch, selection)
        ):
            error = RuntimeError("Draft metadata owner or batch changed before replay")
            admit_replay(binding.vote_mode, False, error, fatal=True)
            raise error
        unit = bridge.prepare_fused(
            runner, shape_key, batch, suffix,
            materialize=ticket.materialize if ticket is not None else None,
        )
        if unit is not None:
            if ticket is not None:
                ticket.discard()
            return unit, TargetRoute.GENERIC
        error = None
        try:
            if ticket is not None:
                ticket.materialize()
        except BaseException as exc:
            error = exc
        vote_mode = binding.vote_mode
        if vote_mode != "replicated" and _lazy_integration_symbol("has_tp_peers")():
            admit_replay(vote_mode, error is None, error, fatal=True)
        elif error is not None:
            admit_replay("replicated", False, error, fatal=True)
        return None
    finally:
        if ticket is not None:
            ticket.close()


def cleanup_draft_caches(backend) -> None:
    from .glm53_flash_session import clear_verified_tp_control_group

    release_draft_metadata_adapter(backend)
    clear_draft_mx_cache()
    clear_verified_tp_control_group("Draft")
    clear_flash_runtime_caches()


def _inputs_ready(worker, forward_batch):
    steps, rows = worker.speculative_num_steps, forward_batch.batch_size
    seed, slots, positions = forward_batch.spec_info, forward_batch.out_cache_loc, forward_batch.positions
    return (
        seed is not None and seed.topk_index is not None and seed.topk_index.shape == (rows, 1)
        and seed.hidden_states is not None and seed.hidden_states.shape[0] == rows
        and slots is not None and slots.shape == (rows * steps,) and positions is not None and positions.shape == (rows,)
    )


def replay_draft(unit, batch, *, steps):
    tokens = unit.replay_staged()
    if tokens.shape != (batch.batch_size, steps):
        raise RuntimeError("GLM-5.3-Flash Draft returned a non-linear candidate chain")
    return tokens


def replay_draft_step(unit, batch, *, copy_output=None, shape_key=None):
    return unit.replay_step(batch, copy_output=copy_output, shape_key=shape_key)
