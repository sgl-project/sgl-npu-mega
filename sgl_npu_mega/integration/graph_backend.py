"""Native fallback graphs and BlockRT sessions share one NPU runner lifetime."""

import logging
from contextlib import contextmanager, nullcontext
from functools import partial
from time import perf_counter

import torch
from sglang.srt.hardware_backend.npu.graph_runner.npu_cudagraph_backend import (
    NPUCudaGraphBackend,
)
from sglang.srt.model_executor.forward_context import (
    ForwardContext,
    forward_context,
    get_forward_context,
)

from .env import env_int, warmup_enabled
from .routing import TargetRoute, admit_replay, agree_target_route, all_admit

logger = logging.getLogger(__name__)
_NO_SHAPE = object()


def _session_warmup_count() -> int:
    if not warmup_enabled("SGLANG_NPU_MK_SESSION_WARMUP"):
        return 0
    return max(0, env_int("SGLANG_NPU_MK_SESSION_WARMUP_COUNT", default=1))


def close_session_unit(unit):
    """Close a BladeRT GraphUnit or custom session wrapper exposing ``close()``."""
    if unit is None:
        return
    direct = getattr(type(unit), "close", None)
    if callable(direct):
        direct(unit)
        return
    runtimes = getattr(unit, "segment_runtimes", None)
    if not isinstance(runtimes, (list, tuple)):
        runtimes = [getattr(unit, "runtime", None)]
    seen = set()
    for runtime in runtimes:
        if runtime is None or id(runtime) in seen:
            continue
        seen.add(id(runtime))
        close = getattr(runtime, "close", None)
        if close is not None:
            close()


class MegaGraphBackend(NPUCudaGraphBackend):
    """Own native fallback and MK Sessions; the model bridge owns their graph ABI.

    The bridge prepares capture inputs before recording and stages live inputs
    only when replaying a Session selected by the dispatcher.
    """

    def __init__(self, runner, npu_binding):
        super().__init__(runner)
        self.npu_binding = npu_binding
        self._sessions = {}
        self._short_sessions = {}
        self._step_sessions = {}
        self._session_seed_topk = {}
        self._output_copies = {}
        self._output_copy_shapes = {}

    def has_target_sessions(self) -> bool:
        """返回后端当前是否持有已发布的通用或短上下文 Session。"""
        return bool(self._sessions or self._short_sessions)

    @staticmethod
    def _bridge_hook(bridge, name: str):
        return getattr(bridge, name) if bridge is not None and getattr(type(bridge), name, None) is not None else None

    def _safe_close_unit(self, unit, *, sync: bool = True):
        if unit is None:
            return
        if sync:
            try:
                self._device_module.synchronize()
            except Exception:  # pylint: disable=broad-exception-caught
                logger.exception("Device synchronize failed during MK session rollback")
        try:
            self._close_unit(unit)
        except Exception:  # pylint: disable=broad-exception-caught
            logger.exception("Failed to close MK session during rollback")

    def _evict_output_copies(self, shape_key):
        copies = getattr(self, "_output_copies", None)
        if not copies:
            return
        tracked = getattr(self, "_output_copy_shapes", None)
        if tracked is not None:
            for key in tracked.pop(shape_key, ()):
                copies.pop(key, None)
        for key in tuple(copies):
            if key == shape_key or (
                isinstance(key, tuple)
                and ((len(key) >= 1 and key[0] == shape_key) or (len(key) >= 2 and key[1] == shape_key))
            ):
                del copies[key]

    def capture_one(
        self, shape_key, forward_fn, capture_inputs=None, post_warmup_hook=None
    ):
        started = perf_counter()
        memory_before = self._device_module.memory_allocated()
        capture_native = partial(
            super().capture_one, shape_key, forward_fn, capture_inputs, post_warmup_hook
        )
        batch = capture_inputs
        if capture_inputs is None:
            runner = self._decode_runner

            def remember_batch(capture_runner, forward_batch):
                nonlocal batch
                if capture_runner is runner:
                    batch = forward_batch

            def remember_draft_batch(capture_runner, _out, forward_batch, _num_tokens):
                remember_batch(capture_runner, forward_batch)

            if self.npu_binding.role == "target":
                hooks = runner.model_runner.capture_head_hooks
                hook = remember_batch
            else:
                hooks = getattr(getattr(runner, "model_runner", None), "capture_tail_hooks", None)
                hook = remember_draft_batch

            if hooks is not None:
                hooks.append(hook)
                try:
                    capture_native()
                finally:
                    hooks.remove(hook)
            else:
                capture_native()

        route = TargetRoute.HOST
        if batch is not None:
            if self.npu_binding.role == "target":
                route = self.npu_binding.target_route(
                    batch,
                    generic_ready=True,
                    short_ready=True,
                    capture=True,
                )
            else:
                mode = self._execution_mode(batch)
                bridge = self.npu_binding.bridge
                steps = self.npu_binding.steps
                if bridge.supports_batch_layout(
                    batch, mode, steps=steps, capture=True
                ):
                    route = TargetRoute.GENERIC
                    if mode != "draft_decode_step" and bridge.can_use_short_context(
                        batch, mode, steps=steps, capture=True
                    ):
                        route = TargetRoute.SHORT
        # Capture entry and Session publication are collective decisions;
        # subsequent replay uses the scheduler's replicated batch metadata.
        route = agree_target_route(route)
        # Keep the SGLang graph for batches declined by the plugin.
        if capture_inputs is not None:
            capture_native()
        bridge = getattr(self.npu_binding, "bridge", None)
        if route:
            prepare_capture = self._bridge_hook(bridge, "prepare_capture")
            if prepare_capture is not None:
                prep_ok = False
                prep_err = None
                try:
                    prep_ok = bool(
                        prepare_capture(
                            self,
                            shape_key,
                            batch,
                            mode=self._execution_mode(batch),
                            route=route,
                            runner=self._decode_runner,
                        )
                    )
                except Exception as exc:  # pylint: disable=broad-exception-caught
                    prep_err = exc
                try:
                    prep_admitted = admit_replay("always", prep_ok, prep_err, fatal=True)
                except Exception:
                    self._evict_shape(shape_key)
                    raise
                if not prep_admitted:
                    self._evict_shape(shape_key)
                    route = TargetRoute.HOST
        else:
            self._evict_shape(shape_key)
        if route:
            if route == TargetRoute.GENERIC and shape_key in self._short_sessions:
                orphan = self._short_sessions.pop(shape_key)
                self._safe_close_unit(orphan)
            # The short verification graph needs more scratch space. Build it
            # first so the generic graph can reuse the same arena allocation
            # unless the model bridge opts into capturing the generic graph first.
            short_first = (
                route == TargetRoute.SHORT
                and self.npu_binding.role == "target"
                and self._bridge_hook(bridge, "short_capture_first") is not False
            )
            hook_kw = {"post_warmup_hook": post_warmup_hook} if post_warmup_hook is not None else {}
            if short_first:
                self._capture_session(shape_key, batch, short=True, **hook_kw)
            try:
                self._capture_session(shape_key, batch, **hook_kw)
            except Exception:
                if shape_key in self._short_sessions:
                    self._safe_close_unit(self._short_sessions.pop(shape_key))
                raise
            if shape_key not in self._sessions and shape_key in self._short_sessions:
                self._safe_close_unit(self._short_sessions.pop(shape_key))
            if route == TargetRoute.SHORT and not short_first and shape_key in self._sessions:
                self._capture_session(shape_key, batch, short=True, **hook_kw)
            if (
                shape_key in self._sessions
                or shape_key in self._short_sessions
                or shape_key in self._step_sessions
            ):
                self._prewarm_serving_staging(batch, short=shape_key in self._short_sessions)
        memory_after = self._device_module.memory_allocated()
        allocated_delta = (
            memory_after - memory_before
            if isinstance(memory_before, int) and isinstance(memory_after, int)
            else None
        )
        logger.info(
            "MK capture shape=%s: %.3fs, allocated_delta_bytes=%s, host=%s generic=%s short=%s",
            shape_key, perf_counter() - started, allocated_delta,
            shape_key in self._graphs, shape_key in self._sessions,
            shape_key in self._short_sessions,
        )

    @contextmanager
    def _borrow_capture_kv(self, batch_size, tokens_per_request, *, admit=None):
        """Borrow whole KV pages per request until capture and tuning finish."""
        vote = all_admit if admit is None else admit
        allocator = slots = request_table = error = None
        try:
            try:
                allocator = self._decode_runner.model_runner.token_to_kv_pool_allocator
                page_size = allocator.page_size
                slots_per_request = (tokens_per_request + page_size - 1) // page_size * page_size
                slots = allocator.alloc(batch_size * slots_per_request)
                if slots is not None:
                    request_table = slots.reshape(batch_size, slots_per_request)
            except Exception as exc:  # pylint: disable=broad-exception-caught
                error = exc
            if not vote(error is None):
                if error is not None:
                    raise error
                raise RuntimeError("MK capture KV allocation failed on a TP rank")
            if not vote(slots is not None):
                yield None
                return
            yield request_table
        finally:
            if slots is not None and allocator is not None:
                self._device_module.synchronize()
                allocator.free(slots)

    def _evict_shape(self, shape_key):
        """Close and remove any cached sessions and output buffers for ``shape_key``."""
        synced = False
        for sessions in (self._short_sessions, self._sessions, self._step_sessions):
            previous = sessions.pop(shape_key, None)
            if previous is not None:
                self._safe_close_unit(previous, sync=not synced)
                synced = True
        self._seed_topk_flags().pop(shape_key, None)
        self._evict_output_copies(shape_key)

    def _capture_session(self, shape_key, batch, *, short=False, post_warmup_hook=None):
        """Record and calibrate a Session before publishing it for replay."""
        mode = self._execution_mode(batch)
        role = mode + ("_short" if short else "")
        variant = TargetRoute.SHORT if short else TargetRoute.GENERIC
        capture_custom = self._bridge_hook(self.npu_binding.bridge, "capture_session")
        unit = None
        if capture_custom is not None:
            unit = capture_custom(
                self, shape_key, batch, mode=mode, variant=variant,
                post_warmup_hook=post_warmup_hook, runner=self._decode_runner,
                generic=self._sessions.get(shape_key), short_shapes=tuple(self._short_sessions),
                borrow_kv=self._borrow_capture_kv, synchronize=self._device_module.synchronize,
            )
            return self._publish_session(shape_key, batch, mode, role, short, unit)
        with self.npu_binding.bridge.stage_capture_batch(
            batch, mode=mode, steps=self.npu_binding.steps,
            borrow_kv=self._borrow_capture_kv,
        ) as prepared:
            if prepared is not None:
                capture_err = None
                try:
                    record = self._make_session_recorder(prepared, mode=mode, variant=variant)
                    if record is not None:
                        unit = self._capture_unit(record, role)
                except Exception as exc:  # pylint: disable=broad-exception-caught
                    capture_err = exc
                try:
                    captured = admit_replay("always", unit is not None, capture_err, fatal=True)
                except Exception:
                    self._safe_close_unit(unit)
                    raise
                # Every rank must reach calibration for the same Session.
                if captured:
                    try:
                        if getattr(unit.runtime, '_static_scheduling', True):
                            unit.runtime.warmup_static()
                            self.npu_binding.hit("warmup_" + role)
                        if self._warm_session(
                            unit, prepared, mode=mode, variant=variant, shape_key=shape_key
                        ):
                            self.npu_binding.hit("warmup_replay_" + role)
                    except Exception:
                        self._safe_close_unit(unit)
                        raise
                elif unit is not None:
                    self._safe_close_unit(unit)
                    unit = None
            else:
                logger.warning(
                    "Ascend MK %s has no scratch KV for shape=%s", role, shape_key
                )
        return self._publish_session(shape_key, batch, mode, role, short, unit)

    def _publish_session(self, shape_key, batch, mode, role, short, unit):
        if mode == "draft_decode_step":
            sessions = self._step_sessions
        else:
            sessions = self._short_sessions if short else self._sessions
        previous = sessions.get(shape_key)
        if previous is not None and previous is not unit:
            try:
                self._device_module.synchronize()
                self._close_unit(previous)
            except Exception:
                self._safe_close_unit(unit)
                raise
            self._evict_output_copies(shape_key)
        if unit is None:
            sessions.pop(shape_key, None)
            if mode == "draft_decode" and not short:
                self._seed_topk_flags().pop(shape_key, None)
            return
        sessions[shape_key] = unit
        if mode == "draft_decode" and not short:
            has_seed = getattr(self.npu_binding.bridge, "has_valid_seed_topk", None)
            self._seed_topk_flags()[shape_key] = (
                bool(has_seed(batch)) if has_seed is not None else False
            )
        self.npu_binding.hit("capture_" + role)

    def _draft_attention(self):
        """Resolve the first draft attention backend when one is available."""
        backend = getattr(self._decode_runner, "draft_attn_backend", None)
        layers = getattr(backend, "attn_backends", None)
        return layers[0] if layers else None

    def _prewarm_serving_staging(self, batch, *, short):
        """Compile the staging kernel for the serving variant of one captured shape."""
        if not warmup_enabled("SGLANG_NPU_MK_STAGE_PREWARM"):
            return
        bridge = self.npu_binding.bridge
        prewarm = getattr(type(bridge), "prewarm_serving_staging", None)
        if prewarm is None:
            return
        try:
            mode = self._execution_mode(batch)
            variants = [TargetRoute.GENERIC] + ([TargetRoute.SHORT] if short else [])
            steps = self.npu_binding.steps
            if self.npu_binding.role != "nextn":
                for variant in variants:
                    prewarm(bridge, batch, mode=mode, variant=variant, steps=steps)
                return
            # The draft staging resolves the KV pool through the forward context, so it
            # must run inside the same draft attention context the session builder uses.
            attention = self._draft_attention()
            if attention is None:
                return
            with forward_context(
                ForwardContext(attn_backend=attention), forward_batch=batch
            ):
                for variant in variants:
                    prewarm(bridge, batch, mode=mode, variant=variant, steps=steps)
        except Exception:
            logger.warning("Ascend MK staging prewarm failed", exc_info=True)

    def _warm_session(self, unit, batch, *, mode, variant, shape_key):
        """Replay a freshly captured Session once while its scratch KV is still borrowed.

        The first replay of a Session costs 1-4.5 s (first launch on the serving
        path); warmup_static()'s own launches do not cover it, so the first
        measured wave used to pay it per batch shape. Replaying here, with the
        prepared capture batch and the scratch request table still active, moves
        that cost ahead of "server ready". It must not run after capture: the
        borrowed KV is released when the capture context exits.
        """
        count = _session_warmup_count()
        if count == 0:
            logger.debug("Ascend MK session replay warmup disabled (mode=%s)", mode)
            return False
        bridge = self.npu_binding.bridge

        def draft_context():
            """The draft replay resolves the KV pool through the forward context, so it
            must run inside the same draft attention context the session builder uses."""
            if self.npu_binding.role != "nextn":
                return nullcontext()
            attention = self._draft_attention()
            if attention is None:
                return nullcontext()
            return forward_context(
                ForwardContext(attn_backend=attention), forward_batch=batch
            )

        for _ in range(count):
            with draft_context():
                bridge.replay(
                    unit, batch, mode=mode, variant=variant,
                    steps=self.npu_binding.steps, shape_key=shape_key,
                    copy_output=lambda key, tensor, dtype=None: tensor,
                )
            self._device_module.synchronize()
        return True

    def _make_session_recorder(self, batch, *, mode, variant):
        binding = self.npu_binding
        make_recorder = partial(
            binding.bridge.make_capture_recorder,
            binding.runtime,
            batch,
            mode=mode,
            variant=variant,
            steps=binding.steps,
        )
        if binding.role == "target":
            return make_recorder()

        attention = self._draft_attention()
        if attention is None:
            return None
        with forward_context(
            ForwardContext(attn_backend=attention), forward_batch=batch
        ):
            return make_recorder()

    _close_unit = staticmethod(close_session_unit)

    def _session_or_none(self, capture, unit, role):
        """Keep the unit only after the model record stays one segment."""
        if unit is not None and not capture.rejected and len(capture.segments()) <= 1:
            return unit
        self._close_unit(unit)
        logger.warning(
            "Ascend MK %s capture discarded the session: rejected=%s segments=%s",
            role,
            capture.rejected,
            len(capture.segments()),
        )
        return None

    def _capture_unit(self, record, role):
        """Record the model build and keep it only if it forms one segment."""
        from bladert.graph.capture import UnsupportedNativeCapture
        from sgl_npu_mega.integration.policy import open_native_capture

        # The SGLang graph is already captured and remains usable if an SDK
        # tile contract cannot describe the MK session.
        try:
            with open_native_capture() as capture:
                return self._session_or_none(capture, record(), role)
        except UnsupportedNativeCapture as exc:
            logger.warning("Ascend MK %s uses the original graph: %s", role, exc)
            return None

    def _execution_mode(self, batch):
        if self.npu_binding.role == "target":
            if batch.forward_mode.is_target_verify():
                return "target_verify"
            return "target_decode"
        if self.npu_binding.draft_mode == "fused":
            return "draft_decode"
        return "draft_decode_step"

    def prepare_replay(self, forward_batch):
        """Leave host batch loading enabled when the bridge depends on it."""
        bridge = getattr(self.npu_binding, "bridge", None)
        if forward_batch is not None and (hook := self._bridge_hook(bridge, "before_host_load_batch")) is not None:
            hook(self, self._decode_runner, forward_batch)
        if self._bridge_hook(bridge, "skip_host_load_batch") is False:
            return False
        prepare = getattr(super(), "prepare_replay", None)
        return prepare(forward_batch) if prepare is not None else False

    def replay(self, shape_key, static_forward_batch, **kwargs):
        bridge = getattr(self.npu_binding, "bridge", None)
        prepare = self._bridge_hook(bridge, "prepare_replay")
        if prepare is not None and static_forward_batch is not None:
            decision = prepare(
                self,
                shape_key,
                static_forward_batch,
                runner=self._decode_runner,
                generic=self._sessions.get(shape_key),
                short=self._short_sessions.get(shape_key),
            )
            if decision is None:
                return super().replay(shape_key, static_forward_batch, **kwargs)
            unit, variant = decision
            if self.npu_binding.role == "target":
                return self._replay_target(shape_key, static_forward_batch, unit, variant=variant)
            return self._replay_fused_draft(shape_key, static_forward_batch, unit)
        if self.npu_binding.role == "target" and static_forward_batch is not None:
            batch = static_forward_batch
            # SGLang can pad to the capture bucket. MK stages the live batch.
            exact_bs = batch.batch_size == self._decode_runner.bs
            generic = self._sessions.get(shape_key) if exact_bs else None
            short = self._short_sessions.get(shape_key) if exact_bs else None
            route = self.npu_binding.target_route(
                batch,
                generic_ready=generic is not None,
                short_ready=short is not None,
            )
            if route:
                unit = short if route == TargetRoute.SHORT else generic
                return self._replay_target(shape_key, batch, unit, variant=route)
        elif self.npu_binding.role == "nextn" and static_forward_batch is not None:
            batch = static_forward_batch
            runner = self._decode_runner
            selection = vars(batch).pop("_npu_mk_draft_graph", None)
            if (
                selection is not None
                and selection[0] is self
                and selection[1] == shape_key
                and runner.raw_bs == shape_key.size
            ):
                return self._replay_fused_draft(shape_key, batch, selection[2])
        return super().replay(shape_key, static_forward_batch, **kwargs)

    def _replay_fused_draft(self, shape_key, batch, unit):
        runner = self._decode_runner
        attention = runner.draft_attn_backend.attn_backends[0]
        variant = (
            TargetRoute.SHORT
            if unit is self._short_sessions.get(shape_key)
            else TargetRoute.GENERIC
        )
        with forward_context(
            ForwardContext(attn_backend=attention), forward_batch=batch
        ):
            tokens = self._replay_session(
                unit, batch, mode="draft_decode", variant=variant, shape_key=shape_key
            )
        size = batch.batch_size
        worker = runner.eagle_worker
        return (
            worker._topk1_parents_prealloc[:size],
            worker._topk1_score_indices_prealloc[:size],
            tokens,
            None,
        )

    def _replay_target(self, shape_key, batch, unit, *, variant):
        with forward_context(get_forward_context(), forward_batch=batch):
            return self._replay_session(
                unit,
                batch,
                mode=self._execution_mode(batch),
                variant=variant,
                shape_key=shape_key,
            )

    def _replay_session(
        self, unit, batch, *, mode, variant=TargetRoute.GENERIC, shape_key=None
    ):
        binding = self.npu_binding
        result = binding.bridge.replay(
            unit,
            batch,
            mode=mode,
            variant=variant,
            steps=binding.steps,
            shape_key=shape_key,
            copy_output=(
                (lambda key, tensor, *, dtype=None: self._copy_output_for_shape(shape_key, key, tensor, dtype=dtype))
                if shape_key is not None
                else self._copy_output
            ),
        )
        role = mode
        if mode == "target_verify" and variant == TargetRoute.SHORT:
            role += "_short"
        binding.hit("replay_" + role)
        return result

    def _copy_output_for_shape(self, shape_key, key, tensor, *, dtype=None):
        return self._copy_output(key, tensor, dtype=dtype, shape_key=shape_key)

    def _copy_output(self, key, tensor, *, dtype=None, shape_key=_NO_SHAPE):
        """Keep two generations per output key for overlapping decode steps.

        Replay outputs stay isolated from the Session. Each key alternates
        between two buffers: a returned tensor survives the next replay and is
        overwritten by the replay after that.
        """
        dtype = tensor.dtype if dtype is None else dtype
        copies = self._output_copies
        entry = copies.get(key)
        if entry is None:
            entry = copies[key] = [
                (torch.empty_like(tensor, dtype=dtype), torch.empty_like(tensor, dtype=dtype)), 0, _NO_SHAPE,
            ]
        buffers, index, last_shape = entry
        if shape_key is not _NO_SHAPE and shape_key != last_shape:
            tracked = getattr(self, "_output_copy_shapes", None)
            if tracked is None:
                tracked = self._output_copy_shapes = {}
            tracked.setdefault(shape_key, set()).add(key)
            entry[2] = shape_key
        result = buffers[index]
        if result.shape != tensor.shape or result.dtype != dtype or result.device != tensor.device:
            raise RuntimeError("Captured output contract changed; rebuild the graph")
        result.copy_(tensor)
        entry[1] = 1 - index
        return result

    def _seed_topk_flags(self):
        flags = getattr(self, "_session_seed_topk", None)
        if flags is None:
            flags = self._session_seed_topk = {}
        return flags

    def get_draft_graph(self, shape_key, *, short=False):
        """Return the recorded draft session for ``shape_key``, preferring the short variant."""
        if short:
            unit = self._short_sessions.get(shape_key)
            if unit is not None:
                return unit
        return self._sessions.get(shape_key)

    def draft_graph_matches_seed_topk(self, shape_key, unit, batch) -> bool:
        """Check that a generic long-context draft session matches the batch's seed-topk contract."""
        if unit is getattr(self, "_short_sessions", {}).get(shape_key):
            return True
        expected = self._seed_topk_flags().get(shape_key)
        if expected is None:
            return True
        has_seed = getattr(self.npu_binding.bridge, "has_valid_seed_topk", None)
        if has_seed is None:
            return True
        return bool(has_seed(batch)) == expected

    def get_draft_step_graph(self, shape_key):
        """Return the recorded single-step draft session for ``shape_key``."""
        return self._step_sessions.get(shape_key)

    def execute_draft_step(self, unit, batch, *, shape_key=None):
        """Replay one recorded draft step and return its recurrent hidden states.

        Runs inside the host's per-step forward context, which already carries
        the draft attention backend and this step's ``ForwardBatch``.
        """
        return self._replay_session(
            unit,
            batch,
            mode="draft_decode_step",
            shape_key=shape_key,
        )

    def cleanup(self):
        primary_error = None
        try:
            if self._sessions or self._short_sessions or self._step_sessions:
                try:
                    self._device_module.synchronize()
                except Exception as exc:  # pylint: disable=broad-exception-caught
                    primary_error = exc
                    logger.exception("Device synchronize failed during graph cleanup")
                errors = []
                for sessions in (
                    self._short_sessions,
                    self._sessions,
                    self._step_sessions,
                ):
                    for key, unit in tuple(sessions.items()):
                        try:
                            self._close_unit(unit)
                            del sessions[key]
                        except Exception as exc:  # pylint: disable=broad-exception-caught
                            errors.append((key, exc))
                            logger.exception("Failed to close MK session for %s", key)
                if errors:
                    primary_error = RuntimeError(
                        f"Graph cleanup failed for {[key for key, _ in errors]}"
                    )
                    primary_error.__cause__ = errors[0][1]
                    raise primary_error
                if primary_error is not None:
                    raise primary_error
        finally:
            bridge = getattr(getattr(self, "npu_binding", None), "bridge", None)
            cleanup_errors = []
            if (on_cleanup_fn := self._bridge_hook(bridge, "on_cleanup")) is not None:
                try:
                    on_cleanup_fn(self)
                except Exception as exc:  # pylint: disable=broad-exception-caught
                    cleanup_errors.append(exc)
                    logger.exception("Model bridge on_cleanup hook failed")
            self._seed_topk_flags().clear()
            self._output_copies.clear()
            if (tracked := getattr(self, "_output_copy_shapes", None)) is not None:
                tracked.clear()
            try:
                super().cleanup()
            except Exception as exc:  # pylint: disable=broad-exception-caught
                cleanup_errors.append(exc)
                logger.exception("Parent graph cleanup failed")
            if primary_error is None and cleanup_errors:
                raise cleanup_errors[0]
