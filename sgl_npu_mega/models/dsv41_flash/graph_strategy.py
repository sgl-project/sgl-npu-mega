# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1-Flash AscendC graph strategy for SGLang on Ascend 950.

Attaches the native DeepSeek-V4.1-Flash AscendC megakernel runtime onto SGLang's
``DeepseekV4ForCausalLM`` (target) and ``DeepseekV4ForCausalLMDSpark`` (draft)
modules before native NPUGraph capture, then replays the captured graphs with
minimal host overhead while preserving greedy-verify and eager fallback guards.
"""

from __future__ import annotations

import logging
import os
from time import perf_counter
from typing import Any

import torch.distributed as dist

from sgl_npu_mega.integration.env import env_flag
from sgl_npu_mega.integration.graph_backend import GraphStrategy

try:
    from sgl_npu_mega.integration.routing import all_admit as _routing_all_admit
except ImportError:
    _routing_all_admit = None

logger = logging.getLogger(__name__)


def all_admit(local: bool) -> bool:
    """Collective TP8 admission vote; returns ``bool(local)`` when single-process."""
    if _routing_all_admit is not None and dist.is_initialized():
        return bool(_routing_all_admit(bool(local)))
    return bool(local)


def _bladert_task_queue_ok(role: str, shape_key: Any, rank: int, rt: Any = None) -> bool:
    """Allow BladeRT when TASK_QUEUE_ENABLE=0 or opcmd_drain_task_queue() is available."""
    tq = os.environ.get("TASK_QUEUE_ENABLE", "1")
    if tq == "0":
        return True
    if getattr(getattr(rt, "opcmd", None), "drain_task_queue", None) is not None:
        return True
    if rank == 0:
        logger.error(
            "[sgl_npu_mega][dsv41] Skipping BladeRT %s capture shape=%s: "
            "TASK_QUEUE_ENABLE=%s without opcmd_drain_task_queue() (set TASK_QUEUE_ENABLE=0 "
            "or rebuild libdsv41_opcmd.so); falling back to native NPUGraph",
            role, shape_key, tq,
        )
    return False


def _dsv41_greedy_verify_allowed(
    forward_batch: Any, verify_epilogue: Any = None, max_greedy_bs: int = 1
) -> bool:
    """Fail-closed guard for greedy-only DeepSeek-V4.1-Flash Target graph replay (bs <= max_greedy_bs)."""
    bs = int(getattr(forward_batch, "batch_size", 1))
    if not (forward_batch.forward_mode.is_target_verify() and 1 <= bs <= max_greedy_bs):
        return True
    if getattr(forward_batch, "return_logprob", False):
        return False
    si = getattr(forward_batch, "sampling_info", None)
    facts = getattr(si, "facts", None) if si is not None else None
    if (
        facts is None
        or not getattr(facts, "all_greedy", False)
        or getattr(facts, "edits_logits", False)
    ):
        return False
    st = getattr(verify_epilogue, "_static_step_state", None)
    if st is not None and not st[1]:
        return False
    return True


def _iter_tail_hook_objects(model_runner: Any):
    """Yield bound objects and closure cells attached to SGLang capture tail hooks."""
    for hook in getattr(model_runner, "capture_tail_hooks", ()):
        bound = getattr(hook, "__self__", None)
        if bound is not None:
            yield bound
        for cell in getattr(hook, "__closure__", None) or ():
            try:
                yield cell.cell_contents
            except ValueError:
                continue


class Dsv41FlashGraphStrategy(GraphStrategy):
    """Native AscendC megakernel capture and replay strategy for DeepSeek-V4.1-Flash."""

    def __init__(self, runner, npu_binding, *, draft: bool = False):
        self._runner = runner
        self._npu_binding = npu_binding
        self._draft = draft
        self._bladert_hit_key = (
            "dsv41_flash_bladert_draft" if draft else "dsv41_flash_bladert_target"
        )
        self._native_hit_key = (
            "dsv41_flash_native_draft" if draft else "dsv41_flash_native_target"
        )
        self._target_rt = None
        self._draft_rt = None
        self._bladert_target_units: dict[Any, tuple[Any, list[Any], Any]] = {}
        self._bladert_draft_units: dict[Any, tuple[Any, list[Any], Any]] = {}

    def _attach_target(self) -> None:
        from .target import Dsv41TargetRuntime

        runner = self._runner
        model_runner = getattr(runner, "model_runner", None)
        model = getattr(model_runner, "model", None)
        model_cfg = getattr(model_runner, "model_config", None)
        model_path = getattr(model_cfg, "model_path", None)
        if model is None or model_path is None:
            return
        context_len = getattr(model_cfg, "context_len", None)
        target_rt = Dsv41TargetRuntime.attach(model, model_path, context_len=context_len)
        self._target_rt = target_rt
        attn_be = getattr(runner, "attn_backend", None) or getattr(
            model_runner, "attn_backend", None
        )
        target_rt.attach_attn_backend(attn_be)
        verify_epilogue = None
        for obj in _iter_tail_hook_objects(model_runner):
            if type(obj).__name__ == "DsparkVerifyEpilogue":
                verify_epilogue = obj
                target_rt.attach_draft_seed_from_epilogue(obj, model_path)
                target_rt.attach_verify_epilogue(obj)
        if (
            getattr(target_rt, "_greedy_verify_epilogue_hooked", False)
            and runner is not None
            and not getattr(runner, "_dsv41_greedy_guard_hooked", False)
        ):
            orig_can_run = runner.can_run_graph
            max_gbs = 8 if getattr(target_rt, "lm_b_mx4", None) is not None else 1

            def _dsv41_greedy_can_run(forward_batch):
                if not _dsv41_greedy_verify_allowed(
                    forward_batch, verify_epilogue, max_greedy_bs=max_gbs
                ):
                    return False
                return orig_can_run(forward_batch)

            runner.can_run_graph = _dsv41_greedy_can_run
            runner._dsv41_greedy_guard_hooked = True

    def _attach_draft(self) -> None:
        if not env_flag("SGLANG_NPU_MK_DRAFT_DECODE", default=True):
            return
        from .draft import Dsv41DraftRuntime

        runner = self._runner
        model_runner = getattr(runner, "model_runner", None)
        model = getattr(model_runner, "model", None)
        model_cfg = getattr(model_runner, "model_config", None)
        model_path = getattr(model_cfg, "model_path", None)
        if model is None or model_path is None:
            return
        context_len = getattr(model_cfg, "context_len", None)
        draft_rt = Dsv41DraftRuntime.attach(model, model_path, context_len=context_len)
        self._draft_rt = draft_rt
        draft_attn_be = (
            getattr(runner, "attn_backend", None)
            or getattr(model_runner, "draft_attn_backend", None)
            or getattr(model_runner, "attn_backend", None)
        )
        draft_rt.attach_attn_backend(draft_attn_be)
        for obj in _iter_tail_hook_objects(model_runner):
            if type(obj).__name__ == "DsparkDraftSampler":
                draft_rt.attach_draft_sampler(obj)

    def capture_one(
        self, backend, shape_key, forward_fn, capture_inputs=None, post_warmup_hook=None
    ):
        role = "draft" if self._draft else "target"
        rank = dist.get_rank() if dist.is_initialized() else 0
        if self._draft:
            self._attach_draft()
        else:
            self._attach_target()
        started = perf_counter()
        if rank == 0:
            logger.info(
                "[sgl_npu_mega][dsv41] Starting native NPUGraph capture role=%s shape=%s",
                role, shape_key,
            )
        active_rt = self._draft_rt if self._draft else self._target_rt
        if active_rt is not None:
            active_rt._last_capture_ctx = None
            active_rt._opcmd_keep.begin_capture(shape_key)

        captured_out: list[Any] = []

        def _recording_forward():
            if active_rt is not None:
                # Keep only the final captured forward's temporaries (drop warmup copies).
                active_rt._opcmd_keep.reset_capture(shape_key)
            out = forward_fn()
            captured_out[:] = [out]
            return out

        try:
            backend.capture_native(
                shape_key, _recording_forward, capture_inputs, post_warmup_hook
            )
        finally:
            if active_rt is not None:
                active_rt._opcmd_keep.end_capture()
        if rank == 0:
            logger.info(
                "[sgl_npu_mega][dsv41] Captured native NPUGraph role=%s shape=%s in %.2fs",
                role, shape_key, perf_counter() - started,
            )
        units = self._bladert_draft_units if self._draft else self._bladert_target_units
        prev = units.pop(shape_key, None)
        if prev is not None and hasattr(prev[0], "close"):
            prev[0].close()
        deactivate = getattr(active_rt, "deactivate_bladert_shape", None)
        if deactivate is not None:
            deactivate(shape_key)

        built = None
        if captured_out and active_rt is not None:
            if (
                self._draft
                and env_flag("SGLANG_NPU_DSV41_BLADERT_DRAFT", default=True)
                and _bladert_task_queue_ok(role, shape_key, rank, active_rt)
            ):
                built = active_rt.build_bladert_draft_unit(shape_key)
            elif (
                not self._draft
                and env_flag("SGLANG_NPU_DSV41_BLADERT_TARGET", default=True)
                and _bladert_task_queue_ok(role, shape_key, rank, active_rt)
            ):
                built = active_rt.build_bladert_target_unit(shape_key)

        if all_admit(built is not None):
            units[shape_key] = (built[0], built[1], captured_out[0])
            activate = getattr(active_rt, "activate_bladert_shape", None)
            if activate is not None:
                activate(shape_key)
        else:
            if built is not None and hasattr(built[0], "close"):
                built[0].close()
            if deactivate is not None:
                deactivate(shape_key)

    def replay(self, backend, shape_key, static_forward_batch, **kwargs):
        units = self._bladert_draft_units if self._draft else self._bladert_target_units
        entry = units.get(shape_key)
        if entry is not None:
            active_rt = self._draft_rt if self._draft else self._target_rt
            drain = getattr(getattr(active_rt, "opcmd", None), "drain_task_queue", None)
            if drain is not None:
                drain()
            entry[0].run()
            self._npu_binding.hit(self._bladert_hit_key, shape=shape_key)
            return entry[2]
        out = backend.replay_native(shape_key, static_forward_batch, **kwargs)
        self._npu_binding.hit(self._native_hit_key, shape=shape_key)
        return out

    def cleanup(self, backend):
        for shape_key, (unit, _, _) in list(self._bladert_target_units.items()):
            if hasattr(unit, "close"):
                unit.close()
            deactivate = getattr(self._target_rt, "deactivate_bladert_shape", None)
            if deactivate is not None:
                deactivate(shape_key)
        self._bladert_target_units.clear()
        for shape_key, (unit, _, _) in list(self._bladert_draft_units.items()):
            if hasattr(unit, "close"):
                unit.close()
            deactivate = getattr(self._draft_rt, "deactivate_bladert_shape", None)
            if deactivate is not None:
                deactivate(shape_key)
        self._bladert_draft_units.clear()
        for rt in (self._target_rt, self._draft_rt):
            keep = getattr(rt, "_opcmd_keep", None)
            if keep is not None and hasattr(keep, "clear_captures"):
                keep.clear_captures()
        del backend
