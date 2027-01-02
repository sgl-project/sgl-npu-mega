"""GLM-5.3-Flash Blade static session capture, TP collective warmup, and tuning."""

from __future__ import annotations

import json
import logging
import re
import sys
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, fields
from functools import partial
from hashlib import sha256
from itertools import chain
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from torch.utils._pytree import tree_leaves

from sgl_npu_mega.integration.tensor_bind import AddressChangedError, copy_into

from .glm53_flash_cache import tensor_layout_meta


def session_warmup_count() -> int:
    """Return the number of startup warmup runs before publishing a session."""
    from sgl_npu_mega.integration.graph_backend import _session_warmup_count

    return _session_warmup_count()

logger = logging.getLogger(__name__)


def _dist_rank() -> int:
    import torch.distributed as dist

    return int(dist.get_rank()) if dist.is_available() and dist.is_initialized() else 0


_CAPTURED_CONSTANTS: ContextVar[list[torch.Tensor] | None] = ContextVar(
    "glm53_flash_captured_constants", default=None,
)


def record_captured_constant(*tensors: torch.Tensor) -> None:
    """Attach lazily allocated device constants to the active static-graph capture so Session.borrowed keeps them alive."""
    bucket = _CAPTURED_CONSTANTS.get()
    if bucket is not None:
        bucket.extend(t for t in tensors if isinstance(t, torch.Tensor))


def clear_flash_runtime_caches() -> None:
    """Drop module-level constant lookup tables on backend cleanup without invalidating tensors owned by live sessions."""
    from .glm53_flash_cache import clear_split_kv_consts
    from .glm53_flash_moe import clear_activation_rows_cache

    clear_split_kv_consts()
    clear_activation_rows_cache()


def emit_capture_audit(npu_binding, *, route: str, shape_key, admitted: bool, runtime=None, extra=None) -> None:
    if not getattr(npu_binding, "audit", None):
        return
    report = {
        "route": route,
        "shape_key": repr(shape_key),
        "admitted": admitted,
        "graph_id": getattr(runtime, "graph_id", None),
        "compiled_nodes": len(getattr(runtime, "op_names", ())) if runtime is not None else 0,
        **(extra or {}),
    }
    write_json_binding(npu_binding, report, suffix=f"-{route}", shape_key=shape_key)


def _current_rank() -> int:
    try:
        from sglang.srt.runtime_context import get_parallel

        return int(get_parallel().tp_rank)
    except Exception:
        return _dist_rank()


def _storage(tensor: torch.Tensor) -> int:
    return tensor.untyped_storage()._cdata


def _view(tensor: torch.Tensor):
    return _storage(tensor), tensor.storage_offset(), tensor_layout_meta(tensor)


def npu_stream_id(device):
    """Read the current stream on every call without materializing an NPU Stream wrapper."""
    if device.type == "npu" and device.index is not None:
        extension = sys.modules.get("torch_npu")
        if getattr(extension, "npu", None) is torch.npu:
            raw = getattr(getattr(extension, "_C", None), "_npu_getCurrentRawStream", None)
            if callable(raw):
                return raw(device.index)
    return torch.npu.current_stream(device).npu_stream


def npu_graph_ready(device) -> bool:
    """Return whether the current NPU device and stream allow capturing or replaying an entry NPUGraph."""
    if device.type != "npu" or not hasattr(torch, "npu") or not hasattr(torch.npu, "NPUGraph"):
        return False
    capturing = getattr(torch.npu, "is_current_stream_capturing", None)
    return capturing is None or not capturing()


from sgl_npu_mega.operators._device import is_fatal_device_error


def is_unsupported_fallback_error(
    exc: BaseException,
    *,
    extra_types: tuple[type[BaseException], ...] = (NotImplementedError, AttributeError),
    forbidden_tokens: tuple[str, ...] = (),
    allowed_tokens: tuple[str, ...] = ("unsupported", "not implemented", "not supported"),
) -> bool:
    """Distinguish explicit unsupported-capability errors from real OOM/execution failures; propagate OOM and device errors via the shared classifier."""
    if is_fatal_device_error(exc):
        return False
    if isinstance(exc, extra_types):
        return True
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        return not any(tok in msg for tok in forbidden_tokens) and any(tok in msg for tok in allowed_tokens)
    return False


def safe_close_unit(unit, synchronize, label: str, *, on_close=None) -> None:
    """回滚或清理时安全同步并关闭 GraphUnit/Session，记录异常而不掩盖主异常。"""
    if unit is not None and callable(synchronize):
        try:
            synchronize()
        except Exception:  # pylint: disable=broad-exception-caught
            logger.exception("[sgl_npu_mega] GLM-5.3-Flash %s synchronize failed during rollback", label)
    try:
        if on_close is not None:
            on_close()
        elif unit is not None:
            unit.close()
    except Exception:  # pylint: disable=broad-exception-caught
        logger.exception("[sgl_npu_mega] GLM-5.3-Flash %s close failed during rollback", label)


def capture_npu_graph(run_eager, *, tag: str):
    """Capture and immediately replay an entry NPUGraph; return None only when capture is explicitly unsupported, propagating first-replay and runtime failures."""
    try:
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            run_eager()
    except AddressChangedError:
        raise
    except Exception as exc:  # pylint: disable=broad-exception-caught
        if not is_unsupported_fallback_error(exc):
            raise
        logger.info("[sgl_npu_mega] GLM-5.3-Flash %s NPUGraph disabled: %s", tag, exc)
        return None
    graph.replay()
    return graph


_HOOK_MISSING = object()


def install_method_hook(target, method_name: str, wrapper) -> object:
    """幂等挂载实例级方法钩子并返回原始属性（未覆写时返回哨兵）。"""
    previous = vars(target).get(method_name, _HOOK_MISSING)
    setattr(target, method_name, wrapper)
    return previous


def restore_method_hook(target, method_name: str, wrapper, previous=_HOOK_MISSING) -> None:
    """仅当目标实例仍挂载指定 wrapper 时恢复原方法或删除实例属性。"""
    if target is not None and vars(target).get(method_name, _HOOK_MISSING) is wrapper:
        if previous is _HOOK_MISSING:
            delattr(target, method_name)
        else:
            setattr(target, method_name, previous)


@dataclass
class StaticSession:
    """Reusable Blade static graph session supporting private slots and bound views."""

    inputs: tuple[torch.Tensor, ...]
    outputs: tuple[torch.Tensor, ...]
    runtime: Any
    bound_inputs: frozenset[int] = frozenset()
    input_aliases: tuple[tuple[int, int], ...] = ()
    borrowed: tuple[torch.Tensor, ...] = ()

    def __post_init__(self):
        self.bound_views = {i: _view(self.inputs[i]) for i in self.bound_inputs}
        skipped = self.bound_inputs.union(i for i, _ in self.input_aliases)
        self._copied_inputs = tuple(i for i in range(len(self.inputs)) if i not in skipped)

    def verify_bound(self, index, value):
        if index in self.bound_views and (
            not isinstance(value, torch.Tensor) or _view(value) != self.bound_views[index]
        ):
            raise AddressChangedError(f"Draft bound input {index} changed, rebuild graph")

    def accepts(self, *inputs) -> bool:
        if len(inputs) != len(self.inputs) or not all(
            isinstance(src, torch.Tensor)
            and (src.shape, src.dtype, src.device) == (dst.shape, dst.dtype, dst.device)
            for src, dst in zip(inputs, self.inputs, strict=True)
        ):
            return False
        for i in self.bound_inputs:
            self.verify_bound(i, inputs[i])
        return all(
            inputs[i] is inputs[owner] or _view(inputs[i]) == _view(inputs[owner])
            for i, owner in self.input_aliases
        )

    def stage(self, *inputs):
        """Validate and copy local inputs before a potentially collective launch."""
        if not self.accepts(*inputs):
            raise ValueError("StaticSession replay input differs from the captured contract")
        for i in self._copied_inputs:
            copy_into(self.inputs[i], inputs[i], str(i), prefix="StaticSession")

    def replay(self, *inputs):
        self.stage(*inputs)
        return self.replay_staged()

    def replay_staged(self):
        self.runtime.run()
        return self.outputs

    def close(self) -> None:
        self.runtime.close()


def _record_profile_graph(runtime, capture_nodes, *, model_label: str, device_id: int, shape) -> None:
    if not isinstance(graph_id := getattr(runtime, "graph_id", None), int):
        return
    try:
        from sgl_npu_mega.integration.graph_registry import publish_graph_metadata

        publish_graph_metadata(
            getattr(runtime, "op_names", None) or capture_nodes,
            model_label=model_label, graph_id=graph_id, tp_rank=_current_rank(),
            device_id=int(device_id or 0), shape=shape,
        )
    except Exception:
        logger.debug("[sgl_npu_mega] failed to register profile graph metadata", exc_info=True)


def _order_sparse_mix(nodes):
    """Keep branches feeding a fused Finalize from straddling the all-AIV barrier."""
    def tensor_id(tensor):
        while getattr(tensor, "_base", None) is not None:
            tensor = tensor._base
        return id(tensor)

    producers = {}
    pending = set()
    edges = []
    for i, node in enumerate(nodes):
        if node.op_name == "mx_grouped_mlp" and node.attrs.get("sparse") == 1:
            pending.add(i)
        elif node.op_name.startswith("MoeFinalizeAllReduceMhcPost") and pending:
            # Read the provider IO contract through Blade's canonical view dependencies.
            _, routed, shared, _, inverse, _, h_res, h_post, *_ = node.graph_inputs
            mix, w2, init, post, post2 = (
                producers.get(tensor_id(t)) for t in (routed, shared, inverse, h_res, h_post)
            )
            if (mix not in pending or w2 is None or init is None or post is None or post != post2
                    or w2 >= mix or init >= mix or nodes[w2].op_name != "QuantBatchMatmulV3"
                    or nodes[post].op_name != "mhc_post_sinkhorn"
                    or nodes[init].op_name != "moe_init_routing_sparse"
                    or producers.get(tensor_id(nodes[mix].graph_inputs[-1])) != init):
                raise RuntimeError(f"Invalid sparse MIX branches at Finalize {i}")
            pending.remove(mix)
            edges.append((w2, mix))
            if post >= mix:
                raise RuntimeError(f"Late Post branch at sparse MIX {mix}")
            edges.append((post, mix))
        for output in node.outputs:
            producers[tensor_id(output)] = i
    if pending:
        raise RuntimeError(f"Missing fused Finalize for sparse MIX nodes {sorted(pending)}")
    for src, dst in edges:
        op = nodes[dst]
        if src not in op.control_predecessors:
            op.control_predecessors = (*op.control_predecessors, src)
    logger.info("[sgl_npu_mega] ordered %d sparse MIX nodes before static compilation", len(edges) // 2)


def _capture_recorded_graph(
    record, output_tensors, *, device_id, extra_native_ops,
    static_fusion, default_native_ops=None, num_experts: int = 288, profile_label=None, shape=None,
    order_sparse_mix=False,
):
    from bladert.graph.capture import UnsupportedNativeCapture

    from sgl_npu_mega.integration.policy import open_native_capture

    merged = {**(default_native_ops or {}), **(extra_native_ops or {})}
    captured_constants: list[torch.Tensor] = []
    token = _CAPTURED_CONSTANTS.set(captured_constants)
    try:
        with open_native_capture(extra_native_ops=merged or None) as capture:
            outputs = record(capture)
            retained = tuple(output_tensors(outputs))
            groups = capture.segments()
            if capture.rejected or len(groups) != 1 or not groups[0]:
                raise UnsupportedNativeCapture("Ascend MK requires one complete captured group")
            for output in retained:
                capture.retain_output(output)
    finally:
        _CAPTURED_CONSTANTS.reset(token)
    options = {"callback": None}
    if static_fusion:
        from bladert.graph.compile.scheduling import moe_callback_options

        has_gmm = any(n.op_name in ("GroupedMatmul", "GroupedMatmulSwigluQuantV2") or n.op_name.startswith("tiled_grouped_matmul") for n in groups[0])
        options.update(moe_callback_options(num_experts if has_gmm else 0))
    if order_sparse_mix:
        _order_sparse_mix(groups[0])
    runtime = capture.build(device_id=device_id, **options)
    if profile_label is not None:
        _record_profile_graph(runtime, groups[0], model_label=profile_label, device_id=device_id, shape=shape)
    return runtime, outputs, tuple(captured_constants)


def capture_static_session(
    forward, input_templates, *, extra_native_ops=None, default_native_ops=None, borrowed=(),
    bound_inputs=(), num_spec_steps=1, static_fusion: bool = False,
    num_experts: int = 288, profile_label: str = "DRAFT", input_aliases=(),
) -> StaticSession:
    """Capture private input slots and explicitly bound views."""
    bound_inputs = frozenset(bound_inputs)
    if any(not 0 <= i < len(input_templates) for i in bound_inputs):
        raise ValueError("invalid bound capture input indices")
    aliases = dict(input_aliases)
    inputs = []
    for i, tpl in enumerate(input_templates):
        if i in aliases:
            owner = aliases[i]
            if not 0 <= owner < i or i in bound_inputs or owner in bound_inputs or tpl is not input_templates[owner]:
                raise ValueError("invalid read-only capture input alias")
            inputs.append(inputs[owner])
        else:
            inputs.append(tpl if i in bound_inputs else torch.zeros_like(tpl, memory_format=torch.contiguous_format))
    inputs = tuple(inputs)
    runtime, outputs, extra_consts = _capture_recorded_graph(
        lambda capture: forward(capture, *inputs), iter,
        device_id=inputs[0].device.index, extra_native_ops=extra_native_ops, default_native_ops=default_native_ops,
        static_fusion=static_fusion, num_experts=num_experts, profile_label=profile_label,
        shape={"input_ids": list(inputs[0].shape), "batch_size": inputs[0].numel(), "num_spec_steps": num_spec_steps},
    )
    try:
        return StaticSession(inputs, outputs, runtime, bound_inputs, tuple(input_aliases), (*borrowed, *extra_consts))
    except Exception:
        runtime.close()
        raise


def capture_bound_verify(
    forward, inputs, *, required_writes, extra_native_ops=None, default_native_ops=None,
    refresh=None, num_experts: int = 288, profile_label: str = "TARGET", shape=None, order_sparse_mix=False,
):
    """Capture a whole-graph Target Verify/Decode unit bound to persistent runner slots."""
    from bladert.graph.compile.graph_unit import GraphUnit

    def output_tensors(output):
        for f in fields(output):
            for leaf in tree_leaves(getattr(output, f.name, None)):
                if isinstance(leaf, torch.Tensor):
                    yield leaf

    runtime, output, extra_consts = _capture_recorded_graph(
        forward,
        output_tensors, device_id=inputs[0].device.index,
        extra_native_ops=extra_native_ops, default_native_ops=default_native_ops,
        static_fusion=True, num_experts=num_experts, profile_label=profile_label, shape=shape,
        order_sparse_mix=order_sparse_mix,
    )
    try:
        copies = sum(n.op_name in ("aten::copy_", "aten::clone", "copy_", "clone") for n in runtime.nodes)
        logger.info(
            "[sgl_npu_mega] %s compiled source_nodes=%d compiled_nodes=%d expected_cache_writes=%d copy_or_clone_nodes=%d graph_id=%d",
            profile_label, len(runtime.nodes), len(runtime.op_names), len(required_writes), copies,
            runtime.graph_id,
        )
        bindings = tuple(_view(t) for t in inputs)

        def update(live_inputs):
            ok = len(live_inputs) == len(bindings) and all(_view(t) == b for t, b in zip(live_inputs, bindings, strict=True))
            if ok and refresh is not None:
                refresh(live_inputs)
            return ok

        unit = GraphUnit(replay=runtime.run, outputs=output, update=update, runtime=runtime)
        if extra_consts:
            unit._captured_constants = extra_consts
        return unit
    except Exception:
        runtime.close()
        raise


def _capture_draft_common(
    forward, inputs, *, borrowed, extra_native_ops, default_native_ops, num_experts,
    bound_inputs, num_spec_steps, input_aliases=(),
) -> StaticSession:
    return capture_static_session(
        forward, inputs, extra_native_ops=extra_native_ops, default_native_ops=default_native_ops,
        borrowed=borrowed, static_fusion=True, num_experts=num_experts,
        bound_inputs=bound_inputs, num_spec_steps=num_spec_steps, input_aliases=input_aliases,
    )


def capture_draft_suffix(
    embed, projection, decoder_step, select_token, tokens, hidden, write_slots, *,
    step_inputs, carried_indices, static_query_lengths, borrowed,
    extra_native_ops=None, default_native_ops=None, bind_seed=False, num_experts: int = 288,
) -> StaticSession:
    """Compile a multi-step fused Draft Suffix into a single ``StaticSession``."""
    from .glm53_flash_mtp import _draft_capture_context, run_draft_suffix

    steps = len(write_slots)

    def forward(capture, token_ids, previous_hidden, *active_inputs):
        metadata = iter(active_inputs[steps:-1])
        with _draft_capture_context(capture):
            return run_draft_suffix(
                embed, projection, decoder_step, select_token, token_ids, previous_hidden,
                active_inputs[:steps], zip(metadata, metadata, metadata, strict=True),
                active_inputs[-1], capture.retain_output,
            )

    inputs = (tokens, hidden, *write_slots, *chain.from_iterable(step_inputs), carried_indices)
    first_page = 2 + steps
    aliases = tuple((first_page + 3 * i, first_page) for i in range(1, steps)) if all(p is step_inputs[0][0] for p, _, _ in step_inputs) else ()
    bound = tuple(i for i in range(first_page + 1, len(inputs) - 1, 3) if inputs[i] is static_query_lengths)
    if bind_seed:
        bound = (0, 1, *bound, len(inputs) - 1)
    return _capture_draft_common(
        forward, inputs, borrowed=borrowed, extra_native_ops=extra_native_ops, default_native_ops=default_native_ops,
        num_experts=num_experts, bound_inputs=bound, num_spec_steps=steps + 1, input_aliases=aliases,
    )


def capture_draft_step(
    embed, projection, decoder_step, tokens, hidden, write_slots, *,
    step_input, carried_indices, static_query_lengths, borrowed,
    extra_native_ops=None, default_native_ops=None, num_experts: int = 288,
) -> StaticSession:
    """Compile one stepwise Draft decoder iteration (without lm_head) into a ``StaticSession``."""
    from .glm53_flash_mtp import _draft_capture_context

    def forward(capture, token_ids, previous_hidden, slots, pages, q_len, kv_len, carry):
        with _draft_capture_context(capture):
            hidden_out = decoder_step(projection(embed(token_ids), previous_hidden), slots, pages, q_len, kv_len, carry)
            capture.retain_output(hidden_out)
            return (hidden_out,)

    pages, q_len, kv_len = step_input
    return _capture_draft_common(
        forward, (tokens, hidden, write_slots, pages, q_len, kv_len, carried_indices),
        borrowed=borrowed, extra_native_ops=extra_native_ops, default_native_ops=default_native_ops,
        num_experts=num_experts, bound_inputs=(4,) if q_len is static_query_lengths else (), num_spec_steps=1,
    )


def flash_tp_device_group(tp_group):
    """Use ``dist.group.WORLD`` when TP spans all ranks so Blade native static tuning works unchanged."""
    import torch.distributed as dist

    if dist.is_initialized() and tp_group.world_size == dist.get_world_size():
        return dist.group.WORLD
    return tp_group.device_group


def tp_sum(value: torch.Tensor, *, group_name: str) -> torch.Tensor:
    """Functional TP Sum AllReduce compatible with Blade static graph capture."""
    return torch.ops._c10d_functional.wait_tensor(torch.ops._c10d_functional.all_reduce(value, "sum", group_name))


_VERIFIED_CTRL_GROUP: tuple[object, int] | None = None
_VERIFIED_CTRL_OWNERS: set[str] = set()
_VERIFIED_ROW_ALIGN_READY: bool = False
_VERIFIED_PRE4_READY: bool = False
_VERIFIED_P2P_VOCAB_AG_READY: bool = False


def verified_tp_control_group() -> tuple[object, int] | None:
    """Return the verified TP Gloo control group handle and world_size from preflight for reuse in capture voting and collective checks."""
    return _VERIFIED_CTRL_GROUP


def verified_row_align_ready() -> bool:
    """Return whether all TP ranks prewarmed row-aligned MhcPost for this shape."""
    return _VERIFIED_ROW_ALIGN_READY


def update_dsa_ctrl_tensor(
    ctrl: torch.Tensor | None,
    prev_val: tuple[int, ...] | None,
    val: tuple[int, ...],
    device,
) -> tuple[torch.Tensor, tuple[int, ...]]:
    """维护小型 int32 静态控制张量：仅对变化的元素在 NPU 上执行异步原址 ``fill_``，消除同步 H2D 拷贝。"""
    if ctrl is None or ctrl.device != device or ctrl.numel() != len(val):
        return torch.tensor(val, dtype=torch.int32, device=device), val
    if val != prev_val:
        if ctrl.device.type == "npu" and all(-0x80000000 <= int(v) <= 0x7FFFFFFF for v in val):
            for idx, v in enumerate(val):
                if prev_val is None or prev_val[idx] != v:
                    ctrl.narrow(0, idx, 1).fill_(int(v))
        else:
            ctrl.copy_(torch.tensor(val, dtype=torch.int32))
    return ctrl, val


def verified_pre4_ready() -> bool:
    """Return whether all TP ranks agreed that the Pre4-fused row-aligned P2P binary is prewarmed."""
    return _VERIFIED_PRE4_READY


def verified_p2p_vocab_ag_ready() -> bool:
    """返回所有 TP rank 是否一致完成 64-AIV 纯 P2P 词表 AllGather+FP32 二进制预热。"""
    return _VERIFIED_P2P_VOCAB_AG_READY


def clear_verified_tp_control_group(owner: str | None = None) -> None:
    """Release the cached preflight TP Gloo control group once all registered owners have cleaned up."""
    global _VERIFIED_CTRL_GROUP, _VERIFIED_ROW_ALIGN_READY, _VERIFIED_PRE4_READY, _VERIFIED_P2P_VOCAB_AG_READY
    if owner is None:
        _VERIFIED_CTRL_OWNERS.clear()
    else:
        _VERIFIED_CTRL_OWNERS.discard(owner)
    if owner == "Verify" or not _VERIFIED_CTRL_OWNERS:
        _VERIFIED_ROW_ALIGN_READY = False
        _VERIFIED_PRE4_READY = False
        _VERIFIED_P2P_VOCAB_AG_READY = False
    if not _VERIFIED_CTRL_OWNERS:
        _VERIFIED_CTRL_GROUP = None


def _vote_or_default(admit):
    if admit is not None:
        return admit
    from sgl_npu_mega.integration.routing import all_admit

    return all_admit


def _resolve_tp_ctrl(ctrl_group):
    """Resolve (cpu_group, world_size, gloo_ready), preferring the pinned Gloo control group handle from preflight."""
    import torch.distributed as dist

    if ctrl_group is not None:
        return ctrl_group[0], int(ctrl_group[1]), True
    from sglang.srt.runtime_context import get_parallel

    tp = get_parallel().tp_group
    world = int(getattr(tp, "world_size", 1))
    cpu = getattr(tp, "cpu_group", None)
    ready = world == 1 or (cpu is not None and dist.is_initialized() and dist.get_backend(cpu) == "gloo")
    return cpu, world, ready


def ctrl_admit(ctrl_group):
    """Return a voting function bound to the verified preflight Gloo control group, falling back to default all_admit when none is provided."""
    if ctrl_group is None:
        return _vote_or_default(None)
    cpu_group, world = ctrl_group[0], int(ctrl_group[1])

    def _vote(ok: bool) -> bool:
        import torch.distributed as dist

        if world <= 1 or not (dist.is_available() and dist.is_initialized()):
            return bool(ok)
        vote = torch.tensor(int(bool(ok)), dtype=torch.int32, device="cpu")
        dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=cpu_group)
        return bool(vote.item())

    return _vote


def _tp_hashes_match(tp, payload) -> bool:
    """Verify all TP ranks agree on an exact SHA-256 digest over ``tp.cpu_group``."""
    import torch.distributed as dist

    world_size = int(tp.world_size)
    if world_size <= 1:
        return True
    local = torch.tensor(list(sha256(repr(payload).encode("utf-8")).digest()), dtype=torch.uint8, device="cpu")
    peers = [torch.empty_like(local) for _ in range(world_size)]
    dist.all_gather(peers, local, group=tp.cpu_group)
    return all(torch.equal(p, local) for p in peers)


def agree_comm_sequence(sequence, *, ctrl_group=None) -> bool:
    """Verify the recorded collective sequence across TP ranks using the pinned preflight Gloo control group to avoid single-rank hangs from secondary context lookups."""
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_initialized() or dist.get_world_size() <= 1:
        return True
    resolved = ctrl_group if ctrl_group is not None else _VERIFIED_CTRL_GROUP
    try:
        cpu_group, world_size, gloo_ready = _resolve_tp_ctrl(resolved)
        if world_size > 1 and not gloo_ready:
            raise RuntimeError("TP Gloo control group is not initialized")
    except Exception as exc:
        raise RuntimeError("GLM-5.3-Flash TP communication agreement requires a verified Gloo control group") from exc
    return _tp_hashes_match(SimpleNamespace(cpu_group=cpu_group, world_size=world_size), tuple(sequence))


def _artifact_signature(art: Path) -> tuple[str, int]:
    """Compare collective payload names and sizes across TP ranks."""
    if not isinstance(art, Path):
        raise TypeError("Collective artifact must be a pathlib.Path")
    if not art.is_file():
        raise RuntimeError(f"Collective artifact file is missing: {art}")
    return art.name, art.stat().st_size


def _draft_top1_enabled(tp_size, rows, policy, device, dtype):
    return bool(
        tp_size == 8 and 1 <= rows <= 16 and any(policy[:2])
        and device.type == "npu" and dtype == torch.bfloat16
    )


def _prepare_draft_top1(tp, group, provider, draft_capture, rows, policy, template, all_admit):
    from sgl_npu_mega.operators.collectives import record_p2p_top1

    enabled = False
    if draft_capture is not None:
        draft_capture.p2p_top1 = None
        enabled = (
            _draft_top1_enabled(tp.world_size, rows, policy, template.device, template.dtype)
            and provider.world == 8 and provider.reference_group is group and template.device.index == provider.device
        )
    if not all_admit(enabled):
        return
    signature = fatal = None
    try:
        if (kernel := provider.prepare_p2p_top1(group, rows, template.device)) is not None:
            signature = (
                kernel.entry, _artifact_signature(kernel.artifact), sha256(kernel.artifact.read_bytes()).digest(),
                kernel.blocks, kernel.fixed_vector_lanes, kernel.sync_all, kernel.input_names, kernel.outputs,
            )
    except Exception as exc:
        if is_fatal_device_error(exc) or not isinstance(exc, (NotImplementedError, RuntimeError, OSError, ValueError)):
            logger.warning("[sgl_npu_mega] Draft P2P Top1 fatal error: %s", exc)
            fatal = exc
        else:
            logger.info("[sgl_npu_mega] Draft P2P Top1 preparation declined: %s", exc)
    if not all_admit(fatal is None):
        raise RuntimeError("GLM-5.3-Flash Draft P2P Top1 preparation failed on a TP rank") from fatal
    if all_admit(signature is not None) and _tp_hashes_match(tp, signature):
        draft_capture.p2p_top1 = partial(record_p2p_top1, group, provider, kernel)
        logger.info("[sgl_npu_mega] Draft P2P Top1 admitted rows=%d blocks=%d", rows, kernel.blocks)


def mhc_row_align_enabled(shape, world):
    """Support row-aligned OneShot+MhcPost(+Pre4) on TP8 for 4..8x4096."""
    return world == 8 and len(shape) == 2 and 4 <= int(shape[0]) <= 8 and int(shape[1]) == 4096


def prepare_collectives(
    head, template, hidden_shape, hidden_dtype, logits_dtype, *, role: str,
    extra_gather_shapes=(), include_gather: bool = True, p2p_policy=nullcontext,
    prepare_mhc_post: bool = False, draft_capture=None, decode_mode: bool = False,
) -> bool:
    """Prewarm and collectively admit AllReduce and optional vocab AllGather communicators across TP ranks."""
    import importlib
    import torch.distributed as dist
    from sglang.srt.runtime_context import get_parallel

    from sgl_npu_mega.integration.routing import all_admit

    global _VERIFIED_CTRL_GROUP, _VERIFIED_ROW_ALIGN_READY, _VERIFIED_PRE4_READY, _VERIFIED_P2P_VOCAB_AG_READY
    if role == "Verify":
        _VERIFIED_ROW_ALIGN_READY = _VERIFIED_PRE4_READY = _VERIFIED_P2P_VOCAB_AG_READY = False
    parallel = get_parallel()
    tp = parallel.tp_group
    if tp.world_size == 1:
        clear_verified_tp_control_group()
        return tp is parallel.attn_tp_group and head.tp_size == 1 and head.num_embeddings_per_partition > 0
    if not (dist.is_initialized() and dist.get_backend(tp.cpu_group) == "gloo"):
        return False
    declines = (NotImplementedError, RuntimeError, OSError, ValueError)

    @contextmanager
    def phase(name, expected=declines):
        fatal = None
        try:
            yield
        except expected as exc:
            if is_fatal_device_error(exc):
                fatal = exc
                logger.warning("[sgl_npu_mega] %s collective %s fatal device error: %s", role, name, exc)
            else:
                logger.info("[sgl_npu_mega] %s collective %s declined: %s", role, name, exc)
        except Exception as exc:
            fatal = exc
            logger.warning("[sgl_npu_mega] %s collective %s unexpected error: %s", role, name, exc)
        if not all_admit(fatal is None):
            raise RuntimeError(f"GLM-5.3-Flash {role} collective {name} failed on a TP rank") from fatal

    plan_spec = None
    with phase("preflight", (*declines, ImportError)):
        provider_mod = importlib.import_module("sgl_npu_mega.operators.collectives.provider")
        from sglang.srt.layers.moe.utils import post_experts_reduction_group, post_experts_sum_is_one_all_reduce
        from sgl_npu_mega.operators._device import _vector_core_count

        provider_type = provider_mod.NativeCollectives
        if (
            tp is parallel.attn_tp_group and post_experts_sum_is_one_all_reduce()
            and tp is post_experts_reduction_group() and tp.world_size == head.tp_size
            and head.num_embeddings_per_partition > 0
            and provider_type.supports_group(group := flash_tp_device_group(tp))
        ):
            gathers = ((((hidden_shape[0], head.num_embeddings_per_partition), logits_dtype),) if include_gather else ()) + tuple(extra_gather_shapes)
            reduce_samples = (template.new_empty(hidden_shape, dtype=hidden_dtype),)
            gather_samples = tuple(template.new_empty(s, dtype=d) for s, d in gathers)
            blocks = _vector_core_count(template.device.index) if template.device.type == "npu" else None
            with p2p_policy():
                policy = provider_mod.current_p2p_policy()
                # Flash pins both P2P channels at capture, including OneShot warmed without lane pinning.
                if any(policy) and (
                    blocks is None or provider_type.p2p_channel(
                        reduce_samples[0], blocks, tp.world_size, mhc_post=prepare_mhc_post,
                    )[0] is not None
                ):
                    from sgl_npu_mega.operators.collectives import supports_fixed_vector_lanes

                    if not supports_fixed_vector_lanes():
                        raise NotImplementedError("P2P fixed Vector lanes require a matching Blade runtime")
            align = role == "Verify" and not decode_mode and prepare_mhc_post and mhc_row_align_enabled(hidden_shape, tp.world_size)
            plan_spec = (
                policy, blocks, align,
                tuple((tuple(s.shape), str(s.dtype)) for s in reduce_samples),
                tuple((tuple(s.shape), str(s.dtype)) for s in gather_samples),
            )
    if not all_admit(plan_spec is not None) or not _tp_hashes_match(tp, plan_spec):
        return False
    ctrl_ok = False
    with phase("control_group_verify", (*declines, KeyError)):
        ctrl_ok = dist.get_backend(tp.cpu_group) == "gloo" and dist.get_process_group_ranks(tp.cpu_group) == dist.get_process_group_ranks(group)
    if not all_admit(ctrl_ok):
        return False

    _VERIFIED_CTRL_GROUP = (tp.cpu_group, int(tp.world_size))
    _VERIFIED_CTRL_OWNERS.add(role)
    bind_ctrl = getattr(provider_mod, "bind_control_group", None)
    with torch.no_grad(), p2p_policy(), (bind_ctrl(group, tp.cpu_group, verified=True) if callable(bind_ctrl) else nullcontext()):
        provider = None
        with phase("initialization"):
            provider = provider_type.create(group, agree=lambda state: _tp_hashes_match(tp, state))
        if not all_admit(provider is not None):
            return False
        signatures, row_align_ready, pre4_ready, vocab_ag_ready = [], False, False, False

        def _record_sig(prepared, tag: str) -> bool:
            signatures.append((prepared[1], _artifact_signature(prepared[0])) if prepared is not None else (tag, None))
            return prepared is not None

        if role == "Verify" and logits_dtype == torch.bfloat16 and callable(prewarm_vg := getattr(provider, "prewarm_p2p_vocab_allgather_fp32", None)):
            vocab_sample = None
            with phase("vocab_ag_sample"):
                vocab_sample = template.new_empty((hidden_shape[0], head.num_embeddings_per_partition), dtype=logits_dtype)
            local_vg = None
            if all_admit(vocab_sample is not None):
                with phase("vocab_ag_prewarm"):
                    local_vg = prewarm_vg(vocab_sample, group)
            # 全 TP 投票决议 P2P vocab_ag_fp32 是否就绪，避免单卡失败导致后续 prepare_all_gather 通信序列错位死锁。
            vocab_ag_ready = all_admit(local_vg is not None)
            _record_sig(local_vg if vocab_ag_ready else None, "vocab_ag_fp32")
            if not vocab_ag_ready and not include_gather and not decode_mode and vocab_sample is not None:
                gather_samples = (vocab_sample, *gather_samples)
        for method, samples in (("prepare_all_reduce", reduce_samples), ("prepare_all_gather", gather_samples)):
            for sample in samples:
                ready = False
                with phase("preparation"):
                    if method == "prepare_all_reduce" and prepare_mhc_post:
                        kernel = provider.prepare_all_reduce(sample, group, prepare_mhc_post=not align)
                        if not align and callable(prep_mhc_post := getattr(provider, "prepare_mhc_post", None)):
                            _record_sig(prep_mhc_post(sample), "mhc_post")
                            if role == "Verify" and not decode_mode:
                                _record_sig(prep_mhc_post(sample, fuse_moe=True), "mhc_post_moe")
                        if align and blocks == 64 and provider.p2p_channel(sample, blocks, tp.world_size) == ("oneshot", 64):
                            if not _record_sig(provider.prepare_mhc_row_align(sample), "oneshot_row"):
                                raise NotImplementedError("Row-aligned reduction kernel prewarm failed")
                            row_align_ready = True
                            _record_sig(provider.prepare_mhc_row_align(sample, fuse_moe=True), "oneshot_row_moe")
                            pre4_ready = all(
                                _record_sig(
                                    provider.prepare_mhc_row_align(sample, fuse_pre4=True, fuse_moe=tm, sinkhorn_tail=mode),
                                    f"oneshot_row_pre4{'_moe' if tm else ''}_{mode}",
                                )
                                for tm, mode in ((False, "rms"), (True, "rms"), (False, "smx"), (True, "smx"), (False, "dmx"))
                            )
                    else:
                        kernel = getattr(provider, method)(sample, group)
                        if (
                            method == "prepare_all_reduce" and role == "Draft" and tp.world_size == 8 and blocks == 64
                            and sample.ndim == 2 and 1 <= int(sample.shape[0]) <= 16 and int(sample.shape[1]) == 4096
                            and provider.p2p_channel(sample, blocks, tp.world_size)[0] in ("oneshot", "twoshot")
                            and callable(prep_add_rms := getattr(provider, "prepare_add_rms", None))
                        ):
                            for tm, mode in ((False, "dmx"), (True, "smx")):
                                _record_sig(prep_add_rms(sample, group=group, fuse_moe=tm, tail_mode=mode), f"oneshot_{'moe_' if tm else ''}add_rms_{mode}")
                    if kernel is None:
                        raise NotImplementedError(f"{method} declined the sample")
                    signatures.append((
                        getattr(kernel, "entry", None), _artifact_signature(kernel.artifact),
                        getattr(kernel, "blocks", None), bool(getattr(kernel, "sync_all", False)),
                        bool(getattr(kernel, "fixed_vector_lanes", False)),
                        tuple((shape, str(dtype)) for _, shape, dtype in getattr(kernel, "outputs", ())),
                    ))
                    ready = True
                if not all_admit(ready):
                    return False
        if signatures and not _tp_hashes_match(tp, signatures):
            return False
        if role == "Verify":
            _VERIFIED_ROW_ALIGN_READY, _VERIFIED_PRE4_READY, _VERIFIED_P2P_VOCAB_AG_READY = (
                row_align_ready, pre4_ready, vocab_ag_ready,
            )
        if role == "Draft" and tp.world_size == 8 and not include_gather:
            _prepare_draft_top1(tp, group, provider, draft_capture, hidden_shape[0], policy, template, all_admit)
    return True


def prepare_verify_collectives(
    model, input_ids, *, include_gather: bool = True, p2p_policy=nullcontext, decode_mode: bool = False,
) -> bool:
    """Prewarm hidden AllReduce and optional vocab AllGather communicators for Target Verify/Decode."""
    head, logits, rows = model.lm_head, model.logits_processor, input_ids.numel()
    logits_dtype = torch.float32 if logits.use_fp32_lm_head else head.weight.dtype
    return prepare_collectives(
        head, input_ids, (rows, head.weight.shape[-1]), torch.bfloat16, logits_dtype,
        role="Verify", include_gather=include_gather, p2p_policy=p2p_policy,
        prepare_mhc_post=True, decode_mode=decode_mode,
    )


def vote_local_check(vote, check_fn, *, phase: str) -> bool:
    """Two-stage unanimous vote: propagate local exceptions across ranks via capture_phase, then agree on the eligibility check result."""
    with capture_phase(vote, phase):
        ok = bool(check_fn())
    return bool(vote(ok))


@contextmanager
def capture_phase(vote, phase):
    """Finish local work on every rank before entering the next collective."""
    error = None
    try:
        yield
    except Exception as exc:
        error = exc
    agreed = vote(error is None)
    if error is not None:
        raise error
    if not agreed:
        raise RuntimeError(f"GLM-5.3-Flash {phase} failed on a TP rank")


@contextmanager
def borrow_capture_rows(pool, rows, synchronize, *, admit=None):
    """Reserve request rows for DSA or KPool until queued capture work finishes."""
    vote = _vote_or_default(admit)
    indices = None
    try:
        with capture_phase(vote, "capture request allocation"):
            if callable(getattr(pool, "alloc_rows", None)) and callable(getattr(pool, "free_rows", None)):
                indices = pool.alloc_rows(rows)
        yield indices if vote(indices is not None) else None
    finally:
        if indices is not None:
            synchronize()
            pool.free_rows(indices)


def _static_tuning_config(enabled: bool | Callable[[], bool], vote, *, read_count: bool = False):
    config_error = None
    requested, count = False, 0
    try:
        requested = bool(enabled() if callable(enabled) else enabled)
        if read_count:
            count = session_warmup_count()
    except Exception as exc:
        config_error = exc
    if not vote(config_error is None):
        raise ValueError("GLM-5.3-Flash invalid static tuning configuration on a TP rank") from config_error
    return (requested, count) if read_count else requested


def run_static_tuning(
    shape_key, runtime, *, enabled: bool | Callable[[], bool] = True, post_warmup_hook=None, tag: str = "", admit=None,
    stage=nullcontext, ctrl_group=None, on_stage_failed: Callable[[], None] | None = None,
) -> bool:
    """Return True only for static tuning. Report rejected staging separately from ordinary warmup."""
    import torch.distributed as dist

    vote = ctrl_admit(ctrl_group) if admit is None else admit
    cpu_group, world_size, gloo_ready = _resolve_tp_ctrl(ctrl_group)
    if not vote(bool(getattr(runtime, "_static_scheduling", True))):
        return False
    requested, count = _static_tuning_config(enabled, vote, read_count=True)
    warmup_static = getattr(runtime, "warmup_static", None)
    has_warmup_static = callable(warmup_static)
    node_count = len(getattr(runtime, "nodes", ())) if isinstance(getattr(runtime, "nodes", None), (list, tuple)) else None
    gloo_group_ready = world_size > 1 and dist.is_initialized() and world_size == dist.get_world_size() and gloo_ready
    if gloo_group_ready and not _tp_hashes_match(
        SimpleNamespace(cpu_group=cpu_group, world_size=world_size),
        (shape_key, node_count, count, has_warmup_static),
    ):
        raise RuntimeError(
            f"GLM-5.3-Flash{f' {tag}' if tag else ''} static tuning bucket, node_count, or warmup mismatch across TP ranks for {shape_key}"
        )
    run_warmup_static = vote(has_warmup_static)

    def _run_staged(body, phase_name: str, *, result: bool) -> bool:
        with capture_phase(vote, f"{phase_name} staging"), stage() as staged:
            if not vote(staged is not False):
                if on_stage_failed is not None:
                    on_stage_failed()
                return False
            body()
        if post_warmup_hook is not None:
            _call_in_phase(vote, "post-warmup hook", post_warmup_hook)
        return result

    if not vote(count > 0):
        if run_warmup_static:
            return _run_staged(lambda: _call_in_phase(vote, "static warmup", warmup_static), "static warmup", result=False)
        if post_warmup_hook is not None:
            _call_in_phase(vote, "post-warmup hook", post_warmup_hook)
        return False
    tune = getattr(runtime, "run_with_static_tuning", None) if requested else None
    if not vote(callable(tune) and (world_size == 1 or gloo_group_ready)):
        def _fallback():
            if run_warmup_static:
                _call_in_phase(vote, "static warmup", warmup_static)
            for _ in range(count):
                _call_in_phase(vote, "Session warmup", runtime.run)

        return _run_staged(_fallback, "fallback warmup", result=False)

    def _tune():
        _call_in_phase(vote, "static tuning", tune)
        for _ in range(1, count):
            _call_in_phase(vote, "Session warmup", runtime.run)

    return _run_staged(_tune, "static tuning", result=True)


def _call_in_phase(vote, phase_name: str, fn) -> None:
    with capture_phase(vote, phase_name):
        fn()


def write_json_binding(npu_binding, report: dict[str, object], *, suffix: str = "", shape_key=None) -> None:
    """Write a model-defined JSON binding summary under ``MK_AUDIT_DIR``."""
    if not getattr(npu_binding, "audit", None):
        return
    try:
        if shape_key is not None:
            raw = repr(shape_key)
            # A digest distinguishes keys that collide after sanitizing or truncating.
            safe = re.sub(r"[^A-Za-z0-9_-]+", "_", raw).strip("_")[:64] or "shape"
            suffix += f"-{safe}-{sha256(raw.encode('utf-8')).hexdigest()[:16]}"
        audit_dir = Path(npu_binding.audit) / f"tp{_current_rank()}"
        audit_dir.mkdir(exist_ok=True, parents=True)
        path = audit_dir / f"bind-{npu_binding.role}{suffix}.json"
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    except Exception:
        logger.exception("[sgl_npu_mega] audit write_json_binding failed")
