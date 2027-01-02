"""SDK-backed A5 collective operators (AllReduce, AllGather, WaitTensor)."""

import torch

from bladert.graph.capture.node import OpNode
from bladert.graph.capture.registry import UnsupportedNativeCapture
from bladert.graph.compile.native_child import native_kernel_bundle

from ..native._helpers import register
from .provider import CollectiveKernel, NativeCollectives

_ALL_REDUCE = "_c10d_functional::all_reduce"
_ALL_GATHER = "_c10d_functional::all_gather_into_tensor"
_WAIT = "_c10d_functional::wait_tensor"


def supports_fixed_vector_lanes():
    """Probe Blade's bundle contract without compiling a kernel or exporting IPC memory."""
    try:
        from bladert.graph.capture.kernel import KernelBundle
    except ImportError:
        return False
    return hasattr(KernelBundle, "native_fixed_vector_lanes")


def _bind_args(function, args, kwargs):
    values = {arg.name: value for arg, value in zip(function._schema.arguments, args)}
    values.update(kwargs)
    return values[function._schema.arguments[0].name], values


def _resolve_provider(tensor, group_name):
    import torch.distributed as dist

    if tensor.device.type != "npu":
        return None, None
    if not dist.is_initialized():
        raise UnsupportedNativeCapture("A5 collective capture requires distributed initialization")
    from torch.distributed.distributed_c10d import _resolve_process_group

    group = _resolve_process_group(group_name)
    provider = NativeCollectives.create(group)
    if provider is None:
        raise UnsupportedNativeCapture("A5 collective capture requires an SDK HCCL provider")
    return group, provider


def _emit_collective_node(capture, label: str, device, group, provider, kernel: CollectiveKernel, *, return_all: bool = False):
    outputs = [torch.empty(shape, dtype=dtype, device=device) for _, shape, dtype in kernel.outputs]
    plan = {
        "version": 1,
        "inputs": kernel.input_names,
        "repeat": kernel.blocks,
        "outputs": [
            dict(name=name, dtype=str(dtype).removeprefix("torch."), shape=shape, sizes=shape)
            for name, shape, dtype in kernel.outputs
        ],
    }
    bundle = native_kernel_bundle(kernel.artifact, {
        "abi": 4,
        "tile_plan": plan,
        "kernel": dict(
            name=kernel.entry,
            kernel_type="vector",
            blocks=kernel.blocks,
            workspace_sizes=kernel.workspace,
            native_resources=kernel.resources,
            sync_all=kernel.sync_all,
            **({"fixed_vector_lanes": True} if kernel.fixed_vector_lanes else {}),
        ),
    })
    if kernel.fixed_vector_lanes and not getattr(bundle, "native_fixed_vector_lanes", False):
        raise UnsupportedNativeCapture("P2P fixed Vector lanes require a matching Blade runtime")
    node = OpNode.from_capture(label, kernel.inputs, outputs, bundle)
    capture.record_collective(node, group, kernel.domain, provider, kernel.service)
    return tuple(outputs) if return_all else outputs[0]


class _CollectiveOp:
    """Declarative wrapper connecting a Torch collective overload to a NativeCollectives prepare method."""

    def __init__(self, label: str, prepare_method: str, validate=None):
        self._label = label
        self._prepare_method = prepare_method
        self._validate = validate

    def capture_torch(self, capture, function, args, kwargs):
        tensor, values = _bind_args(function, args, kwargs)
        group, provider = _resolve_provider(tensor, values["group_name"])
        if provider is None:
            return NotImplemented
        if self._validate is not None:
            self._validate(tensor, group, values)
        try:
            kernel = getattr(provider, self._prepare_method)(tensor, group)
        except NotImplementedError as exc:
            raise UnsupportedNativeCapture(str(exc)) from exc
        return _emit_collective_node(capture, self._label, tensor.device, group, provider, kernel)


class _CollectiveWaitOp:
    """Pass through the tensor already produced by a captured collective node."""

    def capture_torch(self, capture, function, args, kwargs):
        tensor, _ = _bind_args(function, args, kwargs)
        return tensor if capture.is_collective_result(tensor) else NotImplemented


def collective_op(label: str, prepare_method: str, *, validate=None) -> _CollectiveOp:
    """Build a collective capture op backed by ``NativeCollectives.<prepare_method>``."""
    return _CollectiveOp(label, prepare_method, validate=validate)


def collective_wait() -> _CollectiveWaitOp:
    """Build a wait_tensor passthrough op for captured collectives."""
    return _CollectiveWaitOp()


def _check_all_reduce(_tensor, _group, values):
    if values["reduce_op"] != "sum":
        raise UnsupportedNativeCapture("Native AllReduce supports sum")


def _check_all_gather(tensor, group, values):
    import torch.distributed as dist

    if values["group_size"] != dist.get_world_size(group) or tensor.ndim == 0:
        raise UnsupportedNativeCapture("Native AllGather requires a matching group and a non-scalar tensor")


def record_p2p_top1(group, provider, kernel, capture, scores, ids):
    """Record a group-agreed single-core P2P top-1 selection op; ranks must not diverge to another collective path."""
    device = kernel.inputs[0].device
    shape = kernel.outputs[0][1]
    if (capture is None or scores.shape != shape or ids.shape != shape
            or scores.dtype != torch.bfloat16 or ids.dtype != torch.int64
            or scores.device != device or ids.device != device
            or not scores.is_contiguous() or not ids.is_contiguous()):
        raise UnsupportedNativeCapture("Draft P2P Top1 input contract changed")
    bound = kernel._replace(inputs=[kernel.inputs[0], scores, ids])
    return _emit_collective_node(capture, "P2PTop1AllGatherSelect", device, group, provider, bound)


def try_record_all_reduce_mhc_post(
    capture, source, residual, h_res, h_post, group_name: str, *, row_align=False, next_phi=None,
    moe_finalize=None, sinkhorn_tail=None,
):
    """在当前 P2P 通道支持时录制融合的（可选 MoE Finalize +）P2P AllReduce + MhcPost（+ Pre4 + Sinkhorn 尾融合）算子，否则返回 None。"""
    if capture is None or group_name is None or source.device.type != "npu":
        return None
    try:
        group, provider = _resolve_provider(source, group_name)
        if provider is None:
            return None
        kernel = provider.prepare_all_reduce_mhc_post(
            source, residual, h_res, h_post, group, row_align=row_align, next_phi=next_phi,
            moe_finalize=moe_finalize, sinkhorn_tail=sinkhorn_tail,
        )
        multi = len(kernel.outputs) > 1
        prefix = "MoeFinalize" if moe_finalize is not None else ""
        suffix = f"Sinkhorn{sinkhorn_tail[0].capitalize()}" if sinkhorn_tail is not None else ""
        label = f"{prefix}AllReduceMhcPostPre4{suffix}" if multi else f"{prefix}AllReduceMhcPost"
        return _emit_collective_node(capture, label, source.device, group, provider, kernel, return_all=multi)
    except (NotImplementedError, UnsupportedNativeCapture):
        return None


def try_record_all_reduce_add_rms(
    capture, source, residual, gamma, eps: float, group_name: str, *, moe_finalize=None, tail_mode: str = "rms",
):
    """在当前 OneShot P2P 通道支持时录制融合 AllReduce + Residual Add + RMSNorm (+ MXFP8 / MoE Finalize) 算子，否则返回 None。"""
    if capture is None or group_name is None or source.device.type != "npu":
        return None
    try:
        group, provider = _resolve_provider(source, group_name)
        if provider is None:
            return None
        kernel = provider.prepare_all_reduce_add_rms(
            source, residual, gamma, eps, group, moe_finalize=moe_finalize, tail_mode=tail_mode,
        )
        multi = len(kernel.outputs) > 1
        prefix = "MoeFinalize" if moe_finalize is not None else ""
        suffix = {"rms": "", "smx": "Smx", "dmx": "Dmx"}[tail_mode]
        label = f"{prefix}AllReduceAddRms{suffix}"
        return _emit_collective_node(capture, label, source.device, group, provider, kernel, return_all=multi)
    except (NotImplementedError, UnsupportedNativeCapture):
        return None


def try_record_p2p_vocab_allgather_fp32(capture, local_logits, group_name: str):
    """在当前 OneShot P2P 通道支持时录制 64-AIV 纯 P2P 词表 AllGather + 转置 + FP32 融合核，否则返回 None。"""
    if capture is None or group_name is None or local_logits.device.type != "npu":
        return None
    try:
        group, provider = _resolve_provider(local_logits, group_name)
        if provider is None:
            return None
        kernel = provider.prepare_p2p_vocab_allgather_fp32(local_logits, group)
        return _emit_collective_node(capture, "P2PVocabAllGatherFp32", local_logits.device, group, provider, kernel)
    except (NotImplementedError, UnsupportedNativeCapture):
        return None


HcclAllReduce = register(
    _ALL_REDUCE,
    collective_op("HcclAllReduce", "prepare_all_reduce", validate=_check_all_reduce),
)
HcclAllGather = register(
    _ALL_GATHER,
    collective_op("HcclAllGather", "prepare_all_gather", validate=_check_all_gather),
)
HcclWaitTensor = register(_WAIT, collective_wait())
