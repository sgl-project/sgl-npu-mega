# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# BladeRT is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Share the A5 SDK communication domains across Blade graph sessions."""

from __future__ import annotations

import ctypes
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from bladert.graph.compile.cache_paths import CACHE_ROOT

import logging
import math
from pathlib import Path
import struct
import sys
from threading import RLock
from typing import NamedTuple
import weakref

import torch
import torch.distributed as dist
try:
    import torch_npu
except ImportError:
    torch_npu = None

from .._device import _vector_core_count, is_fatal_device_error, is_valid_fp32_eps
from .build import (
    build_p2p_add_rms, build_p2p_mhc_post, build_p2p_top1,
    build_p2p_twoshot, build_p2p_twoshot_mhc_post, build_p2p_vocab_allgather_fp32, build_sdk_hccl,
)
from bladert.graph.compile.native_resources import child_vector_resources
from bladert.graph.compile.tiled_arguments import tensor_layout
from bladert.graph.ops.tiled import _toolkit

logger = logging.getLogger(__name__)
_LOCK = RLock()
_FAILED_SERVICES = []


# Config values and the SDK query enum are different namespaces.
_AIV_EXPANSION = 3
_CCU_SCHED_EXPANSION = 6
_AIV_QUERY_MODE = 1
_AIV_REDUCTIONS = {
    b'AivAllReduceSoleMeshOneShot': 'oneshot',
    b'AivAllReduceSoleMeshTwoShot': 'twoshot',
}
_MIB = 1024 * 1024
_MAX_TRANSFER_BYTES = 256 * _MIB
_CCU_BUFFER_TIERS_MIB = (32, 64, 128, 200, 256)
# Each ping-pong slot spans 2 MiB and flags stride 64 cores. Check per-core UB separately.
_P2P_MAX_BYTES = 1280 * 1024
_P2P_MAX_UB_BYTES = 248 * 1024
_P2P_BUFFER_BYTES = 6 * _MIB
_P2P_MAX_BLOCKS = 64
# Disjoint P2P Direct-Push TwoShot channel: 9 MiB symmetric buffer with static 32 KiB/core slots
# supporting up to min(2 MiB, blocks * 32 KiB) BF16 payloads across up to 64 active AIV cores and 8 ranks.
_P2P_TWOSHOT_MAX_CORE_BYTES = 32 * 1024
_P2P_TWOSHOT_MAX_BYTES = 2 * _MIB
_P2P_TWOSHOT_BUFFER_BYTES = 9 * _MIB
_P2P_TWOSHOT_MAX_BLOCKS = 64
_PROVIDERS = weakref.WeakKeyDictionary()
_REUSE_ONLY = ContextVar('native_collectives_reuse_only', default=False)
_P2P_FIXED_LANES = ContextVar('native_p2p_fixed_lanes', default=False)
_P2P_MAX_BYTES_OVERRIDE = ContextVar('native_p2p_max_bytes', default=None)
_P2P_TWOSHOT_MAX_BYTES_OVERRIDE = ContextVar('native_p2p_twoshot_max_bytes', default=0)
_CONTROL_GROUP_BINDING = ContextVar('native_collectives_control_group', default=None)


@contextmanager
def _with_context_vars(*pairs):
    tokens = [(var, var.set(val)) for var, val in pairs]
    try:
        yield
    finally:
        for var, tok in reversed(tokens):
            var.reset(tok)


def bind_control_group(device_group, cpu_group, *, verified: bool = False):
    """Bind a device ProcessGroup to its matching CPU Gloo control group in this context (supports non-WORLD TP subgroups).

    When ``verified=True``, the caller has already verified matching rank membership and order via
    cross-rank Gloo voting, so resolution returns ``cpu_group`` directly and never silently falls
    back to the device group.
    """
    return _with_context_vars((_CONTROL_GROUP_BINDING, (device_group, cpu_group, bool(verified))))


def current_p2p_policy():
    """Return the active context's P2P OneShot/TwoShot policy snapshot for TP preflight agreement."""
    return (
        _P2P_MAX_BYTES_OVERRIDE.get(),
        _P2P_TWOSHOT_MAX_BYTES_OVERRIDE.get(),
        _P2P_FIXED_LANES.get(),
    )


def override_p2p_max_bytes(max_bytes, *, p2p_twoshot_max_bytes=0):
    """Temporarily override BF16 P2P OneShot and optional TwoShot payload ceilings."""
    return _with_context_vars(
        (_P2P_MAX_BYTES_OVERRIDE, max_bytes),
        (_P2P_TWOSHOT_MAX_BYTES_OVERRIDE, int(p2p_twoshot_max_bytes)),
    )


def use_prepared_collectives(*, p2p_fixed_lanes=False, p2p_max_bytes=None, p2p_twoshot_max_bytes=None):
    """Disallow communicator initialization inside a rank-local capture."""
    pairs = [(_P2P_FIXED_LANES, p2p_fixed_lanes)]
    if p2p_max_bytes is not None:
        pairs.append((_P2P_MAX_BYTES_OVERRIDE, p2p_max_bytes))
    if p2p_twoshot_max_bytes is not None:
        pairs.append((_P2P_TWOSHOT_MAX_BYTES_OVERRIDE, int(p2p_twoshot_max_bytes)))
    pairs.append((_REUSE_ONLY, True))
    return _with_context_vars(*pairs)


def _select_ccu_buffer_mib(transfer_bytes: int) -> int:
    for tier_mib in _CCU_BUFFER_TIERS_MIB:
        if transfer_bytes <= tier_mib * _MIB:
            return tier_mib
    raise NotImplementedError('Unsupported tensor for SDK AllGather')


class CollectiveKernel(NamedTuple):
    """Compiled SDK collective kernel descriptor ready for Blade OpNode capture."""

    entry: str
    artifact: Path
    blocks: int
    resources: object
    domain: object
    inputs: list
    input_names: list[str]
    outputs: list[tuple[str, tuple[int, ...], torch.dtype]]
    workspace: tuple[int, ...] = ()
    sync_all: bool = False
    service: object = None
    fixed_vector_lanes: bool = False


class _ServiceOwner:
    def __init__(self, library, group, comm, tiling, device):
        self.library, self.group, self.device = library, group, device
        self.state = ctypes.c_void_p()
        result = library.mk_sdk_service_create(comm, tiling, len(tiling), ctypes.byref(self.state))
        if result:
            raise RuntimeError(f'SDK communication service creation failed: {result}')

    @property
    def callbacks(self):
        functions = (self.library.mk_sdk_service_begin, self.library.mk_sdk_service_end,
                     self.library.mk_sdk_service_fail)
        return (self.state.value, *(ctypes.cast(fn, ctypes.c_void_p).value for fn in functions))

    def __del__(self):
        if sys.is_finalizing():
            return
        state = getattr(self, 'state', None)
        if state and state.value:
            self.state = ctypes.c_void_p()
            try:
                with torch.npu.device(self.device):
                    result = self.library.mk_sdk_service_destroy(state)
                    if result:
                        _FAILED_SERVICES.append(self)
                        logger.error('SDK service retained after failed close (%s); worker must exit', result)
            except Exception:
                _FAILED_SERVICES.append(self)
                logger.exception('Releasing SDK communication service')


def _hccl_comm_handle(group, device) -> int:
    """Return the integer HCCL communicator handle for ``device``."""
    if isinstance(device, int):
        npu_dev, dev_idx = torch.device('npu', device), device
    else:
        npu_dev = device
        dev_idx = getattr(device, 'index', None)
        if dev_idx is None:
            dev_idx = torch.npu.current_device()
    comm = group._get_backend(npu_dev).get_hccl_comm(dev_idx)
    if not isinstance(comm, int) or isinstance(comm, bool):
        raise NotImplementedError(
            f'ProcessGroupHCCL.get_hccl_comm({dev_idx}) returned {type(comm).__name__}, expected int'
        )
    return comm


def _agree_across_ranks(group, local_error: str | None) -> list[str | None]:
    """Exchange per-rank setup errors so one failing rank never hangs peers."""
    if not dist.is_initialized() or not isinstance(group, dist.ProcessGroup):
        return [local_error]
    ctrl = _control_group(group)
    world = dist.get_world_size(ctrl)
    if world <= 1:
        return [local_error]
    outcomes = [None] * world
    dist.all_gather_object(outcomes, local_error, group=ctrl)
    return outcomes


def _aiv_setup_error(exc: Exception) -> str:
    # Classify before serialization so wrapped device errors survive the TP vote.
    severity = 'fatal' if is_fatal_device_error(exc) else 'unsupported'
    return f'{severity}: {type(exc).__name__}: {exc}'


class _Domain:
    def __init__(self, library, artifact, group, dtype, device, buffer_mib=32):
        self.group, self.dtype, self.device, self.buffer_mib = group, dtype, device, buffer_mib
        comm = _hccl_comm_handle(group, device)
        tiling = ctypes.create_string_buffer(library.mk_sdk_hccl_tiling_bytes())
        context, stage = ctypes.c_void_p(), ctypes.c_int()
        stream = torch_npu._C._npu_getCurrentRawStream(device)
        result = library.mk_sdk_hccl_prepare_tiling(comm, stream, dtype == torch.bfloat16,
            tiling, len(tiling), ctypes.byref(context), ctypes.byref(stage))
        if result or not context.value:
            raise RuntimeError(f'SDK communication context failed: stage={stage.value}, error={result}')
        self.owner = _ServiceOwner(library, group, comm, tiling, device)
        self.context = torch.tensor([context.value], dtype=torch.int64, device=f'npu:{device}')
        self.tiling = torch.tensor(list(tiling.raw), dtype=torch.uint8, device=self.context.device)
        self.identity = context.value
        name = str(dtype).removeprefix('torch.')
        entry = f'mk_sdk_allgather_{name}'
        self.artifact = artifact
        self.entry = entry
        self.facts = child_vector_resources(artifact, entry, 0)
        self.counts = {}


def _library(path):
    library = ctypes.CDLL(str(path))
    library.mk_sdk_hccl_tiling_bytes.restype = ctypes.c_size_t
    library.mk_sdk_hccl_query_mode.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
    library.mk_sdk_hccl_prepare_tiling.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_bool,
        ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int)]
    library.mk_sdk_service_create.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                                            ctypes.POINTER(ctypes.c_void_p)]
    library.mk_sdk_service_destroy.argtypes = [ctypes.c_void_p]
    library.mk_sdk_service_destroy.restype = ctypes.c_int
    library.mk_sdk_prepare_allreduce.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_bool,
        ctypes.c_uint32, ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint64)]
    library.aclrtMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    library.aclrtFree.argtypes = [ctypes.c_void_p]
    library.mk_p2p_get_bare_tgid.argtypes = [ctypes.POINTER(ctypes.c_int32)]
    library.mk_p2p_malloc.argtypes = [ctypes.c_uint64, ctypes.POINTER(ctypes.c_void_p)]
    library.mk_p2p_free.argtypes = [ctypes.c_void_p]
    library.mk_p2p_memset.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int32]
    library.mk_p2p_export.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_char_p, ctypes.c_uint64]
    library.mk_p2p_set_import_pids.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_uint64]
    library.mk_p2p_enable_peer.argtypes = [ctypes.c_int32]
    library.mk_p2p_import.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
    library.mk_p2p_close.argtypes = [ctypes.c_char_p]
    for phase in ('begin', 'end', 'fail'):
        getattr(library, 'mk_sdk_service_' + phase).argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    return library


def _same_rank_gloo(cpu, group) -> bool:
    if cpu is None:
        return False
    try:
        return (
            dist.get_backend(cpu) == "gloo"
            and dist.get_process_group_ranks(cpu) == dist.get_process_group_ranks(group)
        )
    except (AttributeError, RuntimeError, ValueError):
        return False


def _resolve_control_group(group):
    """Resolve ``(control_group, is_gloo)``; verified bindings return ``(cpu, True)`` directly without re-checking backend or falling back to the device group."""
    bound = _CONTROL_GROUP_BINDING.get()
    if bound is not None and bound[0] is group:
        cpu, verified = bound[1], bound[2]
        if verified:
            if cpu is None:
                raise RuntimeError("Verified Gloo control group binding is missing cpu_group")
            return cpu, True
        if _same_rank_gloo(cpu, group):
            return cpu, True
        # Never fall back silently to the device group if an explicit binding fails,
        # otherwise ranks can split between Gloo and HCCL and deadlock.
        raise RuntimeError("Bound Gloo control group does not match device group")
    try:
        from sglang.srt.runtime_context import get_parallel
        cpu = get_parallel().tp_group.cpu_group
    except (ImportError, AttributeError, RuntimeError):
        return group, False
    if _same_rank_gloo(cpu, group):
        return cpu, True
    return group, False


def _control_group(group):
    """Reuse the host TP control plane only for exactly the same rank order (including TP subgroups)."""
    return _resolve_control_group(group)[0]


def _gloo_control_group(group):
    """Return a confirmed CPU Gloo control group, or None if unavailable."""
    ctrl, is_gloo = _resolve_control_group(group)
    if ctrl is None:
        return None
    if not is_gloo:
        try:
            is_gloo = dist.get_backend(ctrl) == 'gloo'
        except (AttributeError, RuntimeError, TypeError, ValueError):
            is_gloo = False
    return ctrl if is_gloo else None


def _is_nd_tensor(tensor, *, device, dtype, numel=None, shape=None) -> bool:
    return (
        isinstance(tensor, torch.Tensor)
        and tensor.device == device
        and tensor.dtype == dtype
        and tensor.is_contiguous()
        and (numel is None or tensor.numel() == numel)
        and (shape is None or tuple(tensor.shape) == shape)
        and tensor_layout(tensor) == 'ND'
    )


def _p2p_spec(fn_name: str, entry: str, **kwargs):
    return (lambda _n=fn_name, _kw=kwargs: globals()[_n](CACHE_ROOT, _toolkit(), **_kw), entry)


_MHC_POST_SPECS = {
    'oneshot_row': _p2p_spec('build_p2p_mhc_post', 'mk_p2p_allreduce_mhc_row_bfloat16', row_align=True),
    'oneshot': _p2p_spec('build_p2p_mhc_post', 'mk_p2p_allreduce_mhc_post_bfloat16'),
    'twoshot': _p2p_spec('build_p2p_twoshot_mhc_post', 'mk_p2p_allreduce_push_twoshot_mhc_post_bfloat16'),
    'oneshot_row_moe': _p2p_spec('build_p2p_mhc_post', 'mk_p2p_allreduce_mhc_row_moe_bfloat16', row_align=True, fuse_moe=True),
    'twoshot_moe': _p2p_spec('build_p2p_twoshot_mhc_post', 'mk_p2p_allreduce_push_twoshot_mhc_post_moe_bfloat16', fuse_moe=True),
    **{
        f"oneshot_row_pre4{'_moe' if fm else ''}_{tm}": _p2p_spec(
            'build_p2p_mhc_post', f"mk_p2p_allreduce_mhc_row_pre4{'_moe' if fm else ''}_{tm}_bfloat16",
            row_align=True, fuse_pre4=True, **({'fuse_moe': True} if fm else {}), sinkhorn_tail=tm,
        )
        for fm, tm in ((False, 'rms'), (True, 'rms'), (False, 'smx'), (True, 'smx'), (False, 'dmx'))
    },
    'vocab_ag_fp32': _p2p_spec('build_p2p_vocab_allgather_fp32', 'mk_p2p_vocab_allgather_fp32'),
    'oneshot_add_rms_dmx': _p2p_spec('build_p2p_add_rms', 'mk_p2p_allreduce_add_rms_dmx_bfloat16', fuse_moe=False, tail_mode='dmx'),
    'oneshot_moe_add_rms_smx': _p2p_spec('build_p2p_add_rms', 'mk_p2p_allreduce_moe_add_rms_smx_bfloat16', fuse_moe=True, tail_mode='smx'),
}

_MHC_SINKHORN_TAIL_MODES = ('rms', 'smx', 'dmx')
_ADD_RMS_VARIANTS = {(False, 'dmx'): 'oneshot_add_rms_dmx', (True, 'smx'): 'oneshot_moe_add_rms_smx'}


def _mx_tail_outputs(rows: int, tail_mode: str) -> list[tuple[str, tuple[int, ...], torch.dtype]]:
    outs: list[tuple[str, tuple[int, ...], torch.dtype]] = []
    if tail_mode in ('smx', 'dmx'):
        outs.extend([('q0', (rows, 4096), torch.float8_e4m3fn), ('s0', (rows, 128), torch.float8_e8m0fnu)])
    if tail_mode == 'dmx':
        outs.extend([('q1', (rows, 4096), torch.float8_e4m3fn), ('s1', (rows, 128), torch.float8_e8m0fnu)])
    return outs


def _validate_moe_finalize_tensors(moe_finalize, source, rows: int, dev, *, with_scale: bool = False):
    """校验 P2P 融合 MoE Finalize 的上游四元组（或含 routed_scaling_factor 的五元组）。"""
    expected = 5 if with_scale else 4
    if not isinstance(moe_finalize, tuple) or len(moe_finalize) != expected:
        req = '(routed, shared, topk_weights, inverse, scale)' if with_scale else '(routed, shared, topk_weights, inverse)'
        raise NotImplementedError(f'Fused MoE Finalize requires {req}')
    routed, shared, topk_weights, inverse = moe_finalize[:4]
    routed_scale = 1.0
    if with_scale:
        scale_val = moe_finalize[4]
        if isinstance(scale_val, bool) or not isinstance(scale_val, (int, float)):
            raise NotImplementedError('Fused MoE Finalize requires numeric routed_scaling_factor')
        routed_scale = float(scale_val)
        if not math.isfinite(routed_scale) or abs(routed_scale) > float(torch.finfo(torch.float32).max):
            raise NotImplementedError('Fused MoE Finalize requires finite FP32 routed_scaling_factor')
    if not (
        shared is source
        and _is_nd_tensor(routed, device=dev, dtype=torch.bfloat16, shape=(rows * 8, 4096))
        and _is_nd_tensor(topk_weights, device=dev, dtype=torch.float32, shape=(rows, 8))
        and _is_nd_tensor(inverse, device=dev, dtype=torch.int32, numel=rows * 8)
        and inverse.ndim in (1, 2)
    ):
        raise NotImplementedError('Fused MoE Finalize tensor shapes/dtypes unsupported')
    return routed, shared, topk_weights, inverse, routed_scale


def _pack_f32_pair(lo_val: float, hi_val: float) -> int:
    """将两个 FP32 标量按 IEEE-754 位模式打包为有符号 int64，供 P2P meta[12..13] 传递超参。"""
    lo_bits = struct.unpack('<I', struct.pack('<f', float(lo_val)))[0]
    hi_bits = struct.unpack('<I', struct.pack('<f', float(hi_val)))[0]
    raw = (hi_bits << 32) | lo_bits
    return raw - (1 << 64) if raw >= (1 << 63) else raw


class NativeCollectives:
    """Share SDK domains per ProcessGroup; graphs and compilers retain their owners."""
    def __init__(self, reference_group, *, agree=None):
        # A peer can fail to load the SDK before entering the first device collective.
        try:
            self._reference_group = weakref.ref(reference_group)
            self.world = dist.get_world_size(reference_group)
            self.device = torch.npu.current_device()
            self._root = build_sdk_hccl(CACHE_ROOT, _toolkit())
            self._library = _library(self._root / 'host.so')
        except Exception:
            if agree is not None:
                agree("failed")
            raise
        if agree is not None and not agree("new"):
            raise NotImplementedError("TP ranks disagree on collective initialization")
        # P2P exchanges only host metadata. Warming WORLD or querying its
        # communicator here would allocate an otherwise unused HCCL domain.
        # The AIV and CCU paths initialize their own expansion-specific groups.
        self.aiv_allreduce = None
        logger.info('MK SDK collectives: ranks=%d, artifacts=%s', self.world, self._root)
        self.domains = {}
        self._aiv_group = None
        self._aiv_parameters = {}
        self._p2p_state = None  # False when unavailable, or dict once initialized
        self._p2p_metas = {}
        self._p2p_domain = object()
        self._p2p_twoshot_state = None  # Physically disjoint TwoShot channel
        self._p2p_twoshot_metas = {}
        self._p2p_twoshot_domain = object()
        self._p2p_top1_state = None
        self._p2p_top1_metas = {}
        self._p2p_top1_domain = object()
        self._p2p_mhc_post_binaries = {}
        self._p2p_pending_exports = []
        self._p2p_unconfirmed_exports = []
        self._p2p_pending_keys = []

    @property
    def reference_group(self):
        return self._reference_group()

    def _gloo_vote_ok(self, ctrl, ok: bool) -> bool:
        if not (dist.is_initialized() and ctrl is not None):
            return ok
        peers = [None] * self.world
        dist.all_gather_object(peers, ok, group=ctrl)
        return all(peers)

    def _new_group(self, reference_group, expansion, buffer_size):
        # Complete local allocation and vote on the control plane before any HCCL collective so a single-rank failure cannot hang peers.
        warmup = options = ranks = local_err = None
        try:
            options = torch_npu._C._distributed_c10d.ProcessGroupHCCL.Options()
            options.hccl_config = {'hccl_op_expansion_mode': expansion, 'hccl_buffer_size': buffer_size}
            ranks = dist.get_process_group_ranks(reference_group)
            warmup = torch.zeros(1, dtype=torch.float32, device=f'npu:{self.device}')
        except Exception as exc:  # pylint: disable=broad-exception-caught
            local_err = exc
        ctrl = _gloo_control_group(reference_group)
        if not self._gloo_vote_ok(ctrl, local_err is None):
            if local_err is not None:
                raise local_err
            raise RuntimeError('A TP peer failed local setup before HCCL communicator warmup')
        group = warmup_err = None
        try:
            group = dist.new_group(ranks=ranks, backend='hccl', pg_options=options, use_local_synchronization=True)
            dist.all_reduce(warmup, group=group)
            torch.npu.synchronize()
        except Exception as exc:  # pylint: disable=broad-exception-caught
            warmup_err = exc
        if not self._gloo_vote_ok(ctrl, warmup_err is None):
            if group is not None:
                dist.destroy_process_group(group)
            if warmup_err is not None:
                raise warmup_err
            raise RuntimeError('A TP peer failed HCCL communicator warmup')
        return group

    def _find_domain(self, dtype, transfer_bytes):
        for (dom_dtype, dom_mib), domain in sorted(self.domains.items(), key=lambda kv: kv[0][1]):
            if dom_dtype == dtype and transfer_bytes <= dom_mib * _MIB:
                return domain
        return None

    def _domain(self, dtype, reference_group, transfer_bytes, buffer_mib=None):
        with _LOCK:
            existing = self._find_domain(dtype, transfer_bytes)
            if existing is not None:
                return existing
            if _REUSE_ONLY.get():
                raise NotImplementedError('A5 AllGather communication domain was not prepared')
            selected_mib = buffer_mib if buffer_mib is not None else _select_ccu_buffer_mib(transfer_bytes)
            group = self._new_group(reference_group, _CCU_SCHED_EXPANSION, selected_mib)
            domain = None
            local_err = None
            try:
                name = str(dtype).removeprefix('torch.')
                domain = _Domain(
                    self._library, self._root / f'{name}.bin', group, dtype, self.device,
                    buffer_mib=selected_mib,
                )
            except Exception as exc:  # pylint: disable=broad-exception-caught
                local_err = f'{type(exc).__name__}: {exc}'
            outcomes = _agree_across_ranks(reference_group, local_err)
            if any(err is not None for err in outcomes):
                domain = None
                dist.destroy_process_group(group)
                raise NotImplementedError(
                    f'SDK CCU AllGather domain initialization failed across ranks: {outcomes}'
                )
            self.domains[(dtype, selected_mib)] = domain
            return domain

    def _agree_domain_tier(self, group, dtype, eligible, transfer_bytes, device) -> int:
        local_tier = 0
        if eligible and transfer_bytes <= _MAX_TRANSFER_BYTES:
            local_tier = _select_ccu_buffer_mib(transfer_bytes)
        ref_fn = getattr(self, "_reference_group", None)
        is_ref = ref_fn is None or group is ref_fn()
        if (self._find_domain(dtype, transfer_bytes) is None and not _REUSE_ONLY.get() and is_ref
                and dist.is_initialized() and isinstance(group, dist.ProcessGroup)):
            # Prefer negotiating the CCU tier on the CPU Gloo control plane; verified bindings go straight to Gloo and never fall back to HCCL (H3).
            ctrl = _gloo_control_group(group)
            if ctrl is not None:
                peers = [None] * self.world
                dist.all_gather_object(peers, int(local_tier), group=ctrl)
                if any(tier is None or tier <= 0 for tier in peers):
                    raise NotImplementedError('Unsupported tensor for SDK AllGather')
                return max(peers)
            # Fallback when Gloo is unavailable: run all_reduce on CPU if a non-device control group exists.
            control = _control_group(group)
            state = torch.tensor(
                [1 if local_tier > 0 else 0, -local_tier],
                dtype=torch.int64,
                device=device if control is group else "cpu",
            )
            dist.all_reduce(state, op=dist.ReduceOp.MIN, group=control)
            if int(state[0].item()) <= 0:
                raise NotImplementedError('Unsupported tensor for SDK AllGather')
            return -int(state[1].item())
        if local_tier <= 0:
            raise NotImplementedError('Unsupported tensor for SDK AllGather')
        return local_tier

    @classmethod
    def supports_group(cls, group):
        if (not torch.npu.get_device_name().startswith('Ascend950')
                or dist.get_world_size(group) not in (2, 4, 8)):
            return False
        backend = group._get_backend(torch.device('npu', torch.npu.current_device()))
        return (type(backend) is torch_npu._C._distributed_c10d.ProcessGroupHCCL
                and hasattr(backend, 'get_hccl_comm'))

    @classmethod
    def create(cls, group, *, agree=None):
        """Optionally coordinate local SDK readiness before the first HCCL warmup."""
        if _REUSE_ONLY.get():
            with _LOCK:
                return _PROVIDERS.get(group, {}).get(torch.npu.current_device())
        try:
            supported = cls.supports_group(group)
            device = torch.npu.current_device() if supported else None
        except Exception:
            if agree is not None:
                agree("failed")
            raise
        if not supported:
            if agree is not None:
                agree("unsupported")
            return None
        with _LOCK:
            # CCU contexts belong to the process group and survive graph eviction.
            providers = _PROVIDERS.setdefault(group, {})
            if device not in providers:
                providers[device] = cls(group) if agree is None else cls(group, agree=agree)
            elif agree is not None:
                # A cached domain skips TP setup. All ranks must skip the same collectives.
                cached = providers[device]
                if not agree(("cached", cached._aiv_group is not None, sorted(map(str, cached.domains)),
                              type(cached._p2p_state).__name__, type(cached._p2p_twoshot_state).__name__,
                              type(cached._p2p_top1_state).__name__)):
                    return None
            return providers[device]

    def _eligible(self, tensor, group):
        return (group is self.reference_group and type(tensor) is torch.Tensor
                and not torch.is_grad_enabled() and not tensor.requires_grad
                and not tensor.is_conj() and not tensor.is_neg()
                and tensor.device.type == 'npu' and tensor.device.index == self.device
                and tensor.dtype in (torch.bfloat16, torch.float32) and tensor.is_contiguous() and tensor.numel() > 0
                and tensor.numel() * tensor.element_size() <= _MAX_TRANSFER_BYTES
                and tensor_layout(tensor) == 'ND')

    def _cleanup_p2p(self, local_ptr=None, imported_keys=(), *, record_pending: bool = False) -> bool:
        has_export = bool(getattr(local_ptr, 'value', None))
        keys = list(imported_keys)
        if not has_export and not keys:
            return True
        lib = getattr(self, '_library', None)
        if lib is None:
            if record_pending:
                self._retain_pending_p2p(local_ptr if has_export else None, keys)
            return False
        npu = getattr(torch, 'npu', None)
        is_initialized = getattr(npu, 'is_initialized', None)
        pending_keys = list(keys)
        remaining_keys, remaining_ptr, ok = [], local_ptr if has_export else None, True
        try:
            ctx = npu.device(self.device) if callable(is_initialized) and is_initialized() else nullcontext()
            with ctx:
                while pending_keys:
                    key = pending_keys.pop(0)
                    try:
                        if lib.mk_p2p_close(key) != 0:
                            remaining_keys.append(key)
                            ok = False
                    except Exception:
                        remaining_keys.append(key)
                        ok = False
                if has_export:
                    try:
                        if lib.mk_p2p_free(local_ptr) == 0:
                            remaining_ptr = None
                        else:
                            ok = False
                    except Exception:
                        ok = False
        except Exception:
            # Retain only keys not yet attempted; never re-queue already closed keys.
            remaining_keys.extend(pending_keys)
            ok = False
        if not ok:
            if record_pending:
                self._retain_pending_p2p(remaining_ptr, remaining_keys)
            logger.warning('[sgl_npu_mega] MK P2P cleanup failed on NPU %s', self.device)
        return ok

    def _retain_pending_p2p(self, local_ptr=None, imported_keys=(), *, unconfirmed_export: bool = False) -> None:
        if imported_keys:
            pending_keys = self.__dict__.setdefault('_p2p_pending_keys', [])
            for key in imported_keys:
                if key not in pending_keys:
                    pending_keys.append(key)
        if bool(getattr(local_ptr, 'value', None)):
            attr = '_p2p_unconfirmed_exports' if unconfirmed_export else '_p2p_pending_exports'
            target = self.__dict__.setdefault(attr, [])
            if all(getattr(p, 'value', None) != local_ptr.value for p in target):
                target.append(local_ptr)

    def close(self) -> None:
        # Collect active channels and previously failed pending handles, release each, and retain failures for retry.
        # Exports in _p2p_unconfirmed_exports whose peer imports were not confirmed closed are never freed in close() to prevent remote use-after-free.
        pending_keys = list(self.__dict__.get('_p2p_pending_keys', ()))
        pending_exports = list(self.__dict__.get('_p2p_pending_exports', ()))
        if '_p2p_pending_keys' in self.__dict__:
            self._p2p_pending_keys = []
        if '_p2p_pending_exports' in self.__dict__:
            self._p2p_pending_exports = []
        for state_attr, metas_attr in (('_p2p_state', '_p2p_metas'), ('_p2p_twoshot_state', '_p2p_twoshot_metas'),
                                       ('_p2p_top1_state', '_p2p_top1_metas')):
            state = getattr(self, state_attr, None)
            if isinstance(state, dict):
                setattr(self, state_attr, False)
                getattr(self, metas_attr, {}).clear()
                self._cleanup_p2p(state.get('local_ptr'), state.get('imported_keys', ()), record_pending=True)
        if pending_keys:
            self._cleanup_p2p(None, pending_keys, record_pending=True)
        for ptr in pending_exports:
            self._cleanup_p2p(ptr, (), record_pending=True)
        unconfirmed = self.__dict__.get('_p2p_unconfirmed_exports', ())
        if unconfirmed:
            logger.warning(
                '[sgl_npu_mega] MK P2P close skipped %d export(s) with unconfirmed peer import close on NPU %s',
                len(unconfirmed), self.device,
            )

    def __del__(self) -> None:
        if sys.is_finalizing():
            return
        try:
            self.close()
        except Exception:
            pass

    def _init_p2p_channel(self, group, *, state_attr, artifact_resolver, entry, buffer_bytes, label):
        current = getattr(self, state_attr, False)
        if current is False:
            return None
        if current is not None:
            return current
        if _REUSE_ONLY.get():
            return None
        lib = self._library
        group = _control_group(group)
        rank = dist.get_rank(group)
        local_ptr = ctypes.c_void_p()
        imported_keys = []

        def _exchange(local):
            peers = [None] * self.world
            try:
                dist.all_gather_object(peers, local, group=group)
            except Exception as exc:
                logger.info('[sgl_npu_mega] MK %s setup exchange failed: %s', label, type(exc).__name__)
                return None
            return peers

        def _abort(*, free_export=True, failed_stage=None, local_closed=None):
            setattr(self, state_attr, False)
            if free_export:
                self._cleanup_p2p(local_ptr, record_pending=True)
            else:
                self._retain_pending_p2p(local_ptr, unconfirmed_export=True)
                logger.warning(
                    '[sgl_npu_mega] MK P2P channel disabled, retaining export after incomplete TP rollback: '
                    'rank=%d device=%s channel=%s buffer_bytes=%d stage=%s imported_peers=%d '
                    'local_closed=%s close_confirmed=%s',
                    rank, self.device, entry, buffer_bytes, failed_stage, len(imported_keys),
                    local_closed, free_export,
                )
            return None

        # Even a failed rank must join the same status exchange after leaving its device context.
        # Explicit CANN 9.2.0 unsupported-feature return codes (safe to downgrade to HCCL across ranks);
        # fatal device errors such as ACL_ERROR_UNINITIALIZE(100001) and ACL_ERROR_RT_MEMORY_ALLOCATION(207001) must propagate across the group.
        unsupported_rcs = frozenset({200001, 200006, 207000, 207021})
        # aclrtDeviceEnablePeerAccess only tolerates success and the official already-enabled codes (100002 / 207015).
        peer_already_enabled_rcs = frozenset({0, 100002, 207015})

        def _check_p2p_rc(op_name: str, rc: int) -> None:
            if rc == 0:
                return
            if rc in unsupported_rcs:
                raise NotImplementedError(f'{op_name} unsupported (rc={rc})')
            raise RuntimeError(f'aclrt {op_name} failed (rc={rc})')

        def _run_stage(stage_name, fn, *, ok_pred=lambda x: x is True, fail_val=False, fatal_val='fatal',
                       is_fatal_item=lambda x: x == 'fatal', on_fail=None):
            fatal_exc = None
            val = fail_val
            try:
                val = fn()
            except Exception as exc:
                if is_fatal_device_error(exc):
                    fatal_exc = exc
                    val = fatal_val
                logger.info('[sgl_npu_mega] MK %s %s failed on rank=%d: %s', label, stage_name, rank, exc)
            peers = _exchange(val)
            if peers is not None and all(ok_pred(item) for item in peers):
                return peers
            if on_fail is not None:
                on_fail(peers)
            else:
                _abort()
            if fatal_exc is not None or (peers is not None and any(is_fatal_item(item) for item in peers)):
                raise RuntimeError(f'MK {label} fatal device error during {stage_name}') from fatal_exc
            return None

        artifact = metadata = my_key = None

        def _stage_export():
            nonlocal artifact, metadata, my_key
            artifact = artifact_resolver()
            if artifact is None or not artifact.is_file() or not hasattr(lib, 'mk_p2p_malloc'):
                raise NotImplementedError('P2P binary or IPC symbols unavailable')
            metadata = child_vector_resources(artifact, entry, 0)
            with torch._C._DisableTorchDispatch(), torch.npu.device(self.device):
                _check_p2p_rc('mk_p2p_malloc', int(lib.mk_p2p_malloc(buffer_bytes, ctypes.byref(local_ptr))))
                _check_p2p_rc('mk_p2p_memset', int(lib.mk_p2p_memset(local_ptr, buffer_bytes, 0)))
                key_buf = ctypes.create_string_buffer(65)
                _check_p2p_rc('mk_p2p_export', int(lib.mk_p2p_export(local_ptr, buffer_bytes, key_buf, 65)))
                bare = ctypes.c_int32()
                _check_p2p_rc('mk_p2p_get_bare_tgid', int(lib.mk_p2p_get_bare_tgid(ctypes.byref(bare))))
                my_key = key_buf.value
            return (True, bare.value, int(self.device), my_key)

        all_info = _run_stage(
            'local export', _stage_export,
            ok_pred=lambda item: item is not None and item[0],
            fail_val=(False,), fatal_val=(False, 'fatal'),
            is_fatal_item=lambda item: item is not None and len(item) == 2 and item[1] == 'fatal',
        )
        if all_info is None:
            return None

        # Authorize every rank before any peer imports.
        def _stage_pids():
            with torch._C._DisableTorchDispatch(), torch.npu.device(self.device):
                all_pids = (ctypes.c_int32 * self.world)(*[p for _, p, _, _ in all_info])
                _check_p2p_rc('mk_p2p_set_import_pids', int(lib.mk_p2p_set_import_pids(my_key, all_pids, self.world)))
            return True

        if _run_stage('PID setup', _stage_pids) is None:
            return None

        peer_ptrs = []

        def _stage_import():
            with torch._C._DisableTorchDispatch(), torch.npu.device(self.device):
                for r in range(self.world):
                    if r == rank:
                        peer_ptrs.append(local_ptr.value)
                    else:
                        _, _, peer_dev, peer_key = all_info[r]
                        rc_peer = int(lib.mk_p2p_enable_peer(peer_dev))
                        if rc_peer not in peer_already_enabled_rcs:
                            _check_p2p_rc(f'mk_p2p_enable_peer(dev={peer_dev})', rc_peer)
                        elif rc_peer != 0:
                            logger.debug('[sgl_npu_mega] mk_p2p_enable_peer(dev=%d) already enabled (rc=%d)', peer_dev, rc_peer)
                        ptr = ctypes.c_void_p()
                        _check_p2p_rc(f'mk_p2p_import(peer={r}, enable_peer_rc={rc_peer})', int(lib.mk_p2p_import(peer_key, ctypes.byref(ptr))))
                        imported_keys.append(peer_key)
                        peer_ptrs.append(ptr.value)
            return True

        def _rollback_imports(import_oks):
            # Peers may hold imports even when local initialization failed.
            closed = self._cleanup_p2p(imported_keys=imported_keys, record_pending=True)
            close_oks = _exchange(closed) if import_oks is not None else None
            _abort(
                failed_stage='import_exchange' if import_oks is None else 'close_exchange',
                local_closed=closed, free_export=close_oks is not None and all(close_oks),
            )

        if _run_stage('peer import', _stage_import, on_fail=_rollback_imports) is None:
            return None

        state = {
            'rank': rank,
            'local_ptr': local_ptr,
            'peer_ptrs': peer_ptrs,
            'imported_keys': imported_keys,
            'artifact': artifact,
            'entry': entry,
            'resources': metadata,
        }
        setattr(self, state_attr, state)
        logger.info('[sgl_npu_mega] MK %s enabled: ranks=%d, rank=%d', label, self.world, rank)
        return state

    def _ensure_p2p(self, group):
        return self._init_p2p_channel(
            group,
            state_attr='_p2p_state',
            artifact_resolver=lambda: self._root / 'p2p_allreduce_bfloat16.bin',
            entry='mk_p2p_allreduce_bfloat16',
            buffer_bytes=_P2P_BUFFER_BYTES,
            label='P2P AllReduce',
        )

    def prepare_p2p_top1(self, group, rows, device):
        """Establish the P2P top-1 channel after group-wide eligibility voting; capture only binds live inputs (1..16 rows)."""
        if self.world != 8 or group is not self.reference_group or not 1 <= rows <= 16:
            return None
        state = self._init_p2p_channel(
            group, state_attr='_p2p_top1_state',
            artifact_resolver=lambda: build_p2p_top1(CACHE_ROOT, _toolkit()),
            entry='mk_p2p_top1_allgather_select', buffer_bytes=8192, label='Draft P2P Top1',
        )
        if state is None:
            return None
        meta = self._p2p_meta(state, self._p2p_top1_metas, rows, 1, device)
        return CollectiveKernel(
            entry=state['entry'], artifact=state['artifact'], blocks=1, fixed_vector_lanes=False,
            resources=state['resources'], domain=self._p2p_top1_domain,
            inputs=[meta], input_names=['meta', 'scores', 'ids'], outputs=[('tokens', (rows,), torch.int64)],
        )

    def _ensure_p2p_twoshot(self, group):
        return self._init_p2p_channel(
            group,
            state_attr='_p2p_twoshot_state',
            artifact_resolver=lambda: build_p2p_twoshot(CACHE_ROOT, _toolkit()),
            entry='mk_p2p_allreduce_push_twoshot_bfloat16',
            buffer_bytes=_P2P_TWOSHOT_BUFFER_BYTES,
            label='P2P Direct-Push TwoShot AllReduce',
        )

    def _p2p_meta(self, state, metas, numel, blocks, device, *, extra_u64=(0, 0)):
        """按 (numel, blocks, device[, extra_u64]) 缓存 P2P 对称内存元数据张量。"""
        meta_key = (numel, blocks, device) if extra_u64 == (0, 0) else (numel, blocks, device, extra_u64)
        meta = metas.get(meta_key)
        if meta is None:
            padded_peers = [*state['peer_ptrs'], *([0] * (8 - self.world))]
            meta = torch.tensor(
                [*padded_peers, state['rank'], numel, blocks, self.world, extra_u64[0], extra_u64[1], 0, 0],
                dtype=torch.int64, device=device,
            )
            metas[meta_key] = meta
        return meta

    def _p2p_channel_state(self, group, channel: str):
        state = self._ensure_p2p(group) if channel == 'oneshot' else self._ensure_p2p_twoshot(group)
        if state is None:
            return None, None, None, False
        if channel == 'oneshot':
            return state, self._p2p_metas, self._p2p_domain, _P2P_FIXED_LANES.get()
        return state, self._p2p_twoshot_metas, self._p2p_twoshot_domain, True

    def _p2p_kernel(self, state, metas, domain, source, blocks, *, fixed_vector_lanes):
        meta = self._p2p_meta(state, metas, source.numel(), blocks, source.device)
        return CollectiveKernel(
            entry=state['entry'], artifact=state['artifact'], blocks=blocks,
            resources=state['resources'], domain=domain,
            inputs=[meta, source], input_names=['meta', 'source'],
            outputs=[('sum', source.shape, source.dtype)], sync_all=False,
            fixed_vector_lanes=fixed_vector_lanes,
        )

    @staticmethod
    def _p2p_oneshot_ub_fits(numel, blocks, world):
        # Mirror p2p_allreduce.cpp.in: flags, eight poll slots, BF16 peers and two FP32 chunks.
        total_vec = numel // 16
        # All launched cores must advance their ping-pong epochs together.
        if blocks <= 0 or total_vec < blocks:
            return False
        max_chunk = ((total_vec + blocks - 1) // blocks) * 16
        ub_bytes = 64 + 8 * 64 + (2 * world + 8) * max_chunk
        return ub_bytes <= _P2P_MAX_UB_BYTES

    @classmethod
    def p2p_channel(cls, source, blocks, world, *, mhc_post=False):
        """Select a candidate without touching IPC so preflight can check its runtime requirements."""
        payload_bytes = source.numel() * source.element_size()
        p2p_limit = _P2P_MAX_BYTES_OVERRIDE.get()
        p2p_blocks = blocks
        if p2p_limit is None or (
                mhc_post and blocks > _P2P_MAX_BLOCKS and world == 8 and len(source.shape) == 2
                and 4 <= source.shape[0] <= 8 and source.shape[1] == 4096):
            # Small TP8 MhcPost can use ordinary OneShot within the 64 flag slots.
            p2p_blocks = min(blocks, _P2P_MAX_BLOCKS)
        effective_p2p_max = _P2P_MAX_BYTES if p2p_limit is None else min(_P2P_MAX_BYTES, int(p2p_limit))
        if (source.dtype == torch.bfloat16 and source.numel() % 16 == 0
                and payload_bytes <= effective_p2p_max
                and p2p_blocks <= _P2P_MAX_BLOCKS
                and cls._p2p_oneshot_ub_fits(source.numel(), p2p_blocks, world)):
            return 'oneshot', p2p_blocks
        twoshot_limit = _P2P_TWOSHOT_MAX_BYTES_OVERRIDE.get()
        effective_twoshot_max = (
            min(int(twoshot_limit), _P2P_TWOSHOT_MAX_BYTES, blocks * _P2P_TWOSHOT_MAX_CORE_BYTES)
            if twoshot_limit > 0 else 0
        )
        rank_stride = _P2P_TWOSHOT_MAX_CORE_BYTES // world if world > 0 else 0
        if (effective_twoshot_max > 0
                and source.dtype == torch.bfloat16
                and 2 <= world <= 8
                and 0 < blocks <= _P2P_TWOSHOT_MAX_BLOCKS
                and payload_bytes > effective_p2p_max
                and payload_bytes <= effective_twoshot_max
                and source.numel() % (blocks * world * 16) == 0
                and (payload_bytes // (blocks * world)) <= rank_stride):
            return 'twoshot', blocks
        # An uneven rank split can still fit the OneShot hardware budget.
        if (effective_twoshot_max > 0
                and effective_p2p_max > 0
                and source.dtype == torch.bfloat16
                and effective_p2p_max < payload_bytes <= min(_P2P_MAX_BYTES, effective_twoshot_max)
                and p2p_blocks <= _P2P_MAX_BLOCKS
                and source.numel() % 16 == 0
                and cls._p2p_oneshot_ub_fits(source.numel(), p2p_blocks, world)):
            return 'oneshot', p2p_blocks
        return None, blocks

    def _resolve_mhc_post_binary(self, channel: str):
        binaries = self.__dict__.setdefault('_p2p_mhc_post_binaries', {})
        if channel in binaries:
            return binaries[channel]
        if _REUSE_ONLY.get():
            return None
        spec = _MHC_POST_SPECS.get(channel)
        if spec is None:
            return None
        builder, entry = spec
        try:
            artifact = builder()
            if artifact is None or not artifact.is_file():
                binaries[channel] = None
                return None
            metadata = child_vector_resources(artifact, entry, 0)
        except Exception as exc:
            if is_fatal_device_error(exc):
                raise
            logger.info('[sgl_npu_mega] MK P2P %s MhcPost binary unavailable: %s', channel, exc)
            binaries[channel] = None
            return None
        resolved = (artifact, entry, metadata)
        binaries[channel] = resolved
        return resolved

    def prepare_mhc_post(self, source, *, fuse_moe: bool = False):
        """预热并返回 P2P OneShot/TwoShot MhcPost（可选融合 MoE Finalize）二进制描述符，不支持时返回 None。"""
        blocks = _vector_core_count(self.device)
        channel, p2p_blocks = self.p2p_channel(source, blocks, self.world, mhc_post=True)
        if channel not in ('oneshot', 'twoshot'):
            return None
        use_blocks = p2p_blocks if channel == 'oneshot' else blocks
        variant = f'{channel}_moe' if fuse_moe else channel
        if not self._mhc_post_ub_fits(variant, source.numel(), use_blocks, self.world):
            return None
        with _LOCK:
            return self._resolve_mhc_post_binary(variant)

    @staticmethod
    def _p2p_vocab_ag_ub_fits(rows: int, cols: int, blocks: int, world: int) -> bool:
        """校验 64-AIV 纯 P2P 词表 AllGather + FP32 融合核的通道与每核 UB 约束（支持多轮行分块覆盖 BS=1..16）。"""
        if not (2 <= world <= 8 and 1 <= blocks <= _P2P_MAX_BLOCKS and 1 <= rows <= 128 and cols > 0 and cols % 16 == 0):
            return False
        if cols * 2 > 2 * _MIB:
            return False
        total_cv = cols // 16
        max_cols = ((total_cv + blocks - 1) // blocks) * 16
        tile_elems = max(16, min(rows, 8) * max_cols)
        # 对应 p2p_vocab_allgather_fp32.cpp.in：flag(64B) + poll(512B) + 2*bf16 + 2*f32
        ub_bytes = 64 + 8 * 64 + 2 * tile_elems * (2 + 4)
        return ub_bytes <= _P2P_MAX_UB_BYTES

    def _resolve_oneshot_kernel(
        self, group, variant: str, numel: int, blocks: int, device, *,
        label: str, extra_u64: tuple[int, int] = (0, 0), require_fixed: bool = False,
    ):
        """在锁内统一完成 OneShot P2P 通道查询、二进制解析与 meta 张量构造。"""
        with _LOCK:
            state, metas, domain, fixed = self._p2p_channel_state(group, 'oneshot')
            if state is None or (require_fixed and not fixed):
                raise NotImplementedError(f'P2P OneShot channel unavailable for {label}')
            resolved = self._resolve_mhc_post_binary(variant)
            if resolved is None:
                raise NotImplementedError(f'{label} binary unavailable for variant={variant}')
            artifact, entry, resources = resolved
            meta = self._p2p_meta(state, metas, numel, blocks, device, extra_u64=extra_u64)
        return artifact, entry, resources, domain, fixed, meta

    def prewarm_p2p_vocab_allgather_fp32(self, source, group):
        """预热纯 P2P 词表 AllGather+FP32 二进制并确保 OneShot 通道就绪，返回 (artifact, entry, resources) 或 None。"""
        p2p_limit = _P2P_MAX_BYTES_OVERRIDE.get()
        if p2p_limit is not None and int(p2p_limit) <= 0:
            return None
        if not (
            isinstance(source, torch.Tensor) and source.dtype == torch.bfloat16
            and source.ndim == 2 and source.is_contiguous() and self._eligible(source, group)
        ):
            return None
        rows, cols = int(source.shape[0]), int(source.shape[1])
        blocks = min(_vector_core_count(self.device), _P2P_MAX_BLOCKS)
        if not self._p2p_vocab_ag_ub_fits(rows, cols, blocks, self.world):
            return None
        with _LOCK:
            state, _, _, _ = self._p2p_channel_state(group, 'oneshot')
            return None if state is None else self._resolve_mhc_post_binary('vocab_ag_fp32')

    def prepare_p2p_vocab_allgather_fp32(self, source, group):
        """准备共享 OneShot 6 MiB 通道的纯 P2P 词表 AllGather + 行优先转置 + FP32 融合核。"""
        p2p_limit = _P2P_MAX_BYTES_OVERRIDE.get()
        if p2p_limit is not None and int(p2p_limit) <= 0:
            raise NotImplementedError('P2P VocabAllGatherFp32 disabled by p2p_max_bytes override')
        if not (
            self._eligible(source, group) and source.dtype == torch.bfloat16
            and source.ndim == 2 and source.is_contiguous() and tensor_layout(source) == 'ND'
        ):
            raise NotImplementedError('P2P VocabAllGatherFp32 requires contiguous ND 2D BF16 local logits')
        rows, cols = int(source.shape[0]), int(source.shape[1])
        blocks = min(_vector_core_count(self.device), _P2P_MAX_BLOCKS)
        if not self._p2p_vocab_ag_ub_fits(rows, cols, blocks, self.world):
            raise NotImplementedError(f'P2P VocabAllGatherFp32 unsupported shape=({rows}, {cols}) blocks={blocks}')
        artifact, entry, resources, domain, fixed, meta = self._resolve_oneshot_kernel(
            group, 'vocab_ag_fp32', source.numel(), blocks, source.device,
            label='P2P VocabAllGatherFp32', extra_u64=(rows, cols),
        )
        return CollectiveKernel(
            entry=entry, artifact=artifact, blocks=blocks, resources=resources, domain=domain,
            inputs=[meta, source], input_names=['meta', 'source'],
            outputs=[('full_logits_fp32', (rows, self.world * cols), torch.float32)],
            sync_all=False, fixed_vector_lanes=fixed,
        )

    @staticmethod
    def _mhc_post_ub_fits(channel: str, numel: int, blocks: int, world: int) -> bool:
        tail_mode = None
        for suffix in ('_rms', '_smx', '_dmx'):
            if channel.endswith(suffix):
                tail_mode = suffix[1:]
                channel = channel[:-4]
                break
        fuse_moe = channel.endswith('_moe')
        base = channel[:-4] if fuse_moe else channel
        if tail_mode is not None and (base != 'oneshot_row_pre4' or (fuse_moe and tail_mode == 'dmx')):
            return False
        if base == 'oneshot_row_pre4' and tail_mode is None:
            return False
        if base in ('oneshot_row', 'oneshot_row_pre4'):
            # 支持 4..8 行（单核最多 512 元素）；RowAlign 仅走寄存器尾声，无需 FP32 回退缓冲。
            if (blocks, world) != (64, 8) or numel % 4096 != 0 or not (4 <= numel // 4096 <= 8):
                return False
            ub_bytes = 64 + 8 * 64 + 256 + 128 + (2 * world + 8) * 512 + 4 * 512 * 2
            if base == 'oneshot_row_pre4':
                ub_bytes += 16 * 512 * 4 + (16 + 24 + 64) * 4
            if fuse_moe:
                # 对应 MoeFinalizeUb<512, 1>: inv(128B) + weight(128B) + 8*512*2B
                ub_bytes += 128 + 128 + 8 * 512 * 2
            if tail_mode is not None:
                # 对应 p2p_mhc_sinkhorn_tail.h MhcSinkhornTailUb（行内 Leader 复用 32 KiB phi_ub_buf 读取 y）
                ub_bytes += 32 + 256 + 32 + 512 + 1024 + 3 * 4096 * 2 + 256
                if tail_mode == 'smx':
                    ub_bytes += 4096 + 512
                elif tail_mode == 'dmx':
                    ub_bytes += 2 * (4096 + 512)
            return ub_bytes <= _P2P_MAX_UB_BYTES
        if blocks <= 0 or numel <= 0 or numel % 4096 != 0:
            return False
        if base == 'oneshot':
            if fuse_moe:
                return False
            total_vec = numel // 16
            active_blocks = min(total_vec, blocks)
            if active_blocks <= 0:
                return False
            max_chunk = ((total_vec + active_blocks - 1) // active_blocks) * 16
            if (max_chunk + 4095) // 4096 + 1 > 4:
                return False
            # 对应 p2p_allreduce.cpp.in -DMK_FUSE_MHC_POST（x_ub BF16 + 分块缓冲，kTileElems=512）。
            ub_bytes = 64 + 8 * 64 + 256 + 128 + (2 * world + 8 + 8) * max_chunk + (4 * 512 * 4 + 4 * 512 * 2 + 512 * 4)
            return ub_bytes <= _P2P_MAX_UB_BYTES
        if base != 'twoshot':
            return False
        # TwoShot：p2p_channel 已保证 numel % (blocks * world * 16) == 0。
        chunk = numel // blocks
        sub = chunk // world
        if (chunk + 4095) // 4096 + 1 > 4:
            return False
        # 对应 p2p_allreduce_twoshot.cpp.in -DMK_FUSE_MHC_POST（x_ub BF16 + 分块缓冲，kTileElems=1024）。
        ub_bytes = (
            64 + 8 * 64 + 256 + 128
            + 2 * chunk * 2 + 2 * sub * 4
            + 4 * chunk * 2
            + (4 * 1024 * 4 + 4 * 1024 * 2 + 1024 * 4)
        )
        if fuse_moe:
            # 对应 MoeFinalizeUb<1024, 2>: inv(128B) + weight(128B) + 2*8*1024*2B
            ub_bytes += 128 + 128 + 2 * 8 * 1024 * 2
        return ub_bytes <= _P2P_MAX_UB_BYTES

    def _is_tp8_oneshot64_hidden(self, source, min_rows: int, max_rows: int) -> bool:
        return (
            self.world == 8 and source.ndim == 2
            and min_rows <= int(source.shape[0]) <= max_rows
            and int(source.shape[1]) == 4096 and source.dtype == torch.bfloat16
            and self.p2p_channel(source, _vector_core_count(self.device), self.world) == ('oneshot', 64)
        )

    def _require_hidden4096(self, source, group, label: str):
        if not self._eligible(source, group) or source.dtype != torch.bfloat16 or source.ndim != 2 or source.shape[1] != 4096:
            raise NotImplementedError(f'{label} requires an eligible [rows, 4096] BF16 hidden')
        return int(source.shape[0]), source.device

    def _is_tp8_add_rms_hidden(self, source) -> bool:
        """检查 1..16 行 Draft 融合 AllReduce+Add+RMS (+MXFP8/MoE) 所需 64-AIV P2P 通道前提（核内按 8 行/批复用 OneShot 槽）。"""
        blocks = _vector_core_count(self.device)
        return (
            self.world == 8 and blocks == 64 and source.ndim == 2
            and 1 <= int(source.shape[0]) <= 16 and int(source.shape[1]) == 4096
            and source.dtype == torch.bfloat16
            and self.p2p_channel(source, blocks, self.world)[0] in ('oneshot', 'twoshot')
        )

    def prepare_add_rms(self, source, *, group=None, fuse_moe: bool = False, tail_mode: str = 'dmx'):
        """预热面向 1..16 行 Draft 的 P2P OneShot AllReduce+Add+RMS (+MXFP8/MoE) 二进制及 6 MiB 通道。"""
        variant = _ADD_RMS_VARIANTS.get((bool(fuse_moe), tail_mode))
        if variant is None or not self._is_tp8_add_rms_hidden(source):
            return None
        with _LOCK:
            if group is not None and self._p2p_channel_state(group, 'oneshot')[0] is None:
                return None
            return self._resolve_mhc_post_binary(variant)

    def prepare_all_reduce_add_rms(
        self, source, residual, gamma, eps: float, group, *, moe_finalize=None, tail_mode: str = 'dmx',
    ):
        """准备共享 6 MiB OneShot P2P 通道的融合 AllReduce + Residual Add + RMSNorm (+ MXFP8 / MoE Finalize) 算子。"""
        rows, dev = self._require_hidden4096(source, group, 'Fused AllReduce+Add+RMS')
        if not (1 <= rows <= 16) or not is_valid_fp32_eps(eps):
            raise NotImplementedError('Fused AllReduce+Add+RMS requires 1..16 rows and valid fp32 eps')
        if not (
            _is_nd_tensor(residual, device=dev, dtype=torch.bfloat16, shape=(rows, 4096))
            and _is_nd_tensor(gamma, device=dev, dtype=torch.bfloat16, shape=(4096,))
        ):
            raise NotImplementedError('Fused AllReduce+Add+RMS residual or gamma unsupported')
        use_moe = moe_finalize is not None
        variant = _ADD_RMS_VARIANTS.get((use_moe, tail_mode))
        if variant is None:
            raise NotImplementedError(f'Unsupported AllReduce+Add+RMS variant: fuse_moe={use_moe}, tail_mode={tail_mode}')
        routed_scale = 1.0
        if use_moe:
            routed, shared, topk_weights, inverse, routed_scale = _validate_moe_finalize_tensors(
                moe_finalize, source, rows, dev, with_scale=True,
            )
        if not self._is_tp8_add_rms_hidden(source):
            raise NotImplementedError('Fused AllReduce+Add+RMS requires TP8 64-core P2P channel')
        artifact, entry, resources, domain, _, meta = self._resolve_oneshot_kernel(
            group, variant, source.numel(), 64, dev,
            label='Fused AllReduce+Add+RMS', extra_u64=(_pack_f32_pair(eps, routed_scale), 0), require_fixed=True,
        )
        if use_moe:
            inputs = [meta, routed, shared, topk_weights, inverse, residual, gamma]
            input_names = ['meta', 'routed', 'shared', 'topk_weights', 'inverse', 'residual', 'gamma']
            outputs = [('norm', (rows, 4096), torch.bfloat16), *_mx_tail_outputs(rows, tail_mode)]
        else:
            inputs = [meta, source, residual, gamma]
            input_names = ['meta', 'source', 'residual', 'gamma']
            outputs = [
                ('updated_res', (rows, 4096), torch.bfloat16),
                ('norm', (rows, 4096), torch.bfloat16),
                *_mx_tail_outputs(rows, tail_mode),
            ]
        return CollectiveKernel(
            entry=entry, artifact=artifact, blocks=64, resources=resources, domain=domain,
            inputs=inputs, input_names=input_names, outputs=outputs, sync_all=False, fixed_vector_lanes=True,
        )

    def prepare_mhc_row_align(self, source, *, fuse_pre4: bool = False, fuse_moe: bool = False, sinkhorn_tail=None):
        # 录制前预校验并缓存行对齐变体，防止图内跨核分块不一致。
        if fuse_pre4 or sinkhorn_tail is not None:
            if (not fuse_pre4 or sinkhorn_tail not in _MHC_SINKHORN_TAIL_MODES
                    or (fuse_moe and sinkhorn_tail == 'dmx')):
                return None
            variant = f"oneshot_row_pre4{'_moe' if fuse_moe else ''}_{sinkhorn_tail}"
        else:
            variant = 'oneshot_row_moe' if fuse_moe else 'oneshot_row'
        if (not self._is_tp8_oneshot64_hidden(source, 4, 8)
                or not self._mhc_post_ub_fits(variant, source.numel(), 64, self.world)):
            return None
        with _LOCK:
            return self._resolve_mhc_post_binary(variant)

    def prepare_all_reduce_mhc_post(
        self, source, residual, h_res, h_post, group, *, row_align=False, next_phi=None, moe_finalize=None,
        sinkhorn_tail=None,
    ):
        """准备共享现有 P2P IPC 通道的融合（可选 MoE Finalize +）AllReduce + 4 流 MhcPost（+ Pre4 + Sinkhorn 尾融合）算子。"""
        rows, dev = self._require_hidden4096(source, group, 'Fused AllReduce+MhcPost')
        if not (
            _is_nd_tensor(residual, device=dev, dtype=torch.bfloat16, numel=rows * 4 * 4096)
            and _is_nd_tensor(h_res, device=dev, dtype=torch.float32, numel=rows * 16)
            and _is_nd_tensor(h_post, device=dev, dtype=torch.float32, numel=rows * 4)
        ):
            raise NotImplementedError('Fused AllReduce+MhcPost tensor shapes/dtypes unsupported')
        use_moe = moe_finalize is not None
        if use_moe:
            routed, shared, topk_weights, inverse, _ = _validate_moe_finalize_tensors(moe_finalize, source, rows, dev)
        tail_mode = None
        extra_u64 = (0, 0)
        if sinkhorn_tail is not None:
            if not isinstance(sinkhorn_tail, tuple) or len(sinkhorn_tail) != 7:
                raise NotImplementedError('Sinkhorn tail requires (mode, alpha, bias, gamma, norm_eps, hc_eps, rms_eps)')
            tail_mode, tail_alpha, tail_bias, tail_gamma, norm_eps, hc_eps, rms_eps = sinkhorn_tail
            if not (
                row_align and next_phi is not None
                and tail_mode in _MHC_SINKHORN_TAIL_MODES
                and _is_nd_tensor(tail_alpha, device=dev, dtype=torch.float32, shape=(3,))
                and _is_nd_tensor(tail_bias, device=dev, dtype=torch.float32, shape=(24,))
                and _is_nd_tensor(tail_gamma, device=dev, dtype=torch.bfloat16, shape=(4096,))
                and is_valid_fp32_eps(norm_eps) and is_valid_fp32_eps(hc_eps)
                and is_valid_fp32_eps(rms_eps, allow_zero=(tail_mode == 'rms'))
            ):
                raise NotImplementedError('Sinkhorn tail fusion inputs or hyperparameters unsupported')
            extra_u64 = (_pack_f32_pair(norm_eps, hc_eps), _pack_f32_pair(rms_eps, 0.0))
        blocks = _vector_core_count(self.device)
        channel, p2p_blocks = self.p2p_channel(source, blocks, self.world, mhc_post=True)
        if channel not in ('oneshot', 'twoshot'):
            raise NotImplementedError('Fused AllReduce+MhcPost requires active P2P OneShot or TwoShot channel')
        use_blocks = p2p_blocks if channel == 'oneshot' else blocks
        with _LOCK:
            state, metas, domain, fixed = self._p2p_channel_state(group, channel)
            if state is None:
                raise NotImplementedError('P2P symmetric channel unavailable for fused AllReduce+MhcPost')
            if row_align:
                if not (fixed and channel == 'oneshot' and 4 <= rows <= 8 and self.world == 8 and blocks == use_blocks == 64):
                    raise NotImplementedError('Row-aligned AllReduce+MhcPost requires fixed-lane TP8 64-core OneShot 4..8 rows')
                if next_phi is not None:
                    if tail_mode is None:
                        raise NotImplementedError('Pre4-fused Row-aligned AllReduce+MhcPost requires sinkhorn_tail')
                    if not _is_nd_tensor(next_phi, device=dev, dtype=torch.float32, shape=(24, 16384)):
                        raise NotImplementedError('Pre4-fused Row-aligned AllReduce+MhcPost phi unsupported')
                    base_variant, use_pre4 = 'oneshot_row_pre4', True
                else:
                    base_variant, use_pre4 = 'oneshot_row', False
            else:
                if next_phi is not None:
                    raise NotImplementedError('Pre4 fusion requires row_align=True')
                base_variant, use_pre4 = channel, False
            variant = f"{base_variant}{'_moe' if use_moe else ''}{f'_{tail_mode}' if tail_mode is not None else ''}"
            if not self._mhc_post_ub_fits(variant, source.numel(), use_blocks, self.world):
                raise NotImplementedError(f'Fused AllReduce+MhcPost exceeds per-core UB budget for variant={variant}')
            # 严禁在互不兼容的 P2P 变体之间单边降级（共享 flag 槽但分块或协议不同会导致跨卡死锁）。
            resolved = self._resolve_mhc_post_binary(variant)
            if resolved is None:
                raise NotImplementedError(f'Fused AllReduce+MhcPost binary unavailable for variant={variant}')
            artifact, entry, resources = resolved
            meta = self._p2p_meta(state, metas, source.numel(), use_blocks, source.device, extra_u64=extra_u64)
        base_tail = [residual.view(rows, 4, 4096), h_res.view(rows, 4, 4), h_post.view(rows, 4)]
        inputs = ([meta, routed, shared, topk_weights, inverse] if use_moe else [meta, source]) + base_tail
        input_names = (['meta', 'routed', 'shared', 'topk_weights', 'inverse'] if use_moe else ['meta', 'source']) + ['residual', 'h_res', 'h_post']
        outputs = [('y', (rows, 4, 4096), torch.bfloat16)]
        if use_pre4:
            inputs.extend([next_phi, tail_alpha, tail_bias, tail_gamma])
            input_names.extend(['phi', 'alpha', 'bias', 'gamma'])
            outputs.extend([('norm', (rows, 4096), torch.bfloat16), *_mx_tail_outputs(rows, tail_mode)])
        return CollectiveKernel(
            entry=entry, artifact=artifact, blocks=use_blocks, resources=resources, domain=domain,
            inputs=inputs, input_names=input_names, outputs=outputs, sync_all=False, fixed_vector_lanes=fixed,
        )

    def prepare_all_reduce(self, source, group, *, prepare_mhc_post: bool = False):
        if not self._eligible(source, group):
            raise NotImplementedError('A5 static AllReduce requires a supported tensor and HCCL AIV policy')
        blocks = _vector_core_count(self.device)
        payload_bytes = source.numel() * source.element_size()
        channel, p2p_blocks = self.p2p_channel(source, blocks, self.world, mhc_post=prepare_mhc_post)
        if channel in ('oneshot', 'twoshot'):
            use_blocks = p2p_blocks if channel == 'oneshot' else blocks
            with _LOCK:
                state, metas, domain, fixed = self._p2p_channel_state(group, channel)
                if state is not None:
                    if prepare_mhc_post and not _REUSE_ONLY.get():
                        self._resolve_mhc_post_binary(channel)
                    return self._p2p_kernel(state, metas, domain, source, use_blocks, fixed_vector_lanes=fixed)
        elif blocks > _P2P_MAX_BLOCKS and (_P2P_MAX_BYTES_OVERRIDE.get() or _P2P_TWOSHOT_MAX_BYTES_OVERRIDE.get()):
            logger.debug(
                'MK P2P override declined: blocks=%d exceeds fixed lane limit=%d, falling back to SDK AllReduce',
                blocks, _P2P_MAX_BLOCKS,
            )
        if self.aiv_allreduce is False:
            raise NotImplementedError('A5 static AllReduce requires a supported tensor and HCCL AIV policy')
        # Keep all lanes resident for SDK synchronization; only the data work
        # uses fewer lanes for medium TP8 BF16 messages.
        compute_blocks = 32 if (blocks == 64 and self.world == 8 and source.dtype == torch.bfloat16
                                and 48 * 1024 <= payload_bytes <= 384 * 1024) else blocks
        key = (source.dtype, source.numel(), blocks, compute_blocks)
        with _LOCK, torch.npu.device(source.device):
            if key in self._aiv_parameters:
                descriptor, entry, blocks, artifact, metadata, aiv_group = self._aiv_parameters[key]
                return CollectiveKernel(
                    entry=entry, artifact=artifact, blocks=blocks, resources=metadata, domain=aiv_group,
                    inputs=[descriptor, source], input_names=['context', 'source'],
                    outputs=[('sum', source.shape, source.dtype)], sync_all=True,
                )
            if self.aiv_allreduce is False:
                raise NotImplementedError('A5 static AllReduce requires HCCL AIV expansion on _aiv_group')
            if _REUSE_ONLY.get():
                raise NotImplementedError('A5 AllReduce tensor parameters were not prepared')
            if self._aiv_group is None:
                # Lite and ordinary HCCL replay have separate flag sequences.
                aiv_group = self._new_group(group, _AIV_EXPANSION, 32)
                mode = ctypes.c_int(-1)
                result = -1
                local_err = local_exc = None
                try:
                    aiv_comm = _hccl_comm_handle(aiv_group, source.device)
                    result = self._library.mk_sdk_hccl_query_mode(aiv_comm, ctypes.byref(mode))
                    if result != 0 or mode.value != _AIV_QUERY_MODE:
                        local_err = f'aiv_mode={mode.value}, query_result={result}'
                except Exception as exc:  # pylint: disable=broad-exception-caught
                    local_exc = exc
                    local_err = _aiv_setup_error(exc)
                outcomes = _agree_across_ranks(group, local_err)
                if any(err is not None for err in outcomes):
                    dist.destroy_process_group(aiv_group)
                    self.aiv_allreduce = False
                    if any(err and err.startswith('fatal:') for err in outcomes):
                        raise RuntimeError(f'SDK AIV AllReduce mode query failed across ranks: {outcomes}') from local_exc
                    logger.info('MK SDK AIV AllReduce disabled: ranks=%d, outcomes=%s',
                                self.world, outcomes)
                    raise NotImplementedError('A5 static AllReduce requires HCCL AIV expansion on _aiv_group')
                self._aiv_group = aiv_group
                self.aiv_allreduce = True
                logger.info('MK SDK AIV AllReduce enabled: ranks=%d, aiv_mode=%d',
                            self.world, mode.value)
            context, size = ctypes.c_void_p(), ctypes.c_uint64()
            algorithm = ctypes.create_string_buffer(256)
            library = self._library
            descriptor = entry = artifact = metadata = None
            local_err = local_exc = None
            try:
                try:
                    comm = _hccl_comm_handle(self._aiv_group, source.device)
                    result = library.mk_sdk_prepare_allreduce(comm, key[1], key[0] == torch.bfloat16,
                        compute_blocks, algorithm, ctypes.byref(context), ctypes.byref(size))
                    if result or not context.value or not size.value:
                        raise RuntimeError(f'SDK AllReduce preparation failed: error={result}, algorithm={algorithm.value!r}')
                    scheme = _AIV_REDUCTIONS.get(algorithm.value)
                    suffix = f'{scheme}_{str(source.dtype).removeprefix("torch.")}'
                    artifact = self._root / f'allreduce_{suffix}.bin'
                    if scheme is None or not artifact.is_file():
                        raise NotImplementedError(f'Missing SDK AllReduce device object for {algorithm.value!r}, {source.dtype}')
                    descriptor = torch.empty(size.value, dtype=torch.uint8, device=source.device)
                    # aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_DEVICE
                    result = library.aclrtMemcpy(descriptor.data_ptr(), size.value, context, size.value, 3)
                    if result:
                        raise RuntimeError(f'aclrtMemcpy for SDK AllReduce parameters failed: {result}')
                    entry = f'mk_sdk_allreduce_{suffix}'
                    metadata = child_vector_resources(artifact, entry, 0)
                finally:
                    if context.value and (result := library.aclrtFree(context)):
                        raise RuntimeError(f'aclrtFree for SDK AllReduce parameters failed: {result}')
            except Exception as exc:  # pylint: disable=broad-exception-caught
                local_exc = exc
                local_err = _aiv_setup_error(exc)
            outcomes = _agree_across_ranks(group, local_err)
            if any(err is not None for err in outcomes):
                if any(err and err.startswith('fatal:') for err in outcomes):
                    raise RuntimeError(f'SDK AIV AllReduce preparation failed across ranks: {outcomes}') from local_exc
                raise NotImplementedError(f'SDK AIV AllReduce preparation failed across ranks: {outcomes}')
            self._aiv_parameters[key] = descriptor, entry, blocks, artifact, metadata, self._aiv_group
            return CollectiveKernel(
                entry=entry, artifact=artifact, blocks=blocks, resources=metadata, domain=self._aiv_group,
                inputs=[descriptor, source], input_names=['context', 'source'],
                outputs=[('sum', source.shape, source.dtype)], sync_all=True,
            )

    def prepare_all_gather(self, source, group):
        eligible = self._eligible(source, group)
        size = source.numel() if hasattr(source, "numel") else 0
        elem_size = source.element_size() if hasattr(source, "element_size") else 0
        transfer_bytes = self.world * size * elem_size
        tier_mib = self._agree_domain_tier(
            group, source.dtype, eligible, transfer_bytes, source.device,
        )
        domain = self._domain(source.dtype, group, transfer_bytes, buffer_mib=tier_mib)
        with _LOCK:
            if size not in domain.counts:
                if _REUSE_ONLY.get():
                    raise NotImplementedError('A5 AllGather tensor count was not prepared')
                domain.counts[size] = torch.tensor([size], dtype=torch.int64, device=source.device)
                logger.info("MK CCU AllGather dtype=%s ranks=%d bytes=%d buffer_mib=%d",
                            source.dtype, self.world, transfer_bytes, domain.buffer_mib)
            count = domain.counts[size]
        return CollectiveKernel(
            entry=domain.entry, artifact=domain.artifact, blocks=1, resources=domain.facts, domain=domain,
            inputs=[source, domain.context, domain.tiling, count],
            input_names=['source', 'context', 'tiling', 'count'],
            outputs=[
                ('gathered', (self.world * source.shape[0], *source.shape[1:]), source.dtype),
                ('status', (4,), torch.int32),
            ],
            workspace=(1,), service=domain.owner,
        )
