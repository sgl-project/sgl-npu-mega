"""Device capabilities and AscendC capture probes shared across operator providers."""

import ctypes
import re
from functools import cache

import torch

_FATAL_DEVICE_RE = re.compile(r"out of memory|\boom\b|device-side assert|aclrt", re.IGNORECASE)


def is_fatal_device_error(exc: BaseException) -> bool:
    """Return True for non-recoverable OOM/ACLRT/device errors along the exception chain (word-bounded to avoid false positives like room/boom)."""
    oom_type = getattr(torch, "OutOfMemoryError", None)
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, MemoryError) or (oom_type is not None and isinstance(cur, oom_type)):
            return True
        if isinstance(cur, Exception) and _FATAL_DEVICE_RE.search(str(cur)):
            return True
        cur = cur.__cause__ if cur.__cause__ is not None else cur.__context__
    return False


def _vector_core_count(device=None):
    """Query once per resolved NPU, even when the current device changes."""
    if device is None:
        device = torch.npu.current_device()
    return _query_vector_core_count(device)


@cache
def _query_vector_core_count(device):
    acl = ctypes.CDLL('libascendcl.so')
    fn = acl.aclrtGetDeviceInfo
    fn.argtypes = [ctypes.c_uint32, ctypes.c_int32, ctypes.POINTER(ctypes.c_int64)]
    fn.restype = ctypes.c_int
    count = ctypes.c_int64()
    rc = int(fn(int(device), 201, ctypes.byref(count)))
    if rc or count.value <= 0:
        if rc == 100001:
            raise RuntimeError(f'aclrtGetDeviceInfo failed for NPU {device} (rc={rc}, count={count.value})')
        raise RuntimeError(f'Cannot query AIV core count for NPU {device} (rc={rc}, count={count.value})')
    return count.value


def safe_vector_core_count(device, *, default: int = 1) -> int:
    """Query VectorCore count with fallback on non-fatal probe errors, propagating fatal device errors."""
    dev_index = device.index if isinstance(device, torch.device) else device
    try:
        return max(1, int(_vector_core_count(dev_index)))
    except (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError) as exc:
        if is_fatal_device_error(exc):
            raise
        return default


def available_vector_cores(device, *kernels):
    """Check A5 device and kernel objects before capture and return available VectorCore count; propagate fatal device errors."""
    from sgl_npu_mega.operators.ascendc._payload import has_kernels

    if device.type != "npu" or not has_kernels(*kernels):
        return 0
    try:
        if not torch.npu.get_device_name(device.index).startswith("Ascend950"):
            return 0
        return max(0, int(_vector_core_count(device.index)))
    except (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError) as exc:
        if is_fatal_device_error(exc):
            raise
        return 0


def capture_releases_intermediate(capture) -> bool:
    """Return whether the BladeRT capture session releases intermediate tensor storage."""
    return bool(capture is not None and getattr(capture, "_release_intermediate_storage", False))


def in_native_capture(capture=None) -> bool:
    """Return True if an explicit capture handle was given or a BladeRT native capture context is active."""
    if capture is not None:
        return True
    try:
        from bladert.graph.capture import current_capture

        return current_capture() is not None
    except Exception:
        return False


def is_contig_tensor(t, dtype=None, *, ndim=None, shape=None, device=None) -> bool:
    """Validate dtype, rank, shape, and device of a zero-offset contiguous tensor."""
    if not (isinstance(t, torch.Tensor) and t.is_contiguous() and not t.storage_offset()):
        return False
    if dtype is not None:
        if isinstance(dtype, tuple):
            if t.dtype not in dtype:
                return False
        elif t.dtype != dtype:
            return False
    if ndim is not None and t.ndim != ndim:
        return False
    if shape is not None and tuple(t.shape) != shape:
        return False
    if device is not None and t.device != device:
        return False
    return True


def is_valid_fp32_eps(v, *, allow_zero: bool = False) -> bool:
    """Validate a normal positive FP32 epsilon constant (optionally allowing 0.0)."""
    if not isinstance(v, float):
        return False
    limits = torch.finfo(torch.float32)
    return (allow_zero and v == 0.0) or (limits.tiny <= v <= limits.max)
