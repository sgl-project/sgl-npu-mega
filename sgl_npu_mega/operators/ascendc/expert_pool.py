"""Native A5 children for the expert-pool bias and row selection."""

import fcntl
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile

import torch

from sgl_npu_mega.paths import cann_arch_prefix


TOP_K = 8
EXPERTS = 256
EXPERT_TILE = 32


def compile_children(cann, rows):
    if rows <= 0:
        raise ValueError("Expert pooling requires a positive row count")
    return _compile_children(cann, rows, cann_arch_prefix())


@lru_cache(maxsize=64)
def _compile_children(cann, rows, arch):
    from bladert.graph.compile.cache_paths import CACHE_ROOT

    source = Path(__file__).parent / "src" / "expert_pool" / "expert_pool.cpp"
    tool_dir = cann / "tools/bisheng_compiler/bin"
    compiler = tool_dir / "ccec"
    sdk = cann / "compiler/tikcpp/tikcfw"
    includes = [
        sdk, sdk / "impl", sdk / "interface", sdk / "lib", sdk / "tiling",
        cann / "include", cann / arch / "include",
    ]
    limits = {
        "POOL_ROWS": rows,
        "SELECT_BLOCKS": min(8, rows),
        "POOL_TOP_K": TOP_K,
        "POOL_EXPERTS": EXPERTS,
        "POOL_EXPERT_TILE": EXPERT_TILE,
    }
    entries = (f"mk_expert_pool_bias_r{rows}", f"mk_expert_pool_select_r{rows}")
    code = source.read_bytes()
    tool = compiler.stat()
    metadata = (str(cann), arch, tool.st_size, tool.st_mtime_ns, limits)
    key = hashlib.sha256(code + Path(__file__).read_bytes() + repr(metadata).encode()).hexdigest()
    root = CACHE_ROOT / "expert_pool" / key
    root.mkdir(parents=True, exist_ok=True)
    binary = root / "pool.bin"
    with (root / "compile.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not binary.is_file():
            with tempfile.TemporaryDirectory(prefix="build-", dir=root) as work:
                work = Path(work)
                specialized = work / source.name
                specialized.write_text(
                    code.decode().replace("mk_expert_pool_bias", entries[0])
                    .replace("mk_expert_pool_select", entries[1])
                )
                obj = work / "pool.o"
                staged = work / binary.name
                subprocess.run([
                    str(compiler), "-O2", "-xcce", "-std=c++17", "-c", "--cce-aicore-only",
                    "--cce-aicore-arch=dav-c310-vec", "--cce-auto-sync=off", "-D__AIV__",
                    *[f"-I{path}" for path in includes],
                    *[f"-D{name}={value}" for name, value in limits.items()],
                    str(specialized), "-o", str(obj),
                ], check=True, capture_output=True, text=True, timeout=90)
                subprocess.run([
                    str(tool_dir / "ld.lld"), "-m", "aicorelinux", "-Ttext=0", "-static",
                    "--no-undefined", str(obj), "-o", str(staged),
                ], check=True, capture_output=True, text=True, timeout=90)
                staged.replace(binary)
    return binary, entries


def _record(capture, inputs, outputs, *, select):
    from bladert.graph.capture import UnsupportedNativeCapture

    # These tensors are passed as raw pointers to fixed-layout AscendC kernels.
    rows = inputs[0].shape[0] if inputs[0].ndim == 2 else 0
    device = inputs[0].device
    if rows <= 0 or device.type != "npu":
        raise UnsupportedNativeCapture("Expert pooling requires a nonempty 2D NPU routing tensor")
    ids = (torch.int32, (rows, TOP_K))
    weights = (torch.float32, (rows, TOP_K))
    votes = (torch.int32, (rows,))
    bias = (torch.float32, (EXPERTS,))
    if select:
        names = ("native_weights", "native_ids", "restricted_weights", "restricted_ids", "votes", "bias")
        output_names = ("weights", "ids")
        layout = (weights, ids, weights, ids, votes, bias, weights, ids)
        blocks = min(8, rows)
        label = "ExpertPoolSelect"
    else:
        names = ("expert_ids", "votes", "bias")
        output_names = ("masked_bias",)
        layout = (ids, votes, bias, bias)
        blocks = EXPERTS // EXPERT_TILE
        label = "ExpertPoolBias"
    for name, tensor, (dtype, shape) in zip(names + output_names, inputs + outputs, layout, strict=True):
        if (
            tensor.device != device or tensor.dtype != dtype
            or tensor.shape != shape or not tensor.is_contiguous()
        ):
            raise UnsupportedNativeCapture(f"{label} requires contiguous {name} {dtype} {shape} on {device}")

    cann = os.getenv("ASCEND_HOME_PATH") or os.getenv("ASCEND_TOOLKIT_HOME")
    if not cann:
        raise UnsupportedNativeCapture("Expert pooling needs ASCEND_HOME_PATH or ASCEND_TOOLKIT_HOME")
    try:
        artifact, entries = compile_children(Path(cann), rows)
    except (OSError, subprocess.SubprocessError) as error:
        detail = getattr(error, "stderr", None) or str(error)
        raise UnsupportedNativeCapture(f"A5 expert-pool compilation failed: {detail}") from error

    from bladert.graph.capture.node import OpNode
    from bladert.graph.compile.native_child import native_kernel_bundle

    entry = entries[1 if select else 0]
    plan = {
        "version": 1,
        "inputs": list(names),
        "repeat": blocks,
        "outputs": [
            dict(name=name, dtype=str(tensor.dtype).removeprefix("torch."),
                 shape=tuple(tensor.shape), sizes=tuple(tensor.shape))
            for name, tensor in zip(output_names, outputs, strict=True)
        ],
    }
    bundle = native_kernel_bundle(artifact, {
        "abi": 4,
        "tile_plan": plan,
        "kernel": dict(name=entry, kernel_type="vector", blocks=blocks, workspace_sizes=()),
    })
    return capture.record(OpNode.from_capture(label, list(inputs), list(outputs), bundle))


def pool_bias(expert_ids, votes, bias):
    from bladert.graph.capture import current_capture

    capture = current_capture()
    if capture is not None:
        return _record(
            capture, (expert_ids, votes, bias), (torch.empty_like(bias),),
            select=False,
        )
    active = torch.arange(TOP_K, device=votes.device) < votes[:, None]
    counts = torch.zeros_like(bias, dtype=torch.int32)
    counts.scatter_add_(0, expert_ids.flatten().long(), active.flatten().int())
    return bias.masked_fill(counts == 0, float("-inf"))


def select_restricted(native_weights, native_ids, restricted_weights, restricted_ids, votes, masked_bias):
    from bladert.graph.capture import current_capture

    capture = current_capture()
    if capture is not None:
        return _record(
            capture, (native_weights, native_ids, restricted_weights, restricted_ids, votes, masked_bias),
            (torch.empty_like(native_weights), torch.empty_like(native_ids)),
            select=True,
        )
    enough_experts = (masked_bias != float("-inf")).sum() >= TOP_K
    restricted = ((votes >= 0) & (votes < TOP_K) & enough_experts)[:, None]
    return (
        torch.where(restricted, restricted_weights, native_weights),
        torch.where(restricted, restricted_ids, native_ids),
    )
