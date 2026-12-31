# SPDX-License-Identifier: Apache-2.0
"""Shared BladeRT ABI-4 bit-packing, ELF resolution, and capture helpers for DeepSeek-V4.1-Flash."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import os
from pathlib import Path
import struct
from typing import Any

DSV41_HIDDEN = 5120
DSV41_HC_STREAMS = 4
DSV41_WORLD = 8
PK_IO_CAPACITY = 32
MAX_NODE_IO_SLOTS = 24
DEFAULT_BLOCKS = 32

_U64_MASK = (1 << 64) - 1
_I64_SIGN_BIT = 1 << 63
_I64_MOD = 1 << 64


def as_u64(val: int) -> int:
    """Bit-cast signed or unsigned int to canonical unsigned 64-bit ``[0, 2^64)``."""
    return int(val) & _U64_MASK


def u64_to_i64(val: int) -> int:
    """Two's-complement bit-cast ``uint64`` -> signed ``int64`` for BladeRT ``DType.I64``."""
    u = int(val) & _U64_MASK
    return u - _I64_MOD if u >= _I64_SIGN_BIT else u


def i64_to_u64(val: int) -> int:
    """Reinterpret signed ``int64`` as unsigned 64-bit integer."""
    return int(val) & _U64_MASK


def f32_to_u32(val: float) -> int:
    """Encode Python float as IEEE-754 binary32 unsigned 32-bit bits."""
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def u32_to_f32(bits: int) -> float:
    """Decode IEEE-754 binary32 unsigned 32-bit bits to Python float."""
    return struct.unpack("<f", struct.pack("<I", int(bits) & 0xFFFFFFFF))[0]


def pack_u32_pair(lo: int, hi: int) -> int:
    """Pack two unsigned 32-bit integers into one unsigned 64-bit word."""
    return (int(lo) & 0xFFFFFFFF) | ((int(hi) & 0xFFFFFFFF) << 32)


def ptr_of(val: Any) -> int:
    """Return device pointer as ``uint64`` for ``None`` (0), non-negative ``int``, or Tensor."""
    if val is None:
        return 0
    if isinstance(val, int):
        if val < 0:
            raise ValueError(f"Device pointer must be non-negative, got {val}")
        return val & _U64_MASK
    data_ptr = getattr(val, "data_ptr", None)
    if callable(data_ptr):
        return int(data_ptr()) & _U64_MASK
    raise TypeError(f"Expected int, None, or Tensor with data_ptr(), got {type(val).__name__}")


def norm_windows(windows: Sequence[Any] | None, *, required: bool) -> list[int]:
    """Validate and convert 8 DirectReduce UB_MEM window addresses to ``uint64``."""
    if not required:
        return [0] * DSV41_WORLD
    if windows is None or len(windows) != DSV41_WORLD:
        raise ValueError(f"windows must provide {DSV41_WORLD} DirectReduce UB_MEM pointers")
    ptrs = [ptr_of(w) for w in windows]
    if any(p == 0 for p in ptrs):
        raise ValueError("all 8 DirectReduce UB_MEM windows must be non-null")
    return ptrs


def dtype_name(tensor: Any) -> str:
    """Return normalized dtype name (e.g. ``int64``, ``bfloat16``)."""
    return str(tensor.dtype).removeprefix("torch.")


def check_contiguous(name: str, tensor: Any) -> None:
    """Raise ``ValueError`` when a tensor is non-contiguous."""
    is_contig = getattr(tensor, "is_contiguous", None)
    if callable(is_contig) and not is_contig():
        raise ValueError(f"{name} must be contiguous")


def desc_u64_to_tensor(words: Sequence[int], *, device: Any = None) -> Any:
    """Materialize packed ``uint64`` descriptor words as contiguous ``torch.int64``."""
    import torch  # pylint: disable=import-outside-toplevel

    return torch.tensor([u64_to_i64(w) for w in words], dtype=torch.int64, device=device).contiguous()


def alloc_like(ref: Any, shape: Sequence[int], dt_name: str) -> Any:
    """Allocate an output tensor on ``ref.device`` (or via mock factory in CPU-only tests)."""
    if callable(getattr(ref, "new_empty", None)):
        import torch  # pylint: disable=import-outside-toplevel

        return torch.empty(tuple(shape), dtype=getattr(torch, dt_name), device=ref.device)
    factory = getattr(ref, "_mock_empty", None)
    if callable(factory):
        return factory(tuple(shape), dt_name)
    raise TypeError(f"Cannot allocate output tensor from reference type {type(ref).__name__}")


def resolve_dsv41_elf(
    kernel_name: str,
    elf_path: str | Path | None = None,
    *,
    env_var: str | None = None,
) -> Path:
    """Locate ``<kernel_name>.o`` via explicit path, env override, package output, or dev tree."""
    candidates: list[Path] = []
    if elf_path is not None:
        candidates.append(Path(elf_path))
    for var in (env_var, f"MK_{kernel_name.upper()}_ELF"):
        if var:
            val = os.environ.get(var)
            if val:
                candidates.append(Path(val))
    for dir_var, sub in (("MK_DRAFT_NATIVE_DIR", ()), ("MEGA_KERNEL_HOME", ("kernels",))):
        dval = os.environ.get(dir_var)
        if dval:
            candidates.append(Path(dval).joinpath(*sub, f"{kernel_name}.o"))
    try:
        from sgl_npu_mega.operators.ascendc._payload import ASCENDC_OPS  # pylint: disable=import-outside-toplevel

        ascendc_file = getattr(ASCENDC_OPS, "__file__", None)
        if ascendc_file:
            candidates.append(Path(ascendc_file).resolve().parent / "kernels" / f"{kernel_name}.o")
    except Exception:  # pylint: disable=broad-exception-caught
        pass
    pkg_root = Path(__file__).resolve().parents[2]
    candidates.append(pkg_root / "output" / "ascendc" / "kernels" / f"{kernel_name}.o")
    candidates.append(pkg_root.parent / "output" / "ascendc" / "kernels" / f"{kernel_name}.o")

    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"{kernel_name}.o not found (searched: {searched})")


def make_mix_manifest(  # pylint: disable=too-many-arguments
    kernel_name: str,
    inputs: Sequence[str],
    outputs: Sequence[tuple[str, str, Sequence[int]]],
    *,
    blocks: int = DEFAULT_BLOCKS,
    workspace_sizes: Sequence[int] = (),
    sync_all: bool = True,
    no_dcci: bool = True,
) -> dict[str, Any]:
    """Build a BladeRT ABI-4 full-chip MIX manifest and validate its IO slot budget."""
    blk = int(blocks)
    if not 32 <= blk <= 64:
        raise ValueError(f"blocks must be in [32, 64] for full-chip MIX, got {blk}")
    ws_list = [int(s) for s in workspace_sizes if int(s) > 0]
    total_ios = len(inputs) + len(outputs) + len(ws_list)
    if total_ios > MAX_NODE_IO_SLOTS:
        raise ValueError(
            f"{kernel_name} uses {total_ios} IO slots (limit {MAX_NODE_IO_SLOTS} << PK_IO_CAPACITY={PK_IO_CAPACITY})"
        )
    return {
        "abi": 4,
        "kernel": {
            "name": kernel_name,
            "op_name": kernel_name,
            "kernel_type": "mix",
            "blocks": blk,
            "workspace_sizes": ws_list,
            "sync_all": bool(sync_all),
            "no_dcci": bool(no_dcci),
        },
        "tile_plan": {
            "version": 1,
            "inputs": list(inputs),
            "repeat": blk,
            "outputs": [
                {
                    "name": out_name,
                    "dtype": dt,
                    "shape": [int(d) for d in shape],
                    "sizes": [int(d) for d in shape],
                }
                for out_name, dt, shape in outputs
            ],
        },
    }


def build_native_bundle(
    elf_path: str | Path,
    manifest: dict[str, Any],
    *,
    reuse_workspace: bool = False,
    bundle_factory: Callable[..., Any] | None = None,
) -> Any:
    """Wrap an ELF binary + ABI-4 manifest in a BladeRT ``native_kernel_bundle``."""
    if bundle_factory is None:
        from bladert.graph.compile.native_child import native_kernel_bundle  # pylint: disable=import-outside-toplevel

        bundle_factory = native_kernel_bundle
    return bundle_factory(Path(elf_path), manifest, reuse_workspace=reuse_workspace)


def record_abi4_op(  # pylint: disable=too-many-arguments
    capture: Any,
    kernel_name: str,
    manifest: dict[str, Any],
    inputs: Sequence[Any],
    outputs: Sequence[Any],
    *,
    elf_path: str | Path | None = None,
    reuse_workspace: bool | None = None,
    tp_group: Any = None,
    control_predecessors: Sequence[int] = (),
    retain_indices: Sequence[int] = (),
    bundle_factory: Callable[..., Any] | None = None,
    op_node_cls: Any = None,
) -> Any:
    """Build bundle, emit an ``OpNode`` into ``capture``, and retain requested outputs."""
    if capture is None:
        raise ValueError(f"{kernel_name} requires an active MegaCapture")
    resolved = (
        Path(elf_path)
        if (elf_path is not None and bundle_factory is not None)
        else resolve_dsv41_elf(kernel_name, elf_path)
    )
    use_reuse = (
        bool(manifest["kernel"]["workspace_sizes"])
        if reuse_workspace is None
        else bool(reuse_workspace)
    )
    bundle = build_native_bundle(
        resolved, manifest, reuse_workspace=use_reuse, bundle_factory=bundle_factory
    )
    if op_node_cls is None:
        from bladert.graph.capture.node import OpNode  # pylint: disable=import-outside-toplevel

        op_node_cls = OpNode
    in_list = list(inputs)
    out_list = list(outputs)
    node = op_node_cls.from_capture(kernel_name, in_list, out_list, bundle)
    if control_predecessors and tp_group is None:
        node.control_predecessors = tuple(int(p) for p in control_predecessors)
    if tp_group is not None:
        capture.record_collective(node, tp_group, "dsv41_mte", "dsv41_native")
        recorded = node.outputs[0] if len(node.outputs) == 1 else tuple(node.outputs)
    else:
        recorded = capture.record(node)
    for idx in retain_indices:
        capture.retain_output(out_list[idx])
    return recorded
