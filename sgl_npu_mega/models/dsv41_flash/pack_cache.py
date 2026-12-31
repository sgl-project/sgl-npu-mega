"""Disk cache for DeepSeek-V4.1-Flash packed target weights.

The sym-288 MoE pack and the PA attention pack are deterministic for a
checkpoint, TP rank, and pack layout. They do not depend on the request, so a
later server start can reload the packed tensors instead of converting them
again. Scratch buffers and kernel pointer tables are rebuilt every process.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any

import torch

logger = logging.getLogger(__name__)

PACK_CACHE_VERSION = 1
# One TP8 rank stores about 36 GiB of packed target weights. Keep a margin so
# eight ranks can land on the same filesystem.
_MIN_FREE_BYTES = 320 * 1024**3


def _checkpoint_fingerprint(model_path: Path) -> str:
    index = model_path / "model.safetensors.index.json"
    digest = hashlib.sha256()
    digest.update(str(model_path.resolve()).encode())
    shard_names: list[str] = []
    if index.is_file():
        raw = index.read_bytes()
        digest.update(raw)
        stat = index.stat()
        digest.update(f"{stat.st_size}:{stat.st_mtime_ns}".encode())
        try:
            weight_map = json.loads(raw.decode("utf-8")).get("weight_map") or {}
            shard_names = sorted(set(weight_map.values()))
        except (UnicodeDecodeError, json.JSONDecodeError, AttributeError):
            shard_names = []
    if not shard_names:
        shard_names = sorted(p.name for p in model_path.glob("*.safetensors"))
    for name in shard_names:
        shard = model_path / name
        try:
            st = shard.stat()
        except OSError:
            continue
        digest.update(f"{name}:{st.st_size}:{st.st_mtime_ns}".encode())
    return digest.hexdigest()[:16]


def _free_bytes(path: Path) -> int:
    probe = path if path.exists() else path.parent
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    stat = os.statvfs(probe)
    return int(stat.f_bavail * stat.f_frsize)


def _writable_dir(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / f".dsv41_write_probe.{os.getpid()}"
        probe.touch(exist_ok=True)
        probe.unlink(missing_ok=True)
        return True
    except OSError:
        return False


def _candidate_cache_bases(model_path: Path) -> list[Path]:
    return [
        model_path.resolve().parent / ".dsv41_pack_cache",
        Path.home() / ".cache" / "dsv41_pack_cache",
        Path("/tmp/dsv41_pack_cache"),
    ]


def default_cache_base(model_path: str | Path) -> Path | None:
    """Pick a writable cache root with enough free space for the packed TP8 weights."""
    model_path = Path(model_path)
    for candidate in _candidate_cache_bases(model_path):
        if _writable_dir(candidate) and _free_bytes(candidate) >= _MIN_FREE_BYTES:
            return candidate
    return None


def _find_valid_readonly_root(
    bases: list[Path],
    fingerprint: str,
    rank: int,
    manifest: dict[str, Any],
) -> Path | None:
    for base in bases:
        root = base / fingerprint / f"v{PACK_CACHE_VERSION}" / f"rank{rank}"
        manifest_path = root / "manifest.json"
        if not manifest_path.is_file():
            continue
        try:
            saved = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if saved == manifest and any(root.glob("layer*.pt")):
            return root
    return None


class PackCache:
    """Per-rank cache of one target layer's packed weights."""

    def __init__(self, root: Path, manifest: dict[str, Any], *, writable: bool = True):
        self.root = root
        self.manifest = manifest
        self.writable = writable

    @classmethod
    def open(
        cls,
        model_path: str | Path,
        rank: int,
        *,
        world: int,
        flags: dict[str, Any],
    ) -> "PackCache | None":
        configured = os.environ.get("SGLANG_NPU_DSV41_PACK_CACHE", "")
        if configured in ("0", "off", "false"):
            return None
        model_path = Path(model_path)
        fingerprint = _checkpoint_fingerprint(model_path)
        manifest = {
            "version": PACK_CACHE_VERSION,
            "model": str(model_path.resolve()),
            "fingerprint": fingerprint,
            "rank": int(rank),
            "world": int(world),
            "flags": flags,
        }
        base: Path | None = None
        if configured:
            candidate = Path(configured)
            if _writable_dir(candidate):
                base = candidate
            else:
                ro_root = _find_valid_readonly_root([candidate], fingerprint, rank, manifest)
                if ro_root is not None:
                    logger.info(
                        "[sgl_npu_mega][dsv41] Using read-only pack cache at %s", ro_root
                    )
                    return cls(ro_root, manifest, writable=False)
                logger.warning(
                    "[sgl_npu_mega][dsv41] Pack cache %s is not writable; falling back",
                    candidate,
                )
        if base is None:
            base = default_cache_base(model_path)
        if base is None:
            ro_root = _find_valid_readonly_root(
                _candidate_cache_bases(model_path), fingerprint, rank, manifest
            )
            if ro_root is not None:
                logger.warning(
                    "[sgl_npu_mega][dsv41] Low free space (<%d GiB) on all cache candidates; "
                    "using existing cache read-only at %s",
                    _MIN_FREE_BYTES // (1024**3),
                    ro_root,
                )
                return cls(ro_root, manifest, writable=False)
            logger.warning(
                "[sgl_npu_mega][dsv41] No writable pack cache directory with >=%d GiB free; "
                "disabling new cache writes",
                _MIN_FREE_BYTES // (1024**3),
            )
            return None
        root = base / fingerprint / f"v{PACK_CACHE_VERSION}" / f"rank{rank}"
        try:
            root.mkdir(parents=True, exist_ok=True)
            for stale in root.glob("*.tmp"):
                stale.unlink(missing_ok=True)
            manifest_path = root / "manifest.json"
            if manifest_path.is_file():
                try:
                    saved = json.loads(manifest_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    saved = None
                if saved != manifest:
                    for stale in root.glob("layer*.pt"):
                        stale.unlink(missing_ok=True)
            _atomic_write_text(manifest_path, json.dumps(manifest, sort_keys=True))
        except OSError as exc:
            logger.warning(
                "[sgl_npu_mega][dsv41] Pack cache init failed at %s (%s); disabling cache",
                root,
                exc,
            )
            return None
        return cls(root, manifest, writable=True)

    def layer_path(self, layer_id: int) -> Path:
        return self.root / f"layer{layer_id:02d}.pt"

    def load_layer(self, layer_id: int, device: torch.device) -> dict[str, torch.Tensor] | None:
        path = self.layer_path(layer_id)
        if not path.is_file():
            return None
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
        except Exception:
            return None
        if not isinstance(payload, dict) or not payload:
            return None
        loaded: dict[str, torch.Tensor] = {}
        for name, tensor in payload.items():
            if not isinstance(tensor, torch.Tensor):
                return None
            loaded[name] = tensor.to(device=device).contiguous()
        return loaded

    def save_layer(self, layer_id: int, tensors: dict[str, torch.Tensor]) -> None:
        if not self.writable:
            return
        path = self.layer_path(layer_id)
        tmp = path.with_suffix(".pt.tmp")
        cpu_payload = {
            name: tensor.detach().to("cpu").contiguous() for name, tensor in tensors.items()
        }
        try:
            torch.save(cpu_payload, tmp)
            tmp.replace(path)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
