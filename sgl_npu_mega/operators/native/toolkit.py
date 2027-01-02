"""Read Ascend950 capability metadata shared by native operator contracts."""

from functools import cache
import json
from pathlib import Path

from sgl_npu_mega.paths import active_toolkit_root as active_toolkit_root

__all__ = ["active_toolkit_root", "toolkit_op_supports"]


@cache
def toolkit_op_supports(
    toolkit_path: str,
    op_name: str,
    *,
    attrs: tuple[str, ...] = (),
    inputs: tuple[str, ...] = (),
    cfg_glob: str = "*-ops-info*.json",
) -> bool:
    """Check whether built-in Ascend950 CANN OPP metadata advertises ``op_name`` with required attrs/inputs."""
    if not toolkit_path or not (root := Path(toolkit_path)).is_dir():
        return False
    cfg_dir = root / "opp/built-in/op_impl/ai_core/tbe/config/ascend950"
    for cfg in sorted(cfg_dir.glob(cfg_glob)):
        try:
            metadata = json.loads(cfg.read_text(encoding="utf-8", errors="ignore"))
            if not isinstance(metadata, dict):
                continue
            entry = metadata.get(op_name)
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(entry, dict) or not isinstance(entry.get("attr", {}), dict):
            continue
        supported_attrs = {s.strip() for s in str(entry.get("attr", {}).get("list", "")).split(",") if s.strip()}
        supported_inputs = {str(v.get("name", "")).strip() for k, v in entry.items() if k.startswith("input") and isinstance(v, dict)}
        return supported_attrs.issuperset(attrs) and supported_inputs.issuperset(inputs)
    return False
