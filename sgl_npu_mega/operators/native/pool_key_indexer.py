"""CANN PoolKeyIndexer contract for paged BF16 and FP8 index caches (with AIV1 cross-core flag-drain overlay)."""

import errno
from functools import cache
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
import re
import shutil
import uuid

from bladert.graph.capture import UnsupportedNativeCapture

from ._helpers import a5_op, derive_op
from .toolkit import active_toolkit_root

logger = logging.getLogger(__name__)

_PKI_ARCH35_REL = (
    "opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc/"
    "pool_key_indexer/op_kernel/arch35/pool_key_indexer_kernel_arch35.h"
)
_PKI_FRONTEND_REL = "opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/dynamic/pool_key_indexer.py"
_PKI_SRC_DIR_REL = "opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc/pool_key_indexer"
_PKI_COMMON_DIR_REL = "opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc/common"
_PKI_CONFIG_GLOB = "opp/built-in/op_impl/ai_core/tbe/config/ascend950/*-ops-info*.json"
_PKI_VENDOR_NS = "mk_pki_flag_drain_impl"
_PKI_STAGED_HEADER_REL = (
    Path("op_impl/ai_core/tbe")
    / _PKI_VENDOR_NS
    / "ascendc/pool_key_indexer/op_kernel/arch35/pool_key_indexer_kernel_arch35.h"
)
_PKI_STAGED_FRONTEND_REL = Path("op_impl/ai_core/tbe") / _PKI_VENDOR_NS / "dynamic/pool_key_indexer.py"
_PKI_STAGED_COMMON_REL = Path("op_impl/ai_core/tbe") / _PKI_VENDOR_NS / "ascendc/common"
_PKI_STAGED_CONFIG_REL = Path("op_impl/ai_core/tbe/config/ascend950/aic-ascend950-ops-info.json")
_PKI_KERNEL_SUB_REL = Path("op_impl/ai_core/tbe") / _PKI_VENDOR_NS / "ascendc/pool_key_indexer"

# In CANN 9.2.0/9.2.1, PoolKeyIndexerKernel::ProcessMain() emits CROSS_VC_EVENT+{0,1}
# from both AIV0 and AIV1 (AIV1 maps to +AIV0_AIV1_OFFSET on AIC, i.e., flags 16/17),
# but the AIC epilogue only drains AIV0 flags {0,1} and omits AIV1 flags {16,17}.
# Inside a persistent megakernel, those unconsumed AIV1 credits carry over to subsequent
# layers/ops on the same cores and cause non-deterministic AIC/AIV1 races on odd AIV rows.
_AIV1_DRAIN_LINES = (
    "        CrossCoreWaitFlag<PkiCommon::ConstInfo::PKI_SYNC_MODE4, PIPE_FIX>(\n"
    "            PkiCommon::ConstInfo::CROSS_VC_EVENT + 0 + PkiCommon::ConstInfo::AIV0_AIV1_OFFSET);\n"
    "        CrossCoreWaitFlag<PkiCommon::ConstInfo::PKI_SYNC_MODE4, PIPE_FIX>(\n"
    "            PkiCommon::ConstInfo::CROSS_VC_EVENT + 1 + PkiCommon::ConstInfo::AIV0_AIV1_OFFSET);\n"
)
_PKI_LEAK_921 = (
    "    if ASCEND_IS_AIC {\n"
    "        matmulService.FreeEventID();\n"
    "        CrossCoreWaitFlag<PkiCommon::ConstInfo::PKI_SYNC_MODE4, PIPE_FIX>(PkiCommon::ConstInfo::CROSS_VC_EVENT + 0);\n"
    "        CrossCoreWaitFlag<PkiCommon::ConstInfo::PKI_SYNC_MODE4, PIPE_FIX>(PkiCommon::ConstInfo::CROSS_VC_EVENT + 1);\n"
    "    }"
)
_PKI_LEAK_920 = (
    "    if ASCEND_IS_AIV {\n"
    "        vectorService.FreeEventID();\n"
    "    } else {\n"
    "        matmulService.FreeEventID();\n"
    "        CrossCoreWaitFlag<PkiCommon::ConstInfo::PKI_SYNC_MODE4, PIPE_FIX>(PkiCommon::ConstInfo::CROSS_VC_EVENT + 0);\n"
    "        CrossCoreWaitFlag<PkiCommon::ConstInfo::PKI_SYNC_MODE4, PIPE_FIX>(PkiCommon::ConstInfo::CROSS_VC_EVENT + 1);\n"
    "    }"
)
_PKI_PATCH_RULES = (
    (_PKI_LEAK_921, _PKI_LEAK_921[:-5] + _AIV1_DRAIN_LINES + "    }"),
    (_PKI_LEAK_920, _PKI_LEAK_920[:-5] + _AIV1_DRAIN_LINES + "    }"),
)

_RE_PROCESS_MAIN = re.compile(r"ProcessMain\s*\(\s*\)\s*\{")
_RE_VC_SET = re.compile(r"CrossCoreSetFlag\s*<[^>]*>\s*\([^;]*CROSS_VC_EVENT\b")
_RE_AIV1_WAIT_0 = re.compile(
    r"CrossCoreWaitFlag\s*<[^>]*>\s*\([^;]*CROSS_VC_EVENT\s*\+\s*0\s*\+[^;]*AIV0_AIV1_OFFSET"
)
_RE_AIV1_WAIT_1 = re.compile(
    r"CrossCoreWaitFlag\s*<[^>]*>\s*\([^;]*CROSS_VC_EVENT\s*\+\s*1\s*\+[^;]*AIV0_AIV1_OFFSET"
)
_RACE_ERRNOS = frozenset(
    code for code in (errno.EEXIST, errno.ENOTEMPTY, errno.ENOTDIR, errno.EACCES) if code is not None
)


def _overlay_cache_base() -> Path:
    try:
        from bladert.graph.compile.cache_paths import CACHE_ROOT
    except ImportError:
        CACHE_ROOT = (Path.home() / ".cache" / "megakernel").resolve()
    return CACHE_ROOT / "vendor_overlays"


def _find_builtin_pki_entry(cann: Path):
    for path in sorted(cann.glob(_PKI_CONFIG_GLOB)):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict) and "PoolKeyIndexer" in data:
            return data["PoolKeyIndexer"]
    return None


def _process_main_scope(header_text: str) -> str:
    match = _RE_PROCESS_MAIN.search(header_text)
    if match is None:
        return header_text
    start = match.start()
    end = header_text.find("\n}", match.end())
    return header_text[start:] if end == -1 else header_text[start : end + 2]


def _inspect_pki_header(header_text: str) -> tuple[str, str | None]:
    """Classify built-in PoolKeyIndexer ProcessMain() as ('patch', fixed), ('clean', None), or ('unsafe', reason)."""
    scope = _process_main_scope(header_text)
    for leak_block, fixed_block in _PKI_PATCH_RULES:
        if scope.count(leak_block) == 1 and header_text.count(leak_block) == 1:
            return "patch", header_text.replace(leak_block, fixed_block, 1)
    if not _RE_VC_SET.search(scope):
        return "clean", None
    if _RE_AIV1_WAIT_0.search(scope) and _RE_AIV1_WAIT_1.search(scope):
        return "clean", None
    return "unsafe", "ProcessMain emits CROSS_VC_EVENT+{0,1} without recognizable AIV1 flag-drain epilogue"


def _pki_overlay_plan(cann: Path):
    """Inspect CANN PoolKeyIndexer sources and return (status, payload_or_reason)."""
    header = cann / _PKI_ARCH35_REL
    if not header.is_file():
        return "missing", f"missing built-in PoolKeyIndexer header at {header}"
    try:
        header_text = header.read_text(encoding="utf-8", errors="surrogateescape")
    except OSError as exc:
        return "unsafe", f"cannot read built-in PoolKeyIndexer header: {exc}"
    status, payload = _inspect_pki_header(header_text)
    if status != "patch":
        return status, payload
    frontend = cann / _PKI_FRONTEND_REL
    src_dir = cann / _PKI_SRC_DIR_REL
    common_dir = cann / _PKI_COMMON_DIR_REL
    if not (frontend.is_file() and src_dir.is_dir() and common_dir.is_dir()):
        return "unsafe", "missing built-in PoolKeyIndexer frontend, source, or common directory for overlay"
    entry = _find_builtin_pki_entry(cann)
    if entry is None:
        return "unsafe", "missing PoolKeyIndexer entry in CANN ascend950 ops-info registry"
    return "patch", (frontend, src_dir, common_dir, entry, payload)


def pki_flag_drain_status(toolkit_path: str | None = None) -> dict[str, object]:
    """Read-only diagnostic status of built-in CANN PoolKeyIndexer AIV1 flag-drain compatibility."""
    root = active_toolkit_root() if toolkit_path is None else toolkit_path
    if not root or not (cann := Path(root).expanduser().resolve()).is_dir():
        return {"cann_root": None, "required": None, "status": "missing", "reason": "CANN toolkit root not found"}
    status, payload = _pki_overlay_plan(cann)
    if status == "patch":
        return {"cann_root": str(cann), "required": True, "status": "patch", "reason": None}
    if status == "clean":
        return {"cann_root": str(cann), "required": False, "status": "clean", "reason": None}
    return {"cann_root": str(cann), "required": None, "status": status, "reason": str(payload)}


def _validate_overlay(target: Path, fixed_header: str) -> bool:
    if not (
        (target / ".ready").is_file()
        and (target / _PKI_STAGED_CONFIG_REL).is_file()
        and (target / _PKI_STAGED_FRONTEND_REL).is_file()
        and (target / _PKI_STAGED_COMMON_REL).is_dir()
        and (target / _PKI_KERNEL_SUB_REL).is_dir()
    ):
        return False
    header_path = target / _PKI_STAGED_HEADER_REL
    try:
        return header_path.is_file() and header_path.read_text(encoding="utf-8", errors="surrogateescape") == fixed_header
    except OSError:
        return False


def _overlay_digest(cann: Path, frontend: Path, src_dir: Path, common_dir: Path, entry, fixed_header: str) -> str:
    hasher = sha256()
    for part in (str(cann), _PKI_VENDOR_NS, json.dumps(entry, sort_keys=True, separators=(",", ":")), fixed_header):
        hasher.update(part.encode("utf-8", errors="surrogateescape"))
        hasher.update(b"\0")
    hasher.update(frontend.read_bytes())
    hasher.update(b"\0")
    for prefix, base_dir, pattern in (("src", src_dir, "*"), ("common", common_dir, "*.h")):
        for path in sorted(base_dir.rglob(pattern)):
            if path.is_file():
                rel = f"{prefix}/{path.relative_to(base_dir).as_posix()}"
                hasher.update(rel.encode("utf-8", errors="surrogateescape"))
                hasher.update(b"\0")
                hasher.update(path.read_bytes())
                hasher.update(b"\0")
    return hasher.hexdigest()[:16]


@cache
def _builtin_pki_flag_drain_vendor_opp():
    """Stage a minimal vendor OPP overlay draining AIV1 CrossCore flags when built-in CANN leaks them.

    Note: assumes the active CANN toolkit root does not change within a serving process.
    """
    root = active_toolkit_root()
    if not root or not (cann := Path(root).expanduser().resolve()).is_dir():
        raise UnsupportedNativeCapture("PoolKeyIndexer persistent capture requires a valid CANN toolkit root")
    status, payload = _pki_overlay_plan(cann)
    if status == "clean":
        return None
    if status != "patch":
        raise UnsupportedNativeCapture(f"PoolKeyIndexer AIV1 flag-drain verification failed ({status}): {payload}")
    frontend, src_dir, common_dir, entry, fixed_header = payload
    try:
        digest = _overlay_digest(cann, frontend, src_dir, common_dir, entry, fixed_header)
    except OSError as exc:
        raise UnsupportedNativeCapture(f"PoolKeyIndexer overlay fingerprint failed: {exc}") from exc

    base = _overlay_cache_base()
    target = base / f"pki_flag_drain_{digest}"
    if target.exists():
        if _validate_overlay(target, fixed_header):
            logger.info("[sgl_npu_mega] Using cached PoolKeyIndexer AIV1 flag-drain overlay at %s", target)
        else:
            raise UnsupportedNativeCapture(
                f"PoolKeyIndexer overlay cache at {target} is corrupted or incomplete; remove it and retry"
            )
    else:
        staging = base / f".tmp_pki_{digest}_{os.getpid()}_{uuid.uuid4().hex[:8]}"
        try:
            base.mkdir(parents=True, exist_ok=True)
            tbe = staging / "op_impl/ai_core/tbe"
            cfg_dir, ns_dir = tbe / "config/ascend950", tbe / _PKI_VENDOR_NS
            dyn_dir, asc_dir = ns_dir / "dynamic", ns_dir / "ascendc"
            for d in (cfg_dir, dyn_dir, asc_dir):
                d.mkdir(parents=True, exist_ok=True)
            (ns_dir / "__init__.py").write_text("", encoding="utf-8")
            (dyn_dir / "__init__.py").write_text("", encoding="utf-8")
            (cfg_dir / "aic-ascend950-ops-info.json").write_text(
                json.dumps({"PoolKeyIndexer": entry}, indent=2), encoding="utf-8",
            )
            shutil.copy2(frontend, dyn_dir / "pool_key_indexer.py")
            shutil.copytree(src_dir, asc_dir / "pool_key_indexer")
            dst_header = staging / _PKI_STAGED_HEADER_REL
            os.chmod(dst_header.parent, dst_header.parent.stat().st_mode | 0o200)
            dst_header.unlink(missing_ok=True)
            dst_header.write_text(fixed_header, encoding="utf-8", errors="surrogateescape")
            os.symlink(common_dir, asc_dir / "common")
            (staging / ".ready").write_text("ok\n", encoding="utf-8")
            try:
                os.replace(staging, target)
                logger.info("[sgl_npu_mega] Staged PoolKeyIndexer AIV1 flag-drain overlay at %s", target)
            except OSError as exc:
                if exc.errno in _RACE_ERRNOS and _validate_overlay(target, fixed_header):
                    logger.info("[sgl_npu_mega] Reused concurrently staged PoolKeyIndexer overlay at %s", target)
                else:
                    raise UnsupportedNativeCapture(
                        f"Failed to publish PoolKeyIndexer AIV1 flag-drain overlay at {target}: {exc}"
                    ) from exc
        except UnsupportedNativeCapture:
            raise
        except OSError as exc:
            raise UnsupportedNativeCapture(
                f"Failed to stage PoolKeyIndexer AIV1 flag-drain overlay at {target}: {exc}"
            ) from exc
        finally:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)

    tracked = tuple(
        path.relative_to(target).as_posix()
        for path in sorted((target / _PKI_KERNEL_SUB_REL).rglob("*"))
        if path.is_file()
    )
    return (target, _PKI_VENDOR_NS, tracked)


@cache
def pool_key_indexer(query_count, request_count, *, quant_mode=-1):
    if quant_mode not in (-1, 0):
        raise ValueError("PoolKeyIndexer requires quant_mode -1 or 0")
    dtype = "float8_e4m3fn" if quant_mode == 0 else "bfloat16"
    vendor_opp = _builtin_pki_flag_drain_vendor_opp()
    contract = {
        "inputs": [
            ["query", dtype, (query_count, 32, 128)],
            ["pool_key", dtype, ("pool_pages", 128, 1, 128)],
            ["weights", "bfloat16", (query_count, 32)],
            ["pool_tail_k", "int64", (request_count,)],
            ["actual_seq_q", "int64", (request_count,)],
            ["actual_seq_k", "int64", (request_count,)],
            ["block_table", "int32", (request_count, "page_slots")],
        ],
        "outputs": [
            ["sparse_indices", "int32", (query_count, 2051)],
            ["sparse_values", "float32", (0,)],
        ],
        "tiling_input_values": {
            "pool_tail_k": (1,) * (request_count - 1) + (0,),
            "actual_seq_q": tuple(range(query_count - request_count + 1, query_count + 1)),
            "actual_seq_k": (8,) * (request_count - 1) + (1,),
        },
        # SGLang allocates a dense five-dimensional cache and borrows a layer slice.
        "input_storage_formats": {"pool_key": ("ND", "NCHW", "NCDHW")},
        "allow_sync_all": True,
        "workspace_count": 1,
        "fixed_attributes": {"key_stride0": 16384, "k_descale_stride0": -1},
        "omitted_optional_inputs": ("q_descale", "k_descale"),
        "empty_sdk_slots": ("sparse_values",),
        "empty_torch_outputs": (1,),
        "required_sdk_source": {
            _PKI_ARCH35_REL: (
                "actualSeqLengthsGmQ.SetGlobalBuffer", "actualSeqLengthsGmKv.SetGlobalBuffer",
                "actualSeqLengthsGmKv.GetValue",
            ),
        },
    }
    if quant_mode == 0:
        contract["inputs"].extend([
            ["q_descale", "float32", (query_count, 32)],
            ["k_descale", "float32", ("pool_pages", 128, 1)],
        ])
        contract["fixed_attributes"]["k_descale_stride0"] = 128
        contract["omitted_optional_inputs"] = ()
        contract["input_storage_formats"]["k_descale"] = ("ND", "NCHW", "NCDHW")
        contract["attribute_values"] = {"quant_mode": (0,)}
    torch_attrs = ("topk", "pool_size", "layout_q", "layout_k", "mask_mode", "quant_mode", "return_value")
    # CANN 9.2.1 adds global SyncAll to the MIX kernel. Keep the 9.2.0 variant as well.
    base = a5_op("PoolKeyIndexer", contract, coarse={"mix": "*"}, torch_attributes=torch_attrs, vendor_opp=vendor_opp)
    return derive_op(base, variants=(({}, derive_op(base, {"allow_sync_all": False})),))
