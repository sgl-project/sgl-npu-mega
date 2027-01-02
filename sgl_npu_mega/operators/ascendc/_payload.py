"""Load the pre-compiled AscendC payload.

Importing ``ascendc_ops.so`` runs the ``MK_DEFINE_OP`` static initializers that
publish the compiled C++ operator definitions to the graph runtime. A missing
payload is tolerated so capture can fall back to the SDK operators.
"""

import importlib.machinery
import importlib.util
import logging

logger = logging.getLogger(__name__)


def _load():
    try:
        from sgl_npu_mega.paths import (  # pylint: disable=import-outside-toplevel
            ascendc_payload_so,
            ensure_operator_home,
        )

        ensure_operator_home()
        path = str(ascendc_payload_so())
        # The module name must match TORCH_EXTENSION_NAME: it selects the
        # PyInit_<name> symbol the extension exports.
        loader = importlib.machinery.ExtensionFileLoader("ascendc_ops", path)
        spec = importlib.util.spec_from_loader("ascendc_ops", loader)
        module = importlib.util.module_from_spec(spec)
        loader.exec_module(module)
        return module
    except Exception as error:  # pylint: disable=broad-exception-caught
        logger.warning("AscendC operator payload unavailable: %s", error)
        return None


ASCENDC_OPS = _load()


def make_tensor_layout_guard(tensors):
    """构建模型无关的 C++ 批量张量布局守卫；载荷未加载或含不支持张量时返回 None 以便透明回退。"""
    guard_cls = getattr(ASCENDC_OPS, "TensorLayoutGuard", None)
    if guard_cls is None:
        return None
    try:
        return guard_cls(tensors)
    except (ValueError, RuntimeError):
        return None


def make_tensor_attr_guard(entries):
    """构建模型无关的 C++ 批量对象属性张量布局守卫；不可用或含不支持张量时返回 None。"""
    guard_cls = getattr(ASCENDC_OPS, "TensorAttrGuard", None)
    if guard_cls is None:
        return None
    try:
        return guard_cls(entries)
    except (ValueError, RuntimeError):
        return None


_WARNED_MISSING: set[tuple[str, ...]] = set()


def has_kernels(*names):
    """Check that the registered payload library and all required kernel objects are present."""
    if ASCENDC_OPS is None:
        return False
    from sgl_npu_mega.paths import resolve_operator_home

    kernels = resolve_operator_home() / "kernels"
    return all((kernels / f"{name}.o").is_file() for name in names)


def has_kernels_or_warn(*names, message: str | None = None) -> bool:
    """Return whether required kernel objects exist, emitting a one-time warning when missing."""
    if has_kernels(*names):
        return True
    key = tuple(names)
    if key not in _WARNED_MISSING:
        _WARNED_MISSING.add(key)
        if message:
            logger.warning("%s", message)
        else:
            logger.warning("[sgl_npu_mega] %s payload missing, falling back", ", ".join(key))
    return False


try:
    from bladert.graph.ops import AscendCOp as _BaseAscendCOp
except Exception:  # pragma: no cover - bladert optional in lightweight unit tests
    _BaseAscendCOp = object


class CaptureOnlyAscendCOp(_BaseAscendCOp):
    """捕获专用 AscendC 算子基类，统一拒绝 eager 执行。"""

    def eager(self, *args, **kwargs):
        raise NotImplementedError(f"{getattr(self, 'kernel', type(self).__name__)} is capture-only")
