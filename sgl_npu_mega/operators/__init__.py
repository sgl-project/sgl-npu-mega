"""Operator contracts and SDK-backed capture handlers for Torch dispatch."""

__all__ = ["TORCH_CAPTURE"]


def __getattr__(name):
    # Device probes and CPU reference paths do not require the BladeRT SDK.
    if name == "TORCH_CAPTURE":
        from .native import TORCH_CAPTURE

        return TORCH_CAPTURE
    raise AttributeError(name)
