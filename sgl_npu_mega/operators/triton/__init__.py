"""Generic NPU Triton operator package (pure-tensor interfaces decoupled from model layers)."""

from .metadata_refresh import (
    try_triton_stage_draft_fast,
    try_triton_verify_dsa_prepare_fused,
)

__all__ = (
    "try_triton_stage_draft_fast",
    "try_triton_verify_dsa_prepare_fused",
)
