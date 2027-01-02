"""GLM-5.3-Flash registration. Shared install gates live in integration (mirrors glm52/spec.py)."""

from __future__ import annotations

import logging
from dataclasses import replace
from functools import partial

from sglang.kernels.plugin_kernels.npu.spec import Decline, MegakernelSpec

from sgl_npu_mega.integration.binding import open_role
from sgl_npu_mega.integration.supported_models import GLM53_FLASH

from .glm53_flash_bridge import accept, build_runtime

logger = logging.getLogger(__name__)


def _prepare(label, runner, cfg, constraints):
    steps = getattr(cfg, "speculative_num_steps", None) or 0
    try:
        return open_role(
            runner,
            cfg,
            label,
            accept=partial(accept, steps=steps),
            build_runtime=partial(build_runtime, decode_mode=steps == 0),
            constraints=constraints,
        )
    except Exception:
        logger.exception("[sgl_npu_mega] prepare_%s failed", label)
        raise


def prepare_target(runner, cfg):
    """Prepare the GLM-5.3-Flash Target provider via ``integration.binding.open_role``."""
    return _prepare("target", runner, cfg, GLM53_FLASH)


def prepare_nextn(runner, cfg):
    """Prepare the GLM-5.3-Flash NextN provider via ``integration.binding.open_role``."""
    if getattr(cfg, "speculative_num_steps", None) == 1:
        return Decline("GLM-5.3-Flash one-step Draft has no recurrent suffix to capture", expected=True)
    return _prepare("nextn", runner, cfg, replace(GLM53_FLASH, min_spec_steps=2))


TARGET = MegakernelSpec("target", prepare_target)
NEXTN = MegakernelSpec("nextn", prepare_nextn)
