# SPDX-License-Identifier: Apache-2.0
"""SGLang adapters for ASD. The host still owns sampling and output commits."""

from __future__ import annotations

import logging
from functools import lru_cache

from sgl_npu_mega.integration.env import env_flag

from .runtime import accept_asd_chain, eligible_asd_rows, read_asd_config

logger = logging.getLogger(__name__)
_ACCEPT = "sglang.srt.speculative.eagle_utils._tree_accept"
_DECODE = (
    "sglang.srt.managers.scheduler_components.batch_result_processor."
    "SchedulerBatchResultProcessor.process_batch_result_decode"
)
_RETRACT = "sglang.srt.managers.schedule_batch.Req.reset_for_retract"
_NV_ACCEPT = "sglang.srt.speculative.eagle_worker_common.accept_draft_tree"
_installed = False


@lru_cache(maxsize=1)
def _checked_config():
    # The loader logs individual patch failures and continues. Check in both
    # the argument resolver and each worker before spending any request budget.
    from sglang.srt.environ import envs
    from sglang.srt.plugins.hook_registry import HookRegistry

    required = {_ACCEPT, _DECODE, _RETRACT}
    if envs.SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.get():
        required.add(_NV_ACCEPT)
    missing = required - HookRegistry._patched
    if missing:
        raise RuntimeError(f"Incomplete SGLang ASD hooks: {sorted(missing)}")
    return read_asd_config()


def _validate(server_args, previous):
    previous(server_args)
    from sglang.srt.arg_groups.model_override_base import resolved_view

    if resolved_view(server_args).device == "npu":
        config = _checked_config()
        if not all(config):
            logger.info("[sgl_npu_mega] ASD disabled by zero limit")
        else:
            logger.info("[sgl_npu_mega] ASD provider=plugin %s", config)


def install_asd() -> bool:
    """Install once per host process, without importing torch or Triton here."""
    global _installed
    if _installed:
        return True
    if not env_flag("SGLANG_NPU_ENABLE_ASD", strict=True):
        return False

    from sglang.srt.arg_groups.resolution_hooks import register_resolution_hook
    from sglang.srt.environ import envs
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    # The legacy SGLang ASD branch already accepts and charges these requests.
    if hasattr(envs, "SGLANG_NPU_ENABLE_ASD"):
        logger.info("[sgl_npu_mega] ASD provider=sglang (built-in)")
        return False

    register_resolution_hook("handle_speculative_decoding")(_validate)
    HookRegistry.register(_RETRACT, _before_retract, HookType.BEFORE)
    HookRegistry.register(_DECODE, _around_decode, HookType.AROUND)
    HookRegistry.register(_ACCEPT, _around_tree_accept, HookType.AROUND)
    if envs.SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.get():
        HookRegistry.register(_NV_ACCEPT, _around_nv_accept, HookType.AROUND)
    _installed = True
    return True


def _before_retract(self):
    # KV may be rebuilt, but previously emitted tokens still spent their budget.
    budget = getattr(self, "asd_budget", None)
    if budget is not None:
        budget.pending.clear()


def _around_decode(original, self, batch, result):
    # In overlap mode the queued batch is frozen. Rows that have since left
    # the batch receive no output, even if their verification kernel ran.
    tracked = [
        (req, budget, len(req.output_ids))
        for req in batch.reqs
        if (budget := getattr(req, "asd_budget", None)) is not None
    ]
    if not tracked:
        return original(self, batch, result)
    forward_iter = batch.forward_iter
    try:
        return original(self, batch, result)
    finally:
        for req, budget, previous_len in tracked:
            if req.finished():
                req.asd_budget = None
            else:
                budget.settle(
                    forward_iter, committed=len(req.output_ids) > previous_len
                )


def _around_nv_accept(original, verify, **kwargs):
    """Keep NPU acceptance in eagle_sample even if NV post-verify is enabled."""
    logits = kwargs["logits_output"].next_token_logits
    if (
        logits is None
        or logits.device.type != "npu"
        or verify.facts.custom_logit_processor
    ):
        return original(verify, **kwargs)

    from sglang.srt.speculative import eagle_worker_common as host

    host.maybe_detect_nan(logits, "verify: target model logits")
    host.maybe_detect_inf(logits, "verify: target model logits")
    tokens, lengths, indices = host.eagle_sample(
        kwargs["verify_input"],
        verify,
        kwargs["logits_output"],
        uno_target_max_top_k=kwargs.get("uno_target_max_top_k"),
        simulated_acc_len_rng=kwargs.get("simulated_acc_len_rng"),
        sparse_bonus_argmax=kwargs.get("sparse_bonus_argmax", False),
    )
    return host.VerifyAccept(tokens=tokens, accept_lens=lengths, accept_index=indices)


def _eligible_batch(
    batch, verify, candidates, logits, *, watermark, vocab_shard, simulated_acc_len
):
    if (
        logits.device.type != "npu"
        or watermark
        or vocab_shard is not None
        or simulated_acc_len is not None
        or verify.tree_topk != 1
        or not 1 < verify.draft_token_num == verify.max_tree_depth
        or logits.ndim != 2
        or logits.stride(-1) != 1
        or logits.shape[0] != candidates.numel()
        or verify.retrieve_index.shape != candidates.shape
        or verify.retrieve_next_token.shape != candidates.shape
        or not verify.retrieve_index.is_contiguous()
        or not verify.retrieve_next_token.is_contiguous()
        or getattr(batch, "forward_iter", None) is None
        or not getattr(batch, "reqs", None)
        or len(batch.reqs) != candidates.shape[0]
    ):
        return False

    from sglang.srt.runtime_context import get_parallel, get_spec
    from sglang.srt.speculative.spec_utils import SIMULATE_ACC_LEN

    return (
        SIMULATE_ACC_LEN <= 0
        and not get_spec().speculative_use_rejection_sampling
        and get_parallel().pp_size == 1
    )


@lru_cache(maxsize=3)
def _log_dispatch(mode: str):
    logger.info("[sgl_npu_mega] ASD dispatch=%s", mode)


def _around_tree_accept(original, **kwargs):
    # eagle_sample has already sanitized and adjusted logits for this view.
    batch = kwargs["batch"]
    verify = kwargs["verify_input"]
    candidates = kwargs["candidates"]
    logits = kwargs["next_token_logits"]
    if not _eligible_batch(
        batch,
        verify,
        candidates,
        logits,
        watermark=kwargs["watermark"],
        vocab_shard=kwargs["vocab_shard"],
        simulated_acc_len=kwargs["simulated_acc_len"],
    ):
        return original(**kwargs)

    config = _checked_config()
    rows = eligible_asd_rows(batch.reqs) if all(config) else []
    if not rows:
        return original(**kwargs)

    from sglang.kernels.ops.sampling import argmax

    # In a mixed batch the host samples exactly once. Replace only eligible
    # rows, leaving constrained rows and random draws intact.
    mixed = len(rows) != len(batch.reqs)
    outputs = original(**kwargs) if mixed else None
    result = accept_asd_chain(
        batch.reqs,
        batch.forward_iter,
        verify,
        candidates.contiguous(),
        argmax(logits),
        logits,
        config,
        selected_rows=rows if mixed else None,
        outputs=outputs,
    )
    _log_dispatch("mixed" if mixed else "single" if len(rows) == 1 else "batched")
    return result
