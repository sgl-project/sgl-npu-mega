# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import struct
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NamedTuple

from sgl_npu_mega.integration.env import env_int

if TYPE_CHECKING:
    import torch
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.speculative.eagle_info import EagleVerifyInput


class ASDConfig(NamedTuple):
    budget: float
    gate: float
    mismatch_cap: int


@dataclass
class ASDBudget:
    committed: torch.Tensor | None = None
    pending: dict[int, torch.Tensor] = field(default_factory=dict)

    def latest(self) -> torch.Tensor | None:
        # Overlap can launch the next round before committing the previous one.
        return next(reversed(self.pending.values()), self.committed)

    def settle(self, forward_iter: int, *, committed: bool) -> None:
        spent = self.pending.pop(forward_iter, None)
        if committed and spent is not None:
            self.committed = spent


def read_asd_config() -> ASDConfig:
    budget = float(os.getenv("SGLANG_NPU_ASD_RISK_BUDGET", "8.0"))
    gate = float(os.getenv("SGLANG_NPU_ASD_MAX_REGRET_PER_VALUE", "0.25"))
    cap = env_int(
        "SGLANG_NPU_ASD_MAX_RELAXED_TOKENS_PER_BLOCK",
        default=2,
        minimum=0,
        strict=True,
    )
    for name, value in (("risk budget", budget), ("regret gate", gate)):
        if not 0 <= value <= float.fromhex("0x1.fffffep127"):
            raise ValueError(f"ASD {name} must be finite and nonnegative in FP32")
        if value > 0 and struct.unpack("f", struct.pack("f", value))[0] == 0:
            raise ValueError(f"ASD {name} underflows in FP32")
    return ASDConfig(budget, gate, cap)


def eligible_asd_rows(reqs: Sequence[Req]) -> list[int]:
    return [
        i
        for i, req in enumerate(reqs)
        if (
            req.sampling_params.top_k == 1
            and req.grammar is None
            and not req.custom_logit_processor
            and not req.return_logprob
            and not req.return_sampling_mask
            and not req.is_retracted
            and not req.finished()
        )
    ]


def accept_asd_chain(
    reqs: Sequence[Req],
    forward_iter: int,
    verify_input: EagleVerifyInput,
    candidates: torch.Tensor,
    target_predict: torch.Tensor,
    logits: torch.Tensor,
    config: ASDConfig,
    *,
    selected_rows: list[int] | None = None,
    outputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    import torch

    from .kernels import verify_asd

    selected_reqs = reqs if selected_rows is None else [reqs[i] for i in selected_rows]
    budgets = []
    for req in selected_reqs:
        if getattr(req, "asd_budget", None) is None:
            req.asd_budget = ASDBudget()
        budgets.append(req.asd_budget)
    values = [budget.latest() for budget in budgets]
    if any(value is None for value in values):
        zero = torch.zeros((), dtype=torch.float32, device=logits.device)
        values = [zero if value is None else value for value in values]

    # Keep the previous scalar intact until the scheduler commits the result.
    spent = values[0] if len(budgets) == 1 else torch.stack(values)
    next_spent = torch.empty_like(spent)
    row_ids = None
    if selected_rows is not None:
        from sglang.srt.utils.device import async_h2d

        row_ids = async_h2d(selected_rows, dtype=torch.int32, device=logits.device)
    result = verify_asd(
        candidates,
        verify_input.retrieve_index,
        verify_input.retrieve_next_token,
        target_predict,
        logits,
        spent,
        next_spent,
        budget=config.budget,
        gate=config.gate,
        mismatch_cap=config.mismatch_cap,
        selected_rows=row_ids,
        outputs=outputs,
    )
    updated = (next_spent,) if len(budgets) == 1 else next_spent.unbind()
    for budget, value in zip(budgets, updated):
        budget.pending[forward_iter] = value
    return result
