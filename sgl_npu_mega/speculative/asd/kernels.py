# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Regret-budget acceptance adapted from vLLM Ascend 390094d590b7, which
# credits Mterzzl/vllm-ascend-asd at 3d47910.

import torch
import triton
import triton.language as tl


@triton.jit
def _asd_step(
    candidates,
    retrieve_index,
    retrieve_next_token,
    target_predict,
    logits,
    predict,
    accept_index,
    row_base,
    node,
    last,
    depth,
    regret_sum,
    mismatches,
    remaining_budget,
    WIDTH: tl.constexpr,
    LOGIT_STRIDE: tl.constexpr,
    VOCAB: tl.constexpr,
    GATE: tl.constexpr,
    CAP: tl.constexpr,
):
    child = tl.load(retrieve_next_token + node)
    has_child = (child >= 0) & (child < WIDTH)
    candidate = tl.load(candidates + child, mask=has_child, other=0)
    child_row = tl.load(retrieve_index + child, mask=has_child, other=-1)
    target = tl.load(target_predict + last)
    valid = (
        has_child
        & (child_row >= row_base)
        & (child_row < row_base + WIDTH)
        & (candidate >= 0)
        & (candidate < VOCAB)
    )
    mismatch = candidate != target
    accept = valid & ~mismatch
    next_regret_sum = regret_sum
    next_mismatches = mismatches
    # Keep the compile-time CAP branch separate from the device predicate.
    if CAP > 0:  # noqa: SIM102
        if valid & mismatch & (mismatches < CAP):
            row = logits + last.to(tl.int64) * LOGIT_STRIDE
            best = tl.load(row + target).to(tl.float32)
            proposed = tl.load(row + candidate).to(tl.float32)
            regret = best - proposed
            next_regret_sum = regret_sum + regret
            next_mismatches = mismatches + 1
            accept = (
                (regret >= 0.0)
                & (regret < float("inf"))
                & (regret / tl.cast(WIDTH - depth, tl.float32) <= GATE)
                & (next_regret_sum <= remaining_budget + 1.0e-9)
            )
    tl.store(predict + last, candidate, mask=accept)
    tl.store(accept_index + depth, child_row, mask=accept)
    return (
        accept,
        tl.where(accept, child, node).to(tl.int32),
        tl.where(accept, child_row, last).to(tl.int32),
        tl.where(accept, next_regret_sum, regret_sum),
        tl.where(accept, next_mismatches, mismatches),
    )


@triton.jit
def _prepare_asd_row(
    predict,
    accept_index,
    retrieve_index,
    base,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.arange(0, BLOCK)
    tl.store(predict + base + offsets, 0, offsets < WIDTH)
    tl.store(accept_index + offsets, -1, (offsets > 0) & (offsets < WIDTH))
    root = tl.load(retrieve_index)
    valid = (root >= base) & (root < base + WIDTH)
    # A malformed root must never index another request's KV or logits.
    root = tl.where(valid, root, base).to(tl.int32)
    tl.store(accept_index, root)
    return root, valid


@triton.jit
def _asd_verify_single(
    candidates,
    retrieve_index,
    retrieve_next_token,
    target_predict,
    logits,
    predict,
    accept_index,
    accept_lens,
    spent_budget,
    next_spent_budget,
    WIDTH: tl.constexpr,
    LOGIT_STRIDE: tl.constexpr,
    VOCAB: tl.constexpr,
    BUDGET: tl.constexpr,
    GATE: tl.constexpr,
    CAP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Direct scalar budgets and a statically unrolled walk avoid batch staging.
    last, active = _prepare_asd_row(
        predict, accept_index, retrieve_index, 0, WIDTH, BLOCK
    )
    spent = tl.load(spent_budget)
    remaining_budget = tl.maximum(BUDGET - spent, 0.0)
    node = tl.full((), 0, tl.int32)
    length = tl.full((), 1, tl.int32)
    regret_sum = tl.full((), 0.0, tl.float32)
    mismatches = tl.full((), 0, tl.int32)
    for depth in tl.static_range(1, WIDTH):
        if active:
            active, node, last, regret_sum, mismatches = _asd_step(
                candidates,
                retrieve_index,
                retrieve_next_token,
                target_predict,
                logits,
                predict,
                accept_index,
                0,
                node,
                last,
                depth,
                regret_sum,
                mismatches,
                remaining_budget,
                WIDTH,
                LOGIT_STRIDE,
                VOCAB,
                GATE,
                CAP,
            )
            length += active.to(tl.int32)
    tl.store(predict + last, tl.load(target_predict + last))
    tl.store(accept_lens, length)
    tl.store(next_spent_budget, spent + regret_sum)


@triton.jit
def _asd_verify_batched(
    candidates,
    retrieve_index,
    retrieve_next_token,
    target_predict,
    logits,
    predict,
    accept_index,
    accept_lens,
    spent_budget,
    next_spent_budget,
    selected_rows,
    WIDTH: tl.constexpr,
    LOGIT_STRIDE: tl.constexpr,
    VOCAB: tl.constexpr,
    BUDGET: tl.constexpr,
    GATE: tl.constexpr,
    CAP: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_SELECTED_ROWS: tl.constexpr,
):
    # Each program processes one independent request and exits on rejection.
    program = tl.program_id(0)
    row = tl.load(selected_rows + program) if HAS_SELECTED_ROWS else program
    base = row * WIDTH
    candidates += base
    retrieve_index += base
    retrieve_next_token += base
    accept_index += base
    last, active = _prepare_asd_row(
        predict, accept_index, retrieve_index, base, WIDTH, BLOCK
    )
    spent = tl.load(spent_budget + program)
    remaining_budget = tl.maximum(BUDGET - spent, 0.0)
    node = tl.full((), 0, tl.int32)
    length = tl.full((), 1, tl.int32)
    regret_sum = tl.full((), 0.0, tl.float32)
    mismatches = tl.full((), 0, tl.int32)
    while (length < WIDTH) & active:
        active, node, last, regret_sum, mismatches = _asd_step(
            candidates,
            retrieve_index,
            retrieve_next_token,
            target_predict,
            logits,
            predict,
            accept_index,
            base,
            node,
            last,
            length,
            regret_sum,
            mismatches,
            remaining_budget,
            WIDTH,
            LOGIT_STRIDE,
            VOCAB,
            GATE,
            CAP,
        )
        length += active.to(tl.int32)
    tl.store(predict + last, tl.load(target_predict + last))
    tl.store(accept_lens + row, length)
    tl.store(next_spent_budget + program, spent + regret_sum)


def verify_asd(
    candidates: torch.Tensor,
    retrieve_index: torch.Tensor,
    retrieve_next_token: torch.Tensor,
    target_predict: torch.Tensor,
    logits: torch.Tensor,
    spent_budget: torch.Tensor,
    next_spent_budget: torch.Tensor,
    *,
    budget: float,
    gate: float,
    mismatch_cap: int,
    selected_rows: torch.Tensor | None = None,
    outputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_size, width = candidates.shape
    if outputs is None:
        predict = torch.empty(
            batch_size * width, dtype=torch.int32, device=logits.device
        )
        accept_index = torch.empty_like(candidates, dtype=torch.int32)
        accept_lens = torch.empty(batch_size, dtype=torch.int32, device=logits.device)
    else:
        predict, accept_lens, accept_index = outputs
    cap = min(mismatch_cap, width - 1) if budget and gate else 0
    args = (
        candidates,
        retrieve_index,
        retrieve_next_token,
        target_predict,
        logits,
        predict,
        accept_index,
        accept_lens,
        spent_budget,
        next_spent_budget,
    )
    config = (
        width,
        logits.stride(0),
        logits.shape[1],
        budget,
        gate,
        cap,
        triton.next_power_of_2(width),
    )
    if batch_size == 1:
        _asd_verify_single[(1,)](*args, *config, num_warps=1)
    else:
        _asd_verify_batched[(spent_budget.numel(),)](
            *args, selected_rows, *config, selected_rows is not None, num_warps=1
        )
    return predict, accept_lens, accept_index
