# SPDX-License-Identifier: Apache-2.0
"""Run the kernel cases on Ascend, or set TRITON_INTERPRET=1 for CPU."""

import importlib.util
import inspect
import os
import unittest
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

from sgl_npu_mega.speculative.asd import hooks
from sgl_npu_mega.speculative.asd.runtime import (
    ASDBudget,
    ASDConfig,
    accept_asd_chain,
    eligible_asd_rows,
)

DEVICE = "cpu" if os.getenv("TRITON_INTERPRET") == "1" else "npu"
if not importlib.util.find_spec("triton") or (
    DEVICE == "npu" and not importlib.util.find_spec("torch_npu")
):
    raise unittest.SkipTest("requires Ascend Triton or TRITON_INTERPRET=1 with Triton")

import torch


def setUpModule():
    if DEVICE == "npu":
        import torch_npu  # noqa: F401

        if not torch.npu.is_available():
            raise unittest.SkipTest("NPU unavailable")
        torch.npu.set_device(int(os.getenv("DEVICE_ID", "0")))


def _inputs(chains, *, permuted=True):
    """Exercise arbitrary ASD slots or the contiguous chain required by the host."""
    width, vocab = 4, 16
    # The sgl_kernel_npu Triton verifier reads target[b, j] in chain order.
    # Keep shuffled slots for the standalone ASD kernel tests.
    order = (2, 0, 3, 1) if permuted else range(width)
    logits = torch.full((len(chains) * width, vocab), -8.0)
    indices, candidates = [], []
    for row, (tokens, gaps) in enumerate(chains):
        mapping = [row * width + i for i in order]
        indices.append(mapping)
        candidates.append([0, *tokens])
        for i, (token, gap) in enumerate(zip(tokens, gaps)):
            logits[mapping[i], i + 1] = 0.0
            logits[mapping[i], token] = -gap
        logits[mapping[-1], 4] = 0.0
    logits = logits.to(DEVICE)
    verify = SimpleNamespace(
        retrieve_index=torch.tensor(indices, device=DEVICE),
        retrieve_next_token=torch.tensor([[1, 2, 3, -1]] * len(chains), device=DEVICE),
    )
    return verify, torch.tensor(candidates, device=DEVICE), logits.argmax(-1), logits


def _req(*, spent=None, top_k=1, return_logprob=False):
    return SimpleNamespace(
        asd_budget=None
        if spent is None
        else ASDBudget(torch.tensor(spent, device=DEVICE)),
        sampling_params=SimpleNamespace(top_k=top_k),
        grammar=None,
        custom_logit_processor=None,
        return_logprob=return_logprob,
        return_sampling_mask=False,
        is_retracted=False,
        finished=lambda: False,
    )


class TestASDVerification(unittest.TestCase):
    def test_single_and_batched_budget_and_indices(self):
        cases = [
            (([1, 5, 3], [0.0, 0.25, 0.0]), 0.0, [1, 5, 3, 4], 0.25),
            (([7, 5, 3], [0.125, 0.25, 0.0]), 0.0, [7, 2], 0.125),
            (([7, 5, 3], [1.0, 0.25, 0.0]), 0.0, [1], 0.0),
            (([1, 5, 3], [0.0, 0.25, 0.0]), 0.375, [1, 2], 0.375),
        ]
        for case in cases:
            self._check_cases([case])
        self._check_cases(cases)

    def _check_cases(self, cases):
        inputs = _inputs([case[0] for case in cases])
        reqs = [_req(spent=case[1]) for case in cases]
        pred, lengths, indices = accept_asd_chain(
            reqs, 1, *inputs, ASDConfig(0.5, 0.25, 1)
        )
        pred, lengths, indices = pred.cpu(), lengths.tolist(), indices.tolist()
        for row, (_, _, tokens, spent) in enumerate(cases):
            self.assertEqual(lengths[row], len(tokens))
            self.assertEqual(
                indices[row],
                [row * 4 + i for i in (2, 0, 3, 1)[: len(tokens)]]
                + [-1] * (4 - len(tokens)),
            )
            self.assertEqual(pred[indices[row][: len(tokens)]].tolist(), tokens)
            self.assertEqual(reqs[row].asd_budget.latest().item(), spent)

    def test_budget_follows_request_across_batch_reordering(self):
        chain = ([1, 5, 3], [0.0, 0.25, 0.0])
        config = ASDConfig(0.375, 0.25, 1)
        first, second = _req(), _req()
        accept_asd_chain([first], 1, *_inputs([chain]), config)
        _, lengths, _ = accept_asd_chain(
            [second, first], 2, *_inputs([chain, chain]), config
        )
        self.assertEqual(lengths.tolist(), [4, 2])
        _, lengths, _ = accept_asd_chain([second], 3, *_inputs([chain]), config)
        self.assertEqual(lengths.tolist(), [2])

    def test_retract_discards_only_uncommitted_budget(self):
        chain = ([1, 5, 3], [0.0, 0.25, 0.0])
        config = ASDConfig(0.5, 0.25, 1)
        req = _req()
        accept_asd_chain([req], 1, *_inputs([chain]), config)
        accept_asd_chain([req], 2, *_inputs([chain]), config)
        req.asd_budget.settle(1, committed=True)
        self.assertEqual(req.asd_budget.latest().item(), 0.5)
        hooks._before_retract(req)
        req.asd_budget.settle(2, committed=False)
        self.assertEqual(req.asd_budget.latest().item(), 0.25)
        _, lengths, _ = accept_asd_chain([req], 3, *_inputs([chain]), config)
        self.assertEqual(lengths.tolist(), [4])
        req.asd_budget.settle(3, committed=True)
        self.assertEqual(req.asd_budget.committed.item(), 0.5)

    def test_invalid_retrieve_rows_stop_without_charging(self):
        chain = ([7, 5, 3], [0.125, 0.25, 0.0])
        inputs = _inputs([chain, chain])
        verify = inputs[0]
        verify.retrieve_index[0, 0] = -1
        verify.retrieve_index[1, 1] = 2  # belongs to request 0
        reqs = [_req(), _req()]
        _, lengths, indices = accept_asd_chain(
            reqs, 1, *inputs, ASDConfig(0.5, 0.25, 1)
        )
        self.assertEqual(lengths.tolist(), [1, 1])
        self.assertEqual(indices.tolist(), [[0, -1, -1, -1], [6, -1, -1, -1]])
        self.assertEqual([req.asd_budget.latest().item() for req in reqs], [0.0, 0.0])

    def test_only_selected_rows_are_overwritten(self):
        from sgl_npu_mega.speculative.asd.kernels import verify_asd

        chain = ([1, 5, 3], [0.0, 0.25, 0.0])
        verify, candidates, targets, logits = _inputs([chain, chain, chain])
        pred = torch.full((12,), 99, device=DEVICE, dtype=torch.int32)
        lens = torch.full((3,), 99, device=DEVICE, dtype=torch.int32)
        idx = torch.full((3, 4), 99, device=DEVICE, dtype=torch.int32)
        spent = torch.zeros((), device=DEVICE)
        new = torch.empty_like(spent)
        verify_asd(
            candidates,
            verify.retrieve_index,
            verify.retrieve_next_token,
            targets,
            logits,
            spent,
            new,
            budget=8.0,
            gate=0.25,
            mismatch_cap=2,
            selected_rows=torch.tensor([1], device=DEVICE, dtype=torch.int32),
            outputs=(pred, lens, idx),
        )
        self.assertEqual(lens.tolist(), [99, 4, 99])
        self.assertEqual(pred.tolist(), [99] * 4 + [5, 4, 1, 3] + [99] * 4)
        self.assertEqual(idx.tolist(), [[99] * 4, [6, 4, 7, 5], [99] * 4])
        self.assertEqual(new.item(), 0.25)


@unittest.skipUnless(DEVICE == "npu", "requires the SGLang NPU verifier")
class TestASDHost(unittest.TestCase):
    def test_greedy_entrypoint_obeys_feature_flag(self):
        self.assertEqual(self._run_entrypoint([_req()], enabled=False), [2])
        self.assertEqual(self._run_entrypoint([_req()], enabled=True), [4])

    def test_mixed_batch_keeps_ineligible_rows_strict(self):
        ordinary = _req(return_logprob=True)
        greedy = _req()
        self.assertEqual(eligible_asd_rows([ordinary, greedy, _req(top_k=4)]), [1])
        self.assertEqual(self._run_entrypoint([ordinary, greedy], enabled=True), [2, 4])
        self.assertIsNone(ordinary.asd_budget)
        self.assertEqual(greedy.asd_budget.latest().item(), 0.25)

    def test_borrowed_verify_view_uses_stock_path(self):
        self.assertEqual(
            self._run_entrypoint([_req()], enabled=True, borrowed=True), [2]
        )

    def _run_entrypoint(self, reqs, *, enabled, borrowed=False):
        from sglang.srt.speculative import eagle_utils

        verify, candidates, _, logits = _inputs(
            [([1, 5, 3], [0.0, 0.25, 0.0])] * len(reqs), permuted=False
        )
        verify.tree_topk = 1
        verify.draft_token_num = verify.max_tree_depth = 4
        verify.retrieve_next_sibling = torch.full_like(verify.retrieve_next_token, -1)
        batch = SimpleNamespace(
            device=logits.device,
            seq_lens=[4] * len(reqs),
            return_logprob=any(req.return_logprob for req in reqs),
        )
        if not borrowed:
            batch.reqs = reqs
            batch.forward_iter = 1
        with (
            patch(
                "sglang.srt.runtime_context.get_spec",
                return_value=SimpleNamespace(speculative_use_rejection_sampling=False),
            ),
            patch("sglang.srt.speculative.spec_utils.SIMULATE_ACC_LEN", -1.0),
            patch.object(
                eagle_utils,
                "get_spec",
                return_value=SimpleNamespace(speculative_use_rejection_sampling=False),
            ),
            patch(
                "sglang.srt.runtime_context.get_parallel",
                return_value=SimpleNamespace(pp_size=1),
            ),
            patch.object(
                hooks,
                "_checked_config",
                return_value=ASDConfig(0.5, 0.25, 1),
            ),
        ):
            original = inspect.unwrap(eagle_utils._tree_accept)
            accept = (
                partial(hooks._around_tree_accept, original) if enabled else original
            )
            _, lengths, _ = accept(
                verify_input=verify,
                batch=batch,
                logits_output=SimpleNamespace(),
                next_token_logits=logits,
                vocab_shard=None,
                sampling_info=SimpleNamespace(facts=SimpleNamespace(all_greedy=True)),
                candidates=candidates,
                uno_target_max_top_k=None,
                watermark=False,
                simulated_acc_len=None,
                simulated_acc_len_rng=None,
                sparse_bonus_argmax=False,
                local_keys=None,
            )
        return lengths.tolist()

    def test_zero_budget_matches_stock_greedy_including_ties(self):
        from sglang.kernels.ops.speculative.spec_tree import verify_tree_greedy_func

        for batch_size in (1, 3):
            verify, candidates, targets, logits = _inputs(
                [([1, 5, 3], [0.0, 0.0, 0.0])] * batch_size, permuted=False
            )
            reqs = [_req() for _ in range(batch_size)]
            predict, lengths, indices = accept_asd_chain(
                reqs, 1, verify, candidates, targets, logits, ASDConfig(0.0, 0.25, 2)
            )
            expected_predict = torch.zeros_like(predict)
            expected_indices = torch.full_like(indices, -1)
            expected_counts = torch.empty_like(lengths)
            verify_tree_greedy_func(
                predicts=expected_predict,
                accept_index=expected_indices,
                accept_token_num=expected_counts,
                candidates=candidates,
                retrieve_index=verify.retrieve_index,
                retrieve_next_token=verify.retrieve_next_token,
                retrieve_next_sibling=torch.full_like(verify.retrieve_next_token, -1),
                target_predict=targets.reshape_as(candidates),
            )
            torch.testing.assert_close(predict, expected_predict)
            torch.testing.assert_close(lengths, expected_counts + 1)
            torch.testing.assert_close(indices, expected_indices)


if __name__ == "__main__":
    unittest.main()
