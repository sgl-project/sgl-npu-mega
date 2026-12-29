# SPDX-License-Identifier: Apache-2.0
"""Exercise registration, routing and output commits without a device or SGLang."""

import os
import sys
import unittest
from contextlib import ExitStack
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from sgl_npu_mega.speculative.asd import hooks
from sgl_npu_mega.speculative.asd.runtime import (
    ASDBudget,
    ASDConfig,
    eligible_asd_rows,
    read_asd_config,
)


def request(**changes):
    req = NS(
        sampling_params=NS(top_k=1),
        grammar=None,
        custom_logit_processor=None,
        return_logprob=False,
        return_sampling_mask=False,
        is_retracted=False,
        finished=lambda: False,
        output_ids=[1],
    )
    vars(req).update(changes)
    return req


class TestASDConfig(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        hooks._checked_config.cache_clear()
        self.addCleanup(hooks._checked_config.cache_clear)

    def test_defaults_and_overrides(self):
        self.assertEqual(read_asd_config(), ASDConfig(8.0, 0.25, 2))
        os.environ.update(
            SGLANG_NPU_ASD_RISK_BUDGET="2",
            SGLANG_NPU_ASD_MAX_REGRET_PER_VALUE="0.1",
            SGLANG_NPU_ASD_MAX_RELAXED_TOKENS_PER_BLOCK="0",
        )
        self.assertEqual(read_asd_config(), ASDConfig(2.0, 0.1, 0))

    def test_invalid_limits(self):
        for key, bad in [
            ("RISK_BUDGET", ("nan", "inf", "-1", "3.5e38")),
            ("MAX_REGRET_PER_VALUE", ("-0.1", "1e-48", "xyz")),
            ("MAX_RELAXED_TOKENS_PER_BLOCK", ("-1", "1.5")),
        ]:
            for value in bad:
                with (
                    self.subTest(key=key, value=value),
                    patch.dict(os.environ, {"SGLANG_NPU_ASD_" + key: value}),
                    self.assertRaises(ValueError),
                ):
                    read_asd_config()

    def test_registration_is_opt_in_and_avoids_duplicate_providers(self):
        envs = NS(SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION=NS(get=lambda: False))
        registry = NS(register=Mock(), _patched=set())
        register_step = Mock()
        host = {
            "sglang.srt.environ": NS(envs=envs),
            "sglang.srt.plugins.hook_registry": NS(
                HookRegistry=registry, HookType=NS(BEFORE="before", AROUND="around")
            ),
            "sglang.srt.arg_groups.resolution_hooks": NS(
                register_resolution_hook=register_step
            ),
            "sglang.srt.arg_groups.model_override_base": NS(
                resolved_view=lambda args: args
            ),
        }
        with patch.dict(sys.modules, host), patch.object(hooks, "_installed", False):
            self.assertFalse(hooks.install_asd())
            os.environ["SGLANG_NPU_ENABLE_ASD"] = "1"
            envs.SGLANG_NPU_ENABLE_ASD = object()
            self.assertFalse(hooks.install_asd())
            registry.register.assert_not_called()
            del envs.SGLANG_NPU_ENABLE_ASD
            self.assertTrue(hooks.install_asd())
            self.assertTrue(hooks.install_asd())
            register_step.assert_called_once_with("handle_speculative_decoding")
            self.assertEqual(registry.register.call_count, 3)
            args, previous = NS(device="npu"), Mock()
            with self.assertRaisesRegex(RuntimeError, "Incomplete"):
                hooks._validate(args, previous)
            registry._patched.update(
                call.args[0] for call in registry.register.call_args_list
            )
            hooks._validate(args, previous)
            previous.assert_called_with(args)


class TestASDRouting(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.spec = NS(speculative_use_rejection_sampling=False)
        self.parallel = NS(pp_size=1)
        self.sim = NS(SIMULATE_ACC_LEN=-1)
        stack.enter_context(
            patch.dict(
                sys.modules,
                {
                    "sglang.srt.runtime_context": NS(
                        get_spec=lambda: self.spec, get_parallel=lambda: self.parallel
                    ),
                    "sglang.srt.speculative.spec_utils": self.sim,
                    "sglang.kernels.ops.sampling": NS(
                        argmax=Mock(return_value="targets")
                    ),
                },
            )
        )
        self.config = stack.enter_context(
            patch.object(hooks, "_checked_config", return_value=ASDConfig(8, 0.25, 2))
        )
        self.accept = stack.enter_context(patch.object(hooks, "accept_asd_chain"))
        self.stock = Mock(return_value=("pred", "lengths", "indices"))
        self.batch = NS(reqs=[request(), request()], forward_iter=3)
        indices = NS(shape=(2, 4), is_contiguous=lambda: True)
        self.verify = NS(
            tree_topk=1,
            draft_token_num=4,
            max_tree_depth=4,
            retrieve_index=indices,
            retrieve_next_token=indices,
        )
        self.logits = NS(
            device=NS(type="npu"), ndim=2, stride=lambda dim: 1, shape=(8, 10)
        )
        self.kwargs = {
            "batch": self.batch,
            "verify_input": self.verify,
            "next_token_logits": self.logits,
            "candidates": NS(shape=(2, 4), numel=lambda: 8, contiguous=lambda: "draft"),
            "watermark": False,
            "vocab_shard": None,
            "simulated_acc_len": None,
        }

    def test_nv_post_verify_is_bypassed_only_for_npu(self):
        host = Mock()
        host.eagle_sample.return_value = ("tokens", "lengths", "indices")
        verify = NS(facts=NS(custom_logit_processor=False))
        kwargs = {
            "verify_input": self.verify,
            "logits_output": NS(next_token_logits=self.logits),
        }
        with patch.dict(
            sys.modules, {"sglang.srt.speculative": NS(eagle_worker_common=host)}
        ):
            hooks._around_nv_accept(self.stock, verify, **kwargs)
            host.VerifyAccept.assert_called_once_with(
                tokens="tokens", accept_lens="lengths", accept_index="indices"
            )
            self.stock.assert_not_called()
            self.logits.device.type = "cuda"
            hooks._around_nv_accept(self.stock, verify, **kwargs)
            self.stock.assert_called_once_with(verify, **kwargs)

    def test_all_greedy_bypasses_stock(self):
        out = hooks._around_tree_accept(self.stock, **self.kwargs)
        self.assertIs(out, self.accept.return_value)
        self.stock.assert_not_called()
        self.assertIsNone(self.accept.call_args.kwargs["selected_rows"])

    def test_mixed_calls_stock_once_and_replaces_only_greedy(self):
        self.batch.reqs[0].sampling_params.top_k = 8
        hooks._around_tree_accept(self.stock, **self.kwargs)
        self.stock.assert_called_once_with(**self.kwargs)
        self.assertEqual(self.accept.call_args.kwargs["selected_rows"], [1])
        self.assertIs(self.accept.call_args.kwargs["outputs"], self.stock.return_value)

    def test_batch_guards_preserve_native_verification(self):
        for obj, key, value in [
            (self.spec, "speculative_use_rejection_sampling", True),
            (self.parallel, "pp_size", 2),
            (self.sim, "SIMULATE_ACC_LEN", 3),
            (self.verify, "tree_topk", 2),
            (self.verify, "max_tree_depth", 3),
            (self.verify, "retrieve_index", NS(shape=(1, 4))),
            (self.logits, "stride", lambda dim: 2),
            (self.logits.device, "type", "cpu"),
            (self.batch, "forward_iter", None),
            (self.batch, "reqs", []),
            (
                self.batch,
                "reqs",
                [request(return_logprob=True), request(grammar=object())],
            ),
        ]:
            with self.subTest(key=key), patch.object(obj, key, value):
                self.assertIs(
                    hooks._around_tree_accept(self.stock, **self.kwargs),
                    self.stock.return_value,
                )
        for key in ("watermark", "vocab_shard", "simulated_acc_len"):
            with self.subTest(key=key), patch.dict(self.kwargs, {key: True}):
                self.assertIs(
                    hooks._around_tree_accept(self.stock, **self.kwargs),
                    self.stock.return_value,
                )
        self.config.return_value = ASDConfig(0, 0.25, 2)
        self.assertIs(
            hooks._around_tree_accept(self.stock, **self.kwargs),
            self.stock.return_value,
        )
        self.accept.assert_not_called()

    def test_excluded_requests(self):
        self.assertEqual(
            eligible_asd_rows(
                [
                    request(grammar=object()),
                    request(return_sampling_mask=True),
                    request(custom_logit_processor=True),
                    request(return_logprob=True),
                    request(is_retracted=True),
                    request(finished=lambda: True),
                    request(sampling_params=NS(top_k=4)),
                    request(),
                ]
            ),
            [7],
        )


class TestASDBudget(unittest.TestCase):
    def test_commit_only_written_rows_and_release_finished_requests(self):
        active, dropped, done = [
            request(asd_budget=ASDBudget(0.1, {3: 0.2, 4: 0.3})) for _ in range(3)
        ]
        batch = NS(reqs=[active, dropped, done, request()], forward_iter=3)

        def commit(processor, batch, result):
            active.output_ids.extend([2, 3])
            done.output_ids.append(4)
            done.finished = lambda: True
            return result

        self.assertEqual(hooks._around_decode(commit, None, batch, "ok"), "ok")
        self.assertEqual(active.asd_budget, ASDBudget(0.2, {4: 0.3}))
        self.assertEqual(active.asd_budget.latest(), 0.3)
        self.assertEqual(dropped.asd_budget.committed, 0.1)
        self.assertNotIn(3, dropped.asd_budget.pending)
        self.assertIsNone(done.asd_budget)

    def test_stale_result_after_retract_cannot_spend_or_reset_budget(self):
        req = request(asd_budget=ASDBudget(0.1, {3: 0.25, 4: 0.5}))
        hooks._before_retract(req)
        self.assertEqual(req.asd_budget.latest(), 0.1)
        req.asd_budget.pending[5] = 0.2
        hooks._around_decode(Mock(), None, NS(reqs=[req], forward_iter=3), None)
        self.assertEqual(req.asd_budget, ASDBudget(0.1, {5: 0.2}))
        hooks._before_retract(request())
