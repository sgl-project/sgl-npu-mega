"""Unit tests for parameterized ModelConstraints and page geometry in integration.policy."""

import unittest
import warnings
from types import SimpleNamespace as NS
from unittest.mock import patch

from tests.unit._fixtures import make_server_cfg as _cfg
from sgl_npu_mega.integration import policy
from sgl_npu_mega.integration.policy import (
    ModelConstraints,
    serving_config_failures,
    window_fits,
)
from sgl_npu_mega.integration.supported_models import GLM52, GLM53_FLASH, SUPPORTED_MODELS


class PolicyConstraintTests(unittest.TestCase):
    def test_kv_cache_modes(self):
        self.assertEqual(GLM53_FLASH.declared_kv_cache_dtypes(), ("bfloat16", "fp8_e4m3"))
        self.assertEqual(GLM52.declared_kv_cache_dtypes(), ("fp8_e4m3",))
        for dtype in GLM53_FLASH.declared_kv_cache_dtypes():
            self.assertEqual(serving_config_failures(_cfg(page_size=512, kv_cache_dtype=dtype), constraints=GLM53_FLASH), [])
        for dtype in ("auto", "int8", "fp8_e5m2"):
            reasons = serving_config_failures(_cfg(page_size=512, kv_cache_dtype=dtype), constraints=GLM53_FLASH)
            self.assertTrue(any("bfloat16" in reason and "fp8_e4m3" in reason for reason in reasons))
        with self.assertRaisesRegex(ValueError, "kv_cache_dtypes"):
            ModelConstraints(128, "bfloat16", 8, kv_cache_dtypes=("fp8_e4m3",))
        nextn = SUPPORTED_MODELS["Glm5NextForConditionalGenerationNextN"].constraints
        self.assertEqual((GLM53_FLASH.min_spec_steps, GLM53_FLASH.max_spec_steps), (1, 7))
        self.assertEqual((nextn.min_spec_steps, nextn.max_spec_steps), (2, 7))
        cfg = _cfg(
            page_size=512, kv_cache_dtype="bfloat16",
            speculative_algorithm="NEXTN", speculative_eagle_topk=1,
            speculative_num_steps=1, speculative_num_draft_tokens=2,
        )
        self.assertEqual(serving_config_failures(cfg, constraints=GLM53_FLASH), [])
        self.assertTrue(any("steps=1" in r for r in serving_config_failures(cfg, constraints=nextn)))

    def test_glm52_defaults_and_scheduling_modes(self):
        self.assertEqual((GLM52.page_size, GLM52.kv_cache_dtype, GLM52.tp_size, GLM52.max_window), (128, "fp8_e4m3", 8, None))
        self.assertEqual(serving_config_failures(_cfg(), constraints=GLM52), [])
        for disabled in (False, True):
            with self.subTest(disable_overlap_schedule=disabled):
                cfg = _cfg(
                    disable_overlap_schedule=disabled,
                    speculative_algorithm="NEXTN",
                    speculative_eagle_topk=1,
                    speculative_num_steps=7,
                    speculative_num_draft_tokens=8,
                )
                self.assertEqual(serving_config_failures(cfg, constraints=GLM52), [])

    def test_dwdp_hidden_state_and_custom_constraints(self):
        self.assertEqual(
            serving_config_failures(_cfg(attn_dp_size=8, ep_size=8), constraints=GLM52),
            ["attn_dp_size=8, expected 1", "ep_size=8, expected 1"],
        )
        for mode in ("last", "full"):
            with self.subTest(mode=mode):
                self.assertEqual(
                    serving_config_failures(_cfg(return_hidden_states_mode=mode), constraints=GLM52),
                    [f"return_hidden_states_mode={mode!r}"],
                )
        custom = ModelConstraints(page_size=64, kv_cache_dtype="bf16", tp_size=4, max_window=4096)
        cfg = _cfg(page_size=64, kv_cache_dtype="bf16", tp_size=4)
        self.assertEqual(serving_config_failures(cfg, constraints=custom), [])
        default_failures = "; ".join(serving_config_failures(cfg, constraints=GLM52))
        for piece in ("page_size=64, expected 128", "kv_cache_dtype='bf16', expected 'fp8_e4m3'", "tp_size=4, expected 8"):
            self.assertIn(piece, default_failures)

    def test_missing_host_attributes_decline_instead_of_raising(self):
        sparse = NS(page_size=128, kv_cache_dtype="fp8_e4m3", tp_size=8)
        self.assertEqual(serving_config_failures(sparse, constraints=GLM52), [])
        bad = NS(page_size=64)
        failures = serving_config_failures(bad, constraints=GLM52)
        self.assertTrue(any("page_size=64" in item for item in failures))
        self.assertTrue(any("tp_size=None" in item for item in failures))

    def test_window_fits_respects_custom_max_window_and_2d_seq_lens(self):
        batch = NS(seq_lens_cpu=[4090])
        self.assertTrue(window_fits(batch, 6, max_window=4096))
        self.assertFalse(window_fits(batch, 7, max_window=4096))
        self.assertTrue(window_fits(batch, 7, max_window=128 * 128))
        # 2D tensor-like seq_lens_cpu (with reshape/tolist) must flatten cleanly.
        class _Fake2D:
            def __len__(self):
                return 2
            def reshape(self, *_):
                return self
            def tolist(self):
                return [10, 20]
        self.assertTrue(window_fits(NS(seq_lens_cpu=_Fake2D()), 5, positive=True, max_window=32))
        self.assertFalse(window_fits(NS(seq_lens_cpu=_Fake2D()), 15, positive=True, max_window=32))


class PageSlotsFallbackTests(unittest.TestCase):
    def setUp(self):
        policy._reset_page_geometry_cache()
        self.addCleanup(policy._reset_page_geometry_cache)

    def test_unavailable_server_args_warn_without_pinning_later_geometry(self):
        def unavailable():
            raise ValueError("Global server args is not set yet!")

        with patch("sgl_npu_mega.integration.policy._read_server_args", side_effect=unavailable):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                self.assertEqual(policy.page_slots(), policy.MIN_PAGE_SLOTS)
        self.assertTrue(any(issubclass(w.category, RuntimeWarning) for w in caught))

        live = NS(page_size=128, context_length=131072)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            with patch("sgl_npu_mega.integration.policy._read_server_args", return_value=None):
                self.assertEqual(policy.page_slots(), policy.MIN_PAGE_SLOTS)
            with patch("sgl_npu_mega.integration.policy._read_server_args", return_value=live) as reader:
                self.assertEqual(policy.page_slots(), 1024)
                self.assertEqual(policy.page_slots(), 1024)
                self.assertEqual(reader.call_count, 1)
            with patch("sgl_npu_mega.integration.policy._read_server_args", side_effect=unavailable) as reader:
                self.assertEqual(policy.page_slots(), 1024)
                self.assertEqual(reader.call_count, 0)

    def test_cpu_seq_lens_numpy2_compat_and_window_fits_live_count(self):
        # NumPy 2.x arrays expose .device == "cpu" (a str without .type).
        np2_like = NS(device="cpu", reshape=lambda *_: NS(tolist=lambda: [16, 32, 999999]))
        self.assertEqual(policy.cpu_seq_lens_values(np2_like), (16, 32, 999999))
        batch = NS(seq_lens_cpu=np2_like)
        self.assertFalse(policy.window_fits(batch, 6, max_window=1024))
        self.assertTrue(policy.window_fits(batch, 6, max_window=1024, live_count=2))
        self.assertFalse(policy.window_fits(batch, 6, max_window=1024, live_count=0))


if __name__ == "__main__":
    unittest.main()
