import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

LAUNCH = Path(__file__).resolve().parents[2] / "scripts" / "launch.sh"

# launch.sh ends with `exec "${PYTHON:-python3}" -m sglang.launch_server ...`, so a
# stub interpreter is enough to see what the server would have been started with:
# the environment launch.sh exported, and the switches it passed on.
STUB = """#!/usr/bin/env bash
echo "STUB_ENV MK_DRAFT=${SGLANG_NPU_MK_DRAFT_DECODE} FUSE=${SGLANG_NPU_FUSE_DRAFT_DECODE} MHC_FUSE=${SGLANG_OPT_FUSE_MHC_POST_PRE:-unset} TL_PRE=${SGLANG_OPT_USE_TILELANG_MHC_PRE:-unset} TL_POST=${SGLANG_OPT_USE_TILELANG_MHC_POST:-unset}"
echo "$@"
"""


def run(*args, python=None, profile="auto", steps=None, mhc_fuse=None, tl_pre=None, tl_post=None, model="/tmp/unused-checkpoint"):
    env = dict(os.environ, MODEL=model, MODEL_PROFILE=profile)
    env["STEPS"] = env.get("STEPS", "7") if steps is None else steps
    env.pop("SGLANG_OPT_FUSE_MHC_POST_PRE", None)
    env.pop("SGLANG_OPT_USE_TILELANG_MHC_PRE", None)
    env.pop("SGLANG_OPT_USE_TILELANG_MHC_POST", None)
    if mhc_fuse is not None:
        env["SGLANG_OPT_FUSE_MHC_POST_PRE"] = mhc_fuse
    if tl_pre is not None:
        env["SGLANG_OPT_USE_TILELANG_MHC_PRE"] = tl_pre
    if tl_post is not None:
        env["SGLANG_OPT_USE_TILELANG_MHC_POST"] = tl_post
    if python is not None:
        env["PYTHON"] = python
    return subprocess.run(
        ["bash", LAUNCH.as_posix(), *args], env=env, capture_output=True, text=True
    )


def config(mode=None, **kwargs):
    args = ["--print-config"] + ([mode] if mode is not None else [])
    result = run(*args, **kwargs)
    assert result.returncode == 0, result.stderr
    return dict(part.split("=", 1) for part in result.stdout.strip().split(" "))


class LaunchModeTests(unittest.TestCase):
    def test_auto_profile_warns_on_unrecognized_architecture(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp)
            for arch, profile, warn in (
                ("UnknownModel", "glm53", True),
                ("GlmMoeDsaForCausalLM", "glm53", False),
                ("Glm5NextForConditionalGeneration", "glm53_flash", False),
            ):
                with self.subTest(arch=arch):
                    (model / "config.json").write_text(f'{{"architectures": ["{arch}"]}}', encoding="utf-8")
                    result = run("--print-config", model=model.as_posix())
                    self.assertEqual(result.returncode, 0)
                    self.assertIn(f"model_profile={profile}", result.stdout.split())
                    self.assertEqual("falling back to glm53" in result.stderr, warn)
        self.assertNotIn("falling back", run("--print-config", profile="glm53").stderr)
        self.assertNotIn("falling back", run("--print-config", model="").stderr)
        self.assertEqual(run("--print-config", profile="unknown_profile").returncode, 2)

    def test_two_dimensions_are_independent(self):
        # (target impl, draft impl, draft fused, MK owns draft, supported)
        expected = {
            "sglang_nospec": ("sglang", "none", "0", "0"),
            "sglang_spec": ("sglang", "sglang", "0", "0"),
            "mega_nospec": ("mega", "none", "0", "0"),
            "mega_spec_sglang_draft": ("mega", "sglang", "0", "0"),
            "mega_spec_fused_draft": ("mega", "mega", "1", "1"),
            "mega_spec_no_fuse_draft": ("mega", "mega", "0", "1"),
        }
        for mode, (target, draft, fused, mk_draft) in expected.items():
            with self.subTest(mode=mode):
                cfg = config(mode)
                self.assertEqual(cfg["model_profile"], "glm53")
                self.assertEqual(config(mode, profile="glm53"), cfg)
                self.assertEqual(cfg["mode"], mode)
                self.assertEqual(cfg["target_impl"], target)
                self.assertEqual(cfg["draft_impl"], draft)
                self.assertEqual(cfg["draft_fused"], fused)
                self.assertEqual(cfg["mk_draft"], mk_draft)
                self.assertEqual(cfg["fuse_draft"], fused)
                self.assertEqual(cfg["supported"], "1")
                self.assertEqual(cfg["plugin"], "0" if mode.startswith("sglang") else "1")
                self.assertEqual(cfg["spec"], "0" if mode.endswith("nospec") else "1")

    def test_flash_reports_unsupported_draft_settings(self):
        for mode, fused in (("mega_spec_fused_draft", "1"), ("mega_spec_no_fuse_draft", "0")):
            for scheduling, steps, reason in (
                ("static", "1", "STEPS"),
                ("static", "8", "STEPS"),
                ("static", "abc", "STEPS"),
                ("dynamic", "2", "SCHEDULING_MODE"),
            ):
                with self.subTest(mode=mode, scheduling=scheduling, steps=steps), patch.dict(os.environ, SCHEDULING_MODE=scheduling):
                    cfg = config(mode, profile="glm53_flash", steps=steps)
                    self.assertEqual((cfg["supported"], cfg["mk_draft"], cfg["fuse_draft"]), ("0", "1", fused))
                    self.assertIn(reason, cfg["reason"])
                    self.assertEqual(run(mode, profile="glm53_flash", steps=steps).returncode, 2)

    def test_sglang_spec_reports_invalid_steps_before_launch(self):
        for profile in ("glm53", "glm53_flash"):
            for steps in ("0", "abc", ""):
                with self.subTest(profile=profile, steps=steps):
                    cfg = config("sglang_spec", profile=profile, steps=steps)
                    self.assertEqual(cfg["supported"], "0")
                    self.assertEqual(cfg["reason"], "requires_positive_integer_STEPS")
                    self.assertEqual(run("sglang_spec", profile=profile, steps=steps, python="false").returncode, 2)

    def test_model_swap_and_fusion_are_not_the_same_thing(self):
        sglang_draft = config("mega_spec_sglang_draft")
        stepwise = config("mega_spec_no_fuse_draft")
        fused = config("mega_spec_fused_draft")
        self.assertEqual(sglang_draft["draft_impl"], "sglang")
        self.assertEqual(stepwise["draft_impl"], "mega")
        self.assertEqual(stepwise["draft_fused"], "0")
        self.assertEqual(fused["draft_impl"], "mega")
        self.assertEqual(fused["draft_fused"], "1")
        self.assertNotEqual(sglang_draft["mode"], stepwise["mode"])
        self.assertNotEqual(stepwise["mode"], fused["mode"])

    def test_every_mode_reaches_the_server_with_its_own_switches(self):
        with tempfile.TemporaryDirectory() as tmp:
            stub = Path(tmp) / "python3"
            stub.write_text(STUB, encoding="utf-8", newline="\n")
            stub.chmod(0o755)
            for mode, mk_draft, fuse in (
                ("mega_spec_sglang_draft", "0", "0"),
                ("mega_spec_no_fuse_draft", "1", "0"),
                ("mega_spec_fused_draft", "1", "1"),
            ):
                with self.subTest(mode=mode):
                    result = run(mode, python=stub.as_posix())
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn(
                        f"STUB_ENV MK_DRAFT={mk_draft} FUSE={fuse} MHC_FUSE=unset TL_PRE=unset TL_POST=unset",
                        result.stdout,
                    )
                    self.assertIn("--enable-npu-megakernel", result.stdout)
                    self.assertNotIn("--disable-overlap-schedule", result.stdout)
                    self.assertIn("--speculative-algorithm NEXTN", result.stdout)
                    self.assertNotIn("--watchdog-timeout", result.stdout)
                    self.assertIn("--page-size 128", result.stdout)
                    self.assertIn("--chunked-prefill-size 8192", result.stdout)
                    self.assertIn(
                        '--cuda-graph-config {"decode":{"backend":"full","bs":[1]}}',
                        result.stdout,
                    )

    def test_flash_fused_profile_passes_its_server_parameters(self):
        with tempfile.TemporaryDirectory() as tmp:
            stub = Path(tmp) / "python3"
            stub.write_text(STUB, encoding="utf-8", newline="\n")
            stub.chmod(0o755)
            flash = run("mega_spec_fused_draft", python=stub.as_posix(), profile="glm53_flash")
        self.assertEqual(flash.returncode, 0, flash.stderr)
        for arg in (
            "STUB_ENV MK_DRAFT=1 FUSE=1 MHC_FUSE=0 TL_PRE=0 TL_POST=0", "--page-size 512", "--tp-size 8",
            "--watchdog-timeout 600", "--chunked-prefill-size 8192", "--context-length 131072",
            '--cuda-graph-config {"decode":{"backend":"full","bs":[1]}}',
        ):
            self.assertIn(arg, flash.stdout)

    @patch.dict(os.environ, KV_CACHE_DTYPE="fp8_e4m3")
    def test_flash_fp8_kv_override(self):
        self.assertEqual(config(profile="glm53_flash")["kv_cache_dtype"], "fp8_e4m3")
        with patch.dict(os.environ, KV_CACHE_DTYPE="int8"):
            self.assertEqual(run("--print-config", profile="glm53_flash").returncode, 2)
            self.assertEqual(config(profile="glm53")["kv_cache_dtype"], "fp8_e4m3")

    def test_flash_rejects_incompatible_mhc_fusion(self):
        result = run("--print-config", profile="glm53_flash", mhc_fuse="1")
        self.assertEqual(result.returncode, 2)
        self.assertIn("SGLANG_OPT_FUSE_MHC_POST_PRE=0", result.stderr)
        for kwargs in ({"tl_pre": "1"}, {"tl_post": "1"}):
            res = run("--print-config", profile="glm53_flash", **kwargs)
            self.assertEqual(res.returncode, 2)
            self.assertIn("SGLANG_OPT_USE_TILELANG_MHC_PRE=0", res.stderr)
        self.assertEqual(config(profile="glm53", mhc_fuse="1")["model_profile"], "glm53")
        self.assertEqual(config("mega_spec_fused_draft", profile="glm53_flash", mhc_fuse="")["supported"], "1")
        self.assertEqual(config("mega_spec_no_fuse_draft", profile="glm53_flash")["supported"], "1")

    def test_flash_mhc_boolean_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            stub = Path(tmp) / "python3"
            stub.write_text(STUB, encoding="utf-8", newline="\n")
            stub.chmod(0o755)
            for value in ("0", "false", "OFF", "no", "n", "", "  FaLsE\t", "  "):
                with self.subTest(value=value):
                    result = run(profile="glm53_flash", python=stub.as_posix(), mhc_fuse=value, tl_pre=value, tl_post=value)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn("MHC_FUSE=0 TL_PRE=0 TL_POST=0", result.stdout)
        for key in ("mhc_fuse", "tl_pre", "tl_post"):
            for value in ("1", "true", "yes", "on", "invalid", "f alse"):
                with self.subTest(key=key, value=value):
                    self.assertEqual(run("--print-config", profile="glm53_flash", **{key: value}).returncode, 2)

    def test_default_is_the_fused_draft_mode(self):
        default = config()
        self.assertEqual(default["mode"], "mega_spec_fused_draft")
        self.assertEqual(default["mk_draft"], "1")
        self.assertEqual(default["fuse_draft"], "1")

    def test_unknown_mode_fails_with_usage(self):
        result = run("not_a_mode")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Unknown launch mode", result.stderr)
        self.assertIn("mega_spec_no_fuse_draft", result.stderr)

    def test_help_explains_both_dimensions(self):
        result = run("--help")
        self.assertEqual(result.returncode, 0)
        for mode in (
            "sglang_nospec",
            "sglang_spec",
            "mega_nospec",
            "mega_spec_sglang_draft",
            "mega_spec_fused_draft",
            "mega_spec_no_fuse_draft",
        ):
            self.assertIn(mode, result.stdout)
        self.assertIn("SGLANG_NPU_MK_DRAFT_DECODE", result.stdout)
        self.assertIn("SGLANG_NPU_FUSE_DRAFT_DECODE", result.stdout)


if __name__ == "__main__":
    unittest.main()
