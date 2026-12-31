import os
import subprocess
import tempfile
import unittest
from pathlib import Path

LAUNCH = Path(__file__).resolve().parents[2] / "scripts" / "launch.sh"

# launch.sh ends with `exec "${PYTHON:-python3}" -m sglang.launch_server ...`, so a
# stub interpreter is enough to see what the server would have been started with:
# the environment launch.sh exported, and the switches it passed on.
STUB = """#!/usr/bin/env bash
echo "STUB_ENV MK_DRAFT=${SGLANG_NPU_MK_DRAFT_DECODE} FUSE=${SGLANG_NPU_FUSE_DRAFT_DECODE} PLUGINS=${SGLANG_PLUGINS:-} TQ=${TASK_QUEUE_ENABLE:-} SHARE_POOL=${SGLANG_NPU_SHARE_DSPARK_GRAPH_POOL:-} MID_FOLD=${SGLANG_OPT_DSV41_DSPARK_MID_FOLD:-} ALLOC=${PYTORCH_NPU_ALLOC_CONF:-} PACK_CACHE=${SGLANG_NPU_DSV41_PACK_CACHE:-}"
echo "$@"
"""


def run(*args, python=None, profile="auto", steps="7", model="/tmp/unused-checkpoint", extra_env=None):
    env = dict(os.environ, MODEL=model, MODEL_PROFILE=profile, STEPS=steps)
    for key in (
        "SPECULATIVE_ALGORITHM",
        "DSPARK_BLOCK_SIZE",
        "SGLANG_PLUGINS",
        "TASK_QUEUE_ENABLE",
        "SGLANG_NPU_SHARE_DSPARK_GRAPH_POOL",
        "SGLANG_OPT_DSV41_DSPARK_MID_FOLD",
        "PYTORCH_NPU_ALLOC_CONF",
        "SGLANG_NPU_DSV41_PACK_CACHE",
    ):
        env.pop(key, None)
    if extra_env:
        env.update(extra_env)
    if python is not None:
        env["PYTHON"] = python
    return subprocess.run(
        ["bash", str(LAUNCH), *args], env=env, capture_output=True, text=True
    )


def config(mode=None, *, profile="auto", model="/tmp/unused-checkpoint", extra_env=None):
    args = ["--print-config"] + ([mode] if mode is not None else [])
    result = run(*args, profile=profile, model=model, extra_env=extra_env)
    assert result.returncode == 0, result.stderr
    return dict(part.split("=", 1) for part in result.stdout.strip().split(" "))


class LaunchModeTests(unittest.TestCase):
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
                self.assertEqual(cfg["mode"], mode)
                self.assertEqual(cfg["target_impl"], target)
                self.assertEqual(cfg["draft_impl"], draft)
                self.assertEqual(cfg["draft_fused"], fused)
                self.assertEqual(cfg["mk_draft"], mk_draft)
                self.assertEqual(cfg["fuse_draft"], fused)
                self.assertEqual(cfg["supported"], "1")
                self.assertEqual(cfg["plugin"], "0" if mode.startswith("sglang") else "1")
                self.assertEqual(cfg["spec"], "0" if mode.endswith("nospec") else "1")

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
            stub.write_text(STUB, encoding="utf-8")
            stub.chmod(0o755)
            for mode, mk_draft, fuse in (
                ("mega_spec_sglang_draft", "0", "0"),
                ("mega_spec_no_fuse_draft", "1", "0"),
                ("mega_spec_fused_draft", "1", "1"),
            ):
                with self.subTest(mode=mode):
                    result = run(mode, python=str(stub))
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn(
                        f"STUB_ENV MK_DRAFT={mk_draft} FUSE={fuse}", result.stdout
                    )
                    self.assertIn("--enable-npu-megakernel", result.stdout)
                    self.assertNotIn("--disable-overlap-schedule", result.stdout)
                    self.assertNotIn("--skip-server-warmup", result.stdout)
                    self.assertIn("--speculative-algorithm NEXTN", result.stdout)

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

    def test_auto_profile_detects_dsv41_flash(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp)
            (model / "config.json").write_text(
                '{"architectures": ["DeepseekV41ForCausalLM"], "model_type": "deepseek_v41", "dspark_block_size": 5}',
                encoding="utf-8",
            )
            cfg = config(model=model.as_posix(), profile="auto")
        self.assertEqual(cfg["model_profile"], "dsv41_flash")
        self.assertEqual(cfg["speculative_algorithm"], "DSPARK")
        self.assertEqual(cfg["dspark_block_size"], "5")

    def test_dsv41_flash_launches_with_dspark_flags_and_clean_baseline_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            stub = Path(tmp) / "python3"
            stub.write_text(STUB, encoding="utf-8", newline="\n")
            stub.chmod(0o755)
            result = run(
                "sglang_spec",
                python=stub.as_posix(),
                profile="dsv41_flash",
                extra_env={"DSPARK_BLOCK_SIZE": "5"},
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--speculative-algorithm DSPARK", result.stdout)
        self.assertIn("--speculative-dspark-block-size 5", result.stdout)
        self.assertIn("--speculative-num-steps 1", result.stdout)
        self.assertIn("--speculative-num-draft-tokens 6", result.stdout)
        self.assertNotIn("--speculative-algorithm NEXTN", result.stdout)
        self.assertNotIn("--quantization modelslim", result.stdout)
        self.assertIn("--skip-server-warmup", result.stdout)
        self.assertIn("--context-length 8192", result.stdout)
        self.assertIn("--mem-fraction-static 0.80", result.stdout)
        self.assertIn("PLUGINS= ", result.stdout)
        self.assertIn("MID_FOLD= ", result.stdout)
        self.assertIn("ALLOC=expandable_segments:True", result.stdout)

    def test_dsv41_mega_exports_runtime_defaults_and_respects_overrides(self):
        with tempfile.TemporaryDirectory() as tmp:
            stub = Path(tmp) / "python3"
            stub.write_text(STUB, encoding="utf-8", newline="\n")
            stub.chmod(0o755)
            result = run(
                "mega_spec_no_fuse_draft",
                python=stub.as_posix(),
                profile="dsv41_flash",
                extra_env={"DSPARK_BLOCK_SIZE": "7"},
            )
            override = run(
                "mega_spec_sglang_draft",
                python=stub.as_posix(),
                profile="dsv41_flash",
                extra_env={"SGLANG_OPT_DSV41_DSPARK_MID_FOLD": "0"},
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--enable-npu-megakernel", result.stdout)
        self.assertIn("--skip-server-warmup", result.stdout)
        self.assertIn("--speculative-dspark-block-size 7", result.stdout)
        self.assertIn("--speculative-num-draft-tokens 8", result.stdout)
        for token in (
            "MK_DRAFT=1",
            "PLUGINS=npu_megakernel",
            "TQ=1",
            "SHARE_POOL=0",
            "MID_FOLD=1",
        ):
            self.assertIn(token, result.stdout)
        self.assertEqual(override.returncode, 0, override.stderr)
        self.assertIn("MK_DRAFT=0", override.stdout)
        self.assertIn("MID_FOLD=0", override.stdout)

    def test_dsv41_gamma_comes_from_checkpoint_when_unset(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "ckpt"
            model.mkdir()
            (model / "config.json").write_text(
                '{"architectures": ["DeepseekV41ForCausalLM"], "dspark_block_size": 4}',
                encoding="utf-8",
            )
            stub = Path(tmp) / "python3"
            stub.write_text(STUB, encoding="utf-8", newline="\n")
            stub.chmod(0o755)
            result = run(
                "sglang_spec",
                python=stub.as_posix(),
                profile="auto",
                model=model.as_posix(),
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--speculative-dspark-block-size 4", result.stdout)
        self.assertIn("--speculative-num-draft-tokens 5", result.stdout)

    def test_auto_profile_rejects_incompatible_deepseek_v4_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "other_v4"
            model.mkdir()
            (model / "config.json").write_text(
                '{"architectures": ["DeepseekV4ForCausalLM"], "model_type": "deepseek_v4", '
                '"hidden_size": 4096, "moe_intermediate_size": 2048, '
                '"n_routed_experts": 256, "num_hidden_layers": 43}',
                encoding="utf-8",
            )
            cfg = config(model=model.as_posix(), profile="auto")
        self.assertNotEqual(cfg["model_profile"], "dsv41_flash")

    def test_dsv41_launcher_leaves_pack_cache_unset_for_space_aware_selector(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "ckpt"
            model.mkdir()
            stub = Path(tmp) / "python3"
            stub.write_text(STUB, encoding="utf-8", newline="\n")
            stub.chmod(0o755)
            auto_run = run(
                "mega_spec_no_fuse_draft",
                python=stub.as_posix(),
                profile="dsv41_flash",
                model=model.as_posix(),
            )
            override_run = run(
                "mega_spec_no_fuse_draft",
                python=stub.as_posix(),
                profile="dsv41_flash",
                model=model.as_posix(),
                extra_env={"SGLANG_NPU_DSV41_PACK_CACHE": "/custom/pack_cache"},
            )
        self.assertEqual(auto_run.returncode, 0, auto_run.stderr)
        self.assertIn("PACK_CACHE=\n", auto_run.stdout)
        self.assertEqual(override_run.returncode, 0, override_run.stderr)
        self.assertIn("PACK_CACHE=/custom/pack_cache\n", override_run.stdout)


if __name__ == "__main__":
    unittest.main()
