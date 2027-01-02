"""Contract between this plugin and the SGLang host.

Set ``SGLANG_NPU_MEGA_HOST_CONTRACT=1`` to fail instead of skip when host NPU hooks are absent.
"""

import ast
import importlib
import inspect
import json
import os
import sys
import unittest
from dataclasses import fields
from functools import wraps
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from tests.unit._fixtures import patch_modules, require_modules

ROOT = Path(__file__).resolve().parents[2]
HOST_MODULES = {
    "sglang.kernels.plugin_kernels.npu.spec": ("register", "Decline", "MegakernelSpec"),
    "sglang.srt.kernel_plugins.npu": ("install_npu_megakernel",),
    "sglang.srt.model_executor.runner_backend.utils": ("resolve_decode_backend",),
    "sglang.srt.speculative.eagle_megakernel": ("EagleDraftRuntime",),
    "sglang.srt.speculative.eagle_draft_cuda_graph_runner": ("EAGLEDraftCudaGraphRunner",),
    "sglang.srt.model_executor.runner.decode_cuda_graph_runner": ("DecodeCudaGraphRunner",),
    "sglang.srt.hardware_backend.npu.graph_runner.npu_cudagraph_backend": ("NPUCudaGraphBackend",),
    "sglang.srt.hardware_backend.npu.attention.mla_preprocess": ("is_mla_preprocess_enabled",),
    "sglang.srt.arg_groups.model_override_base": ("resolved_view",),
    "sglang.srt.arg_groups.resolution_hooks": ("register_resolution_hook",),
    "sglang.srt.plugins.hook_registry": ("HookRegistry", "HookType"),
    "sglang.srt.managers.scheduler_components.profiler_manager": ("SchedulerProfilerManager",),
    "sglang.srt.disaggregation.decode": ("DecodeTransferQueue", "FINISH_ABORT", "_is_fake_transfer"),
    "sglang.srt.speculative.eagle_utils": ("per_step_draft_out_cache_loc",),
    "sglang.srt.model_executor.forward_context": (
        "get_req_to_token_pool",
        "get_token_to_kv_pool",
    ),
    "sglang.srt.runtime_context": ("get_parallel", "get_server_args"),
    "sglang.srt.model_executor.model_runner": ("ModelRunner",),
    "sglang.srt.speculative.eagle_worker_v2": ("EagleDraftWorker",),
    "sglang.srt.speculative.base_spec_worker": ("EagleDraftWorkerBase",),
}
HOST_PRIVATE_METHODS = {
    "sglang.srt.model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner": (
        "_make_graph_key",
        "_resolve_attention_variant",
    ),
    "sglang.srt.speculative.eagle_draft_cuda_graph_runner.EAGLEDraftCudaGraphRunner": (
        "_make_graph_key",
        "_sampling_variant",
        "_resolve_attention_variant",
    ),
}
HOST_PRIVATE_ATTRS = {
    "sglang.srt.model_executor.model_runner.ModelRunner": ("canary_manager",),
    "sglang.srt.speculative.base_spec_worker.EagleDraftWorkerBase": (
        "_topk1_parents_prealloc",
        "_topk1_score_indices_prealloc",
    ),
    "sglang.srt.plugins.hook_registry.HookRegistry": ("_patched",),
}
HOST_PRIVATE_SOURCE = {
    "sglang.srt.model_executor.model_runner": (
        "self.capture_head_hooks",
        "self.capture_tail_hooks",
        "self.canary_manager",
    ),
    "sglang.srt.arg_groups.model_override_base": ("server_args._model_config",),
}
BLADERT_PRIVATE = {
    "bladert.graph.compile.runtime.MegakernelRuntime": ("_run_with_static_tuning", "run_with_static_tuning"),
    "bladert.graph.capture.dag.MegaCapture": (),
}
HOST_CLASS_ATTRS = {
    ("sglang.srt.speculative.eagle_megakernel", "EagleDraftRuntime"): (
        "bind_draft_graphs", "begin_draft_round", "run_draft_loop",
    ),
    ("sglang.srt.speculative.eagle_worker_v2", "EagleDraftWorker"): (
        "draft", "draft_forward",
    ),
    ("sglang.srt.speculative.eagle_draft_cuda_graph_runner", "EAGLEDraftCudaGraphRunner"): (
        "can_run_graph", "_make_graph_key", "_sampling_variant", "_resolve_attention_variant",
    ),
    ("sglang.srt.model_executor.runner.decode_cuda_graph_runner", "DecodeCudaGraphRunner"): (
        "_resolve_attention_variant",
    ),
    ("sglang.srt.managers.scheduler_components.profiler_manager", "SchedulerProfilerManager"): (
        "_start_profile", "_stop_profile",
    ),
    ("sglang.srt.disaggregation.decode", "DecodeTransferQueue"): (
        "_commit_transfer_to_req",
    ),
}


def _parse(rel: str) -> ast.Module:
    return ast.parse((ROOT / rel).read_text(encoding="utf-8"))


def _top_names(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
    return names


def _class_methods(tree: ast.Module, cls: str) -> set[str]:
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == cls:
            return {c.name for c in node.body if isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef))}
    return set()


class PluginSurfaceTests(unittest.TestCase):
    def test_public_plugin_surfaces_exist(self):
        self.assertIn("register", _top_names(_parse("sgl_npu_mega/__init__.py")))
        self.assertIn("sglang.kernels.plugin_kernels.npu.spec", (ROOT / "sgl_npu_mega/__init__.py").read_text(encoding="utf-8"))
        self.assertLessEqual({"TARGET", "NEXTN"}, _top_names(_parse("sgl_npu_mega/models/glm52/spec.py")))
        self.assertLessEqual({"capture_one", "replay", "cleanup"}, _class_methods(_parse("sgl_npu_mega/integration/graph_backend.py"), "MegaGraphBackend"))
        self.assertLessEqual({"graph_backend", "target_route"}, _class_methods(_parse("sgl_npu_mega/integration/binding.py"), "Binding"))

    def test_lazy_registration_and_model_specific_constraints(self):
        from sgl_npu_mega import register
        from sgl_npu_mega.integration import arg_gate
        from sgl_npu_mega.integration.policy import ModelConstraints
        from sgl_npu_mega.integration.supported_models import ModelProvider, SUPPORTED_MODELS

        provider = ModelProvider("example.spec:TARGET", ModelConstraints(64, "bf16", 4))
        registry = Mock()
        with (
            patch.dict(SUPPORTED_MODELS, ExampleTarget=provider),
            patch.dict(sys.modules, {"sglang.kernels.plugin_kernels.npu.spec": NS(register=registry)}),
            patch("sgl_npu_mega.integration.arg_gate.install_arg_gate"),
            patch("sgl_npu_mega.integration.profile_follow.install_profile_follow"),
        ):
            register()
        self.assertEqual(
            {c.kwargs["architecture"]: c.kwargs["path"] for c in registry.call_args_list},
            {
                "GlmMoeDsaForCausalLM": "sgl_npu_mega.models.glm52.spec:TARGET",
                "GlmMoeDsaForCausalLMNextN": "sgl_npu_mega.models.glm52.spec:NEXTN",
                "Glm5NextForConditionalGeneration": "sgl_npu_mega.models.glm53_flash.glm53_flash_spec:TARGET",
                "Glm5NextForConditionalGenerationNextN": "sgl_npu_mega.models.glm53_flash.glm53_flash_spec:NEXTN",
                "ExampleTarget": "example.spec:TARGET",
            },
        )

        cfg = NS(device="npu", enable_npu_megakernel=True)
        with (
            patch.dict(SUPPORTED_MODELS, ExampleTarget=provider),
            patch.dict(sys.modules, {"sglang.srt.arg_groups.model_override_base": NS(resolved_view=lambda _: cfg)}),
            patch.object(arg_gate, "_architectures", return_value=("ExampleTarget",)),
            patch("sgl_npu_mega.integration.policy.serving_config_failures") as check,
        ):
            arg_gate._failures(cfg)
        check.assert_called_once_with(cfg, constraints=provider.constraints)

    def _binding_module(self):
        require_modules("torch")
        from sgl_npu_mega import integration

        host = {
            "sglang.kernels.plugin_kernels.npu.spec": Mock(),
            "sglang.srt.environ": Mock(),
            "sglang.srt.model_executor.runner.decode_cuda_graph_runner": Mock(),
            "sglang.srt.runtime_context": Mock(),
            "sglang.srt.speculative.eagle_draft_cuda_graph_runner": Mock(),
        }
        mod_name = "sgl_npu_mega.integration.binding"
        saved_mod = sys.modules.get(mod_name)
        saved_attr = getattr(integration, "binding", None)

        def _restore():
            if saved_mod is None:
                sys.modules.pop(mod_name, None)
            else:
                sys.modules[mod_name] = saved_mod
            if saved_attr is None:
                vars(integration).pop("binding", None)
            else:
                setattr(integration, "binding", saved_attr)

        self.addCleanup(_restore)
        with patch.dict(vars(integration)), patch_modules(host):
            sys.modules.pop(mod_name, None)
            return importlib.import_module(mod_name)

    def test_binding_rolls_back_peer_and_gather_failures(self):
        binding = self._binding_module()
        import torch

        model = torch.nn.Linear(2, 2)
        b = binding.Binding("target", "stepwise", 5, Mock(), build_runtime=Mock(), constraints=Mock())
        b.audit, b._write_audit = True, Mock()

        def peer_failure(outcomes, local, *, group):
            outcomes[:] = [local, "peer OOM"]

        with (patch.object(binding, "check_tp_routing", return_value=(object(), 2)),
              patch.object(binding, "get_parallel", side_effect=AssertionError("TP group queried twice")),
              patch.object(torch.distributed, "all_gather_object") as gather):
            for failure in (peer_failure, RuntimeError("gather failed")):
                gather.side_effect = failure
                with self.assertRaisesRegex(RuntimeError, "peer OOM|gather failed"):
                    b.build(model)
                self.assertIsNone(b.runtime)
                self.assertFalse(hasattr(model, "_derived_weight_cache_error"))
        b._write_audit.assert_not_called()

    def test_binding_audit_and_buffer_storage_guard(self):
        binding = self._binding_module()
        import torch

        bridge = NS(binding_layout=Mock(return_value={"model": "example"}))
        with (
            TemporaryDirectory() as directory,
            patch.dict(os.environ, MK_AUDIT_DIR=directory),
            patch.object(binding, "check_tp_routing", return_value=(object(), 1)),
            patch.object(binding, "get_parallel", return_value=NS(tp_rank=2)),
        ):
            provider = binding.Binding(
                "target", "stepwise", 7, object(), build_runtime=Mock(), constraints=Mock()
            )
            model = torch.nn.Linear(2, 2)
            provider.build(model)
            self.assertFalse(list(Path(directory).iterdir()))

            provider.bridge = bridge
            provider.build(model)
            bridge.binding_layout.assert_called_once_with(provider.runtime)
            self.assertEqual(
                json.loads((Path(directory) / "tp2/bind-target.json").read_text()),
                {"model": "example"},
            )

            bridge.binding_layout.side_effect = OSError("audit failed")
            with self.assertLogs("sgl_npu_mega.integration.binding", "ERROR"):
                provider.build(model)
            self.assertIs(provider.runtime, provider._build_runtime.return_value)

            model.register_buffer("workspace", torch.zeros(1), persistent=False)
            del model._derived_weight_cache_error

            def move_workspace(loaded, *, draft):
                self.assertFalse(draft)
                loaded.workspace = loaded.workspace.clone()
                return object()

            provider._build_runtime = move_workspace
            with self.assertRaisesRegex(RuntimeError, "workspace:"):
                provider.build(model)
            self.assertIsNone(provider.runtime)
            self.assertFalse(hasattr(model, "_derived_weight_cache_error"))

def missing_host_modules(module_names=HOST_MODULES) -> list[str]:
    """The host modules that cannot be imported here, each with its reason."""
    missing = []
    for module_name in module_names:
        try:
            importlib.import_module(module_name)
        except Exception as exc:  # not installed, or a build that breaks on import
            missing.append(f"{module_name} ({type(exc).__name__}: {exc})")
    return missing


class HostContractTests(unittest.TestCase):
    """Runs wherever the host SGLang build with the NPU hooks is importable."""

    def setUp(self):
        self.require_modules(HOST_MODULES)

    def require_modules(self, module_names):
        missing = missing_host_modules(module_names)
        if not missing:
            return
        reason = "host modules are not importable here: " + "; ".join(missing)
        if os.environ.get("SGLANG_NPU_MEGA_HOST_CONTRACT") == "1":
            self.fail(reason)
        self.skipTest(reason)

    def test_glm53_flash_host_verify_output(self):
        """Verify full FP32 Verify logits output matches the host SGLang logits ABI with an isolated wrapper shell."""
        import torch
        from sgl_npu_mega.models.glm53_flash.glm53_flash_model import Glm53FlashMegaModel
        from sgl_npu_mega.models.glm53_flash.glm53_flash_target_graph import publish_verify_output

        weight = torch.arange(32, dtype=torch.bfloat16).reshape(8, 4)
        hidden = torch.arange(24, dtype=torch.bfloat16).reshape(6, 4)
        model = Glm53FlashMegaModel(
            layers=(), final_norm_weight=torch.ones(4), final_norm_eps=1e-5, final_norm_bias=None,
            lm_head_weight=weight, tp_sum=None, tp_size=1, tp_group_name=None, valid_vocab_size=8,
        )
        out = model._lm_head(None, None, hidden)
        self.assertIs(publish_verify_output(out), out)
        self.assertIs(out.hidden_states, hidden)
        self.assertTrue(torch.equal(out.next_token_logits, torch.nn.functional.linear(hidden, weight).float()))
        published = publish_verify_output(out, copy_output=lambda _k, t: t.clone(), shape_key=1)
        self.assertIsNot(out, published)
        self.assertIsNot(published.next_token_logits, out.next_token_logits)
        self.assertTrue(torch.equal(published.next_token_logits, out.next_token_logits))

    def test_preparation_and_draft_protocol(self):
        from sgl_npu_mega.integration.binding import Binding

        spec = importlib.import_module("sglang.kernels.plugin_kernels.npu.spec")
        mode_fields = {"mode", "draft_mode"}.intersection(spec.NpuBinding.__annotations__)
        self.assertTrue(mode_fields, "NpuBinding must declare mode or draft_mode")
        binding = Binding("nextn", "fused", 5, Mock(), constraints=Mock())
        for name in mode_fields:
            self.assertEqual(getattr(binding, name), "fused")
        self.assertLessEqual({"model", "token_to_kv_pool", "physical_slots"}, {f.name for f in fields(spec.PreparationView)})
        for method in ("build", "graph_backend"):
            self.assertTrue(callable(getattr(spec.NpuBinding, method)))

    def test_draft_host_metadata_and_replay_contract(self):
        """Verify signatures and metadata fields of SGLang Draft runner and Ascend DSA backend."""
        runner_mod = "sglang.srt.speculative.eagle_draft_cuda_graph_runner"
        dsa_mod = "sglang.srt.hardware_backend.npu.attention.ascend_dsa_backend"
        self.require_modules((runner_mod, dsa_mod))

        runner = importlib.import_module(runner_mod).EAGLEDraftCudaGraphRunner
        for attr in ("execute", "_replay_graph", "_make_graph_key", "_sampling_variant", "_resolve_attention_variant", "_pad_to_bucket"):
            self.assertTrue(hasattr(runner, attr), f"EAGLEDraftCudaGraphRunner.{attr} is missing")

        dsa = importlib.import_module(dsa_mod)
        draft_backend = dsa.AscendDSAAttnMultiStepDraftBackend
        self.assertIs(draft_backend.backend_cls, dsa.AscendDSAAttnBackend)
        for backend in (draft_backend, dsa.AscendDSAAttnBackend):
            sig = inspect.signature(backend.init_forward_metadata_out_graph)
            sig.bind(object(), object())
            sig.bind(object(), object(), in_capture=True)
            self.assertIs(sig.parameters["in_capture"].default, False)
        self.assertLessEqual(
            {"block_tables", "actual_seq_lengths_q", "actual_seq_lengths_kv", "seq_lens_cpu_int",
             "seq_lens", "page_size", "cache_lens_int32", "real_page_table"},
            {field.name for field in fields(dsa.AscendDSAForwardMetadata)},
        )

    def test_glm53_flash_private_host_attributes_contract(self):
        """Verify private host attributes referenced by GLM-5.3-Flash exist in the served SGLang build."""
        npu = "sglang.srt.hardware_backend.npu"
        targets = (
            ("sglang.srt.models.deepseek_nextn", "DeepseekModelNextN", "_project_with_target_hidden"),
            ("sglang.srt.models.deepseek_v2", "DeepseekV2MoE", "_forward_shared_experts"),
            (f"{npu}.attention.ascend_backend", "AscendAttnBackend", "_a5_zero_rope"),
            (f"{npu}.moe.activation", "NPUSwigluMxfp8Quant", "_apply_activation"),
            (f"{npu}.memory_pool_npu", "NPUMLATokenToKVPool", "_kv_local_offset"),
        )
        self.require_modules(tuple(mod for mod, _, _ in targets))
        for mod_name, cls, method in targets:
            owner = getattr(importlib.import_module(mod_name), cls)
            self.assertTrue(callable(getattr(owner, method, None)), f"{cls}.{method} is missing")
        moe = importlib.import_module("sglang.srt.models.deepseek_v2").DeepseekV2MoE
        self.assertTrue(any(callable(getattr(moe, name, None)) for name in ("_gate_and_topk", "gate_and_topk")))
        pool = importlib.import_module(f"{npu}.memory_pool_npu").NPUMLATokenToKVPool
        source = inspect.getsource(pool)
        for name in ("_compress_tail_k", "_compress_tail_score"):
            self.assertIn(f"self.{name}", source)

    def test_host_symbols_and_entry_point_discovery(self):
        import tomllib
        from importlib.metadata import EntryPoint, EntryPoints
        from sglang.kernels.plugin_kernels.npu import spec
        from sglang.srt import plugins

        for mod_name, symbols in HOST_MODULES.items():
            mod = importlib.import_module(mod_name)
            for sym in symbols:
                self.assertTrue(hasattr(mod, sym), f"{mod_name}.{sym} is missing")
        for (mod_name, cls_name), attrs in HOST_CLASS_ATTRS.items():
            cls = getattr(importlib.import_module(mod_name), cls_name)
            for attr in attrs:
                self.assertTrue(hasattr(cls, attr), f"{mod_name}.{cls_name}.{attr} is missing")

        points = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["entry-points"]
        group = "sglang.srt.plugins"
        self.assertEqual(points[group], {"npu_megakernel": "sgl_npu_mega:register"})
        providers = EntryPoints(EntryPoint(n, v, group) for n, v in points[group].items())
        with (
            patch.dict(spec._registry, clear=True),
            patch.object(plugins, "entry_points", return_value=providers),
            patch.object(plugins.envs.SGLANG_PLUGINS, "get", return_value=None),
            patch("sgl_npu_mega.integration.profile_follow.install_profile_follow", return_value=True),
        ):
            callback, _ = plugins.load_plugins_by_group(group)["npu_megakernel"]
            callback()
            callback()
            for arch, role, attr, mod_path in (
                ("GlmMoeDsaForCausalLM", "target", "TARGET", "sgl_npu_mega.models.glm52.spec"),
                ("GlmMoeDsaForCausalLMNextN", "nextn", "NEXTN", "sgl_npu_mega.models.glm52.spec"),
                ("Glm5NextForConditionalGeneration", "target", "TARGET", "sgl_npu_mega.models.glm53_flash.glm53_flash_spec"),
                ("Glm5NextForConditionalGenerationNextN", "nextn", "NEXTN", "sgl_npu_mega.models.glm53_flash.glm53_flash_spec"),
            ):
                exp = spec.MegakernelSpec(role, lambda resources, cfg: None)
                with patch.object(spec, "import_module", return_value=NS(**{attr: exp})) as load:
                    self.assertIs(spec.find_spec(arch), exp)
                    load.assert_called_once_with(mod_path)
            self.assertIsNone(spec.find_spec("UnregisteredModel"))

    def test_tp_routing_checked_and_online_updates_guarded(self):
        import torch
        from sgl_npu_mega.integration import binding, routing
        from sgl_npu_mega.integration.supported_models import GLM52

        model, builder = torch.nn.Linear(2, 2), Mock()
        with patch.dict(os.environ, SGLANG_NPU_MK_TP_VOTE="always"):
            b = binding.Binding("target", "stepwise", 7, Mock(), build_runtime=builder, constraints=GLM52)
        parallel = NS(tp_group=NS(cpu_group=object()))

        def gather(configs, local, *, group):
            self.assertIs(group, parallel.tp_group.cpu_group)
            configs[:] = [local, peer]

        with (
            patch.object(routing, "get_parallel", return_value=parallel),
            patch.object(binding, "get_parallel", return_value=parallel),
            patch.object(routing.dist, "get_world_size", return_value=2),
            patch.object(routing.dist, "all_gather_object", side_effect=gather),
        ):
            for peer in (("replicated", False), ("always", True)):
                with self.assertRaisesRegex(RuntimeError, "TP ranks"):
                    b.build(model)
                builder.assert_not_called()
            peer = ("always", False)
            # Build also coordinates per-rank runtime failures across TP ranks.
            peer_build_error = None

            def gather_any(configs, local, *, group):
                self.assertIs(group, parallel.tp_group.cpu_group)
                if isinstance(local, tuple):
                    configs[:] = [local, peer]
                else:
                    configs[:] = [local, peer_build_error]

            with patch.object(routing.dist, "all_gather_object", side_effect=gather_any):
                peer_build_error = "RuntimeError: peer OOM"
                with self.assertRaisesRegex(RuntimeError, "peer TP rank"):
                    b.build(model)
                builder.reset_mock()
                peer_build_error = None
                b.build(model)
                builder.assert_called_once_with(model, draft=False)
                self.assertIn("megakernel", model._derived_weight_cache_error)
                model._derived_weight_cache_error = "existing restriction"
                b.build(model)
                self.assertEqual(model._derived_weight_cache_error, "existing restriction")

    def test_draft_rebinding_preserves_host_can_run_decorator(self):
        from sgl_npu_mega.integration.draft import NpuEagleDraftRuntime

        def native(_):
            return True

        @wraps(native)
        def decorated(_):
            return False

        runner = NS(can_run_graph=decorated)
        binding = NS(draft_mode="fused", pd_decode=False)
        for _ in range(2):
            runtime = NpuEagleDraftRuntime(NS(), binding)
            runtime.bind_draft_graphs(runner)
            installed = runner.can_run_graph
            runtime.bind_draft_graphs(runner)
            self.assertIs(runner.can_run_graph, installed)
            self.assertIs(installed.__wrapped__, decorated)
            self.assertIs(installed._npu_mk_runtime, runtime)
            self.assertFalse(installed(NS()))

    def test_draft_admission_bound_once_and_host_weight_storage_guard(self):
        import torch
        from sgl_npu_mega.integration.binding import _assert_host_weights_intact, _weight_storages
        from sgl_npu_mega.integration.draft import NpuEagleDraftRuntime

        for mode in ("stepwise", "fused"):
            rt = NpuEagleDraftRuntime(Mock(), NS(draft_mode=mode, pd_decode=False))
            first, second = Mock(), Mock()
            rt.bind_draft_graphs(first)
            installed = first.can_run_graph
            rt.bind_draft_graphs(second)
            rt.bind_draft_graphs(first)
            self.assertIs(first.can_run_graph, installed)
            replacement = NpuEagleDraftRuntime(Mock(), NS(draft_mode=mode, pd_decode=False))
            replacement.bind_draft_graphs(first)
            self.assertIs(first.can_run_graph.__wrapped__, installed.__wrapped__)

        # Stepwise wrappers on worker.draft, worker.draft_forward, draft_runner.forward,
        # and draft_attn_backend.init_forward_metadata are all idempotent.
        sw_worker = Mock()
        sw_orig_draft = sw_worker.draft
        sw_orig_loop = sw_worker.draft_forward
        sw_orig_fwd = sw_worker.draft_runner.forward
        sw_runner = Mock()
        sw_rt = NpuEagleDraftRuntime(sw_worker, NS(draft_mode="stepwise", pd_decode=True))
        installed_draft = sw_worker.draft
        installed_loop = sw_worker.draft_forward
        installed_fwd = sw_worker.draft_runner.forward
        sw_rt._install_pd_draft_guard()
        self.assertIs(sw_worker.draft, installed_draft)
        sw_rt2 = NpuEagleDraftRuntime(sw_worker, NS(draft_mode="stepwise", pd_decode=True))
        self.assertIs(sw_worker.draft.__wrapped__, sw_orig_draft)
        self.assertIs(sw_worker.draft_forward, installed_loop)
        self.assertIs(sw_worker.draft_runner.forward, installed_fwd)
        self.assertIs(sw_worker.draft_forward.__wrapped__, sw_orig_loop)
        self.assertIs(sw_worker.draft_runner.forward.__wrapped__, sw_orig_fwd)
        sw_rt2.bind_draft_graphs(sw_runner)
        installed_init = sw_runner.draft_attn_backend.init_forward_metadata
        sw_rt2.bind_draft_graphs(sw_runner)
        self.assertIs(sw_runner.draft_attn_backend.init_forward_metadata, installed_init)
        sw_worker.draft_runner = NS(forward=Mock(), canary_manager=object())
        sw_rt2.bind_draft_graphs(sw_runner)
        self.assertIs(sw_worker.draft_forward, installed_loop)
        batch = NS(_npu_mk_draft_step=lambda _: "step")
        installed_init(batch)
        installed_init.__wrapped__.assert_called_once_with(batch)
        sw_worker.draft_runner.canary_manager = None
        installed_init(batch)
        installed_init.__wrapped__.assert_called_once()
        sw_orig_loop.side_effect = lambda fb: sw_worker.draft_runner.forward(fb)
        self.assertEqual(sw_worker.draft_forward(batch).logits_output, "step")

        model = torch.nn.Linear(2, 2)
        model.tied = model.weight
        before = _weight_storages(model)
        model.register_buffer("extra", torch.zeros(1))
        _assert_host_weights_intact(model, before)
        del model.tied
        with self.assertRaisesRegex(RuntimeError, "tied: .* -> missing"):
            _assert_host_weights_intact(model, before)

        m2, data = torch.nn.Module(), bytearray(8)
        m2.register_buffer("buf", torch.frombuffer(data, dtype=torch.uint8))
        b2 = _weight_storages(m2)
        m2.buf = m2.buf.clone()
        with self.assertRaisesRegex(RuntimeError, "buf: "):
            _assert_host_weights_intact(m2, b2)
        m2.buf = torch.frombuffer(data, dtype=torch.uint8, count=4)
        with self.assertRaisesRegex(RuntimeError, "buf: "):
            _assert_host_weights_intact(m2, b2)

    def test_private_host_and_bladert_surfaces(self):
        import inspect

        for qualname, methods in HOST_PRIVATE_METHODS.items():
            module_name, _, attr = qualname.rpartition(".")
            owner = getattr(importlib.import_module(module_name), attr)
            for method in methods:
                self.assertTrue(callable(getattr(owner, method, None)), f"{qualname}.{method} is missing")

        for qualname, attrs in HOST_PRIVATE_ATTRS.items():
            module_name, _, attr = qualname.rpartition(".")
            owner = getattr(importlib.import_module(module_name), attr)
            for name in attrs:
                self.assertTrue(hasattr(owner, name), f"{qualname}.{name} is missing")

        for module_name, needles in HOST_PRIVATE_SOURCE.items():
            source = inspect.getsource(importlib.import_module(module_name))
            for needle in needles:
                self.assertIn(needle, source, f"{module_name} no longer mentions {needle}")

        missing = []
        for qualname, attrs in BLADERT_PRIVATE.items():
            module_name, _, attr = qualname.rpartition(".")
            try:
                owner = getattr(importlib.import_module(module_name), attr)
            except Exception as exc:
                missing.append(f"{qualname} ({type(exc).__name__}: {exc})")
                continue
            for name in attrs:
                if not hasattr(owner, name):
                    missing.append(f"{qualname}.{name}")
        try:
            capture_src = inspect.getsource(importlib.import_module("bladert.graph.capture.dag"))
            runtime_src = inspect.getsource(importlib.import_module("bladert.graph.compile.runtime"))
        except Exception as exc:
            missing.append(f"bladert sources ({type(exc).__name__}: {exc})")
            capture_src = runtime_src = ""
        if "self._release_intermediate_storage" not in capture_src:
            missing.append("MegaCapture._release_intermediate_storage")
        if "self._static_scheduling" not in runtime_src:
            missing.append("MegakernelRuntime._static_scheduling")
        if missing:
            reason = "bladert private surfaces unavailable: " + "; ".join(missing)
            if os.environ.get("SGLANG_NPU_MEGA_HOST_CONTRACT") == "1":
                self.fail(reason)
            self.skipTest(reason)

        model = NS()
        self.assertIsNone(getattr(model, "_derived_weight_cache_error", None))
        model._derived_weight_cache_error = "guard"
        self.assertEqual(model._derived_weight_cache_error, "guard")


if __name__ == "__main__":
    unittest.main()
