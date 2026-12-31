"""CPU-only unit tests for DeepSeek-V4.1-Flash admission guards and cleanliness."""

from __future__ import annotations

import ast
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from tests.unit._fixtures import make_server_cfg as _cfg
from sgl_npu_mega.integration.policy import serving_config_failures
from sgl_npu_mega.integration.supported_models import DSV41_FLASH
from sgl_npu_mega.models.dsv41_flash.bridge import Dsv41FlashBridge, accept

DSV41_DIR = Path(__file__).resolve().parents[2] / "sgl_npu_mega" / "models" / "dsv41_flash"


class _FakeTensor:
    def __init__(self, shape: tuple[int, ...], values: list[int] | None = None):
        self.shape = shape
        self._values = list(values) if values is not None else [1]

    @property
    def data(self):
        return self

    def numel(self) -> int:
        total = 1
        for dim in self.shape:
            total *= dim
        return total


def _make_target_layer(n_experts: int = 384, hidden_size: int = 5120):
    return NS(
        mlp=NS(
            gate=NS(
                weight=_FakeTensor((n_experts, hidden_size)),
                e_score_correction_bias=_FakeTensor((n_experts,)),
            ),
            experts=NS(
                w13_weight=_FakeTensor((n_experts, 576, hidden_size // 2)),
                w2_weight=_FakeTensor((n_experts, hidden_size, 144)),
                w13_weight_scale_inv=_FakeTensor((n_experts, 576, hidden_size // 32)),
                w2_weight_scale_inv=_FakeTensor((n_experts, hidden_size, 9)),
            ),
            shared_experts=NS(
                gate_up_proj=NS(
                    weight=_FakeTensor((576, hidden_size)),
                    weight_scale_inv=_FakeTensor((576, hidden_size // 32)),
                ),
                down_proj=NS(
                    weight=_FakeTensor((hidden_size, 288)),
                    weight_scale_inv=_FakeTensor((hidden_size, 9)),
                ),
            ),
        ),
        hc_ffn_fn=_FakeTensor((24, 4 * hidden_size)),
        hc_attn_fn=_FakeTensor((24, 4 * hidden_size)),
        self_attn=NS(
            q_norm=NS(weight=_FakeTensor((512,))),
            kv_norm=NS(weight=_FakeTensor((512,))),
            attn_sink=_FakeTensor((64,)),
        ),
    )


def _make_draft_stage(n_experts: int = 128, hidden_size: int = 5120):
    return NS(
        mlp=NS(
            gate=NS(
                weight=_FakeTensor((n_experts, hidden_size)),
                e_score_correction_bias=_FakeTensor((n_experts,)),
            )
        ),
        hc_ffn_fn=_FakeTensor((24, 4 * hidden_size)),
        hc_attn_fn=_FakeTensor((24, 4 * hidden_size)),
        self_attn=NS(
            q_norm=NS(weight=_FakeTensor((512,))),
            kv_norm=NS(weight=_FakeTensor((512,))),
            attn_sink=_FakeTensor((64,)),
        ),
    )


class DeepseekV4ForCausalLM:
    def __init__(
        self,
        *,
        model_type: str = "deepseek_v41",
        hidden_size: int = 5120,
        moe_intermediate_size: int = 2304,
        n_routed_experts: int = 384,
        num_hidden_layers: int = 40,
        with_layers: bool = True,
    ):
        self.config = NS(
            model_type=model_type,
            hidden_size=hidden_size,
            moe_intermediate_size=moe_intermediate_size,
            n_routed_experts=n_routed_experts,
            n_shared_experts=1,
            num_experts_per_tok=6,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=64,
            head_dim=512,
            qk_rope_head_dim=64,
            q_lora_rank=1280,
            o_lora_rank=1024,
            o_groups=8,
            hc_mult=4,
            sliding_window=128,
            index_n_heads=32,
            index_head_dim=128,
            index_topk=512,
            quantization_config={
                "quant_method": "fp8",
                "scale_fmt": "ue8m0",
                "expert_dtype": "fp4",
            },
        )
        layers = (
            [_make_target_layer(n_routed_experts, hidden_size) for _ in range(num_hidden_layers)]
            if with_layers
            else None
        )
        self.model = NS(config=self.config, layers=layers)


class DeepseekV4ForCausalLMDSpark:
    def __init__(
        self,
        *,
        model_type: str = "deepseek_v41",
        hidden_size: int = 5120,
        moe_intermediate_size: int = 2304,
        dspark_n_routed_experts: int = 128,
        num_stages: int = 3,
        gamma: int = 5,
    ):
        self.config = NS(
            model_type=model_type,
            hidden_size=hidden_size,
            moe_intermediate_size=moe_intermediate_size,
            dspark_n_routed_experts=dspark_n_routed_experts,
            dspark_num_experts_per_tok=3,
            dspark_block_size=gamma,
            num_nextn_predict_layers=num_stages,
            quantization_config={
                "quant_method": "fp8",
                "scale_fmt": "ue8m0",
                "expert_dtype": "fp4",
            },
        )
        self.gamma = gamma
        self.stages = [
            _make_draft_stage(dspark_n_routed_experts, hidden_size) for _ in range(num_stages)
        ]


class Dsv41BridgeGuardTests(unittest.TestCase):
    def test_accepts_target_and_dspark_draft(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SGLANG_NPU_SHARE_DSPARK_GRAPH_POOL", None)
            reasons, bridge = accept(DeepseekV4ForCausalLM(), NS(), draft=False, steps=1)
            self.assertEqual(reasons, [])
            self.assertIsInstance(bridge, Dsv41FlashBridge)
            reasons_d, bridge_d = accept(DeepseekV4ForCausalLMDSpark(), NS(), draft=True, steps=1)
            self.assertEqual(reasons_d, [])
            self.assertIsInstance(bridge_d, Dsv41FlashBridge)

    def test_rejects_incompatible_v4_checkpoint_with_host_weights_intact(self):
        incompat = DeepseekV4ForCausalLM(
            model_type="deepseek_v4",
            hidden_size=4096,
            moe_intermediate_size=2048,
            n_routed_experts=256,
            num_hidden_layers=43,
        )
        orig_w13 = incompat.model.layers[0].mlp.experts.w13_weight
        orig_numel = orig_w13.numel()
        reasons, bridge = accept(incompat, NS(), draft=False, steps=1)
        self.assertIsNone(bridge)
        joined = "; ".join(reasons)
        for expected_fragment in (
            "model_type",
            "hidden_size=4096",
            "moe_intermediate_size=2048",
            "num_hidden_layers=43",
            "n_routed_experts=256",
            "target layer count 43 != 40",
        ):
            self.assertIn(expected_fragment, joined)
        # Host expert weights must remain completely untouched when admission declines.
        self.assertIs(incompat.model.layers[0].mlp.experts.w13_weight, orig_w13)
        self.assertEqual(incompat.model.layers[0].mlp.experts.w13_weight.numel(), orig_numel)

    def test_rejects_missing_config_or_bad_draft_geometry(self):
        bare = type("DeepseekV4ForCausalLM", (), {})()
        reasons, bridge = accept(bare, NS(), draft=False)
        self.assertIsNone(bridge)
        self.assertTrue(any("missing model.config" in r for r in reasons), reasons)

        bad_draft = DeepseekV4ForCausalLMDSpark(
            model_type="deepseek_v4",
            hidden_size=4096,
            dspark_n_routed_experts=64,
            num_stages=2,
            gamma=3,
        )
        reasons_d, bridge_d = accept(bad_draft, NS(), draft=True)
        self.assertIsNone(bridge_d)
        self.assertTrue(any("draft stage count 2 != 3" in r for r in reasons_d), reasons_d)
        self.assertTrue(any("gamma=3 != 5" in r for r in reasons_d), reasons_d)

    def test_rejects_bounded_swa_request_window(self):
        for attr in ("request_window", "swa_req_ring_size"):
            with self.subTest(attr=attr):
                reasons, bridge = accept(DeepseekV4ForCausalLM(), NS(**{attr: object()}))
                self.assertIsNone(bridge)
                self.assertTrue(any("request_window" in r for r in reasons), reasons)

    def test_rejects_shared_dspark_graph_pool(self):
        with patch.dict(os.environ, {"SGLANG_NPU_SHARE_DSPARK_GRAPH_POOL": "1"}):
            reasons, bridge = accept(DeepseekV4ForCausalLM(), NS())
            self.assertIsNone(bridge)
            self.assertTrue(any("SGLANG_NPU_SHARE_DSPARK_GRAPH_POOL" in r for r in reasons), reasons)

    def test_rejects_wrong_class_and_missing_kv_pool(self):
        reasons, bridge = accept(object(), None)
        self.assertIsNone(bridge)
        self.assertEqual(len(reasons), 2)


class Dsv41MirrorlessAndPolicyTests(unittest.TestCase):
    def test_eager_mirrorless_fix_skips_native_device_seq_lens(self):
        try:
            from sgl_npu_mega.models.dsv41_flash.target import Dsv41TargetRuntime
        except ImportError as exc:
            self.skipTest(f"requires torch: {exc}")
        # Upstream #60182 handles device-driven A5 V4.1 metadata natively.
        be_native = NS(
            needs_cpu_seq_lens=False,
            _dsv41_device_seq_lens=True,
            init_forward_metadata=lambda fb: None,
        )
        self.assertFalse(Dsv41TargetRuntime._install_eager_mirrorless_fix(be_native, 0, "Target"))
        self.assertFalse(getattr(be_native, "_dsv41_eager_ml_hooked", False))

        # CPU seq_lens backends stay unhooked unless explicitly opted out via env.
        be_cpu = NS(
            needs_cpu_seq_lens=True,
            _dsv41_device_seq_lens=False,
            init_forward_metadata=lambda fb: None,
        )
        with patch.dict(os.environ, {"SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS": "1"}):
            self.assertFalse(Dsv41TargetRuntime._install_eager_mirrorless_fix(be_cpu, 0, "Target"))

        # Legacy mirrorless backends without #60182 get hooked cleanly.
        be_legacy = NS(
            needs_cpu_seq_lens=False,
            _dsv41_device_seq_lens=False,
            init_forward_metadata=lambda fb: None,
        )
        self.assertTrue(Dsv41TargetRuntime._install_eager_mirrorless_fix(be_legacy, 0, "Target"))
        self.assertTrue(getattr(be_legacy, "_dsv41_eager_ml_hooked", False))

    def test_resolve_fused_ops_dir_search_order(self):
        try:
            import sgl_npu_mega
            from sgl_npu_mega.models.dsv41_flash.weights import resolve_fused_ops_dir
        except ImportError as exc:
            self.skipTest(f"requires torch: {exc}")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg = root / "sgl_npu_mega"
            wheel_dir = pkg / "operators" / "runtime" / "fused_ops"
            dev_dir = root / "output" / "ascendc" / "fused_ops"
            env_dir = root / "custom_ops"
            for d in (wheel_dir, dev_dir, env_dir):
                d.mkdir(parents=True)
                (d / "libmoe.so").write_bytes(b"moe")
                (d / "libmoe_mb.so").write_bytes(b"moe_mb")
            fake_init = pkg / "__init__.py"
            fake_init.write_text("", encoding="utf-8")

            with patch.object(sgl_npu_mega, "__file__", str(fake_init)):
                with patch.dict(os.environ, {"SGLANG_NPU_DSV41_LIB_DIR": str(env_dir)}):
                    self.assertEqual(resolve_fused_ops_dir(), env_dir.resolve())
                with patch.dict(os.environ, {}, clear=False):
                    os.environ.pop("SGLANG_NPU_DSV41_LIB_DIR", None)
                    self.assertEqual(resolve_fused_ops_dir(), wheel_dir.resolve())
                    (wheel_dir / "libmoe.so").unlink()
                    self.assertEqual(resolve_fused_ops_dir(), dev_dir.resolve())

    def test_dsv41_policy_constraints_accept_dspark_and_nospec(self):
        for kv_dtype in ("fp8_e4m3", "bfloat16", "auto"):
            cfg = _cfg(
                kv_cache_dtype=kv_dtype,
                speculative_algorithm="DSPARK",
                speculative_eagle_topk=None,
                speculative_num_steps=1,
                speculative_num_draft_tokens=6,
            )
            self.assertEqual(serving_config_failures(cfg, constraints=DSV41_FLASH), [])

        nospec = _cfg(kv_cache_dtype="auto", speculative_algorithm=None)
        self.assertEqual(serving_config_failures(nospec, constraints=DSV41_FLASH), [])

        bad = _cfg(kv_cache_dtype="auto", page_size=64, speculative_adaptive=True)
        failures = serving_config_failures(bad, constraints=DSV41_FLASH)
        self.assertTrue(any("page_size=64" in item for item in failures), failures)
        self.assertTrue(any("speculative_adaptive" in item for item in failures), failures)

        self.assertFalse(hasattr(DSV41_FLASH, "tp_sizes"))
        for bad_tp in (1, 2, 4):
            with self.subTest(tp_size=bad_tp):
                tp_failures = serving_config_failures(
                    _cfg(kv_cache_dtype="auto", tp_size=bad_tp),
                    constraints=DSV41_FLASH,
                )
                self.assertTrue(
                    any(f"tp_size={bad_tp}, expected 8" in item for item in tp_failures),
                    tp_failures,
                )

    def test_opcmd_keepalive_retains_all_captured_shapes_without_eviction(self):
        try:
            from sgl_npu_mega.models.dsv41_flash.weights import _OpCmdKeepalive
        except ImportError as exc:
            self.skipTest(f"requires torch: {exc}")
        keep = _OpCmdKeepalive(eager_maxlen=3)
        keep.extend(["e0", "e1", "e2", "e3"])
        self.assertEqual(list(keep._eager), ["e1", "e2", "e3"])

        for bs in (1, 2, 4, 8):
            keep.begin_capture(bs)
            keep.extend([f"warmup_{bs}_{i}" for i in range(5)])
            keep.reset_capture(bs)
            keep.extend([f"cap_{bs}_{i}" for i in range(6)])
            keep.append(f"cap_{bs}_tail")
            keep.end_capture()
        for bs in (1, 2, 4, 8):
            self.assertEqual(len(keep._captured[bs]), 7)
            self.assertEqual(keep._captured[bs][0], f"cap_{bs}_0")
            self.assertEqual(keep._captured[bs][-1], f"cap_{bs}_tail")
        keep.clear_captures()
        self.assertEqual(keep._captured, {})

    def test_graph_strategy_avoids_private_backend_attrs(self):
        gs_src = (DSV41_DIR / "graph_strategy.py").read_text(encoding="utf-8")
        for forbidden_attr in ("_graphs", "_outputs", "_decode_runner"):
            self.assertNotIn(forbidden_attr, gs_src)
        self.assertNotIn("handles_draft_replay", gs_src)

    def test_dsv41_flash_has_no_triton_or_glm53_flash_imports(self):
        forbidden = ("triton", "sgl_npu_mega.models.glm53_flash")
        violations = []
        for py_file in sorted(DSV41_DIR.glob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    names = [node.module]
                else:
                    continue
                for mod in names:
                    if any(mod == prefix or mod.startswith(prefix + ".") for prefix in forbidden):
                        violations.append(f"{py_file.name}:{node.lineno} imports {mod}")
        self.assertEqual(violations, [], "\n".join(violations))

        print_hits = []
        for py_file in sorted(DSV41_DIR.glob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "print"
                ):
                    print_hits.append(f"{py_file.name}:{node.lineno}")
        self.assertEqual(print_hits, [], "\n".join(print_hits))

        gs_tree = ast.parse((DSV41_DIR / "graph_strategy.py").read_text(encoding="utf-8"))
        bases = []
        for node in gs_tree.body:
            if isinstance(node, ast.ClassDef) and node.name == "Dsv41FlashGraphStrategy":
                bases = [ast.unparse(b) for b in node.bases]
        self.assertEqual(bases, ["GraphStrategy"])

    def test_resolve_max_rope_len_covers_long_context(self):
        try:
            from sgl_npu_mega.models.dsv41_flash.weights import _resolve_max_rope_len
        except ImportError as exc:
            self.skipTest(f"requires torch: {exc}")
        cfg_1m = NS(max_position_embeddings=1048576)
        self.assertEqual(_resolve_max_rope_len(cfg_1m, None), 131072)
        self.assertEqual(_resolve_max_rope_len(cfg_1m, 8192), 131072)
        self.assertEqual(_resolve_max_rope_len(cfg_1m, 135168), 135232)
        self.assertEqual(_resolve_max_rope_len(cfg_1m, 2000000), 1048576)
        cfg_short = NS(max_position_embeddings=65536)
        self.assertEqual(_resolve_max_rope_len(cfg_short, 135168), 65536)


class Dsv41DirectReduceTests(unittest.TestCase):
    def test_window_query_failure_releases_native_state_before_retry(self):
        from sgl_npu_mega.models.dsv41_flash import weights

        reducer = weights.Dsv41DirectReduce.__new__(weights.Dsv41DirectReduce)
        reducer.rank, reducer.device_group = 0, object()
        reducer._comm = comm = weights._PTR(1234)
        reducer._windows_fn = Mock(return_value=-6)
        reducer._close, reducer._destroy = Mock(), Mock()
        with patch.object(weights.torch, "npu", create=True) as npu, patch.object(
            weights.dist, "barrier"
        ), patch.object(weights.atexit, "register") as register:
            npu.synchronize.side_effect = [None, None, RuntimeError("cleanup sync failed")]
            with self.assertRaisesRegex(RuntimeError, "v41_windows failed"):
                reducer._attach_windows()
            reducer.close()
        register.assert_not_called()
        reducer._close.assert_called_once_with()
        reducer._destroy.assert_called_once_with(comm)
        self.assertFalse(reducer._comm)


class Dsv41DraftResourceTests(unittest.TestCase):
    def test_expert_shards_match_full_packed_channels(self):
        import torch
        from sgl_npu_mega.models.dsv41_flash import weights

        reader = weights._SafetensorSliceReader.__new__(weights._SafetensorSliceReader)
        with patch.multiple(weights, D=64, H=256, H_LOCAL=32):
            tensors = {}
            for e in (7, 8):
                for name in ("w1", "w3", "w2"):
                    n, k = (64, 256) if name == "w2" else (256, 64)
                    for suffix, div in (("weight", 2), ("scale", 32)):
                        data = torch.arange(n * k // div).reshape(n, k // div) + len(tensors)
                        tensors[f"experts.{e}.{name}.{suffix}"] = (data.byte(),)
            reader.get = tensors.__getitem__
            ids = range(7, 9)
            full = reader._read_experts("experts.", ids)
            self.assertTrue(torch.equal(full[0][1, 1], tensors["experts.8.w3.weight"][0]))
            shards = [reader._read_experts("experts.", ids, shard_rank=r) for r in range(8)]
            for actual, expected in zip(zip(*shards), full):
                self.assertTrue(torch.equal(torch.cat(actual, dim=2), expected))

    def test_sym288_local_matches_all_to_all_send_order(self):
        import torch
        from sgl_npu_mega.models.dsv41_flash import weights

        # Treat the eight destinations of one whole expert as eight separate local slices.
        d, h = weights.D, weights.H
        rng = torch.Generator().manual_seed(41)
        full = [
            torch.randint(0, 256, shape, generator=rng, dtype=torch.uint8)
            for shape in ((1, 2, h, d // 2), (1, 2, h, d // 32), (1, d, h // 2), (1, d, h // 32))
        ]
        local = [torch.cat(x.chunk(8, dim=2), dim=0) for x in full]
        with patch.object(weights.dist, "all_to_all_single", side_effect=lambda dst, src, group: dst.copy_(src)) as a2a:
            packed = weights.redistribute_sym288(*full, group=object())
            self.assertEqual(a2a.call_count, 6)
            a2a.reset_mock()
            expected = weights.pack_sym288_local(*local)
            a2a.assert_not_called()
        for actual, reference in zip(packed, expected):
            self.assertTrue(actual.is_contiguous() and torch.equal(actual, reference))

    def test_mb_weights_published_once_after_complete_load(self):
        import torch
        from sgl_npu_mega.models.dsv41_flash import draft

        rt = draft.Dsv41DraftRuntime.__new__(draft.Dsv41DraftRuntime)
        rt._model_path, rt.rank, rt.device = "checkpoint", 2, torch.device("cpu")
        rt._mb_experts = []
        rt.stage_entries = [dict(ffn_v={"fn": torch.full((2, 4), float(i))}) for i in range(3)]
        with patch.object(draft, "_SafetensorSliceReader") as reader, patch.object(
            draft, "_alloc_aligned", return_value=torch.zeros(2, 4)
        ) as alloc:
            load = reader.return_value.load_draft_stage_sym288_mb
            load.side_effect = [{}, OSError("read failed")]
            with self.assertRaises(OSError):
                rt._ensure_mb_resources(attn_ws_bytes=64, moe_ws_misc_bytes=128)
            self.assertFalse(rt._mb_experts)
            alloc.assert_not_called()
            reader.return_value.close.assert_called_once()
            load.side_effect = [{"b": i} for i in range(3)]
            rt._ensure_mb_resources(attn_ws_bytes=64, moe_ws_misc_bytes=128)
            alloc.assert_any_call((64,), torch.uint8, rt.device, 64)
            alloc.assert_any_call((128,), torch.uint8, rt.device, 64)
            packed = rt._mb_experts
            rt._ensure_mb_resources(attn_ws_bytes=64, moe_ws_misc_bytes=128)
            self.assertIs(rt._mb_experts, packed)
            self.assertEqual([w["b"] for w in packed], [0, 1, 2])
            self.assertEqual(float(packed[2]["fn_dual"][0, 0]), 2.0)
            self.assertEqual(reader.call_count, 2)
            self.assertEqual(reader.return_value.close.call_count, 2)


class Dsv41GraphStrategyCollectiveAndRecaptureTests(unittest.TestCase):
    @staticmethod
    def _make_binding():
        class _FakeBinding:
            def __init__(self):
                self.hits: set[str] = set()
                self.dispatch_counts: dict[str, int] = {}
                self.log_lines: list[str] = []

            def hit(self, route, *, shape=None):
                self.dispatch_counts[route] = self.dispatch_counts.get(route, 0) + 1
                if route not in self.hits:
                    self.hits.add(route)
                    self.log_lines.append(f"Ascend MK dispatch={route} shape={shape} N=1 rank=0")

        return _FakeBinding()

    @staticmethod
    def _make_backend():
        class _FakeBackend:
            def __init__(self):
                self.native_outputs: dict[object, object] = {}
                self.native_replays: list[object] = []

            def capture_native(self, shape_key, forward_fn, _capture_inputs, _post_hook):
                self.native_outputs[shape_key] = forward_fn()

            def replay_native(self, shape_key, _batch, **_kwargs):
                self.native_replays.append(shape_key)
                return self.native_outputs[shape_key]

        return _FakeBackend()

    @staticmethod
    def _make_unit(tag: str):
        class _FakeUnit:
            def __init__(self):
                self.tag = tag
                self.runs = 0
                self.closes = 0

            def run(self):
                self.runs += 1

            def close(self):
                self.closes += 1

        return _FakeUnit()

    @staticmethod
    def _make_mock_runtime(*, draft: bool, builder_fn):
        class _FakeKeep:
            def begin_capture(self, _shape):
                pass

            def reset_capture(self, _shape):
                pass

            def end_capture(self):
                pass

            def clear_captures(self):
                pass

        class _FakeRuntime:
            def __init__(self):
                self.opcmd = NS(drain_task_queue=lambda: None)
                self._opcmd_keep = _FakeKeep()
                self._last_capture_ctx = None
                self._pending_bladert_meta = {}
                self._active_bladert_meta = {}
                self.fm = NS(
                    _dsv41_in_graph_replay_meta=False,
                    _dsv41_draft_in_graph_replay_meta=False,
                )
                self.epilogue = NS(folds_engram_commit=False)

            def build_bladert_target_unit(self, shape_key):
                res = builder_fn(shape_key)
                if res is not None:
                    self._pending_bladert_meta[shape_key] = (self.fm, self.epilogue)
                return res

            def build_bladert_draft_unit(self, shape_key):
                res = builder_fn(shape_key)
                if res is not None:
                    self._pending_bladert_meta[shape_key] = self.fm
                return res

            def activate_bladert_shape(self, shape_key):
                pending = self._pending_bladert_meta.pop(shape_key, None)
                if pending is None:
                    return
                if draft:
                    pending._dsv41_draft_in_graph_replay_meta = True
                else:
                    fm, epi = pending
                    fm._dsv41_in_graph_replay_meta = True
                    epi.folds_engram_commit = True
                self._active_bladert_meta[shape_key] = pending

            def deactivate_bladert_shape(self, shape_key):
                self._pending_bladert_meta.pop(shape_key, None)
                prev = self._active_bladert_meta.pop(shape_key, None)
                if prev is None:
                    return
                if draft:
                    prev._dsv41_draft_in_graph_replay_meta = False
                else:
                    fm, epi = prev
                    fm._dsv41_in_graph_replay_meta = False
                    if not any(o is epi for _, o in self._active_bladert_meta.values()):
                        epi.folds_engram_commit = False

        return _FakeRuntime()

    def test_one_rank_decline_forces_all_eight_ranks_to_native_replay(self):
        try:
            from sgl_npu_mega.models.dsv41_flash import graph_strategy as gs
        except ImportError as exc:
            self.skipTest(f"requires torch: {exc}")

        for draft in (False, True):
            with self.subTest(draft=draft):
                strategies = []
                backends = []
                bindings = []
                runtimes = []
                units_by_rank = {}
                for rank in range(8):
                    binding = self._make_binding()
                    backend = self._make_backend()

                    def _make_builder(r):
                        def _build(_shape_key):
                            if r == 3:
                                return None
                            unit = self._make_unit(f"rank{r}")
                            units_by_rank[r] = unit
                            return (unit, [])

                        return _build

                    rt = self._make_mock_runtime(draft=draft, builder_fn=_make_builder(rank))
                    strat = gs.Dsv41FlashGraphStrategy(NS(), binding, draft=draft)
                    if draft:
                        strat._draft_rt = rt
                        strat._attach_draft = lambda: None
                    else:
                        strat._target_rt = rt
                        strat._attach_target = lambda: None
                    strategies.append(strat)
                    backends.append(backend)
                    bindings.append(binding)
                    runtimes.append(rt)

                # Simulate synchronized TP8 MIN vote across the 8 isolated rank strategies.
                votes: list[bool] = []
                local_results: list[bool] = []
                for rank in range(8):
                    local_ok = rank != 3
                    local_results.append(local_ok)
                collective_ok = all(local_results)

                def _vote(local: bool) -> bool:
                    votes.append(bool(local))
                    return collective_ok

                with (
                    patch.object(gs, "all_admit", side_effect=_vote),
                    patch.dict(
                        os.environ,
                        {
                            "TASK_QUEUE_ENABLE": "0",
                            "SGLANG_NPU_DSV41_BLADERT_TARGET": "1",
                            "SGLANG_NPU_DSV41_BLADERT_DRAFT": "1",
                        },
                    ),
                ):
                    for rank in range(8):
                        strategies[rank].capture_one(
                            backends[rank], 4, lambda r=rank: f"native_{r}"
                        )

                self.assertEqual(len(votes), 8)
                self.assertEqual(votes.count(False), 1)
                native_route = (
                    "dsv41_flash_native_draft" if draft else "dsv41_flash_native_target"
                )
                bladert_route = (
                    "dsv41_flash_bladert_draft" if draft else "dsv41_flash_bladert_target"
                )
                for rank in range(8):
                    out = strategies[rank].replay(backends[rank], 4, NS())
                    self.assertEqual(out, f"native_{rank}")
                    self.assertEqual(backends[rank].native_replays, [4])
                    self.assertEqual(bindings[rank].dispatch_counts.get(native_route), 1)
                    self.assertEqual(bindings[rank].dispatch_counts.get(bladert_route, 0), 0)
                    # Deferred replay metadata flags must stay False after a failed vote.
                    self.assertFalse(runtimes[rank].fm._dsv41_in_graph_replay_meta)
                    self.assertFalse(runtimes[rank].fm._dsv41_draft_in_graph_replay_meta)
                    self.assertFalse(runtimes[rank].epilogue.folds_engram_commit)
                    if rank != 3:
                        self.assertEqual(units_by_rank[rank].closes, 1)
                        self.assertEqual(units_by_rank[rank].runs, 0)

    def test_recapture_fallback_invalidates_old_unit_and_clears_replay_flags(self):
        try:
            from sgl_npu_mega.models.dsv41_flash import graph_strategy as gs
        except ImportError as exc:
            self.skipTest(f"requires torch: {exc}")

        for draft in (False, True):
            with self.subTest(draft=draft):
                binding = self._make_binding()
                backend = self._make_backend()
                unit_a = self._make_unit("A")
                build_mode = ["A"]

                def _builder(_shape_key):
                    if build_mode[0] == "A":
                        return (unit_a, [])
                    return None

                rt = self._make_mock_runtime(draft=draft, builder_fn=_builder)
                strat = gs.Dsv41FlashGraphStrategy(NS(), binding, draft=draft)
                if draft:
                    strat._draft_rt = rt
                    strat._attach_draft = lambda: None
                else:
                    strat._target_rt = rt
                    strat._attach_target = lambda: None

                with (
                    patch.object(gs, "all_admit", side_effect=bool),
                    patch.dict(
                        os.environ,
                        {
                            "TASK_QUEUE_ENABLE": "0",
                            "SGLANG_NPU_DSV41_BLADERT_TARGET": "1",
                            "SGLANG_NPU_DSV41_BLADERT_DRAFT": "1",
                        },
                    ),
                ):
                    strat.capture_one(backend, 1, lambda: "output_A")
                    self.assertEqual(strat.replay(backend, 1, NS()), "output_A")
                    self.assertEqual(unit_a.runs, 1)
                    self.assertEqual(unit_a.closes, 0)
                    if draft:
                        self.assertTrue(rt.fm._dsv41_draft_in_graph_replay_meta)
                    else:
                        self.assertTrue(rt.fm._dsv41_in_graph_replay_meta)
                        self.assertTrue(rt.epilogue.folds_engram_commit)

                    # Recapture shape 1 natively with output B while builder declines.
                    build_mode[0] = "none"
                    strat.capture_one(backend, 1, lambda: "output_B")
                    self.assertEqual(unit_a.closes, 1)
                    self.assertFalse(rt.fm._dsv41_draft_in_graph_replay_meta)
                    self.assertFalse(rt.fm._dsv41_in_graph_replay_meta)
                    self.assertFalse(rt.epilogue.folds_engram_commit)

                    out = strat.replay(backend, 1, NS())
                    self.assertEqual(out, "output_B")
                    self.assertEqual(unit_a.runs, 1)
                    self.assertEqual(unit_a.closes, 1)
                    self.assertEqual(backend.native_replays, [1])
                    # Both BladeRT and subsequent native fallback routes must be recorded.
                    bladert_route = (
                        "dsv41_flash_bladert_draft" if draft else "dsv41_flash_bladert_target"
                    )
                    native_route = (
                        "dsv41_flash_native_draft" if draft else "dsv41_flash_native_target"
                    )
                    self.assertEqual(binding.dispatch_counts[bladert_route], 1)
                    self.assertEqual(binding.dispatch_counts[native_route], 1)

    def test_smoke_route_markers_reject_native_only_under_min_bs_negative_control(self):
        try:
            from sgl_npu_mega.models.dsv41_flash import graph_strategy as gs
        except ImportError as exc:
            self.skipTest(f"requires torch: {exc}")
        from tests.e2e.test_dsv41_flash_server import _expected_dsv41_route_patterns

        # Simulate BS 1/4/8 with empty BladeRT unit maps (e.g. BLADERT_*_MIN_BS=9).
        target_binding = self._make_binding()
        draft_binding = self._make_binding()
        target_backend = self._make_backend()
        draft_backend = self._make_backend()
        target_strat = gs.Dsv41FlashGraphStrategy(NS(), target_binding, draft=False)
        draft_strat = gs.Dsv41FlashGraphStrategy(NS(), draft_binding, draft=True)
        for bs in (1, 4, 8):
            target_backend.native_outputs[bs] = f"t{bs}"
            draft_backend.native_outputs[bs] = f"d{bs}"
            self.assertEqual(target_strat.replay(target_backend, bs, NS()), f"t{bs}")
            self.assertEqual(draft_strat.replay(draft_backend, bs, NS()), f"d{bs}")

        log = "\n".join(target_binding.log_lines + draft_binding.log_lines)
        # Negative control: MIN_BS=9 keeps BladeRT enabled in env, so smoke must NOT pass
        # as BladeRT coverage when only native replays occurred.
        must_match, _ = _expected_dsv41_route_patterns(
            "mega_spec_no_fuse_draft",
            env={
                "SGLANG_NPU_DSV41_BLADERT_TARGET": "1",
                "SGLANG_NPU_DSV41_BLADERT_DRAFT": "1",
                "SGLANG_NPU_DSV41_BLADERT_TARGET_MIN_BS": "9",
                "SGLANG_NPU_DSV41_BLADERT_DRAFT_MIN_BS": "9",
            },
        )
        for pattern in must_match:
            self.assertIsNone(pattern.search(log), f"{pattern.pattern} falsely matched {log!r}")

        # Explicit native mode (BLADERT_*=0) matches native markers and forbids BladeRT markers.
        must_native, forbid_bladert = _expected_dsv41_route_patterns(
            "mega_spec_no_fuse_draft",
            env={
                "SGLANG_NPU_DSV41_BLADERT_TARGET": "0",
                "SGLANG_NPU_DSV41_BLADERT_DRAFT": "0",
            },
        )
        for pattern in must_native:
            self.assertIsNotNone(pattern.search(log))
        for pattern in forbid_bladert:
            self.assertIsNone(pattern.search(log))


if __name__ == "__main__":
    unittest.main()
