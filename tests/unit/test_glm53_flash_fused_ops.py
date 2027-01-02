"""Contract tests for GLM-5.3-Flash fused AscendC, Triton, and device probe operators."""

from __future__ import annotations

import errno
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, Mock, patch

try:  # BladeRT-only dependencies: the CPU unit gate must skip, not fail
    import torch
    import bladert  # noqa: F401
except Exception as exc:  # pragma: no cover - depends on the runner
    raise unittest.SkipTest(f"requires torch and bladert: {exc}") from exc

from sgl_npu_mega.models.glm53_flash import glm53_flash_bridge as bridge
from sgl_npu_mega.operators import _device
from tests.unit._fixtures import ascendc_module

BF16, FP8 = torch.bfloat16, torch.float8_e4m3fn


class AscendCFusedOpsContractTests(unittest.TestCase):
    def test_missing_payload_warning_formats_custom_and_default_messages(self):
        from sgl_npu_mega.operators.ascendc import _payload

        with (patch.object(_payload, "ASCENDC_OPS", None),
              patch.object(_payload, "_WARNED_MISSING", set()),
              self.assertLogs(_payload.logger, level="WARNING") as logs):
            self.assertFalse(_payload.has_kernels_or_warn("custom", message="Fast path unavailable"))
            self.assertFalse(_payload.has_kernels_or_warn("first", "second"))
        self.assertEqual([record.getMessage() for record in logs.records], [
            "Fast path unavailable", "[sgl_npu_mega] first, second payload missing, falling back",
        ])

    def test_mx_quant_grouped_mlp_kda_fg_routing_and_mhc_contracts(self):
        from sgl_npu_mega.models.glm53_flash.glm53_flash_moe import dense_rms_mx_quant_core_num
        with ascendc_module("mx_ops") as mod:
            sw = mod.ClippedSwigluMx()
            for rows, blocks in ((8, 8), (192, 64), (768, 64), (1024, 64)):
                res = sw.capture(torch.randn(rows, 512, dtype=BF16), blocks)
                q, s = res.outputs
                self.assertEqual((sw.kernel, res.options, q.shape, q.dtype, s.shape, s.dtype),
                                 ("clipped_swiglu_mx_quant", {"attrs": {"blocks": blocks}}, (rows, 256), FP8, (rows, 4, 2), torch.float8_e8m0fnu))
            with self.assertRaises(NotImplementedError):
                sw.eager(torch.randn(8, 512, dtype=BF16), 8)
            for r, b in ((0, 1), (1025, 64), (8, 0), (8, 9), (128, 65)):
                with self.assertRaises(ValueError):
                    sw.capture(torch.empty(r, 512, dtype=BF16), b)

            mlp_op, dense_op = mod.MxGroupedMlpOp(), mod.MxGroupedMlpDenseOp()
            w_q, ws = torch.empty(288, 512, 4096, dtype=FP8), torch.empty(288, 512, 64, 2, dtype=torch.uint8)
            w2_q, ws2 = torch.empty(288, 4096, 256, dtype=FP8), torch.empty(288, 4096, 4, 2, dtype=torch.uint8)
            for rows, sp in ((48, 1), (64, 1), (96, 0), (512, 0), (1024, 0)):
                res = mlp_op.capture(torch.empty(rows, 4096, dtype=FP8), torch.empty(rows, 64, 2, dtype=torch.uint8),
                                     w_q, ws, w2_q, ws2, torch.empty(576 if sp else 288, dtype=torch.int64), sp)
                self.assertEqual((mlp_op.kernel, res.outputs[0].shape, res.outputs[0].dtype, res.options),
                                 ("mx_grouped_mlp", (rows, 4096), BF16, {"attrs": {"sparse": sp}}))
            x48, s48, cnt = torch.empty(48, 4096, dtype=FP8), torch.empty(48, 64, 2, dtype=torch.uint8), torch.empty(576, dtype=torch.int64)
            with self.assertRaises(NotImplementedError):
                mlp_op.eager(x48, s48, w_q, ws, w2_q, ws2, cnt, 1)
            for bad in ((x48, s48, w_q, ws, w2_q, ws2, torch.empty(288, 2, dtype=torch.int64), 1),
                        (x48, torch.empty(48, 128, dtype=torch.uint8), w_q, ws, w2_q, ws2, cnt, 1),
                        (torch.empty(1032, 4096, dtype=FP8), s48, w_q, ws, w2_q, ws2, torch.empty(288, dtype=torch.int64), 0)):
                with self.assertRaises(ValueError):
                    mlp_op.capture(*bad)
            for rows, sp, exp, ok in ((384, 0, 288, True), (1024, 0, 288, True), (256, 0, 288, False), (768, 1, 288, False), (768, 0, 287, False)):
                args = (torch.empty(rows, 4096, dtype=FP8), torch.empty(rows, 64, 2, dtype=torch.uint8), w_q, ws, w2_q, ws2, torch.empty(exp, dtype=torch.int64), sp)
                if ok:
                    self.assertEqual(dense_op.capture(*args).outputs[0].shape, (rows, 4096))
                else:
                    with self.assertRaises(ValueError):
                        dense_op.capture(*args)

            lin = mod.MxLinearCubeOp()
            self.assertEqual(lin.kernel_type, mod.KernelType.AscendC_CUBE)
            for rows, k, n, n_pad, ok in ((6, 4096, 3336, 3344, True), (48, 4096, 3336, 3344, True),
                                          (1, 8192, 4096, 4096, True), (16, 4096, 19360, 19360, True),
                                          (17, 4096, 19360, 19360, False), (6, 4096, 3336, 3336, False)):
                args = (torch.empty(rows, k, dtype=FP8), torch.empty(rows, k // 64, 2, dtype=torch.uint8),
                        torch.empty(n_pad, k, dtype=FP8), torch.empty(n_pad, k // 64, 2, dtype=torch.uint8), n)
                if ok:
                    self.assertEqual((lin.kernel, lin.capture(*args).outputs[0].shape), ("mx_linear_cube", (rows, n)))
                else:
                    with self.assertRaises(ValueError):
                        lin.capture(*args)
            with self.assertRaises(ValueError):
                lin.capture(torch.empty(6, 4096, dtype=FP8), torch.empty(6, 64, 2, dtype=torch.uint8),
                            torch.empty(3345, 4096, dtype=FP8)[1:], torch.empty(3344, 64, 2, dtype=torch.uint8), 3336)

        with ascendc_module("kda_conv_recurrent_onorm") as kda_mod:
            kda_fg = kda_mod.KdaFgConvRecurrentOnormOp()
            mk_kda = lambda b, w, ph: (
                torch.empty(b * w, 3336, dtype=BF16), torch.empty(b * w if ph == 2 else 1024, 1024 if ph == 2 else 128, dtype=BF16),
                torch.empty(1024, 128, dtype=BF16), torch.empty(4, 3072, dtype=BF16), torch.empty(128, dtype=BF16),
                torch.empty(8), torch.empty(1024), torch.zeros(b, dtype=torch.int64), torch.ones(b, dtype=torch.int32),
                torch.arange(0, b * w + 1, w, dtype=torch.int32), torch.arange(b * w, dtype=torch.int32),
                torch.zeros(b, dtype=torch.bool), torch.empty(16, w + 2, 3072, dtype=BF16),
                torch.empty(b * w + 4, 8, 128, 128), torch.empty(16, 8, 128, 128), torch.zeros(b, dtype=torch.int64), ph,
            )
            for b, w, ph in ((8, 6, 0), (1, 6, 1), (1, 6, 2)):
                res = kda_fg.capture(*mk_kda(b, w, ph))
                self.assertEqual((kda_fg.kernel, res.outputs[0].shape, res.options), ("kda_fg_conv_recurrent_onorm", (b * w, 8, 128), {"attrs": {"phase": ph}}))
            with self.assertRaises(ValueError):
                kda_fg.capture(*mk_kda(2, 6, 1))

            qkv_op = kda_mod.KdaQkvbfgProjOp()
            self.assertEqual([a.has_default_value() for a in torch._C.parse_schema(qkv_op.schema).arguments], [False, False])
            for k, n, upper in ((4096, 3336, 128), (1024, 4096, 128), (8192, 4096, 128), (4096, 19360, 16)):
                w = torch.empty((n, k), dtype=BF16, device="meta")
                for rows in (1, upper):
                    res = qkv_op.capture(torch.empty((rows, k), dtype=BF16, device="meta"), w)
                    self.assertEqual((res.outputs[0].shape, bool(res.options)), ((rows, n), False))
                with self.assertRaises(ValueError):
                    qkv_op.capture(torch.empty((upper + 1, k), dtype=BF16, device="meta"), w)

        with ascendc_module("moe_init_routing") as mod:
            op = mod.MoeInitRoutingSparse()
            for t in (1, 6, 8):
                self.assertEqual(tuple(x.shape for x in op.capture(torch.empty(t, 4096, dtype=FP8), torch.zeros(t, 128, dtype=torch.uint8), torch.zeros(t, 8, dtype=torch.int32), 64).outputs),
                                 ((t * 8, 4096), (t * 8, 128), (t * 8,), (288, 2)))
            for t, b in ((0, 64), (9, 64), (6, 6), (6, 65)):
                with self.assertRaises(ValueError):
                    op.capture(torch.empty(t, 4096, dtype=FP8), torch.zeros(t, 128, dtype=torch.uint8), torch.zeros(t, 8, dtype=torch.int32), b)

        with ascendc_module("mhc_pre_sinkhorn") as mod:
            phi, alpha, bias, gamma = torch.empty(24, 16384), torch.empty(3), torch.empty(24), torch.empty(4096, dtype=BF16)
            for rows, cores, eps, exp in ((6, 64, 1e-5, [(64, 0, 24, 32)]), (6, 32, 1e-5, [(32, 0, 4, 8), (32, 4, 20, 32)]),
                                          (6, 64, 0.0, [(64, 0, 4, 8), (32, 4, 20, 32)]), (8, 64, 1e-5, [(64, 0, 4, 8), (32, 4, 20, 32)]), (24, 64, 1e-5, [])):
                ops = Mock(mhc_pre_proj=Mock(side_effect=lambda x, ph, *a: torch.empty(rows, 64, a[-1])), mhc_post_sinkhorn=Mock(return_value=(object(), object())))
                with patch.object(_device, "in_native_capture", return_value=True), patch.object(mod, "available_vector_cores", return_value=cores), patch.object(torch.ops, "mk_ascendc", ops):
                    res = mod.try_mhc_pre_rms_norm(torch.empty(rows, 4, 4096, dtype=BF16), phi, alpha, bias, gamma, norm_eps=1e-5, hc_eps=1e-6, rms_eps=eps, max_rows=8, capture=object())
                    self.assertEqual([c.args[2:] for c in ops.mhc_pre_proj.call_args_list], exp)
                    self.assertIsNone(res) if not exp else self.assertEqual(ops.mhc_sinkhorn_rms_norm.call_args.args[1] is ops.mhc_post_sinkhorn.call_args.args[0], exp == [(64, 0, 24, 32)])
            proj, rms, post_op = mod.MhcPreProj(), mod.MhcSinkhornRmsNorm(), mod.MhcPostSinkhorn()
            for rows, pb in ((1, 16), (6, 32), (48, 64), (128, 16)):
                x = torch.empty(rows, 4, 4096, dtype=BF16)
                part = proj.capture(x, phi, pb).outputs[0]
                self.assertEqual((part.shape, len(rms.capture(x, part, alpha, bias, gamma, 1e-20, 1e-6, 1e-5, min(rows, 64)).outputs),
                                  len(post_op.capture(part, alpha, bias, 1e-20, 1e-6, min(rows, 64)).outputs)), ((rows, pb, 32), 1, 2))

        with ascendc_module("split_kv_attention") as mod:
            prep, merge = mod.SplitKvPrepare(), mod.AttentionLseMerge()
            self.assertEqual(tuple(t.shape for t in prep.capture(torch.empty(6, 16, 512, dtype=BF16), torch.empty(6, 1, 2048, dtype=torch.int32),
                                                                 torch.empty(1, 32, dtype=torch.int32), torch.empty(1, dtype=torch.int32), 4, 512, 16).outputs),
                             ((24, 16, 512), (24, 1, 512), (4, 32), (4,)))
            for rows, parts in ((6, 5), (1, 8), (2, 8), (3, 4), (1, 16)):
                d, st = torch.empty(rows * parts, 8, 512, dtype=BF16), torch.empty(1, rows * parts, 8)
                args = (d, st, st, rows, parts, rows * 8)
                self.assertNotIn("preload_weights", merge.capture(*args).options["attrs"])
                if parts in (5, 8):
                    self.assertEqual(merge.capture(*args, 1).options["attrs"]["preload_weights"], 1)
                else:
                    with self.assertRaises(ValueError):
                        merge.capture(*args, 1)
                with patch.object(mod.torch.ops.mk_ascendc, "attention_lse_merge", create=True) as op:
                    mod.attention_lse_merge(d, st, st, rows=rows, parts=parts, blocks=rows * 8, preload_weights=True)
                    op.assert_called_once_with(*args, *((1,) if parts in (5, 8) else ()))

        self.assertEqual((dense_rms_mx_quant_core_num(65, vector_cores=64), dense_rms_mx_quant_core_num(91, vector_cores=64)), (13, 13))

    def test_fatal_device_error_toolkit_triton_and_payload_guards(self):
        from sgl_npu_mega.operators.ascendc import _payload
        from sgl_npu_mega.operators.native import swiglu_mx_quant as swiglu
        from sgl_npu_mega.operators.native.toolkit import toolkit_op_supports
        from sgl_npu_mega.operators.triton import metadata_refresh as refresh

        self.assertFalse(_device.is_fatal_device_error(RuntimeError("no room left")) or _device.is_fatal_device_error(RuntimeError("rc=207000")))
        chained = RuntimeError("wrapper")
        chained.__cause__ = MemoryError("oom")
        self.assertTrue(_device.is_fatal_device_error(chained) and _device.is_fatal_device_error(OSError("aclrt launch failed")))

        dev = NS(type="npu", index=0)
        with patch("sgl_npu_mega.operators.ascendc._payload.has_kernels", return_value=True), patch.object(torch, "npu", NS(get_device_name=lambda _: "Ascend950DT"), create=True):
            for err in (MemoryError("oom"), RuntimeError("aclrtSynchronizeStream failed")):
                with patch.object(_device, "_vector_core_count", side_effect=err), self.assertRaises(type(err)):
                    _device.available_vector_cores(dev, "clipped_swiglu_mx_quant")
            with patch.object(_device, "_vector_core_count", side_effect=RuntimeError("probe unavailable")):
                self.assertEqual((_device.available_vector_cores(dev, "clipped_swiglu_mx_quant"), _device.safe_vector_core_count(0, default=48)), (0, 48))

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "toolkit"
            self.assertFalse(toolkit_op_supports(str(p), "SwigluMxQuant"))
            p.touch()
            self.assertFalse(toolkit_op_supports(str(p), "RmsNorm"))

        gate = Mock(spec=torch.Tensor, device=NS(type="npu"), dtype=BF16, ndim=2, shape=(1, 128), is_contiguous=Mock(return_value=True))
        for cause in (MemoryError(), RuntimeError("aclrt launch failed")):
            err = RuntimeError("CANN compile failed")
            err.__cause__ = cause
            with patch.object(swiglu, "_toolkit_supports_clamped_swiglu_mx_quant", return_value=True), patch.object(swiglu, "swiglu_mx_quant") as op:
                op.return_value.capture_inputs.side_effect = err
                with self.assertRaises(RuntimeError) as raised:
                    swiglu.record_swiglu_mx_quant(None, gate)
                self.assertIs(raised.exception, err)
            with patch.object(refresh, "_TRITON_READY", None), patch("builtins.__import__", side_effect=err), self.assertRaises(RuntimeError):
                refresh._load_triton_kernels()
            self.assertIsNone(refresh._TRITON_READY)

        i32_1, i32_2, i32_6 = (torch.zeros(n, dtype=torch.int32) for n in (1, 2, 6))
        i64_1, i64_2, i64_6, i64_8 = (torch.zeros(n, dtype=torch.int64) for n in (1, 2, 6, 8))
        b_1, b_2, b_6 = (torch.zeros(n, dtype=torch.bool) for n in (1, 2, 6))
        z16 = torch.zeros(1, 16, dtype=torch.int32)
        base = (torch.zeros(4, 16, dtype=torch.int32), i32_1, i32_1, torch.zeros(4, dtype=torch.int32), z16, i32_1, i32_1, z16,
                i64_1, i64_1, i64_1, torch.zeros(1, 4, dtype=torch.int32), (i64_1, i32_1, i32_1, torch.zeros(1, 2, dtype=torch.int64)),
                i32_1, i32_1, i32_2, (b_1, b_1, i64_1, i32_1, i32_2, i64_1, i64_1, i32_6), i64_6, (i64_6, i64_8, b_6, i64_2, b_2), i32_6, torch.zeros(6, 32, dtype=torch.int32))
        for batch in (1, 17):
            self.assertFalse(refresh.try_triton_verify_dsa_prepare_fused(*base, batch=batch, width=6, pool_size=4, page_size=128, index_page_size=128,
                                                                         max_seq_pages=2, real_batch=1, live_bs=1, working_slots=8, scratch_slots=8, request_slots=16, cache_slots=64, is_short=True))
        OutOfResources = type("OutOfResources", (RuntimeError,), {"__module__": "triton.runtime.errors"})
        self.assertTrue(refresh._is_triton_compile_error(OutOfResources("shared mem exceeded")))
        fk = MagicMock()
        with patch.object(refresh, "_load_triton_kernels", return_value={"draft_stage": fk}), patch.object(refresh, "_is_stream_capturing", return_value=True):
            self.assertFalse(refresh._launch_triton("draft_stage", NS(type="npu"), ("cold_key",), (1,)))
        fk.__getitem__.assert_not_called()

        with patch.object(_payload, "ASCENDC_OPS", NS(TensorLayoutGuard=Mock(side_effect=RuntimeError("bad")), TensorAttrGuard=Mock(side_effect=RuntimeError("bad")))):
            self.assertIsNone(_payload.make_tensor_layout_guard((torch.zeros(1),)))
            self.assertIsNone(_payload.make_tensor_attr_guard(((0, "x", torch.zeros(1)),)))

    def test_pool_key_indexer_aiv1_flag_drain_overlay_and_dispatch(self):
        from bladert.graph.capture import UnsupportedNativeCapture
        from sgl_npu_mega.models.glm53_flash import glm53_flash_moe as moe_mod, glm53_flash_ops as fops
        from sgl_npu_mega.models.glm53_flash.glm53_flash_model import Glm53FlashKDA, Glm53FlashMegaModel, Glm53FlashMhc
        from sgl_npu_mega.models.glm53_flash.glm53_flash_target_graph import cleanup_target_caches
        from sgl_npu_mega.operators.ascendc import mhc_cube_fused as cube_ops
        from sgl_npu_mega.operators.native import pool_key_indexer as pki, swiglu_mx_quant as swiglu_mod

        ev, m4 = "PkiCommon::ConstInfo::CROSS_VC_EVENT", "PkiCommon::ConstInfo::PKI_SYNC_MODE4"
        entry_set = f"    if ASCEND_IS_AIV {{\n        CrossCoreSetFlag<{m4}, PIPE_V>({ev} + 0);\n        CrossCoreSetFlag<{m4}, PIPE_V>({ev} + 1);\n    }}\n"
        waits = f"        matmulService.FreeEventID();\n        CrossCoreWaitFlag<{m4}, PIPE_FIX>({ev} + 0);\n        CrossCoreWaitFlag<{m4}, PIPE_FIX>({ev} + 1);\n"
        leak_920 = f"    if ASCEND_IS_AIV {{\n        vectorService.FreeEventID();\n    }} else {{\n{waits}    }}"
        leak_921 = f"    if ASCEND_IS_AIC {{\n{waits}    }}"
        fixed_ep = (f"    if ASCEND_IS_AIC {{\n{waits}"
                    f"        CrossCoreWaitFlag<{m4}, PIPE_FIX>(\n            {ev} + 0 + PkiCommon::ConstInfo::AIV0_AIV1_OFFSET);\n"
                    f"        CrossCoreWaitFlag<{m4}, PIPE_FIX>(\n            {ev} + 1 + PkiCommon::ConstInfo::AIV0_AIV1_OFFSET);\n    }}")

        def _make_cann(root: Path, ep: str, *, entry=entry_set, extra_hdr="// aux v1\n", common_hdr="// c1\n", iface="pool_key_indexer", ro=False):
            hdr = root / pki._PKI_ARCH35_REL
            hdr.parent.mkdir(parents=True, exist_ok=True)
            hdr.write_text(f"void PoolKeyIndexerKernel<LIT>::ProcessMain() {{\n{entry}{ep}\n}}\n", encoding="utf-8")
            (hdr.parent / "aux.h").write_text(extra_hdr, encoding="utf-8")
            (root / pki._PKI_FRONTEND_REL).parent.mkdir(parents=True, exist_ok=True)
            (root / pki._PKI_FRONTEND_REL).write_text("# frontend\n", encoding="utf-8")
            (root / pki._PKI_COMMON_DIR_REL).mkdir(parents=True, exist_ok=True)
            (root / pki._PKI_COMMON_DIR_REL / "common.h").write_text(common_hdr, encoding="utf-8")
            cfg = root / "opp/built-in/op_impl/ai_core/tbe/config/ascend950/aic-ascend950-ops-info.json"
            cfg.parent.mkdir(parents=True, exist_ok=True)
            cfg.write_text(json.dumps({"PoolKeyIndexer": {"opFile": {"value": "pool_key_indexer"}, "opInterface": {"value": iface}}}), encoding="utf-8")
            if ro:
                os.chmod(hdr, 0o444)

        def _run_ov(cann: Path, cbase: Path | None = None, *, extra_p=None):
            pki._builtin_pki_flag_drain_vendor_opp.cache_clear()
            try:
                pc = patch.object(pki, "_overlay_cache_base", return_value=cbase) if cbase else patch.object(pki, "_PKI_VENDOR_NS", pki._PKI_VENDOR_NS)
                pe = extra_p if extra_p else patch.object(pki, "_PKI_VENDOR_NS", pki._PKI_VENDOR_NS)
                with patch.object(pki, "active_toolkit_root", return_value=str(cann)), pc, pe:
                    return pki._builtin_pki_flag_drain_vendor_opp()
            finally:
                pki._builtin_pki_flag_drain_vendor_opp.cache_clear()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for tag, leak, ro in (("920", leak_920, True), ("921", leak_921, False)):
                cann, cb = root / f"cann_{tag}", root / f"cache_{tag}"
                _make_cann(cann, leak, ro=ro)
                try:
                    st = bridge.standard_cann_status(str(cann))
                    self.assertEqual((st["standard_cann_only"], st["pki_flag_drain_required"], st["pki_flag_drain_status"]), (False, True, "patch"))
                    tgt_dir, ns, tracked = _run_ov(cann, cb)
                    patched = (tgt_dir / pki._PKI_STAGED_HEADER_REL).read_text(encoding="utf-8")
                    self.assertTrue(ns == pki._PKI_VENDOR_NS and (tgt_dir / ".ready").is_file()
                                    and any(p.endswith("pool_key_indexer_kernel_arch35.h") for p in tracked)
                                    and all(f"CROSS_VC_EVENT + {i} + PkiCommon::ConstInfo::AIV0_AIV1_OFFSET" in patched for i in (0, 1)))
                    (tgt_dir / pki._PKI_STAGED_HEADER_REL).write_text("// corrupted\n", encoding="utf-8")
                    with self.assertRaises(UnsupportedNativeCapture):
                        _run_ov(cann, cb)
                finally:
                    if ro:
                        os.chmod(cann / pki._PKI_ARCH35_REL, 0o644)

            cann_d, cache_d = root / "cann_d", root / "cache_d"
            digests = []
            for kw in ({}, {"extra_hdr": "// aux v2\n"}, {"common_hdr": "// c2\n"}, {"iface": "pki_v2"}):
                _make_cann(cann_d, leak_920, **kw)
                digests.append(_run_ov(cann_d, cache_d)[0].name)
            self.assertEqual(len(set(digests)), 4)

            cann_ok = root / "cann_ok"
            _make_cann(cann_ok, fixed_ep)
            self.assertEqual((bridge.standard_cann_status(str(cann_ok))["pki_flag_drain_status"], _run_ov(cann_ok)), ("clean", None))
            cann_bad = root / "cann_bad"
            _make_cann(cann_bad, leak_920.replace("FreeEventID();", "FreeEventID(); // note"))
            self.assertEqual(bridge.standard_cann_status(str(cann_bad))["pki_flag_drain_status"], "unsafe")
            with self.assertRaises(UnsupportedNativeCapture):
                _run_ov(cann_bad)

            cann_race, cache_race = root / "cann_race", root / "cache_race"
            _make_cann(cann_race, leak_920)
            orig_rep = pki.os.replace
            vdir, ns, _ = _run_ov(cann_race, cache_race, extra_p=patch.object(pki.os, "replace", side_effect=lambda s, d: (orig_rep(s, d), (_ for _ in ()).throw(OSError(errno.EEXIST, "race")))))
            self.assertTrue(ns == pki._PKI_VENDOR_NS and (vdir / ".ready").is_file())

        # Clipped SwiGLU strict capture + PKI vendor_opp + KDA FG/grouped MLP/KDA MX/mHC Cube dispatch
        fake_dev = NS(type="npu", index=0)
        w_gu, w_dn = Mock(spec=torch.Tensor, device=fake_dev, shape=(64, 128)), Mock(spec=torch.Tensor, device=fake_dev, shape=(64, 64))
        s_gu, s_dn = Mock(spec=torch.Tensor), Mock(spec=torch.Tensor)
        mlp = NS(swiglu_limit=10.0)
        hidden = Mock(spec=torch.Tensor, device=fake_dev, dtype=BF16, ndim=2, shape=(4, 64), is_contiguous=Mock(return_value=True))
        with (patch.object(swiglu_mod, "supports_swiglu_mx_quant", return_value=True),
              patch.object(swiglu_mod, "record_swiglu_mx_quant", side_effect=UnsupportedNativeCapture("fb")),
              patch.object(moe_mod, "mx_linear", return_value=Mock()),
              self.assertRaisesRegex(UnsupportedNativeCapture, "fb")):
            moe_mod.forward_glm53_flash_fused_mx_mlp(object(), mlp, hidden, extracted=(None, None, w_gu, s_gu, w_dn, s_dn, w_gu, s_gu, w_dn, s_dn))

        fake_v = (Path("/tmp/fake_pki"), pki._PKI_VENDOR_NS, ("a.h",))
        for qm in (-1, 0):
            pki.pool_key_indexer.cache_clear()
            with patch.object(pki, "_builtin_pki_flag_drain_vendor_opp", return_value=fake_v):
                op = pki.pool_key_indexer(6, 1, quant_mode=qm)
            self.assertEqual((op.vendor_opp, op.variants[0][1].vendor_opp), (fake_v, fake_v))
            pki.pool_key_indexer.cache_clear()

        cap, fake_out = NS(retain_output=Mock()), Mock()
        for batch, exp_ph in ((1, [1, 2]), (4, [0])):
            calls = []
            def fake_op(*args):
                calls.append(args[-1])
                return (Mock(view=Mock(return_value=Mock())), Mock(), Mock()) if args[-1] == 1 else (fake_out, Mock(), Mock())
            cap.retain_output.reset_mock()
            with (patch("sgl_npu_mega.operators.ascendc.kda_conv_recurrent_onorm.prepare_kda_fg_inputs", return_value=[Mock()] * 16),
                  patch("sgl_npu_mega.operators.ascendc.kda_conv_recurrent_onorm.kda_fg_payload_available", return_value=True),
                  patch.object(torch.ops.mk_ascendc, "kda_fg_conv_recurrent_onorm", fake_op, create=True)):
                res = fops.try_record_glm53_flash_kda_fg_chain(
                    cap, Mock(spec=torch.Tensor, ndim=2, shape=(batch * 6, 3336)), object(), object(), object(), object(), (object(), object(), -5.0),
                    NS(conv_slots=Mock(spec=torch.Tensor, numel=lambda b=batch: b), accepted=None, bounds=None, indices=None, invalid=None, source=None), object(), object(), temporal=object(),
                )
            self.assertEqual((res, calls, cap.retain_output.call_count), (fake_out, exp_ph, 2))

        quant = NS(w13_weight=object(), w13_weight_scale=object(), w2_weight=object(), w2_weight_scale=object())
        core = NS(config=NS(layer=NS(w13_kernel=NS(apply=Mock(return_value="w13")), w2_kernel=NS(apply=Mock(return_value="w2")))), activation=NS(_apply_activation=Mock()))
        for routes, glt in ((384, 1), (48, 2)):
            with patch("sgl_npu_mega.operators.ascendc.mx_ops.try_grouped_mlp", return_value="fused") as mm:
                self.assertEqual(moe_mod._grouped_projections(core, quant, torch.empty(routes, 4096), object(), object(), glt, sgq=True, expert_capture=object()), "fused")
                mm.assert_called_once()
        for routes, glt, exp_called in ((192, 1, False), (16, 2, False), (384, 1, True)):
            with patch("sgl_npu_mega.operators.ascendc.mx_ops.try_grouped_mlp", return_value=None) as mm, \
                 patch("sgl_npu_mega.operators.ascendc.mx_ops.try_clipped_swiglu_mx", return_value=(object(), object())):
                self.assertEqual(moe_mod._grouped_projections(core, quant, torch.empty(routes, 4096), object(), object(), glt, sgq=True, expert_capture=object()), "w2")
                self.assertEqual(mm.called, exp_called)

        x, w_o = torch.randn(6, 1024, dtype=BF16), torch.randn(4096, 1024, dtype=BF16)
        self.assertTrue(torch.equal(fops.record_glm53_flash_kda_o_proj(None, x, w_o, None), torch.nn.functional.linear(x, w_o)))
        with patch("sgl_npu_mega.operators.ascendc.mx_ops.try_mx_linear_cube") as cube_mx:
            proj = lambda bs, rows, ok=True: Glm53FlashKDA._try_mx_in_proj(object(), NS(fp8_verify_tp8=ok, batch_size=bs, tokens=rows), (object(), object()), (object(), object(), 3336))
            for bs, rows, ok in ((1, 6, False), (1, 3, True), (17, 68, True), (16, 129, True)):
                self.assertIsNone(proj(bs, rows, ok))
            for bs, rows in ((1, 4), (1, 6), (4, 24), (8, 48), (16, 128)):
                self.assertIs(proj(bs, rows), cube_mx.return_value)

        torch.manual_seed(42)
        phi = torch.randn(24, 16384, dtype=torch.float32) * 0.05
        packed = cube_ops.pack_mhc_phi_hilo(phi)
        unpacked = packed.transpose(0, 1).contiguous().view(48, 16384)
        self.assertTrue((tuple(packed.shape), packed.dtype) == ((32, 48, 512), BF16) and (unpacked[:24].float() + unpacked[24:].float() - phi).abs().max().item() < 1e-5)
        norm = NS(weight=torch.ones(4096, dtype=BF16), variance_epsilon=1e-5, bias=None)
        mhc = Glm53FlashMhc(NS(config=NS(rms_norm_eps=1e-5, hc_eps=1e-6, hc_mult=4, hc_sinkhorn_iters=20),
                               hc_attn_fn=phi, hc_attn_scale=torch.full((3,), 0.1), hc_attn_base=torch.zeros(24),
                               hc_ffn_fn=phi.clone(), hc_ffn_scale=torch.full((3,), 0.1), hc_ffn_base=torch.zeros(24),
                               input_layernorm=norm, post_attention_layernorm=norm), layer_id=3, is_sparse_mlp=True)
        with patch.object(cube_ops, "mhc_cube_fused_available", return_value=True):
            self.assertIsNone(mhc._try_cube_mhc(NS(release_intermediate=True), torch.zeros(6, 16384, dtype=BF16), mhc.attn_weights, mhc.in_norm_weight, 1e-5))
        fake_ret = (torch.empty(48, 4096, dtype=BF16), torch.empty(48, 4096, dtype=FP8), torch.empty(48, 128, dtype=torch.uint8),
                    torch.empty(48, 4096, dtype=FP8), torch.empty(48, 128, dtype=torch.uint8), torch.empty(48, 4), torch.empty(48, 4, 4))
        with patch.object(cube_ops, "mhc_cube_fused_available", return_value=True), patch.object(cube_ops, "try_mhc_cube_dual_mx", return_value=fake_ret):
            self.assertIsNotNone(mhc._try_cube_mhc(NS(release_intermediate=True), torch.zeros(48, 16384, dtype=BF16), mhc.ffn_weights, mhc.post_norm_weight, 1e-5, single_mx=False))
        model = object.__new__(Glm53FlashMegaModel)
        model.layers = (NS(mhc=mhc),)
        cleanup_target_caches(NS(), backend=NS(npu_binding=NS(runtime=NS(mega_model=model))))
        self.assertEqual(mhc._phi_hilo_cache, {})

        # Verify DeferredMoeFinalize.finalize() delegates to npu_moe_finalize_routing for OneShot mid-batch (BS=2/4) fallback.
        dm = moe_mod.DeferredMoeFinalize(
            torch.zeros(8, 4, dtype=BF16), torch.zeros(1, 4, dtype=BF16),
            torch.ones(1, 8), torch.arange(8, dtype=torch.int32), torch.zeros(1, 8, dtype=torch.int32),
        )
        sentinel = object()
        with patch.object(torch.ops.npu, "npu_moe_finalize_routing", return_value=sentinel, create=True) as mock_fin:
            self.assertIs(dm.finalize(), sentinel)
            mock_fin.assert_called_once()


if __name__ == "__main__":
    unittest.main()
