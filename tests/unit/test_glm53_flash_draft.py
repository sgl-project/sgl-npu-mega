"""Contract tests for GLM-5.3-Flash fused/stepwise NextN draft, metadata deferral, and packed Top1."""

from __future__ import annotations

import unittest
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

try:  # BladeRT-only dependencies: the CPU unit gate must skip, not fail
    import torch
    import bladert  # noqa: F401
except Exception as exc:  # pragma: no cover - depends on the runner
    raise unittest.SkipTest(f"requires torch and bladert: {exc}") from exc

from sgl_npu_mega.integration.tensor_bind import AddressChangedError
from sgl_npu_mega.models.glm53_flash import glm53_flash_bridge as bridge
from sgl_npu_mega.models.glm53_flash import glm53_flash_cache as cache
from sgl_npu_mega.models.glm53_flash import glm53_flash_mtp_runtime as drt
from sgl_npu_mega.models.glm53_flash import glm53_flash_session as sess
from sgl_npu_mega.models.glm53_flash import glm53_flash_target_graph as tgt
from sgl_npu_mega.models.glm53_flash.glm53_flash_session import StaticSession
from tests.unit._fixtures import make_flash_draft_batch, make_layout_guard, require_modules


class DraftTop1AndPolicyTests(unittest.TestCase):
    def test_draft_mx_weights_packed_top1_and_flash_p2p_policy(self):
        proj = NS(weight=torch.empty(4096, 8192, device="meta", dtype=torch.bfloat16))
        logits = NS(weight=torch.empty(19360, 4096, device="meta", dtype=torch.bfloat16), tp_size=8, local_top1_offset=object())
        cfg = dict(rows=1, steps=5, tp8_fp8=True)
        pack = lambda w, *, dst_type, scale_alg: (self.assertEqual((dst_type, scale_alg), (torch.float8_e4m3fn, 1)),
                                                  (w.to(dst_type), torch.empty(w.shape[0], w.shape[1] // 64, 2, device="meta", dtype=torch.uint8)))[1]
        drt.clear_draft_mx_cache()
        with patch.object(torch.ops.npu, "npu_dynamic_mx_quant", side_effect=pack, create=True) as quant:
            for ch in (dict(rows=0), dict(rows=17), dict(steps=1), dict(steps=8), dict(tp8_fp8=False)):
                self.assertIsNone(drt._draft_mx_weights(proj, logits, **(cfg | ch)))
            for ch in (dict(tp_size=4), dict(local_top1_offset=None), dict(weight=proj.weight)):
                self.assertIsNone(drt._draft_mx_weights(proj, NS(**(vars(logits) | ch)), **cfg))
            quant.assert_not_called()
            first = None
            for r, st in ((1, 5), (2, 3), (4, 5), (8, 5), (16, 7), (4, 5)):
                # 模拟每次 capture 重新构造 DraftLogits 时执行 head.weight.detach() 产生新 Tensor 对象，验证底层 storage 缓存仍命中。
                detached_logits = NS(**(vars(logits) | dict(weight=logits.weight.detach())))
                packed = drt._draft_mx_weights(proj, detached_logits, **(cfg | dict(rows=r, steps=st)))
                pre, head = packed
                self.assertEqual([tuple(t.shape) for t in (*pre, *head)], [(8192, 4096), (128, 4096, 2), (4096, 19360), (64, 19360, 2)])
                first = packed if first is None else first
                self.assertIs(packed, first)
            # 相同底层存储跨 BS 与重复捕获均复用缓存，仅量化一次（projection + logits 共 2 次）。
            self.assertEqual((quant.call_count, proj.weight.dtype, logits.weight.dtype), (2, torch.bfloat16, torch.bfloat16))
        drt.clear_draft_mx_cache()

        fp = NS(weight=NS(shape=(4096, 8192), device=NS(type="npu")))
        fl = NS(weight=NS(shape=(19360, 4096), device=NS(type="npu")), tp_size=8, local_top1_offset=object())
        with (patch("sgl_npu_mega.operators.ascendc.mx_ops.mx_linear_cube_available", return_value=True),
              patch("sgl_npu_mega.operators.ascendc.mx_ops.pack_mx_linear_cube_weight", side_effect=lambda _: ("q", "s", 1)) as pk,
              patch.object(torch.ops.npu, "npu_dynamic_mx_quant", return_value=(NS(t=lambda: "q0"), NS(transpose=lambda *_: "s0")), create=True) as qn):
            self.assertEqual(drt._draft_mx_weights(fp, fl, rows=1, steps=5, tp8_fp8=True), (("q0", "s0"), ("q0", "s0")))
            pk.assert_not_called()
            self.assertEqual(qn.call_count, 2)
            cube_first = None
            for r, st in ((2, 3), (8, 5), (16, 7)):
                cur = drt._draft_mx_weights(fp, fl, rows=r, steps=st, tp8_fp8=True)
                self.assertEqual(cur, (("q", "s", 1), ("q", "s", 1)))
                cube_first = cur if cube_first is None else cube_first
                self.assertIs(cur, cube_first)
            # BS=2/8/16 共用同一份 Cube-NZ 权重打包，避免多桶重复占用显存。
            self.assertEqual(pk.call_count, 2)
            drt.clear_draft_mx_cache()
            drt._draft_mx_weights(fp, fl, rows=4, steps=5, tp8_fp8=True)
            self.assertEqual(pk.call_count, 4)
        drt.clear_draft_mx_cache()

        self.assertTrue(tgt.local_top1_eligible(8, 19360, 154880, 19360)
                        and not tgt.local_top1_eligible(8, 19360, 154880, 19361)
                        and not tgt.local_top1_eligible(1, 154880, 154880, 154880))
        torch.manual_seed(0)
        full = torch.randn(4, 32, dtype=torch.bfloat16)
        full[1, 3] = full[1, 19] = torch.tensor(1.5, dtype=torch.bfloat16)
        shards, cap = full.chunk(2, dim=1), []
        for rank in range(2):
            tgt.tp_local_top1(shards[rank], torch.full((4, 1), rank * 16, dtype=torch.int64), lambda x, c=cap: (c.append(x), x.repeat(2, 1))[1], 2)
        self.assertTrue(torch.equal(tgt.tp_local_top1(shards[0], torch.zeros((4, 1), dtype=torch.int64), lambda _: torch.cat(cap, dim=0), 2), full.argmax(dim=1)))

        with patch("bladert.graph.compile.scheduling.SCHEDULING_MODE", "dynamic", create=True):
            self.assertEqual(bridge._flash_p2p_limits(None), (0, 0, False))
        with patch("bladert.graph.compile.scheduling.SCHEDULING_MODE", "static", create=True):
            self.assertEqual(bridge._flash_p2p_limits(None), (192 * 1024, 2 * 1024 * 1024, True))
            with patch("sgl_npu_mega.operators._device._vector_core_count", return_value=64):
                self.assertEqual(bridge._flash_p2p_limits(NS(type="npu", index=0)), (64 * 1024, 2 * 1024 * 1024, True))


class DraftMetadataDeferralTests(unittest.TestCase):
    def _setup(self, *, support=True, in_capture=False, canary=None):
        orig = Mock()
        attn = NS(init_forward_metadata_out_graph=orig)
        br = NS(supports_fused_metadata_deferral=Mock(return_value=support), prepare_fused=Mock(return_value=None))
        binding = NS(role="nextn", draft_mode="fused", vote_mode="replicated", bridge=br, steps=5, hit=Mock())
        backend = NS(npu_binding=binding)
        worker = NS(draft_runner=NS(canary_manager=canary))
        runner = NS(backend=backend, draft_attn_backend=attn, eagle_worker=worker)
        backend._decode_runner = runner
        adm = drt.FlashDraftAdmission(worker, binding)
        adm.bind(runner, lambda: in_capture)
        return runner, backend, attn, orig, binding, br, adm

    def _batch(self, backend, shape_key, unit, *, rows=2):
        b = make_flash_draft_batch(rows, hidden_size=16)
        b._npu_mk_draft_graph = (backend, shape_key, unit)
        return b, b.spec_info

    def test_deferral_layout_discard_materialize_and_cleanup(self):
        pool = NS(req_to_token=torch.zeros(4, 512, dtype=torch.int32))
        steps = [NS(req_to_token_pool=pool, page_size=128, speculative_step_id=i) for i in range(4)]
        draft = NS(speculative_num_steps=5, topk=1, attn_backends=steps)
        native = NS(should_run_indexer=Mock(return_value=False))
        worker = NS(topk=1, speculative_num_steps=5, speculative_num_draft_tokens=6, draft_attn_backend=draft,
                    draft_runner=NS(model=NS(model=NS(decoder=NS(self_attn=native)))),
                    index_share_for_mtp_iteration=True, seed_dsa_topk_from_draft_extend=True)
        inputs = drt.Glm53FlashDraftCarriedAttentionInputs(worker, native, fixed_page_table_type=NS)
        inputs._get_or_create_query_lengths(1, torch.device("cpu"))
        unit = drt.Glm53FlashDraftSuffixSession(NS(outputs=None), 5, inputs)
        key, binding = NS(size=1), NS(steps=5)
        backend = NS(get_draft_graph=lambda _: unit)
        runner = NS(eagle_worker=worker, draft_attn_backend=draft, backend=backend)
        batch, seed = self._batch(backend, key, unit, rows=1)
        admit = lambda: drt.supports_draft_metadata_deferral(binding, runner, key, batch, unit)

        factory = drt.make_tensor_layout_guard
        with patch.object(drt, "make_tensor_layout_guard", lambda ts: factory(ts) or make_layout_guard(ts)):
            self.assertTrue(admit())
        seed.hidden_states = seed.hidden_states.clone()
        with patch.object(drt, "_inputs_ready", side_effect=AssertionError("unexpected layout miss")):
            self.assertTrue(admit())
            for obj, attr, val in ((steps[1], "req_to_token_pool", NS(req_to_token=pool.req_to_token)),
                                   (steps[2], "is_hybrid_swa", True), (batch, "out_cache_loc_is_physical", False)):
                with patch.object(obj, attr, val, create=True):
                    self.assertFalse(admit())
            with patch.object(native, "should_run_indexer", return_value=True):
                self.assertFalse(admit())
        for obj, attr, val, exp in ((batch, "seq_lens", torch.ones(1, dtype=torch.float32), False),
                                    (seed, "topk_index", torch.zeros(1, 2, dtype=torch.int64), False),
                                    (batch, "req_pool_indices", batch.req_pool_indices.long(), True)):
            with patch.object(obj, attr, val):
                self.assertIs(admit(), exp)
        self.assertTrue(admit())

        # Defer -> discard on MK hit; defer -> materialize on fallback; disable gates; old backend cleanup preserves shared wrapper.
        r, be, attn, orig, _, br, adm = self._setup()
        k4, u4 = NS(size=4), Mock()
        b1, s1 = self._batch(be, k4, u4, rows=2)
        adm.remember_candidate(r, b1)
        adm.deliver_candidate(r, NS(reqs=[1, 2]), s1, True, lambda *_: (k4, u4))
        ticket = getattr(b1, "_npu_mk_draft_metadata", None)
        attn.init_forward_metadata_out_graph(NS(**(vars(b1) | dict(batch_size=4, num_padding=2))))
        self.assertTrue(isinstance(ticket, drt.DraftMetadataTicket) and ticket.deferred)
        orig.assert_not_called()
        br.prepare_fused.return_value = u4
        dec = drt.prepare_draft_replay(br, be, k4, b1, runner=r)
        self.assertTrue(dec is not None and dec[0] is u4 and not ticket.deferred)

        b2, s2 = self._batch(be, k4, u4, rows=2)
        adm.remember_candidate(r, b2)
        adm.deliver_candidate(r, NS(reqs=[1, 2]), s2, True, lambda *_: (k4, u4))
        v2 = NS(**(vars(b2) | dict(batch_size=4, num_padding=2)))
        attn.init_forward_metadata_out_graph(v2)
        br.prepare_fused.return_value = None
        self.assertIsNone(drt.prepare_draft_replay(br, be, k4, b2, runner=r))
        orig.assert_called_once_with(v2)
        drt.release_draft_metadata_adapter(be)
        self.assertIs(attn.init_forward_metadata_out_graph, orig)

        for kw in (dict(in_capture=True), dict(canary=object())):
            r2, be2, at2, orig2, _, _, adm2 = self._setup(**kw)
            bd, sd = self._batch(be2, NS(size=2), Mock(), rows=2)
            adm2.remember_candidate(r2, bd)
            adm2.deliver_candidate(r2, NS(reqs=[1, 2]), sd, True, lambda *_: (NS(size=2), Mock()))
            v = NS(**vars(bd))
            at2.init_forward_metadata_out_graph(v)
            orig2.assert_called_once_with(v)

        require_modules("sglang.srt.hardware_backend.npu.graph_runner.npu_cudagraph_backend")
        from sgl_npu_mega.integration.graph_backend import MegaGraphBackend, NPUCudaGraphBackend

        orig3 = Mock()
        attn3 = NS(init_forward_metadata_out_graph=orig3)
        bind3 = NS(draft_mode="fused", bridge=bridge.Glm53FlashNextNBridge(model=None, projection=None))
        adm3 = drt.FlashDraftAdmission(NS(), bind3)
        old = object.__new__(MegaGraphBackend)
        old.npu_binding, old._sessions, old._short_sessions, old._step_sessions, old._output_copies = bind3, {}, {}, {}, {}
        old._decode_runner = NS(backend=old, draft_attn_backend=attn3)
        adm3.bind(old._decode_runner, lambda: False)
        wrapper = attn3.init_forward_metadata_out_graph
        new = NS(npu_binding=bind3)
        rn = new._decode_runner = NS(backend=new, draft_attn_backend=attn3)
        adm3.bind(rn, lambda: False)
        adapter = drt._DRAFT_METADATA_ADAPTERS[id(new)]
        with patch.object(NPUCudaGraphBackend, "cleanup"):
            old.cleanup()
            old._decode_runner = None
            drt._DRAFT_METADATA_ADAPTERS[id(old)] = adapter
            old.cleanup()
        self.assertTrue(adapter._owns(rn, new) and attn3.init_forward_metadata_out_graph is wrapper)
        drt.release_draft_metadata_adapter(new)
        self.assertIs(attn3.init_forward_metadata_out_graph, orig3)

        # 回归测试：挂载在正常类方法上的 _DraftMetadataAdapter 卸载时必须恢复原类方法，不得覆写为非法哨兵。
        calls_cls = []

        class _ClassDraftAttn:
            def init_forward_metadata_out_graph(self, fb):
                calls_cls.append(fb)

        cls_attn = _ClassDraftAttn()
        cls_bind = NS(role="nextn", draft_mode="fused", vote_mode="replicated", bridge=NS(), steps=5)
        cls_be = NS(npu_binding=cls_bind)
        cls_runner = NS(backend=cls_be, draft_attn_backend=cls_attn)
        drt.FlashDraftAdmission(NS(draft_runner=NS(canary_manager=None)), cls_bind).bind(cls_runner, lambda: False)
        self.assertIn("init_forward_metadata_out_graph", vars(cls_attn))
        drt.release_draft_metadata_adapter(cls_be)
        self.assertNotIn("init_forward_metadata_out_graph", vars(cls_attn))
        cls_attn.init_forward_metadata_out_graph("ok")
        self.assertEqual(calls_cls, ["ok"])


class StepwiseAndPaddedDraftTests(unittest.TestCase):
    def test_draft_publication_requires_successful_staging_when_warming(self):
        for case in ("no_kv", "no_rows", "no_plan", "peer_declined", "warmup", "disabled"):
            with self.subTest(case=case):
                batch = make_flash_draft_batch(1)
                worker = Mock(speculative_num_steps=5)
                pool = Mock(req_to_token=torch.full((1, 6), -1, dtype=torch.int32))
                pool.alloc_rows.return_value = None if case == "no_rows" else [0]
                worker.draft_attn_backend.attn_backends = [NS(req_to_token_pool=pool)]
                runner = Mock(eagle_worker=worker)
                slots = None if case == "no_kv" else torch.arange(6).view(1, 6)
                borrow = Mock(return_value=nullcontext(slots))
                runtime = NS(run=Mock(), warmup_static=None if case == "disabled" else Mock())
                if case == "no_kv":
                    runtime.run_with_static_tuning = Mock()
                unit = Mock(steps=5, session=NS(runtime=runtime))
                unit.fast_stage_plan.return_value = None if case == "no_plan" else object()
                hook = Mock()

                peer_votes = iter([False] if case == "peer_declined" else [])

                def vote(ok):
                    return ok and (not unit._stage_fast_eager.called or next(peer_votes, True))

                with (patch.dict(vars(drt), all_admit=bool),
                      patch.object(drt, "_prepare_glm53_flash_draft_collectives", return_value=True),
                      patch.object(drt, "_record_draft", return_value=unit),
                      patch.object(sess, "verified_tp_control_group", return_value=(None, 1)),
                      patch.object(sess, "ctrl_admit", return_value=vote),
                      patch.object(sess, "session_warmup_count", return_value=int(case != "disabled")),
                      patch.object(cache, "validate_kv", return_value=torch.zeros(6, 1, 1))):
                    result = drt.capture_draft_session(
                        None, NS(npu_binding=NS()), 1, batch, mode="draft_decode", variant=None,
                        runner=runner, borrow_kv=borrow, synchronize=Mock(), post_warmup_hook=hook,
                    )
                if case in ("warmup", "disabled"):
                    self.assertIs(result, unit)
                    unit.close.assert_not_called()
                    hook.assert_called_once_with()
                    if case == "warmup":
                        runtime.warmup_static.assert_called_once_with()
                        runtime.run.assert_called_once_with()
                    else:
                        borrow.assert_not_called()
                        runtime.run.assert_not_called()
                else:
                    self.assertIsNone(result)
                    unit.close.assert_called_once_with()
                    hook.assert_not_called()
                    runtime.warmup_static.assert_not_called()
                    runtime.run.assert_not_called()
                    if case == "no_kv":
                        runtime.run_with_static_tuning.assert_not_called()

    def test_step_kv_failure_tuning_votes_clamping_and_eviction(self):
        binding = NS(pd_decode=False, vote_mode="auto")
        unit = drt.Glm53FlashDraftStepSession(Mock(inputs=[torch.zeros(1)]), 5, NS(worker=NS(draft_runtime=NS(npu_binding=binding), draft_runner=Mock())))
        err = AddressChangedError("KV address changed")
        unit.cache_guard = Mock(verify=Mock(side_effect=err))
        for pd, mode in ((False, "auto"), (True, "always")):
            binding.pd_decode = pd
            admit = Mock(side_effect=err)
            with patch.dict(vars(drt), admit_replay=admit), self.assertRaises(AddressChangedError):
                unit.replay_step(Mock())
            admit.assert_called_once_with(mode, False, err, fatal=True)
        unit.session.replay_staged.assert_not_called()

        require_modules("sglang.srt.speculative.eagle_megakernel", "sglang.srt.hardware_backend.npu.graph_runner.npu_cudagraph_backend")
        from sgl_npu_mega.integration.draft import NpuEagleDraftRuntime, _resolve_draft_bucket
        from sgl_npu_mega.integration.graph_backend import MegaGraphBackend

        backend = object.__new__(MegaGraphBackend)
        backend._decode_runner, backend._device_module = Mock(), Mock()
        alloc = backend._decode_runner.model_runner.token_to_kv_pool_allocator
        alloc.page_size, alloc.alloc.side_effect = 512, RuntimeError("allocation failed")
        worker = Mock(speculative_num_steps=5)
        worker.draft_attn_backend.attn_backends = [Mock()]
        vote = Mock(side_effect=bool)
        with (patch.dict(vars(drt), all_admit=vote), patch.object(backend, "_borrow_capture_kv", wraps=backend._borrow_capture_kv) as borrow,
              self.assertRaisesRegex(RuntimeError, "allocation failed"),
              drt._stage_draft_tuning(backend._decode_runner, worker, NS(batch_size=2), Mock(), borrow_kv=borrow, synchronize=backend._device_module.synchronize)):
            self.fail("unexpected")
        alloc.alloc.side_effect, alloc.alloc.return_value, alloc.free.side_effect = None, torch.arange(1024), RuntimeError("release failed")
        worker.draft_attn_backend.attn_backends[0].req_to_token_pool.alloc_rows.return_value = None
        with (patch.dict(vars(drt), all_admit=vote), self.assertRaisesRegex(RuntimeError, "release failed"),
              drt._stage_draft_tuning(backend._decode_runner, worker, NS(batch_size=2), Mock(), borrow_kv=backend._borrow_capture_kv, synchronize=backend._device_module.synchronize) as staged):
            self.assertFalse(staged)

        model = NS(model=NS(decoder=NS(self_attn=NS(should_run_indexer=lambda _: False))),
                   logits_processor=lambda ids, h, head, fb, _: h, lm_head=object())
        br = bridge.Glm53FlashNextNBridge(model=model, projection=Mock())
        b = make_flash_draft_batch(3)
        self.assertTrue(br.supports_batch_layout(b, "draft_decode_step", steps=5)
                        and not br.supports_batch_layout(b, "draft_decode_step", steps=1)
                        and not br.supports_batch_layout(make_flash_draft_batch(3, out_cache_loc_is_physical=False), "draft_decode_step", steps=5))
        rcfg = NS(capture_bs=(1, 4, 8, 16), disable_padding=False, enable_padding=True)
        self.assertEqual((_resolve_draft_bucket(rcfg, 3, br), _resolve_draft_bucket(rcfg, 7, br), _resolve_draft_bucket(rcfg, 17, br)), (4, 8, None))

        b.input_ids = torch.tensor([7, 8, 9])
        hidden, carry = b.spec_info.hidden_states.fill_(2), b.spec_info.dsa_topk_indices.fill_(3)
        table = torch.arange(3 * 1024, dtype=torch.int32).reshape(3, 1024)
        attn = drt.Glm53FlashDraftCarriedAttentionInputs(NS(draft_attn_backend=NS(attn_backends=[NS(page_size=512, req_to_token_pool=NS(req_to_token=table))])), None)
        tokens, staged = b.input_ids.new_full((4,), 99), hidden.new_full((4, hidden.size(1)), 99)
        slots, pages, query, kv, indices = [carry.new_full(s, 99) for s in ((4,), (4, 2), (4,), (4,), (4, carry.size(1)))]
        output = torch.arange(4, dtype=hidden.dtype)[:, None].expand_as(staged)
        session = StaticSession((tokens, staged, slots, pages, query, kv, indices), (output,), None)
        su = drt.Glm53FlashDraftStepSession(session, 5, attn)
        b.out_cache_loc = torch.tensor([-1, 0, 42], dtype=torch.int64)
        su.stage_step(b, raw_bs=3, step_offset=2)
        self.assertEqual((slots.tolist(), kv.tolist(), tokens.tolist(), pages.tolist()),
                         ([0, 0, 42, 0], [18, 18, 18, 1], [7, 8, 9, 0], [[0, 1], [2, 3], [4, 5], [0, 0]]))
        self.assertTrue(torch.equal(staged[:3], hidden) and not staged[3].any() and torch.equal(indices[:3], carry) and (indices[3] == -1).all())

        b.out_cache_loc = torch.tensor([2**31, 2**31 - 1, 1], dtype=torch.int64)
        with patch.object(session, "replay_staged", return_value=session.outputs), patch.dict(vars(drt), admit_replay=Mock(return_value=True)):
            res = su.replay_step(b, shape_key=NS(size=4))
            drt.admit_replay.assert_called_once_with("always", True, None, fatal=True)
        self.assertTrue(slots.tolist() == [0, 2**31 - 1, 1, 0] and torch.equal(res, output[:3]))
        with patch.dict(vars(drt), admit_replay=Mock(side_effect=lambda _vm, _ok, e, fatal=True: (_ for _ in ()).throw(e))), self.assertRaisesRegex(RuntimeError, "bucket mismatch"):
            su.replay_step(b, shape_key=NS(size=8))

        sw_bind = NS(role="nextn", draft_mode="stepwise", steps=5, pd_decode=False, vote_mode="replicated", bridge=br, constraints=NS(max_window=4096))
        step_u = object()
        be_sw = NS(npu_binding=sw_bind, get_draft_step_graph=Mock(return_value=step_u), execute_draft_step=Mock(return_value=torch.ones(3, 4096, dtype=torch.bfloat16)))
        wk_sw = NS(draft_runner=NS(model=model, canary_manager=None, forward=Mock(return_value="native")), draft_forward=lambda fb: wk_sw.draft_runner.forward(fb))
        rn_sw = NS(backend=be_sw, capture_bs=(1, 4, 8), disable_padding=False, enable_padding=True, draft_attn_backend=NS(init_forward_metadata=Mock()),
                   can_run_graph=Mock(return_value=True), _make_graph_key=lambda bs, **_: NS(size=bs), _sampling_variant=lambda _: None, _resolve_attention_variant=lambda _, __: None)
        NpuEagleDraftRuntime(wk_sw, sw_bind).bind_draft_graphs(rn_sw)
        fb = make_flash_draft_batch(3, input_ids=torch.zeros(3, dtype=torch.int64))
        with patch("sgl_npu_mega.integration.draft._host_capture_active", return_value=False):
            self.assertFalse(rn_sw.can_run_graph(fb))
        self.assertEqual(tuple(wk_sw.draft_forward(fb).logits_output.next_token_logits.shape), (3, 4096))

        gb = object.__new__(MegaGraphBackend)
        gb._sessions, gb._short_sessions, gb._output_copies, gb._device_module = {}, {}, {}, Mock()
        gb.npu_binding = NS(bridge=br, steps=5, pd_decode=False, vote_mode="replicated", hit=Mock())
        sm = Mock(inputs=[torch.zeros(4)], replay_staged=Mock(return_value=(torch.ones(4, 16),)))
        ue = drt.Glm53FlashDraftStepSession(sm, 5, NS(worker=NS(draft_runtime=NS(npu_binding=gb.npu_binding))))
        ue.stage_step = Mock()
        gb._step_sessions = {4: ue}
        gb.execute_draft_step(ue, NS(input_ids=torch.zeros(3)), shape_key=4)
        gb._output_copies[(4, "logits")] = ([torch.zeros(1)], 0)
        gb._evict_shape(4)
        self.assertFalse(gb._output_copies)

    def test_suffix_fallback_budget_and_i64_pinned_fast_replay(self):
        from sgl_npu_mega.models.glm53_flash.glm53_flash_mtp import run_draft_suffix

        with self.assertRaisesRegex(RuntimeError, "non-linear"):
            drt.replay_draft(Mock(replay_staged=Mock(return_value=torch.zeros(2, 4, dtype=torch.int64))), NS(batch_size=2), steps=5)
        self.assertEqual(tuple(drt.replay_draft(Mock(replay_staged=Mock(return_value=torch.zeros(2, 5, dtype=torch.int64))), NS(batch_size=2), steps=5).shape), (2, 5))

        retained = []
        rows_out = run_draft_suffix(
            embed=lambda tok: tok.to(torch.bfloat16).unsqueeze(-1).expand(-1, 4), projection=lambda e, h: e + h,
            decoder_step=lambda x, *_a: x + 1, select_token=lambda _h: torch.tensor([11, 13], dtype=torch.int32),
            tokens=torch.tensor([7, 9], dtype=torch.int64), hidden=torch.ones((2, 4), dtype=torch.bfloat16),
            write_slots=(torch.tensor([0, 1]), torch.tensor([2, 3])), step_inputs=((None, None, None), (None, None, None)), carry=None, retain=retained.append,
        )
        self.assertEqual((len(rows_out), len(retained), rows_out[-1].tolist()), (3, 2, [11, 13]))

        dl = object.__new__(tgt.DraftLogits)
        dl.weight, dl.vocab_size, dl.tp_size, dl.gather, dl.max_rows = torch.zeros((16, 64), dtype=torch.bfloat16), 128, 8, (lambda x: x), 8
        dl.local_top1_offset = torch.zeros((8, 1), dtype=torch.int64)
        q, s = torch.zeros((1, 64), dtype=torch.uint8), torch.zeros((1, 1, 2), dtype=torch.uint8)
        w_mx = (torch.zeros((64, 16), dtype=torch.uint8), torch.zeros((1, 16, 2), dtype=torch.uint8))
        with patch("sgl_npu_mega.layers.quant_linear.mxfp8_projection", return_value=torch.zeros((1, 16), dtype=torch.bfloat16)) as mp, \
             patch("sgl_npu_mega.models.glm53_flash.glm53_flash_target_graph.tp_local_top1", return_value=torch.tensor([0])) as mt:
            self.assertEqual(int(dl.select(torch.zeros((1, 64), dtype=torch.bfloat16), mx_weight=w_mx, pre_quant=(q, s)).item()), 0)
        mp.assert_called_once_with(q, w_mx[0], s, w_mx[1], torch.bfloat16)
        mt.assert_called_once()

        # Fused draft zero-capture, generic fallback, stage budget + full-bucket reserve, and i64 pinned fast replay.
        admit_ok = lambda _vm, ok, err, fatal=True: bool(ok) and err is None
        def _mk_fix():
            s0, s1 = torch.tensor([10, 20, 30, 40], dtype=torch.int32), torch.tensor([11, 21, 31, 41], dtype=torch.int32)
            suf = NS(steps=3, session=NS(inputs=[None, None, s0, s1]), attention_inputs=NS(native_attention=None))
            wk = NS(topk=1, speculative_num_steps=3, speculative_num_draft_tokens=4, hot_token_id=None,
                    index_share_for_mtp_iteration=True, seed_dsa_topk_from_draft_extend=True)
            ba = NS(batch_size=4, num_padding=2, out_cache_loc_is_physical=True, attn_cp_metadata=None,
                    spec_info=NS(dsa_topk_indices=torch.zeros(4, 1, dtype=torch.int32)))
            return s0, s1, suf, NS(raw_bs=2, eagle_worker=wk), ba, NS(vote_mode="replicated", hit=Mock())

        for tz in (True, False):
            s0, s1, suf, rn, ba, bi = _mk_fix()
            with patch.object(drt, "_prepare_draft_local", return_value=(suf, None, tz)), patch.object(drt, "_lazy_integration_symbol", return_value=admit_ok):
                self.assertIs(drt.prepare_draft_fused(bi, rn, NS(size=4), ba, suf), suf)
            self.assertEqual((s0.tolist(), s1.tolist()), ([10, 20, 30, 40], [11, 21, 31, 41]) if tz else ([10, 20, 0, 0], [11, 21, 0, 0]))

        # 回归测试（IC-3 #6）：fast staging miss 时先物化延迟元数据再走 _prepare_draft_generic 命中 MK 并清零 padding 写槽。
        s0, s1, suf, rn, ba, bi = _mk_fix()
        seq = []
        mat = Mock(side_effect=lambda: seq.append("materialize"))
        with (patch.object(drt, "_prepare_draft_local", return_value=(None, ba, False)),
              patch.object(drt, "_prepare_draft_generic", side_effect=lambda _w, _b, s: (seq.append("generic"), s)[1]),
              patch.object(drt, "_lazy_integration_symbol", return_value=admit_ok)):
            self.assertIs(drt.prepare_draft_fused(bi, rn, NS(size=4), ba, suf, materialize=mat), suf)
        self.assertEqual((seq, s0.tolist(), s1.tolist()), (["materialize", "generic"], [10, 20, 0, 0], [11, 21, 0, 0]))

        s0, s1, suf, rn, ba, bi = _mk_fix()
        with patch.object(drt, "_prepare_draft_local", return_value=(None, None, False)), patch.object(drt, "_lazy_integration_symbol", return_value=admit_ok):
            self.assertIsNone(drt.prepare_draft_fused(bi, rn, NS(size=4), ba, suf))
        bi.hit.assert_called_once()

        host_buf = torch.full((8,), -1, dtype=torch.int32)
        src_i64 = torch.tensor([1, -1, 3, 4, 5, 6, 7, 8], dtype=torch.int64)
        self.assertTrue(drt._host_staged_tensor(src_i64, host_buf, 8, cache_loc=True) is src_i64 and host_buf.tolist() == [-1] * 8)

        u_bud = drt.Glm53FlashDraftSuffixSession(Mock(inputs=[torch.zeros(1)], outputs=None), 3, NS())
        u_bud._stage_fast_eager = Mock(return_value=True)
        caps = []
        with patch.object(drt, "capture_npu_graph", side_effect=lambda fn, tag="": (fn(), caps.append(Mock()) or caps[-1])[1]):
            for i in range(25):
                with patch.object(u_bud, "_stage_signature", return_value=(1, 16, 16, 100 + i, 512, (1, 2), ())):
                    u_bud._stage_fast(None)
                    u_bud._stage_fast(None)
            self.assertEqual((len(caps), len(u_bud._stage_graphs)), (16, 8))
            full_sig = (1, 16, 16, 16, 512, (1, 2), ())
            with patch.object(u_bud, "_stage_signature", return_value=full_sig):
                u_bud._stage_fast(None)
                u_bud._stage_fast(None)
        self.assertTrue(len(caps) == 17 and full_sig in u_bud._stage_graphs)

        # Dynamic i64 out_cache_loc pinned slot & O(1) fast replay + stream switch
        rows, steps = 2, 3
        tok_b, hid_b, carry_b = torch.tensor([[1], [2]], dtype=torch.int64), torch.zeros((rows, 4), dtype=torch.bfloat16), torch.zeros((rows, 4), dtype=torch.int32)
        seq_b, req_b, pos_b = torch.tensor([10, 12], dtype=torch.int32), torch.tensor([0, 1], dtype=torch.int64), torch.tensor([9, 11], dtype=torch.int64)
        host_i32 = torch.full((rows * steps,), -1, dtype=torch.int32)
        rt_tbl, q_len = torch.arange(16, dtype=torch.int32).view(2, 8), torch.ones((rows,), dtype=torch.int32)
        spool = NS(req_to_token=rt_tbl)
        bks = [NS(req_to_token_pool=spool, page_size=1, speculative_step_id=s, dsa_dcp_target=False,
                  dense_mla_dcp_target=False, use_quant_flash_attn=False, is_hybrid_swa=False) for s in range(steps - 1)]
        wk = NS(topk=1, speculative_num_steps=steps, speculative_num_draft_tokens=steps + 1, hot_token_id=None,
                index_share_for_mtp_iteration=True, seed_dsa_topk_from_draft_extend=True,
                draft_attn_backend=NS(attn_backends=bks), draft_runner=NS(token_to_kv_pool=object()),
                _topk1_parents_prealloc=torch.zeros((rows, 1)), _topk1_score_indices_prealloc=torch.zeros((rows, 1)))
        ai = NS(worker=wk, native_attention=NS(should_run_indexer=lambda _: False), _static_query_lengths={(rows, torch.device("cpu")): q_len},
                accepts=lambda _b, capture=False: True, _fast_linear_decode_context=lambda *_: (rt_tbl, 1, req_b, seq_b, (1, 2)))
        e32 = lambda *s: torch.empty(s, dtype=torch.int32)
        sess = NS(inputs=[torch.empty((rows,), dtype=torch.int64), torch.empty((rows, 4), dtype=torch.bfloat16),
                          e32(rows), e32(rows), e32(rows, 8), q_len, e32(rows), e32(rows, 8), q_len, e32(rows), e32(rows, 4)],
                  outputs=None, bound_inputs=frozenset(), input_aliases=(), verify_bound=lambda _i, _t: None)
        u_i64 = drt.Glm53FlashDraftSuffixSession(sess, steps, ai)
        u_i64.cache_guard, u_i64._stage_fast_eager = NS(verify=lambda _: None), Mock(return_value=True)
        bufs = NS(topk_index=tok_b, hidden_states=hid_b, dsa_seed_topk=carry_b, seq_lens=seq_b, req_pool_indices=req_b, positions=pos_b, out_cache_loc=host_i32)
        rn, bi, fg = NS(eagle_worker=wk, buffers=bufs, raw_bs=rows), NS(steps=steps), Mock()
        fnpu = NS(current_stream=lambda _: NS(npu_stream=777), is_current_stream_capturing=lambda: False)
        mk_b = lambda vals: NS(batch_size=rows, num_padding=0, out_cache_loc_is_physical=True, attn_cp_metadata=None,
                               forward_mode=NS(is_decode=lambda: True), positions=pos_b, seq_lens=seq_b, req_pool_indices=req_b,
                               req_pool_indices_cpu=[0, 1], out_cache_loc=torch.tensor(vals, dtype=torch.int64),
                               spec_info=NS(topk_index=tok_b, hidden_states=hid_b, dsa_topk_indices=carry_b))
        cap_m = Mock(side_effect=lambda fn, tag="": (fn(), fg)[1])
        with patch.object(drt, "npu_graph_ready", return_value=True), patch.object(drt, "capture_npu_graph", cap_m), patch.object(drt.torch, "npu", fnpu, create=True):
            self.assertEqual(drt._prepare_draft_local(bi, rn, mk_b([11, 12, 13, 14, 15, 16]), u_i64, indexer_checked=True)[0], u_i64)
            b2 = mk_b([21, 22, 23, 24, 25, 26])
            self.assertEqual(drt._prepare_draft_local(bi, rn, b2, u_i64, indexer_checked=True)[0], u_i64)
            self.assertFalse(u_i64.try_fast_stage_replay(rn, b2, live_rows=1))
            for owner, attr in ((bufs, "hidden_states"), (bufs, "positions"), (spool, "req_to_token")):
                orig = getattr(owner, attr)
                with patch.object(owner, attr, orig.view_as(orig)):
                    self.assertFalse(u_i64.try_fast_stage_replay(rn, b2, live_rows=rows))
            for vals in ([31, 32, 33, 34, 35, 36], [41, 42, 43, 44, 45, 46]):
                with patch.object(u_i64, "_stage_fast", side_effect=AssertionError("expected direct replay")):
                    self.assertEqual(drt._prepare_draft_local(bi, rn, mk_b(vals), u_i64, indexer_checked=True)[0], u_i64)
                self.assertEqual(u_i64._i64_slot_owner.tolist(), vals)
            fnpu.current_stream = lambda _: NS(npu_stream=888)
            for vals in ([61, 62, 63, 64, 65, 66], [71, 72, 73, 74, 75, 76], [81, 82, 83, 84, 85, 86]):
                self.assertEqual(drt._prepare_draft_local(bi, rn, mk_b(vals), u_i64, indexer_checked=True)[0], u_i64)
            self.assertEqual((u_i64._fast_stage_cache[1], u_i64._i64_slot_owner.tolist()), (888, [81, 82, 83, 84, 85, 86]))
        self.assertEqual((cap_m.call_count, fg.replay.call_count, host_i32.tolist()), (2, 3, [-1] * (rows * steps)))

        # 回归测试：Triton staging 不可用时，_stage_fast_eager 与 _stage_fast 无损回退 PyTorch 并已完成 padding 写槽清零（返回 True）。
        u_fb = drt.Glm53FlashDraftSuffixSession(sess, steps, ai)
        plan_fb = (
            rows, rows, torch.device("cpu"), rt_tbl, 2, req_b, seq_b, (1, 2),
            tok_b.reshape(-1), hid_b, torch.tensor([5, 6, 7, 8, 9, 10], dtype=torch.int64), carry_b, q_len, 1,
        )
        with patch.object(u_fb, "_try_triton_stage", return_value=False):
            self.assertIs(u_fb._stage_fast(plan_fb), True)
        self.assertEqual(sess.inputs[2].tolist(), [5, 0])
        self.assertEqual(sess.inputs[3].tolist(), [6, 0])
        self.assertEqual(sess.inputs[4].tolist(), [[0, 0, 1, 1, 2, 2, 3, 3], [0, 0, 0, 0, 0, 0, 0, 0]])
        self.assertEqual(sess.inputs[6].tolist(), [11, 1])
        self.assertEqual(sess.inputs[9].tolist(), [12, 1])


if __name__ == "__main__":
    unittest.main()
