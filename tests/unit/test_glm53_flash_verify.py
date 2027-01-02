"""Contract tests for GLM-5.3-Flash Target admission, KV/KPool/KDA bindings, guards, and replay."""

from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
import weakref
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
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
from sgl_npu_mega.models.glm53_flash import glm53_flash_session as sess
from sgl_npu_mega.models.glm53_flash import glm53_flash_target_graph as tgt
from tests.unit._fixtures import FakeAttrGuard, make_layout_guard, require_modules


class SparseMixOrderingTests(unittest.TestCase):
    @staticmethod
    def _branch(*, short):
        op = lambda name, inputs=(), count=1: NS(
            op_name=name, graph_inputs=list(inputs), outputs=[object() for _ in range(count)], control_predecessors=(), attrs={},
        )
        post, route, shared, topk = op("mhc_post_sinkhorn", count=2), op("moe_init_routing_sparse", count=4), op("QuantBatchMatmulV3"), op("MoeGatingTopK")
        mix = op("mx_grouped_mlp", [route.outputs[0], NS(_base=route.outputs[-1])])
        mix.attrs["sparse"] = 1
        fin = op("MoeFinalizeAllReduceMhcPostPre4SinkhornSmx", [
            object(), mix.outputs[0], shared.outputs[0], topk.outputs[0], route.outputs[2], object(), NS(_base=post.outputs[1]), post.outputs[0],
        ])
        return [*([topk, post] if short else [post, topk]), shared, route, op("unrelated"), mix, fin]

    def test_sparse_mix_ordering_preserves_edges_and_rejects_broken_branches(self):
        first, second = self._branch(short=False), self._branch(short=True)
        first[-2].control_predecessors, second[-1].control_predecessors = (1,), (6,)
        for _ in range(2):
            sess._order_sparse_mix(first + second)
            self.assertEqual((first[-2].control_predecessors, second[-2].control_predecessors, second[-1].control_predecessors), ((1, 2, 0), (9, 8), (6,)))
        for broken in ("unknown", "post", "late", "groups", "finalize"):
            valid, branch = self._branch(short=False), self._branch(short=True)
            if broken == "unknown":
                branch[2].op_name = "other"
            elif broken == "post":
                branch[-1].graph_inputs[6] = valid[0].outputs[1]
            elif broken == "late":
                branch.insert(-1, branch.pop(1))
            elif broken == "groups":
                branch[-2].graph_inputs[-1] = valid[3].outputs[-1]
            else:
                branch.pop()
            with self.assertRaises(RuntimeError):
                sess._order_sparse_mix(valid + branch)
            self.assertEqual(valid[-2].control_predecessors, ())
        dense = NS(op_name="mx_grouped_mlp", attrs={"sparse": 0}, control_predecessors=(1,), outputs=[])
        sess._order_sparse_mix([dense])
        self.assertEqual(dense.control_predecessors, (1,))


class TargetAdmissionAndGuardTests(unittest.TestCase):
    def test_stream_id_linear_metadata_replay_fast_guard_and_kda_mx_cache(self):
        dev, cur = NS(type="npu", index=2), [7]
        pub = NS(current_stream=Mock(return_value=NS(npu_stream=19)))
        raw = Mock(side_effect=lambda _i: cur[0])
        ext = NS(npu=pub, _C=NS(_npu_getCurrentRawStream=raw))
        with patch.dict("sys.modules", {"torch_npu": ext}), patch.object(torch, "npu", pub, create=True):
            self.assertEqual(sess.npu_stream_id(dev), 7)
            cur[0] = 13
            self.assertEqual(sess.npu_stream_id(dev), 13)
            del ext._C._npu_getCurrentRawStream
            self.assertEqual(sess.npu_stream_id(dev), 19)

        launches, orig_calls = [], []
        pool = NS(req_index_to_mamba_index_mapping=torch.tensor([0, 7, 12]))
        lin = NS(
            req_to_token_pool=pool, topk=1, enable_unified_memory=False, replayssm_write_pos_list=None,
            verify_scratch_rows_list=None, _fused_state_indices_ok=False, _state_ids=NS(write=None), _request_ids=NS(write=None),
            state_indices_list=[torch.zeros(1)], query_start_loc_list=[torch.zeros(2)],
            cached_cuda_graph_verify_query_start_loc=torch.tensor([0, 6]), mamba_track_indices_buf=torch.zeros(2),
            request_rows_list=[torch.zeros(1)], request_units_list=[torch.zeros(1)],
        )
        owner = NS(_owner_ready=lambda: True, runner=NS(attn_backend=NS(linear_attn_backend=lin)))
        backing = bytearray(8)
        req, track = torch.frombuffer(backing, dtype=torch.int64), torch.tensor([13])
        def load(fb):
            bs = fb.batch_size
            lin.state_indices_list[0][:bs].copy_(pool.req_index_to_mamba_index_mapping[fb.req_pool_indices])
            lin.mamba_track_indices_buf[:bs].copy_(fb.mamba_track_indices)
        def orig(fb, in_capture=False):
            orig_calls.append(fb)
            load(fb)
            lin.forward_metadata = NS(mamba_cache_indices=lin.state_indices_list[0][:fb.batch_size], mamba_track_indices=lin.mamba_track_indices_buf[:fb.batch_size])
        adapter = tgt._LinearMetadataReplay(owner, lin, orig, NS(_validate_mamba_replay_state_indices=False))
        with (patch.object(tgt, "make_tensor_layout_guard", side_effect=make_layout_guard),
              patch.object(tgt, "_is_host_capture_mode", return_value=False), patch.object(tgt, "npu_graph_ready", return_value=True),
              patch.object(tgt, "capture_npu_graph", side_effect=lambda fn, *, tag: (fn(), NS(replay=lambda rec=orig_calls[-1]: (launches.append(rec), load(rec))))[1]),
              patch.object(torch, "npu", NS(current_stream=lambda _: NS(npu_stream=7)), create=True)):
            for i in range(6):
                req.fill_(1 + i % 2)
                track.fill_(19 + i)
                fb = NS(batch_size=1, num_padding=0, req_pool_indices=req[:1], mamba_track_indices=track[:1])
                owner._pending = None if i == 4 else NS(pending=True, args=(fb,), bucket_bs=1, real_batch=1, width=6)
                if i == 3:
                    fb.req_pool_indices = torch.frombuffer(backing, dtype=torch.int64)
                lin.init_forward_metadata_out_graph(fb)
                self.assertEqual((lin.forward_metadata.mamba_cache_indices.item(), lin.forward_metadata.mamba_track_indices.item()), (7 if i % 2 == 0 else 12, 19 + i))
            self.assertEqual((len(orig_calls), len(launches)), (4, 2))
            req2, track2 = torch.tensor([1, 2], dtype=torch.int64), torch.tensor([31, 32])
            lin.state_indices_list[0] = torch.zeros(2)
            for _ in range(3):
                fb2 = NS(batch_size=2, num_padding=0, req_pool_indices=req2[:2], mamba_track_indices=track2[:2])
                owner._pending = NS(pending=True, args=(fb2,), bucket_bs=2, real_batch=2, width=4)
                lin.init_forward_metadata_out_graph(fb2)
            self.assertEqual(len(launches), 3)
            delattr(lin, "cached_cuda_graph_verify_query_start_loc")
            fb_d = NS(batch_size=1, num_padding=0, req_pool_indices=req[:1], mamba_track_indices=track[:1])
            owner._pending = NS(pending=True, args=(fb_d,), bucket_bs=1, real_batch=1, width=6)
            lin.init_forward_metadata_out_graph(fb_d)
            self.assertTrue(adapter.disabled and len(orig_calls) == 7)
        adapter.detach()
        adapter.detach()
        self.assertNotIn("init_forward_metadata_out_graph", vars(lin))

        # Verify fast guard & KDA MX cache sharing/release.
        b = tgt.VerifyGraphBindings.__new__(tgt.VerifyGraphBindings)
        b.batch_size, b.tokens, b.decode_mode, b._has_query_start_loc = 1, 6, False, True
        b.kda, b.kpool = NS(indices=torch.zeros(1)), object()
        slots = {n: NS(buffer=(t := torch.arange(6)), slice_for=lambda bs, k, t=t: t[:k]) for n in ("input_ids", "positions", "req_pool_indices", "seq_lens", "out_cache_loc")}
        b.runner = NS(buffer_registry=NS(has_slot=slots.__contains__, get_slot=slots.__getitem__))
        b.full = NS(forward_metadata=NS(block_tables=torch.zeros(1, 3), seq_lens=torch.zeros(1), actual_seq_lengths_q=torch.ones(1), kpool_write_plan=NS(num_draft_tokens=6, req=torch.ones(1))))
        original = NS(mamba_cache_indices=torch.zeros(1), query_start_loc=torch.arange(2))
        b.linear = NS(forward_metadata=original, verify_intermediate_state_indices=torch.arange(1))
        with (patch.object(tgt, "make_tensor_attr_guard", side_effect=FakeAttrGuard), patch.object(tgt, "make_tensor_layout_guard", side_effect=make_layout_guard),
              patch.object(tgt, "npu_graph_ready", return_value=True), patch.object(torch, "npu", NS(current_stream=lambda _: NS(npu_stream=7)), create=True)):
            saved = b._build_fast_replay_cache(7)
            current = b.linear.forward_metadata = NS(**vars(original))
            self.assertTrue(b._fast_cache_matches(saved))
            current.query_start_loc = original.query_start_loc.view_as(original.query_start_loc)
            self.assertTrue(b._fast_cache_matches(saved))
            current.query_start_loc = original.query_start_loc
            current.query_start_loc.resize_(3)
            self.assertFalse(b._fast_cache_matches(saved))
            current.query_start_loc.resize_(2)
            b.full.forward_metadata.kpool_write_plan.req = torch.zeros(1)
            self.assertFalse(b._fast_cache_matches(saved))

        from sgl_npu_mega.models.glm53_flash.glm53_flash_model import Glm53FlashKDA, Glm53FlashMegaModel
        attn = Glm53FlashKDA.__new__(Glm53FlashKDA)
        attn.layer_id, attn.fused_split_sizes, attn._kda_mx_cache = 0, (3072, 8, 128, 128), None
        w = Mock(spec=torch.Tensor, shape=(3336, 4096), device=NS(type="npu"))
        attn.fused_qkvbfg_weight = w
        model = Glm53FlashMegaModel.__new__(Glm53FlashMegaModel)
        model.layers = (NS(attention=attn, is_sparse_mlp=True), NS(attention=object(), is_sparse_mlp=True))
        def bind_kda(rows=48, *, batch=8, fp8=True):
            bd = tgt.VerifyGraphBindings.__new__(tgt.VerifyGraphBindings)
            bd.batch_size, bd.tokens, bd.fp8_verify_tp8, bd.borrowed = batch, rows, fp8, (w,)
            bd.prepare_kda_mx(model)
            return bd
        fake_pack = lambda _: (torch.empty(3344, 4096, device="meta", dtype=torch.float8_e4m3fn), torch.empty(3344, 64, 2, device="meta", dtype=torch.uint8), 3336)
        with patch("sgl_npu_mega.operators.ascendc.mx_ops.mx_linear_cube_available", return_value=True), \
             patch("sgl_npu_mega.operators.ascendc.mx_ops.pack_mx_linear_cube_weight", side_effect=fake_pack) as pk:
            for bd in (bind_kda(3, batch=1), bind_kda(6, batch=1, fp8=False), bind_kda(129, batch=16), bind_kda(68, batch=17)):
                self.assertFalse(bd.kda_mx)
            with patch.object(model.layers[0], "is_sparse_mlp", False):
                self.assertTrue(not bind_kda(6, batch=1).kda_mx and 0 in (bs4 := bind_kda(24, batch=4)).kda_mx)
            bs1, bs8 = bind_kda(6, batch=1), bind_kda(48, batch=8)
            self.assertTrue(bs1.kda_mx[0] is bs8.kda_mx[0] is bs4.kda_mx[0] and pk.call_count == 1)
            refs = [weakref.ref(t) for t in bs8.borrowed[1:]]
            model.clear_derived_caches()
            del bs1, bs4, bs8
            self.assertTrue(attn._kda_mx_cache is None and all(r() is None for r in refs))

    def test_scheduling_short_recapture_hadamard_padding_and_cleanup(self):
        with patch("bladert.graph.compile.scheduling.SCHEDULING_MODE", "dynamic"):
            errs, target = bridge.accept(None, None, draft=False, steps=5)
            self.assertTrue(target is None and "SCHEDULING_MODE=static" in errs[0])

        require_modules("sglang.srt.runtime_context", "sglang.srt.hardware_backend.npu.graph_runner.npu_cudagraph_backend")
        from sgl_npu_mega.integration.graph_backend import MegaGraphBackend, NPUCudaGraphBackend
        from sgl_npu_mega.integration.routing import TargetRoute

        batch = NS(batch_size=2, input_ids=torch.zeros(12))
        br = NS(decode_mode=False, stage_capture_batch=Mock(return_value=nullcontext(batch)))
        generic = NS(fp8_verify_tp8=True, kpool_read=NS(pool_size=4))
        backend = Mock(npu_binding=NS(steps=5, runtime=NS(mega_model=NS(tp_size=8, borrowed_tensors=()))))
        short_shapes = []
        with (patch.object(sess, "ctrl_admit", return_value=bool), patch.object(tgt, "VerifyGraphBindings") as bindings,
              patch.object(tgt, "_record_target_verify"), patch.object(tgt, "_agree_target_capture", return_value=True), patch.object(tgt, "run_static_tuning")):
            for val in ("0", "1"):
                with patch.dict(os.environ, SGLANG_NPU_MK_STAGE_PREWARM=val):
                    self.assertIsNotNone(tgt.capture_target_session(
                        br, backend, 2, batch, mode="target_verify", variant=TargetRoute.SHORT, runner=backend._decode_runner,
                        generic=(None, generic), short_shapes=tuple(short_shapes), borrow_kv=backend._borrow_capture_kv, synchronize=backend._device_module.synchronize,
                    ))
                short_shapes.append(2)
                self.assertEqual(bindings.return_value.prewarm_triton_refresh.call_count, int(val))

        # Hadamard, padding, KDA slots, short context, decode checkpoint, and session cleanup isolation.
        pool = Mock(full_attention_layer_id_mapping=[3])
        kv, idx_t, tail = torch.empty(1, 128, 1, 528, dtype=torch.float8_e4m3fn), torch.empty(1, 128, 1, 128, dtype=torch.float8_e4m3fn), torch.empty(1, 1, 128, dtype=torch.bfloat16)
        h = cache._sylvester_hadamard_128().clone()
        with patch.object(cache, "validate_kv", return_value=kv), patch.object(cache, "_kpool_buffers", lambda *_: (0, idx_t, tail, tail, torch.ones(idx_t.shape[:-1]), h)), \
             patch.object(torch, "allclose", wraps=torch.allclose) as chk:
            cache.validate_target_pool(pool, [3])
            cache.validate_target_pool(pool, [3])
            self.assertEqual(chk.call_count, 1)
            h.set_(torch.zeros_like(h))
            with self.assertRaisesRegex(ValueError, "Sylvester"):
                cache.validate_target_pool(pool, [3])

        for pad, bs, live, ok in ((0, 1, None, True), (2, 8, 6, True), (8, 8, None, False), (-1, 8, None, False), (True, 8, None, False)):
            self.assertIs(cache.valid_padding(pad, bs, *((live,) if live is not None else ())), ok)
        cache.validate_host_kda_slots([0, 1], [0, 1, 2, 3], batch_size=2, working_slots=4, scratch_slots=8)
        for bad_w, bad_s, bs in ((torch.empty(0, dtype=torch.int64), torch.tensor([5]), 1), ([1, 1], [0, 1], 2), ([0], [0, 1], 2)):
            with self.assertRaises(ValueError):
                cache.validate_host_kda_slots(bad_w, bad_s, batch_size=bs, working_slots=4, scratch_slots=8)

        br_t = bridge.Glm53FlashTargetBridge(model=object(), decode_mode=False, width=6, pool=NS(dsa_kv_cache_store_fp8=True))
        mode = NS(is_target_verify=lambda: True, is_decode=lambda: False)
        b_ok = NS(batch_size=2, num_padding=0, max_seq_len_override=None, max_seq_len_host=200, input_ids=torch.zeros(12, dtype=torch.int64),
                  out_cache_loc=torch.zeros(12, dtype=torch.int64), forward_mode=mode, actual_forward_mode=mode,
                  spec_info=NS(draft_token_num=6, spec_steps=5, topk=1, seq_lens_sum=300))
        padded = NS(**(vars(b_ok) | dict(num_padding=1, out_cache_loc=torch.zeros(6, dtype=torch.int64))))
        self.assertTrue(br_t.supports_batch_layout(b_ok, "target_verify", steps=5) and br_t.supports_batch_layout(padded, "target_verify", steps=5, capture=False)
                        and not br_t.supports_batch_layout(padded, "target_verify", steps=5, capture=True)
                        and br_t.can_use_short_context(b_ok, "target_verify", steps=5, seq_lens=[100, 200])
                        and not br_t.can_use_short_context(b_ok, "target_verify", steps=5, seq_lens=[100, 2042]))
        pad_s = NS(**(vars(b_ok) | dict(batch_size=4, num_padding=1, max_seq_len_host=0, input_ids=torch.zeros(24, dtype=torch.int64),
                                        spec_info=NS(draft_token_num=6, spec_steps=5, topk=1, seq_lens_sum=30))))
        self.assertTrue(br_t.can_use_short_context(pad_s, "target_verify", steps=5, seq_lens=[10, 10, 10, 9999])
                        and not bridge.Glm53FlashTargetBridge(model=Mock(), decode_mode=False, width=6, pool=NS(dsa_kv_cache_store_fp8=False)).can_use_short_context(pad_s, "target_verify", steps=5, capture=True))

        self.assertTrue(tgt._decode_may_track_checkpoint(NS(mamba_track_mask_cpu=[False, True], mamba_track_mask=object(), seq_lens_cpu=[10, 20])))
        self.assertFalse(tgt._decode_may_track_checkpoint(NS(mamba_track_mask_cpu=[False, False], mamba_track_mask=object(), seq_lens_cpu=[10, 20])))
        with patch.object(tgt, "_get_mamba_track_grid", return_value=lambda _: 512):
            self.assertTrue(tgt._decode_may_track_checkpoint(NS(mamba_track_mask_cpu=None, mamba_track_mask=object(), seq_lens_cpu=[512, 100])))
            self.assertFalse(tgt._decode_may_track_checkpoint(NS(mamba_track_mask_cpu=None, mamba_track_mask=object(), seq_lens_cpu=[511, 100])))

        # Cleanup isolation + verified ctrl group refcount + StaticSession address check.
        closed = []
        failing = tgt._TargetSession(NS(runtime=NS(close=Mock(side_effect=RuntimeError("boom")))), NS(close=lambda: closed.append("b")))
        with self.assertRaisesRegex(RuntimeError, "boom"):
            failing.close()
        self.assertEqual(closed, ["b"])

        order = []
        gb = object.__new__(MegaGraphBackend)
        gb._device_module, gb._short_sessions, gb._output_copies, gb._output_copy_shapes = NS(synchronize=Mock()), {}, {"k": ([], 0)}, {1: {"k"}}
        gb._sessions = {1: NS(runtime=NS(close=lambda: order.append("s1"))), 2: NS(runtime=NS(close=Mock(side_effect=RuntimeError("s2")))), 3: NS(runtime=NS(close=lambda: order.append("s3")))}
        gb._step_sessions = {4: NS(runtime=NS(close=lambda: order.append("st4")))}
        gb.npu_binding = NS(bridge=type("B", (), {"on_cleanup": staticmethod(lambda _: (_ for _ in ()).throw(RuntimeError("hook")))})())
        with patch.object(NPUCudaGraphBackend, "cleanup", side_effect=lambda: order.append("parent")), self.assertRaisesRegex(RuntimeError, "Graph cleanup failed"):
            gb.cleanup()
        self.assertEqual((order, set(gb._sessions), bool(gb._output_copies)), (["s1", "s3", "st4", "parent"], {2}, False))

        sess._VERIFIED_CTRL_GROUP = ("gloo", 8)
        sess._VERIFIED_CTRL_OWNERS.clear()
        sess._VERIFIED_CTRL_OWNERS.update({"Verify", "Draft"})
        sess.clear_verified_tp_control_group("Verify")
        self.assertEqual(sess.verified_tp_control_group(), ("gloo", 8))
        sess.clear_verified_tp_control_group("Draft")
        self.assertIsNone(sess.verified_tp_control_group())

        t_in = torch.zeros(2, 4)
        s = sess.StaticSession(inputs=(t_in,), outputs=(t_in,), runtime=NS(run=Mock(), close=Mock()), bound_inputs=frozenset({0}))
        self.assertTrue(s.accepts(t_in) and not s.accepts(torch.zeros(3, 4)))
        with self.assertRaises(AddressChangedError):
            s.accepts(torch.zeros(2, 4))

    def test_kpool_bindings_cache_guard_and_routing_tuning_contracts(self):
        from sgl_npu_mega.integration import binding as bmod, graph_backend as gb, routing

        out = cache.masked_write(torch.zeros(8, 4), torch.tensor([1, 3, 1]), torch.tensor([True, False, True]), torch.tensor([[1.0] * 4, [2.0] * 4, [5.0] * 4]))
        out0 = cache.masked_write(torch.zeros(8, 4), torch.tensor([0]), torch.tensor([True]), torch.ones(1, 4), protect_zero=True)
        self.assertTrue(torch.equal(out[1], torch.full((4,), 5.0)) and torch.equal(out[3], torch.zeros(4)) and torch.equal(out0[0], torch.zeros(4)))

        state = cache.prepare_glm53_flash_kpool_read(torch.tensor([5, 11]), torch.tensor([1, 2]), torch.tensor([0, 3]), torch.tensor([0, 1]),
                                                     torch.tensor([[0, 1], [2, 3]], dtype=torch.int32), torch.arange(2), torch.arange(8)[None, :], topk=4, pool_size=4)
        self.assertTrue(tuple(state.keep_history.shape) == (2, 8) and int(state.lengths[:-1].min().item()) >= 1)

        dec = cache.KPoolDecodeBinding(torch.tensor([[8, 0], [12, 0]], dtype=torch.int32), torch.tensor([0, 1], dtype=torch.int32),
                                       torch.zeros(2, dtype=torch.int32), torch.ones(2, dtype=torch.int32), torch.tensor([512, 1024], dtype=torch.int32),
                                       batch=2, pool_size=4, request_slots=4, tail_size=8, cache_pages=8)
        dec.bind_capture_cache_rows()
        self.assertEqual(dec.vectorized_buffers.cache_rows.tolist(), [256, 384])

        plan = NS(num_draft_tokens=6, req=torch.tensor([0, 1]), write_start=torch.tensor([2, 0]),
                  tail_logical_start=torch.tensor([0, 0]), write_loc=torch.tensor([[1, 2], [3, 4]]), effective_n_per_batch=torch.tensor([6, 6]))
        ver = cache.KPoolVerifyBinding(plan, torch.tensor([1] * 6 + [0] * 6), batch=2, width=6, pool_size=4, request_slots=4, cache_slots=16)
        ver.bind_capture_cache_rows()
        self.assertEqual((len(ver.triton_args()), ver.vectorized_buffers.cache_rows.tolist()), (5, [1, 2, 3, 4]))

        # TargetCacheGuard tail replacement / in-place transpose / flags
        pool_f = NS()
        self.assertTrue(cache.host_dsa_flags_compatible(pool_f))
        for flag in cache.UNSUPPORTED_DSA_HOST_FLAGS:
            with patch.object(pool_f, flag, True, create=True):
                self.assertFalse(cache.host_dsa_flags_compatible(pool_f))

        checked = []
        kv_pool = NS(
            k_buffer=torch.empty(2, 1, 8, 1, 4), index_k_buffer=torch.empty(2, 1, 8, 1, 2),
            _compress_tail_k=[torch.empty(2, 3) for _ in range(2)], _compress_tail_score=[torch.empty(2, 3) for _ in range(2)],
            _kv_local_offset=lambda i: i, layer_transfer_counter=None, kpool_use_compress=True, physical_page_size=8,
            start_layer=0, dtype=torch.float32, store_dtype=torch.float32,
            full_attention_layer_id_mapping={0: 0, 1: 1}, indexer_layer_id_to_slot={0: 0, 1: 1},
        )
        kv_pool.get_kv_buffer, kv_pool.get_index_k_buffer = (lambda i: (kv_pool.k_buffer[i], None)), (lambda i: kv_pool.index_k_buffer[i])
        kv_pool.get_compress_tail_buffers = lambda i: (kv_pool._compress_tail_k[i], kv_pool._compress_tail_score[i])
        routes = {i: NS(view=kv_pool, view_layer_id=i) for i in (0, 1)}
        kv_pool.layer_router = NS(_layers=routes, read=routes.__getitem__)
        full, linear = NS(token_to_kv_pool=kv_pool), NS(req_to_token_pool=NS(mamba_map={}))
        host = NS(full_attn_backend=full, linear_attn_backend=linear)
        with patch.object(cache, "make_tensor_layout_guard", lambda ts: make_layout_guard(ts, on_check=checked.append)):
            target = cache.TargetCacheGuard(full, linear, decode=False)
        target.verify(host)
        for tail in (kv_pool._compress_tail_k, kv_pool._compress_tail_score):
            orig = tail[1]
            for repl in (orig.clone(), orig.t()):
                tail[1] = repl
                with self.assertRaises(AddressChangedError):
                    target.verify(host)
            tail[1] = orig
            orig.transpose_(0, 1)
            with self.assertRaises(AddressChangedError):
                target.verify(host)
            orig.transpose_(0, 1)

        # Routing + publish_verify_output + borrow_kv + static tuning TP agreement.
        with self.assertRaisesRegex(RuntimeError, "bad slot"):
            routing.admit_replay("replicated", False, RuntimeError("bad slot"), fatal=True)
        with patch.object(routing, "_minimum_tp_vote", return_value=int(routing.ReplayStatus.FATAL)), self.assertRaises(AddressChangedError):
            routing.admit_replay("always", True, None, fatal=True)
        with patch.object(routing, "_minimum_tp_vote", return_value=int(routing.ReplayStatus.READY)):
            self.assertTrue(routing.admit_replay("always", True, None))

        @dataclass
        class _FakeLogits:
            next_token_logits: object
            hidden_states: object = None
            next_token_logits_layout: object = None
            extra_flag: int = 7

        logits, hidden = torch.arange(16, dtype=torch.bfloat16).reshape(2, 8), torch.ones(2, 4, dtype=torch.bfloat16)
        raw = _FakeLogits(logits, hidden, extra_flag=99)
        copied = []
        pub = tgt.publish_verify_output(raw, copy_output=lambda k, t, dtype=None: (copied.append(k), t.clone())[1], shape_key=NS(size=2))
        self.assertTrue(pub is not raw and len(copied) == 2 and pub.extra_flag == 99 and tgt.publish_verify_output(raw) is raw)

        free_m = Mock()
        be = object.__new__(gb.MegaGraphBackend)
        be._decode_runner = NS(model_runner=NS(token_to_kv_pool_allocator=NS(page_size=4, alloc=lambda n: torch.arange(n, dtype=torch.int64), free=free_m)))
        be._device_module = NS(synchronize=Mock(side_effect=RuntimeError("sync failed")))
        with patch.object(gb, "all_admit", return_value=True), self.assertRaisesRegex(RuntimeError, "sync failed"):
            with be._borrow_capture_kv(1, 4):
                pass
        free_m.assert_not_called()

        events = []
        @contextmanager
        def _stage(res=True):
            events.append("enter")
            try:
                yield res
            finally:
                events.append("exit")
        rt = NS(_static_scheduling=True, warmup_static=lambda: events.append("ws"), run=lambda: events.append("run"))
        for wc, en, sr, exp in ((0, True, True, ["enter", "ws", "exit", "hook"]), (0, True, False, ["enter", "exit"]), (2, False, True, ["enter", "ws", "run", "run", "exit", "hook"])):
            events.clear()
            with patch.object(sess, "_resolve_tp_ctrl", return_value=(None, 1, True)), patch.object(sess, "session_warmup_count", return_value=wc):
                self.assertFalse(sess.run_static_tuning((4,), rt, enabled=en, post_warmup_hook=lambda: events.append("hook"), admit=bool, stage=lambda r=sr: _stage(r)))
            self.assertEqual(events, exp)
        rt_tp = NS(_static_scheduling=True, run_with_static_tuning=Mock(), run=Mock(), nodes=(1, 2))
        with patch.object(sess, "_resolve_tp_ctrl", return_value=(object(), 8, True)), patch.object(sess, "session_warmup_count", return_value=1), \
             patch("torch.distributed.is_initialized", return_value=True), patch("torch.distributed.get_world_size", return_value=8), \
             patch.object(sess, "_tp_hashes_match", return_value=False), self.assertRaisesRegex(RuntimeError, "mismatch across TP ranks"):
            sess.run_static_tuning((4,), rt_tp, enabled=True, admit=bool)
        rt_tp.run.assert_not_called()

    @contextmanager
    def _verify_collectives(self, cores=64, rows=4):
        dev_group, cpu_group = object(), object()
        tp = NS(world_size=8, device_group=dev_group, cpu_group=cpu_group)
        parallel = NS(tp_group=tp, attn_tp_group=tp)
        head = NS(tp_size=8, num_embeddings_per_partition=1024, weight=NS(shape=(1024, 4096), dtype=torch.bfloat16))
        model = NS(lm_head=head, logits_processor=NS(use_fp32_lm_head=False))
        with tempfile.TemporaryDirectory() as tmp:
            art = Path(tmp) / "oneshot.bin"
            art.write_bytes(b"ok")
            kernel = NS(entry="oneshot_mhc", artifact=art, blocks=min(cores, 64), sync_all=False, fixed_vector_lanes=False, outputs=())
            row_align_mock = Mock(return_value=None)
            provider = NS(
                prepare_all_reduce=Mock(return_value=kernel),
                prepare_all_gather=Mock(return_value=kernel),
                p2p_channel=Mock(return_value=("oneshot", kernel.blocks)),
                prepare_mhc_row_align=row_align_mock,
            )
            fake_provider_mod = NS(
                NativeCollectives=NS(
                    supports_group=Mock(return_value=True),
                    p2p_channel=Mock(return_value=("oneshot", 64)),
                    create=Mock(return_value=provider),
                ),
                current_p2p_policy=Mock(return_value=(None, 0, False)),
                bind_control_group=lambda *_a, **_kw: nullcontext(),
            )
            fake_moe_utils = NS(post_experts_sum_is_one_all_reduce=lambda: True, post_experts_reduction_group=lambda: tp)
            fake_rt_ctx = NS(get_parallel=lambda: parallel)
            fake_ids = NS(
                numel=lambda: rows,
                device=NS(type="npu", index=0),
                new_empty=lambda shape, dtype=None: torch.empty(shape, dtype=dtype),
            )

            with patch.dict("sys.modules", {
                "sgl_npu_mega.operators.collectives.provider": fake_provider_mod,
                "sglang.srt.runtime_context": fake_rt_ctx,
                "sglang.srt.layers.moe.utils": fake_moe_utils,
            }), \
                 patch("sgl_npu_mega.operators._device._vector_core_count", return_value=cores), \
                 patch("torch.distributed.is_initialized", return_value=True), \
                 patch("torch.distributed.get_world_size", return_value=8), \
                 patch("torch.distributed.get_backend", return_value="gloo"), \
                 patch("torch.distributed.get_process_group_ranks", return_value=list(range(8))), \
                 patch("sgl_npu_mega.integration.routing.all_admit", side_effect=lambda ok: bool(ok)), \
                 patch.object(sess, "_tp_hashes_match", return_value=True):
                try:
                    yield model, fake_ids, provider, art
                finally:
                    sess.clear_verified_tp_control_group()

    def test_collective_build_declines_but_device_failures_are_fatal(self):
        from sgl_npu_mega.operators.collectives import build

        with self._verify_collectives() as (model, ids, provider, art):
            def compile_sdk(*args, **kwargs):
                with (art.with_name("build.log").open("w") as log,
                      patch.object(subprocess, "run", side_effect=subprocess.CalledProcessError(2, ["ccec"]))):
                    log.write("missing header")
                    build._run_sdk_command(["ccec"], log=log, work=art.parent, cache=art.parent, env={})

            provider.prepare_all_reduce.side_effect = compile_sdk
            self.assertFalse(sess.prepare_verify_collectives(model, ids))
            for message in ("OOM", "aclrt launch failed", "device-side assert"):
                provider.prepare_all_reduce.side_effect = RuntimeError(message)
                with self.subTest(message=message), self.assertRaisesRegex(RuntimeError, "failed on a TP rank"):
                    sess.prepare_verify_collectives(model, ids)

    def test_verify_row_align_follows_prewarmed_channel(self):
        from sgl_npu_mega.integration.routing import TargetRoute
        from sgl_npu_mega.models.glm53_flash import glm53_flash_model as model_mod
        from sgl_npu_mega.operators import collectives
        from sgl_npu_mega.operators.ascendc import mhc_pre_sinkhorn

        for cores in (64, 54, 72):
            with self.subTest(cores=cores), self._verify_collectives(cores, 6) as (model, ids, provider, art):
                provider.prepare_mhc_row_align.return_value = (art, "row")
                batch = NS(batch_size=1, input_ids=ids)
                br = NS(decode_mode=False, stage_capture_batch=Mock(return_value=nullcontext(batch)))
                runner = NS(model_runner=NS(model=model))
                mega = Mock(tp_size=8, decode_mode=False, tp_group_name="tp")
                backend = NS(npu_binding=NS(steps=5, runtime=NS(mega_model=mega)))
                bindings = Mock(batch_size=1, decode_mode=False, kda_mx={})
                with (patch.object(bridge, "flash_p2p_policy", nullcontext),
                      patch.object(sess, "ctrl_admit", return_value=bool),
                      patch.object(tgt, "VerifyGraphBindings", return_value=bindings),
                      patch.object(tgt, "_record_target_verify"),
                      patch.object(tgt, "_agree_target_capture", return_value=True),
                      patch.object(tgt, "run_static_tuning"),
                      patch.object(tgt, "_dist_rank", return_value=0),
                      patch.object(mhc_pre_sinkhorn, "mhc_pre_fused_available", return_value=True)):
                    self.assertTrue(tgt.prepare_target_capture(br, backend, 1, batch, mode="target_verify", route=None, runner=runner))
                    self.assertIs(sess.verified_row_align_ready(), cores == 64)
                    entry = tgt.capture_target_session(
                        br, backend, 1, batch, mode="target_verify", variant=TargetRoute.GENERIC,
                        runner=runner, borrow_kv=Mock(),
                    )
                self.assertIsNotNone(entry)
                self.assertIs(bindings.agreed_row_align, cores == 64)
                self.assertIs(bindings.agreed_pre4, cores == 64)
                hidden = NS(device=ids.device, ndim=2, shape=(6, 4096), dtype=torch.bfloat16)
                mega._embed.return_value = hidden
                layer = Mock(layer_id=0, is_sparse_mlp=False, uses_mla_mx=False)
                layer.mhc._dense_rms_mx_enabled = False
                mega.layers = [layer]
                layer.mhc.attn_pre.return_value = (hidden, None, None)
                layer.mhc.attn_post_to_ffn_pre.return_value = (hidden, None, None, None, None)
                layer.attention.forward.return_value = layer.mlp.forward.return_value = hidden
                with (patch("bladert.graph.capture.layer_scope", nullcontext),
                      patch("sgl_npu_mega.operators._device.capture_releases_intermediate", return_value=False),
                      patch.object(model_mod, "Glm53FlashMhc"), patch.object(model_mod, "_rms_norm"),
                      patch.object(collectives, "try_record_all_reduce_mhc_post") as record):
                    model_mod.Glm53FlashMegaModel.forward(mega, bindings, Mock())
                self.assertGreaterEqual(len(record.call_args_list), 2)
                self.assertTrue(all(c.kwargs["row_align"] is (cores == 64) for c in record.call_args_list))
                expected = "oneshot_row" if cores == 64 else "p2p_mhc_post"
                self.assertEqual([op[0] for op in bindings._recorded_comm_ops[-2:]], [expected] * 2)

    def test_collectives_decode_mla_guards_tail_routing_vocab_ag_and_dsa_ticket(self):
        from bladert.graph.capture import UnsupportedNativeCapture
        from sgl_npu_mega.integration.routing import TargetRoute
        from sgl_npu_mega.models.glm53_flash import glm53_flash_model as fmod, glm53_flash_moe as fmoe

        tp = NS(world_size=8, device_group=object(), cpu_group=object())
        head = NS(tp_size=8, num_embeddings_per_partition=1024, weight=NS(shape=(1024, 4096), dtype=torch.bfloat16))
        model = NS(lm_head=head, logits_processor=NS(use_fp32_lm_head=False))
        with tempfile.TemporaryDirectory() as tmp:
            art = Path(tmp) / "oneshot.bin"
            art.write_bytes(b"ok")
            k = NS(entry="oneshot_mhc", artifact=art, blocks=64, sync_all=False, fixed_vector_lanes=False, outputs=())
            row_m = Mock(return_value=None)
            prov = NS(prepare_all_reduce=Mock(return_value=k), prepare_all_gather=Mock(return_value=k), p2p_channel=Mock(return_value=("oneshot", 64)), prepare_mhc_row_align=row_m)
            fp = NS(NativeCollectives=NS(supports_group=Mock(return_value=True), p2p_channel=Mock(return_value=("oneshot", 64)), create=Mock(return_value=prov)),
                    current_p2p_policy=Mock(return_value=(None, 0, False)), bind_control_group=lambda *a, **kw: nullcontext())
            fids = NS(numel=lambda: 4, device=NS(type="npu", index=0), new_empty=lambda sh, dtype=None: torch.empty(sh, dtype=dtype))
            with patch.dict("sys.modules", {"sgl_npu_mega.operators.collectives.provider": fp,
                                            "sglang.srt.runtime_context": NS(get_parallel=lambda: NS(tp_group=tp, attn_tp_group=tp)),
                                            "sglang.srt.layers.moe.utils": NS(post_experts_sum_is_one_all_reduce=lambda: True, post_experts_reduction_group=lambda: tp)}), \
                 patch("sgl_npu_mega.operators._device._vector_core_count", return_value=64), \
                 patch("torch.distributed.is_initialized", return_value=True), patch("torch.distributed.get_world_size", return_value=8), \
                 patch("torch.distributed.get_backend", return_value="gloo"), patch("torch.distributed.get_process_group_ranks", return_value=list(range(8))), \
                 patch("sgl_npu_mega.integration.routing.all_admit", side_effect=bool), patch.object(sess, "_tp_hashes_match", return_value=True):
                self.assertTrue(sess.prepare_verify_collectives(model, fids, include_gather=False, decode_mode=True))
                row_m.assert_not_called()
                self.assertFalse(sess.prepare_verify_collectives(model, fids, include_gather=False, decode_mode=False))
                row_m.assert_called_once()

                # 回归测试：本卡 prewarm_p2p_vocab_allgather_fp32 成功但其他 rank 投票否决时，本卡必须一致补预热 vocab_gather。
                ag_m = Mock(return_value=k)
                reject_countdown = [0]
                def _vg_ok(*_a, **_kw):
                    # 第 1 次 all_admit 为 phase("vocab_ag_prewarm") 退出时的 fatal 同步，第 2 次才是 vocab_ag_ready 投票。
                    reject_countdown[0] = 2
                    return (art, "vocab_ag_fp32")
                prov_vg = NS(
                    prepare_all_reduce=Mock(return_value=k), prepare_all_gather=ag_m,
                    p2p_channel=Mock(return_value=("oneshot", 64)),
                    prepare_mhc_row_align=Mock(return_value=(art, "oneshot_row")),
                    prewarm_p2p_vocab_allgather_fp32=Mock(side_effect=_vg_ok),
                )
                fp.NativeCollectives.create.return_value = prov_vg
                def _reject_vocab_ag(ok: bool) -> bool:
                    if reject_countdown[0] > 0:
                        reject_countdown[0] -= 1
                        if reject_countdown[0] == 0:
                            return False
                    return bool(ok)
                with patch("sgl_npu_mega.integration.routing.all_admit", side_effect=_reject_vocab_ag):
                    self.assertTrue(sess.prepare_verify_collectives(model, fids, include_gather=False, decode_mode=False))
                ag_m.assert_called_once()
                self.assertFalse(sess.verified_p2p_vocab_ag_ready())

                # 回归测试（P1-3）：单卡 vocab_sample 分配 OOM 必须走 vocab_ag_sample 阶段同步报错，不得让其他 rank 进入 IPC 预热。
                vg_skip = Mock()
                prov_oom = NS(
                    prepare_all_reduce=Mock(return_value=k), prepare_all_gather=Mock(return_value=k),
                    p2p_channel=Mock(return_value=("oneshot", 64)),
                    prepare_mhc_row_align=Mock(return_value=(art, "oneshot_row")),
                    prewarm_p2p_vocab_allgather_fp32=vg_skip,
                )
                fp.NativeCollectives.create.return_value = prov_oom
                oom_calls = [0]
                def _new_empty_oom(sh, dtype=None):
                    oom_calls[0] += 1
                    # 第 1 次为 reduce_sample，第 2 次为 vocab_sample
                    if oom_calls[0] == 2:
                        raise RuntimeError("NPU out of memory")
                    return torch.empty(sh, dtype=dtype)
                fids_oom = NS(numel=lambda: 4, device=NS(type="npu", index=0), new_empty=_new_empty_oom)
                with self.assertRaisesRegex(RuntimeError, "vocab_ag_sample failed on a TP rank"):
                    sess.prepare_verify_collectives(model, fids_oom, include_gather=False, decode_mode=False)
                vg_skip.assert_not_called()

        # 回归测试：pyproject.toml 必须包含 collectives 依赖的 src/common/mhc_reduce.h。
        pyproject_text = (Path(__file__).resolve().parents[2] / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn("src/common/mhc_reduce.h", pyproject_text)

        # BF16 MLA dsa_kv_mask guard, KDA/RMSNorm geometry guards, and stage_target_capture sync error guard.
        attn = object.__new__(fmod.Glm53FlashMLA)
        attn.layer_id, attn.ape, attn.ape_rows = 0, None, 0
        attn.mla_projections = NS(prepare=lambda h, **_: (h, h, torch.zeros(2, 1, 512, dtype=torch.bfloat16)))
        attn._project_key_gate, attn._normalize_key = (lambda *_: (torch.zeros(2, 128), torch.zeros(2, 128))), (lambda k: k)
        idx_v = NS(get_index_k_buffer=lambda _: torch.zeros(8, 128, dtype=torch.bfloat16), get_compress_tail_buffers=lambda _: (torch.zeros(1, 128), torch.zeros(1, 128)))
        pool = NS(get_kv_buffer=lambda _: (torch.zeros(8, 1, 512, dtype=torch.bfloat16), None), layer_router=NS(read=lambda _: NS(view=idx_v, view_layer_id=0)))
        with patch.object(fmod, "apply_glm53_flash_kpool_write", return_value=torch.zeros(8, 128)), self.assertRaisesRegex(UnsupportedNativeCapture, "dsa_kv_mask"):
            attn.forward(object(), torch.zeros(2, 16, dtype=torch.bfloat16),
                         NS(tokens=2, decode_mode=False, full=NS(token_to_kv_pool=pool), _output_slots=lambda: torch.zeros(2, dtype=torch.int64),
                            dsa_kv_mask=None, short_indices=torch.zeros(2, 4, dtype=torch.int32), kpool=object()), lambda x: x)
        with self.assertRaisesRegex(ValueError, "lower_bound"):
            fmod.Glm53FlashKDA.validate_geometry(NS(attn=NS(num_v_heads=16, head_v_dim=128, head_q_dim=128, head_k_dim=128, num_q_heads=16, num_k_heads=16, bias=None, lower_bound=-4.0, conv_weights=torch.zeros(3 * 16 * 128, 4)),
                                                    o_norm=NS(weight=torch.zeros(128), bias=None, activation="sigmoid", eps=1e-5)), 0)
        with self.assertRaisesRegex(ValueError, "RMSNorm"):
            bridge._validate_rmsnorm(NS(weight=torch.zeros(4096, dtype=torch.float32), variance_epsilon=1e-5), 4096, "norm")

        freed, saved_t, new_v = [], torch.tensor([7, 8], dtype=torch.int32), torch.tensor([1, 2], dtype=torch.int32)
        runner = NS(attn_backend=NS(full_attn_backend=NS(forward_metadata=object()),
                                    linear_attn_backend=NS(forward_metadata=object(), req_to_token_pool=NS(mamba_pool=NS(clear_slots=Mock()), mamba_allocator=NS(alloc=lambda n: torch.arange(n, dtype=torch.int64), free=freed.append)))))
        with patch.object(sess, "borrow_capture_rows", lambda *a, **kw: nullcontext([0])), patch.object(tgt, "_target_capture_inputs", return_value=[(saved_t, new_v)]), \
             self.assertRaisesRegex(RuntimeError, "sync boom"):
            with tgt.stage_target_capture(runner, NS(batch_size=1, input_ids=torch.zeros(2, dtype=torch.int64)), decode_mode=False,
                                          borrow_kv=lambda *a, **kw: nullcontext(torch.zeros((1, 8), dtype=torch.int64)), synchronize=Mock(side_effect=RuntimeError("sync boom")), admit=bool):
                self.assertEqual(saved_t.tolist(), [1, 2])
        self.assertEqual((saved_t.tolist(), freed), ([7, 8], []))

        # DeferredMoeFinalize + Verify tail routing + P2P vocab AG + DSA ticket discard.
        hidden = Mock(spec=torch.Tensor, ndim=2, shape=(6, 4096), dtype=torch.bfloat16, device=NS(type="npu", index=0))
        res_4, h_res, h_post, w3 = Mock(spec=torch.Tensor), Mock(), Mock(), (Mock(), Mock(), Mock())
        res_4.view.return_value = res_4
        s0_t, s1_t = Mock(view=Mock(return_value="s0")), Mock(view=Mock(return_value="s1"))
        defer_p = fmoe.DeferredMoeFinalize(Mock(), hidden, Mock(), Mock(), Mock())
        def _mk_layer(lid, *, sparse, mla_mx=False):
            mhc = NS(attn_weights=w3, ffn_weights=w3, in_norm_weight=Mock(), in_norm_eps=1e-5, in_norm_bias=None,
                     post_norm_weight=Mock(), post_norm_eps=1e-5, post_norm_bias=None, norm_eps=1e-5, hc_eps=1e-6,
                     _dense_rms_mx_enabled=not sparse, attn_pre=Mock(return_value=(hidden, h_res, h_post)),
                     attn_pre_mx=Mock(return_value=(hidden, h_res, h_post, ("q", "s"))),
                     attn_post_to_ffn_pre=Mock(return_value=(hidden, res_4, h_res, h_post, None)), apply_post=Mock(return_value=res_4))
            mlp = NS(local_moe=NS(supports_shared_mx=sparse), forward=Mock(side_effect=lambda *a, **kw: defer_p if (sparse and kw.get("defer_finalize")) else hidden))
            return NS(layer_id=lid, is_sparse_mlp=sparse, uses_mla_mx=mla_mx, mhc=mhc, attention=NS(forward=Mock(return_value=hidden)), mlp=mlp)
        def _run_m(*, decode_mode, tail_ok=True, moe_ok=True):
            m = object.__new__(fmod.Glm53FlashMegaModel)
            m.layers = (_mk_layer(0, sparse=False), _mk_layer(1, sparse=True), _mk_layer(2, sparse=True, mla_mx=True), _mk_layer(3, sparse=True))
            m.tp_size, m.tp_group_name, m.tp_sum, m.decode_mode = 8, "tp8", (lambda v: v), decode_mode
            m.final_norm_weight = m.final_norm_eps = m.final_norm_bias = None
            m._embed, m._lm_head = Mock(return_value=hidden), Mock(return_value="logits")
            def _rec(_cap, _src, _res, _hr, _hp, _grp, *, row_align=False, next_phi=None, moe_finalize=None, sinkhorn_tail=None):
                if (moe_finalize is not None and not moe_ok) or (sinkhorn_tail is not None and not tail_ok):
                    return None
                if sinkhorn_tail is not None:
                    tm = sinkhorn_tail[0]
                    return (res_4, "n") if tm == "rms" else ((res_4, "n", "q0", s0_t) if tm == "smx" else (res_4, "n", "q0", s0_t, "q1", s1_t))
                return (res_4, Mock()) if next_phi is not None else res_4
            bds = NS(batch_size=1, agreed_pre4=not decode_mode, _recorded_comm_ops=[], _runner_slot=lambda _: hidden)
            with patch.dict("sys.modules", {"sgl_npu_mega.operators.ascendc": NS(), "sgl_npu_mega.operators.ascendc.mhc_pre_sinkhorn": NS(mhc_pre_fused_available=lambda *a, **kw: True)}), \
                 patch("bladert.graph.capture.layer_scope", lambda _: nullcontext()), patch.object(fmod.Glm53FlashMhc, "expand_streams", return_value=res_4), \
                 patch.object(fmod.Glm53FlashMhc, "contract_streams", return_value=hidden), patch.object(fmod, "_rms_norm", return_value=hidden), \
                 patch("sgl_npu_mega.operators._device.capture_releases_intermediate", return_value=True), \
                 patch("sgl_npu_mega.operators.collectives.try_record_all_reduce_mhc_post", side_effect=_rec), \
                 patch("sgl_npu_mega.models.glm53_flash.glm53_flash_ops.sparse_groups_enabled", return_value=False):
                self.assertEqual(m.forward(bds, object()), "logits")
            return [c[0] for c in bds._recorded_comm_ops if c[0] != "release_mid"]

        tags_ok = _run_m(decode_mode=False)
        self.assertEqual(tags_ok, ["oneshot_row_pre4_smx", "oneshot_row_pre4_rms", "oneshot_row_pre4_dmx", "oneshot_row_pre4_moe_smx",
                                   "oneshot_row_pre4_dmx", "oneshot_row_pre4_moe_rms", "oneshot_row_pre4_dmx", "oneshot_row_moe"])
        self.assertEqual(_run_m(decode_mode=False, tail_ok=False, moe_ok=False), ["oneshot_row"] * 8)

        b_ref = tgt.VerifyGraphBindings.__new__(tgt.VerifyGraphBindings)
        healthy_dsa = object()
        b_ref._pending_dsa_ticket, b_ref._refresh_graph_disabled = None, False
        b_ref._dsa_refresh_graph, b_ref._dsa_refresh_sig, b_ref._refresh_eager = healthy_dsa, ("dsa_sig",), Mock()
        b_ref.refresh(())
        self.assertIs(b_ref._dsa_refresh_graph, healthy_dsa)
        b_ref._refresh_eager.assert_called_once()

        lm_m = object.__new__(fmod.Glm53FlashMegaModel)
        lm_m.tp_size, lm_m.tp_group_name, lm_m.decode_mode, lm_m.valid_vocab_size = 8, "tp8", False, 32
        lm_m.lm_head_weight = torch.ones(4, 4, dtype=torch.bfloat16)
        h6, p2p_out = torch.zeros(6, 4, dtype=torch.bfloat16), torch.zeros(6, 32, dtype=torch.float32)
        b_p2p = NS(tokens=6, decode_mode=False, agreed_p2p_vocab_ag=True, _recorded_comm_ops=[])
        with patch("sgl_npu_mega.operators.collectives.try_record_p2p_vocab_allgather_fp32", return_value=p2p_out):
            self.assertIs(lm_m._lm_head(object(), b_p2p, h6).next_token_logits, p2p_out)
        b_no = NS(tokens=6, decode_mode=False, agreed_p2p_vocab_ag=False, _recorded_comm_ops=[])
        with patch.object(tgt, "vocab_gather", return_value=torch.zeros(48, 4, dtype=torch.bfloat16)):
            out_vg = lm_m._lm_head(object(), b_no, h6)
            self.assertEqual((tuple(out_vg.next_token_logits.shape), out_vg.next_token_logits.dtype), ((6, 32), torch.float32))
            self.assertEqual(b_no._recorded_comm_ops, [("vocab_gather", (6, 4), "torch.bfloat16")])

        ticket = NS(pending=True, matches_replay=Mock(return_value=False), discard=Mock(side_effect=lambda: setattr(ticket, "pending", False)), materialize=Mock())
        ad = tgt._TargetDsaAdapter.__new__(tgt._TargetDsaAdapter)
        ad.take_pending = Mock(return_value=ticket)
        be = NS(npu_binding=NS(vote_mode="replicated", hit=Mock(), target_route=Mock(return_value=TargetRoute.GENERIC)))
        ba = NS(batch_size=1, num_padding=0, seq_lens_cpu=None, max_seq_len_override=None, input_ids=torch.zeros(6, dtype=torch.int64),
                forward_mode=NS(is_idle=lambda: False, is_target_verify=lambda: True))
        with patch.object(tgt, "prepare_target", return_value=True) as prep, patch("sgl_npu_mega.integration.routing.admit_replay", return_value=True):
            self.assertIsNotNone(tgt.prepare_target_replay(NS(decode_mode=False, _target_dsa_adapter=ad, _replayed_keys=set()), be, 1, ba, runner=NS(), generic=(NS(outputs=NS()), object()), short=None))
        ticket.discard.assert_called_once()
        ticket.materialize.assert_not_called()
        self.assertIsNone(prep.call_args.kwargs["dsa_ticket"])


if __name__ == "__main__":
    unittest.main()
