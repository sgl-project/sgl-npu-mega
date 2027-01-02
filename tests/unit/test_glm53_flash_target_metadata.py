"""GLM-5.3-Flash Target Verify DSA 元数据刷新适配器核心契约单测。"""

from __future__ import annotations

import unittest
from types import SimpleNamespace as NS
from typing import NamedTuple
from unittest.mock import patch

try:  # BladeRT-only dependencies: the CPU unit gate must skip, not fail
    import torch
    import bladert  # noqa: F401
except Exception as exc:  # pragma: no cover - depends on the runner
    raise unittest.SkipTest(f"requires torch and bladert: {exc}") from exc

from sgl_npu_mega.models.glm53_flash import glm53_flash_session as sess
from sgl_npu_mega.models.glm53_flash import glm53_flash_target_graph as tgt


class _ShapeKey(NamedTuple):
    size: int
    logits_variant: str | None = None


class _FakeNpuTensor(torch.Tensor):
    @staticmethod
    def __new__(cls, data):
        return torch.Tensor._make_subclass(cls, data)

    @property
    def device(self):
        return NS(type="npu", index=0)


def _make_dsa_backend(bs=2, width=6, page_size=128, ratio=4, *, with_eff_n=False):
    orig_calls, z = [], lambda s, dt=torch.int32: _FakeNpuTensor(torch.zeros(s, dtype=dt))
    req_to_token = z((8, 512))
    plan = NS(
        num_draft_tokens=width, req=z(bs, torch.int64), write_start=z(bs), tail_logical_start=z(bs),
        write_loc=z((bs, 2), torch.int64), pool_seqlens_per_q=None, seqlens_per_q=None,
        pool_context_lens_per_req=None, pool_schedule_metadata=None, pool_topk_v2_plan=None,
        effective_n_per_batch=z(bs) if with_eff_n else None,
    )
    md = NS(
        block_tables=z((bs, 16)), seq_lens=z(bs), cache_lens_int32=z(bs), real_page_table=z((bs, 16)),
        pool_query_ends=z(bs, torch.int64), pool_key_lens=z(bs, torch.int64), pool_tail_lens=z(bs, torch.int64),
        pool_page_table=z((bs, 4)), cp_read_metadata=None, cp_query_num_tokens=None, kpool_write_plan=plan,
    )

    class _FakeAttn:
        def __init__(self):
            self.page_size, self.dsa_index_kpool, self.speculative_num_draft_tokens = page_size, ratio, width
            self.needs_cpu_seq_lens, self.req_to_token = True, req_to_token
            self.req_to_token_pool, self.token_to_kv_pool = NS(req_to_token=req_to_token), NS(index_page_size=128)
            self.graph_metadata, self.forward_metadata, self.graph_mode = {bs: md}, None, False

        def init_forward_metadata_out_graph(self, fb, in_capture=False):
            orig_calls.append((fb, in_capture))
            self.forward_metadata, self.graph_mode = md, True

    return _FakeAttn(), md, orig_calls


class TargetDsaMetadataTests(unittest.TestCase):
    def test_prepare_target_capture_gather_policy(self):
        model = NS(logits_processor=NS(vocab_size=154880))
        for decode_mode, sk, rows in (
            (False, _ShapeKey(1, None), 6),
            (False, _ShapeKey(8, "full_logits"), 48),
            (True, _ShapeKey(1, None), 1),
        ):
            br = NS(decode_mode=decode_mode)
            with patch.object(sess, "prepare_verify_collectives", return_value=True) as prep_coll, \
                 patch.object(sess, "verified_tp_control_group", return_value=None), \
                 patch.object(sess, "verified_pre4_ready", return_value=True), \
                 patch.object(sess, "verified_p2p_vocab_ag_ready", return_value=not decode_mode):
                self.assertTrue(tgt.prepare_target_capture(
                    br, NS(npu_binding=NS(runtime=NS(mega_model=NS()))), sk,
                    NS(input_ids=torch.zeros(rows, dtype=torch.int64)),
                    mode="target_verify", route=1, runner=NS(model_runner=NS(model=model)),
                ))
            self.assertEqual(prep_coll.call_args.kwargs["include_gather"], decode_mode)

    def test_target_dsa_adapter_bind_defer_materialize_and_detach(self):
        bs = 2
        full, _md, orig_calls = _make_dsa_backend(bs=bs)
        backend = NS(has_target_sessions=lambda: True)
        runner = NS(backend=backend, attn_backend=NS(full_attn_backend=full))
        bridge = NS()
        orig_method = full.init_forward_metadata_out_graph

        tgt._bind_target_dsa_adapter(bridge, runner, bs, backend=backend)
        wrapped = full.init_forward_metadata_out_graph
        tgt._bind_target_dsa_adapter(bridge, runner, bs, backend=backend)
        self.assertIs(full.init_forward_metadata_out_graph, wrapped)

        mode_v = NS(is_target_verify=lambda: True, is_idle=lambda: False)
        fb = NS(
            batch_size=bs, num_padding=0, forward_mode=mode_v, actual_forward_mode=mode_v,
            req_pool_indices=_FakeNpuTensor(torch.zeros(bs, dtype=torch.int64)),
            seq_lens=_FakeNpuTensor(torch.tensor([16, 32], dtype=torch.int64)),
            seq_lens_cpu=torch.tensor([16, 32], dtype=torch.int64),
            spec_info=NS(spec_input_type=NS(name="EAGLE_VERIFY")),
            out_cache_loc=_FakeNpuTensor(torch.zeros(bs * 6, dtype=torch.int64)),
            ragged_verify_layout=None, attn_cp_metadata=None,
        )
        with patch.object(tgt, "_is_stream_capturing", return_value=False), \
             patch.object(tgt, "_is_host_capture_mode", return_value=False):
            # in_capture 与不支持宿主标志必须透传原版
            full.init_forward_metadata_out_graph(fb, in_capture=True)
            full.use_flash_mla = True
            try:
                full.init_forward_metadata_out_graph(fb)
            finally:
                delattr(full, "use_flash_mla")
            self.assertEqual(len(orig_calls), 2)

            # 正常 Verify 轮次延迟为单次票据，materialize 时物化一次
            full.init_forward_metadata_out_graph(fb)
            self.assertEqual(len(orig_calls), 2)
            ticket = bridge._target_dsa_adapter.take_pending()
            self.assertIsNotNone(ticket)
            self.assertTrue(ticket.matches_replay(fb, bs))
            ticket.materialize()
            ticket.materialize()
            self.assertEqual(len(orig_calls), 3)

        tgt.cleanup_target_caches(bridge)
        self.assertEqual(full.init_forward_metadata_out_graph, orig_method)
        self.assertFalse(hasattr(bridge, "_target_dsa_adapter"))

    def test_verify_dsa_sig_handles_multielement_tensor_views(self):
        # 回归测试：BS>1 时 sig 仅保存张量布局元数据而非 Tensor 对象，避免 Python == 触发多元素布尔歧义异常。
        t1 = _FakeNpuTensor(torch.zeros((8, 4), dtype=torch.int32))
        t2 = _FakeNpuTensor(torch.zeros((8, 4), dtype=torch.int32))
        self.assertNotEqual(tgt.tensor_layout_meta(t1), tgt.tensor_layout_meta(t2))
        self.assertEqual(tgt.tensor_layout_meta(t1), tgt.tensor_layout_meta(t1))

        # 回归测试：prewarm_triton_refresh 遇到多元素 req_to_token Tensor 不得触发 bool(Tensor) 歧义异常。
        full, md, _ = _make_dsa_backend(bs=1)
        full.forward_metadata = md
        b = tgt.VerifyGraphBindings.__new__(tgt.VerifyGraphBindings)
        b.decode_mode, b.batch_size, b.tokens, b.full = False, 1, 6, full
        b.kda, b.kda_plan = NS(indices=_FakeNpuTensor(torch.zeros(6, dtype=torch.int32))), NS(width=6)
        b.runner = NS(buffer_registry=NS(has_slot=lambda n: n in ("req_pool_indices", "seq_lens"),
                                         get_slot=lambda n: NS(slice_for=lambda *_: _FakeNpuTensor(torch.zeros(1, dtype=torch.int64)))))
        b.inputs = lambda: ()
        called = []
        b._refresh_dsa_eager = lambda _in, ticket: called.append(ticket.req_to_token) or True
        self.assertTrue(b.prewarm_triton_refresh())
        self.assertEqual(len(called), 1)
        self.assertIs(called[0], full.req_to_token)
        b._refresh_dsa_eager = lambda _in, ticket: False
        self.assertFalse(b.prewarm_triton_refresh())

        # 回归测试：Target refresh() 在 _try_refresh_dsa 返回 False 时，先物化宿主元数据再走 _refresh_eager，不得抛错。
        order = []
        b._pending_dsa_ticket = NS(materialize=lambda: order.append("materialize"), discard=lambda: order.append("discard"))
        b._try_refresh_dsa = lambda _in, _tk: False
        b._refresh_eager = lambda _in: order.append("eager")
        b.refresh(())
        self.assertEqual(order, ["materialize", "eager"])

    def test_target_cache_guard_detects_list_k_buffer_element_swap(self):
        from sgl_npu_mega.integration.tensor_bind import AddressChangedError
        from sgl_npu_mega.models.glm53_flash import glm53_flash_cache as cache
        from tests.unit._fixtures import make_layout_guard

        kv_list = [torch.zeros((2, 4, 1, 16), dtype=torch.bfloat16)]
        idx_buf = torch.zeros((1, 4, 1, 8), dtype=torch.bfloat16)
        tail_k = [torch.zeros((1, 4, 8), dtype=torch.bfloat16)]
        tail_s = [torch.zeros((1, 4), dtype=torch.bfloat16)]
        view = NS(
            indexer_layer_id_to_slot={0: 0}, start_layer=0, store_dtype=torch.bfloat16, dtype=torch.bfloat16,
            kpool_use_compress=True, index_k_buffer=idx_buf, _compress_tail_k=tail_k, _compress_tail_score=tail_s,
            layer_transfer_counter=None,
        )
        route = NS(view=view, view_layer_id=0)
        router = NS(_layers={0: route}, read=lambda _l: route)
        pool = NS(
            full_kv_pool=None, k_buffer=kv_list, kpool_use_compress=True, physical_page_size=4,
            store_dtype=torch.bfloat16, dtype=torch.bfloat16, start_layer=0, layer_transfer_counter=None,
            _kv_local_offset=lambda l: l, full_attention_layer_id_mapping={0: 0}, layer_router=router,
        )
        router._pool = pool
        entries = ((0, cache._spec(kv_list[0]), 0, cache._spec(idx_buf[0]), cache._spec(tail_k[0]), cache._spec(tail_s[0]), ()),)
        guard = cache.TargetCacheGuard.__new__(cache.TargetCacheGuard)
        with patch.object(cache, "make_tensor_layout_guard", side_effect=make_layout_guard):
            guard._fast_full = cache.TargetCacheGuard._build_fast_full(pool, entries)
        self.assertIsNotNone(guard._fast_full)
        self.assertTrue(guard._verify_fast_full(pool, {0: 0}))
        # 仅替换 list 内部单层 Tensor 地址，必须被 kv_guard 捕获并抛出 AddressChangedError。
        kv_list[0] = torch.zeros((2, 4, 1, 16), dtype=torch.bfloat16)
        with self.assertRaises(AddressChangedError):
            guard._verify_fast_full(pool, {0: 0})

    def test_prepare_target_replay_discards_stale_ticket_on_host_and_votes_materialize_error(self):
        from unittest.mock import Mock
        from sgl_npu_mega.integration.routing import TargetRoute

        # 1) HOST 降级路径下，不匹配的残留旧票据必须在入口 discard，不得物化覆写当前批次。
        stale = NS(pending=True, matches_replay=Mock(return_value=False), discard=Mock(), materialize=Mock())
        ad = tgt._TargetDsaAdapter.__new__(tgt._TargetDsaAdapter)
        ad.take_pending = Mock(return_value=stale)
        be = NS(npu_binding=NS(vote_mode="replicated", hit=Mock(), target_route=Mock(return_value=TargetRoute.HOST)))
        ba = NS(batch_size=1, num_padding=0, seq_lens_cpu=None, max_seq_len_override=None, input_ids=torch.zeros(6, dtype=torch.int64),
                forward_mode=NS(is_idle=lambda: False, is_target_verify=lambda: True))
        with patch("sgl_npu_mega.integration.routing.admit_replay", return_value=False):
            self.assertIsNone(tgt.prepare_target_replay(NS(decode_mode=False, _target_dsa_adapter=ad), be, 1, ba, runner=NS(), generic=None, short=None))
        stale.discard.assert_called_once()
        stale.materialize.assert_not_called()

        # 2) vote_mode="always" 下，回退物化抛异常必须经 admit_replay 跨卡传播。
        boom = RuntimeError("materialize boom")
        live = NS(pending=True, matches_replay=Mock(return_value=True), discard=Mock(), materialize=Mock(side_effect=boom))
        ad.take_pending = Mock(return_value=live)
        be_always = NS(npu_binding=NS(vote_mode="always", hit=Mock(), target_route=Mock(return_value=TargetRoute.HOST)))
        calls = []
        def _admit(vm, ok, err, fatal=True):
            calls.append((vm, ok, err, fatal))
            if err is not None:
                raise err
            return False
        with patch("sgl_npu_mega.integration.routing.agree_target_route", return_value=TargetRoute.HOST), \
             patch("sgl_npu_mega.integration.routing.has_tp_peers", return_value=True), \
             patch("sgl_npu_mega.integration.routing.admit_replay", side_effect=_admit), \
             self.assertRaisesRegex(RuntimeError, "materialize boom"):
            tgt.prepare_target_replay(NS(decode_mode=False, _target_dsa_adapter=ad), be_always, 1, ba, runner=NS(), generic=None, short=None)
        self.assertEqual(calls[-1], ("always", False, boom, True))


if __name__ == "__main__":
    unittest.main()
