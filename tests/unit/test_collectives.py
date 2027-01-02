# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.

"""Capture contracts use the actual group and Torch tensor geometry."""

import subprocess
import tempfile
import unittest
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, call, patch

try:  # NPU-only dependencies: the CPU unit gate must skip, not fail
    import torch
    import bladert  # noqa: F401
    import torch_npu  # noqa: F401
except Exception as exc:  # pragma: no cover - depends on the runner
    raise unittest.SkipTest(f"requires torch, bladert and torch_npu: {exc}") from exc

from sgl_npu_mega.operators import collectives
from sgl_npu_mega.operators.collectives import provider as collectives_provider
from sgl_npu_mega.operators.collectives.build import SdkBuildError
from sgl_npu_mega.operators.collectives.provider import CollectiveKernel, NativeCollectives


class CollectiveCaptureTests(unittest.TestCase):
    def test_control_plane_requires_identical_rank_order(self):
        cpu, world = object(), object()
        parallel = NS(tp_group=NS(cpu_group=cpu))
        dist = collectives_provider.dist
        with (patch.dict("sys.modules", {"sglang.srt.runtime_context": NS(get_parallel=lambda: parallel)}),
              patch.object(dist, "group", NS(WORLD=world)),
              patch.object(dist, "get_backend", return_value="gloo") as backend,
              patch.object(dist, "get_process_group_ranks", side_effect=[[0, 1], [0, 1], [1, 0], [0, 1]])):
            self.assertIs(collectives_provider._control_group(world), cpu)
            self.assertIs(collectives_provider._control_group(world), world)
            backend.return_value = "hccl"
            self.assertIs(collectives_provider._control_group(world), world)
            other = object()
            self.assertIs(collectives_provider._control_group(other), other)

    def test_provider_does_not_warm_reference_communicator(self):
        reference = Mock()
        with (patch.object(collectives_provider.dist, "get_world_size", return_value=8),
              patch.object(collectives_provider.dist, "all_reduce") as reduce,
              patch.object(torch, "npu", NS(current_device=lambda: 0), create=True),
              patch.object(collectives_provider, "_library"),
              patch.object(collectives_provider, "build_sdk_hccl"),
              patch.object(collectives_provider, "_toolkit")):
            provider = NativeCollectives(reference)
        self.assertIs(provider.reference_group, reference)
        reference._get_backend.assert_not_called()
        reduce.assert_not_called()

    def test_unsupported_sdk_preparation_declines_capture(self):
        group = object()
        tensor = NS(device=NS(type="npu"), ndim=2, shape=(2, 3), dtype=torch.int64)
        schema = NS(arguments=[NS(name="input")])
        provider = Mock()
        provider.prepare_all_gather.side_effect = NotImplementedError("unsupported tensor")
        provider.prepare_all_reduce.side_effect = NotImplementedError("unsupported policy")
        for op in (collectives.HcclAllGather, collectives.HcclAllReduce):
            with (patch("torch.distributed.is_initialized", return_value=True),
                  patch("torch.distributed.get_world_size", return_value=2),
                  patch("torch.distributed.distributed_c10d._resolve_process_group", return_value=group),
                  patch.object(NativeCollectives, "create", return_value=provider)):
                with self.assertRaises(collectives.UnsupportedNativeCapture):
                    op.capture_torch(Mock(), NS(_schema=schema), (tensor,),
                                     dict(group_size=2, group_name="subgroup", reduce_op="sum"))

    def test_all_gather_preserves_subgroup_and_non_glm_shapes(self):
        group = object()
        schema = NS(arguments=[NS(name=name) for name in ("input", "group_size", "group_name")])
        function = NS(_schema=schema)
        domain = NS(entry="gather", artifact="gather.o", facts={}, owner=object(),
                    context=torch.zeros(1), tiling=torch.zeros(1))
        empty = torch.empty
        for shape in ((7,), (2, 3), (2, 3, 4)):
            tensor = NS(device=NS(type="npu"), shape=shape, ndim=len(shape), dtype=torch.float32)
            expected = (2 * shape[0], *shape[1:])
            kernel = CollectiveKernel(
                entry=domain.entry, artifact=domain.artifact, blocks=1, resources=domain.facts, domain=domain,
                inputs=[tensor, domain.context, domain.tiling, torch.ones(1)],
                input_names=["source", "context", "tiling", "count"],
                outputs=[("gathered", expected, torch.float32), ("status", (4,), torch.int32)],
                workspace=(1,), service=domain.owner,
            )
            provider = NS(prepare_all_gather=Mock(return_value=kernel))
            capture = Mock()
            with (patch("torch.distributed.is_initialized", return_value=True),
                  patch("torch.distributed.get_world_size", return_value=2),
                  patch("torch.distributed.distributed_c10d._resolve_process_group", return_value=group) as resolve,
                  patch.object(NativeCollectives, "create", return_value=provider),
                  patch.object(collectives, "native_kernel_bundle") as bundle,
                  patch.object(collectives.OpNode, "from_capture"),
                  patch.object(collectives.torch, "empty", side_effect=lambda shape, dtype, device: empty(shape, dtype=dtype))):
                result = collectives.HcclAllGather.capture_torch(capture, function, (tensor, 2, "subgroup"), {})
            self.assertEqual(result.shape, expected)
            resolve.assert_called_once_with("subgroup")
            self.assertIs(provider.prepare_all_gather.call_args.args[1], group)
            self.assertEqual(bundle.call_args.args[1]["tile_plan"]["outputs"][0]["shape"], expected)
            self.assertIs(capture.record_collective.call_args.args[1], group)
            self.assertIs(capture.record_collective.call_args.args[2], domain)

    def _make_provider(self, query_mode_value, root):
        provider = object.__new__(NativeCollectives)
        provider.world = 8
        provider.device = 0
        provider._root = root
        provider.domains = {}
        provider._aiv_group = None
        provider._aiv_parameters = {}
        provider.aiv_allreduce = None

        def query_mode(_comm, out_mode):
            out_mode._obj.value = query_mode_value
            return 0

        def prepare_allreduce(_comm, _count, _bf16, _blocks, algorithm, out_ctx, out_size):
            algorithm.value = b"AivAllReduceSoleMeshTwoShot"
            out_ctx._obj.value = 0x1000
            out_size._obj.value = 16
            return 0

        provider._library = NS(
            mk_sdk_hccl_query_mode=Mock(side_effect=query_mode),
            mk_sdk_prepare_allreduce=Mock(side_effect=prepare_allreduce),
            aclrtMemcpy=Mock(return_value=0),
            aclrtFree=Mock(return_value=0),
        )
        return provider

    def test_select_ccu_buffer_mib_tiers(self):
        mib = collectives_provider._MIB
        cases = (
            (1, 32),
            (32 * mib, 32),
            (32 * mib + 1, 64),
            (64 * mib, 64),
            (64 * mib + 1, 128),
            (128 * mib, 128),
            (128 * mib + 1, 200),
            (200 * mib, 200),
            (200 * mib + 1, 256),
            (256 * mib, 256),
        )
        for transfer_bytes, expected_mib in cases:
            with self.subTest(transfer_bytes=transfer_bytes):
                self.assertEqual(collectives_provider._select_ccu_buffer_mib(transfer_bytes), expected_mib)
        with self.assertRaises(NotImplementedError):
            collectives_provider._select_ccu_buffer_mib(256 * mib + 1)

    def test_all_gather_sizes_domain_by_tier_and_rejects_oversized_followup(self):
        group = object()
        provider = self._make_provider(collectives_provider._AIV_QUERY_MODE, Path("."))
        provider._eligible = Mock(return_value=True)
        provider._new_group = Mock(return_value=group)
        elems_8m = (8 << 20) // (8 * 2)
        small = NS(dtype=torch.bfloat16, shape=(elems_8m,), device="cpu",
                   element_size=lambda: 2, numel=lambda: elems_8m)
        elems_32m = (32 << 20) // (8 * 2)
        fit = NS(dtype=torch.bfloat16, shape=(elems_32m,), device="cpu",
                 element_size=lambda: 2, numel=lambda: elems_32m)
        over = NS(dtype=torch.bfloat16, shape=(elems_32m + 1,), device="cpu",
                  element_size=lambda: 2, numel=lambda: elems_32m + 1)

        def fake_domain(_lib, _bin, _grp, _dtype, _dev, buffer_mib=32):
            return NS(entry="gather", artifact=Path("gather.bin"), facts={},
                      context=torch.zeros(1), tiling=torch.zeros(1), owner=object(),
                      counts={}, buffer_mib=buffer_mib)

        with patch.object(collectives_provider, "_Domain", side_effect=fake_domain):
            first = provider.prepare_all_gather(small, group)
            second = provider.prepare_all_gather(fit, group)
            self.assertIs(second.domain, first.domain)
            provider._new_group.assert_called_once_with(
                group, collectives_provider._CCU_SCHED_EXPANSION, 32
            )
            upgraded = provider.prepare_all_gather(over, group)
            self.assertEqual(upgraded.domain.buffer_mib, 64)
            self.assertEqual(provider._new_group.call_count, 2)
            provider._new_group.assert_called_with(
                group, collectives_provider._CCU_SCHED_EXPANSION, 64
            )
            too_big = NS(
                dtype=torch.bfloat16,
                shape=((256 << 20) // (8 * 2) + 1,),
                device="cpu",
                element_size=lambda: 2,
                numel=lambda: (256 << 20) // (8 * 2) + 1,
            )
            with self.assertRaises(NotImplementedError):
                provider.prepare_all_gather(too_big, group)

    def test_all_gather_large_first_call_picks_higher_tier(self):
        group = object()
        provider = self._make_provider(collectives_provider._AIV_QUERY_MODE, Path("."))
        provider._eligible = Mock(return_value=True)
        provider._new_group = Mock(return_value=group)
        elems = (56 << 20) // (8 * 2)
        source = NS(dtype=torch.bfloat16, shape=(elems,), device="cpu",
                    element_size=lambda: 2, numel=lambda: elems)

        def fake_domain(_lib, _bin, _grp, _dtype, _dev, buffer_mib=32):
            return NS(entry="gather", artifact=Path("gather.bin"), facts={},
                      context=torch.zeros(1), tiling=torch.zeros(1), owner=object(),
                      counts={}, buffer_mib=buffer_mib)

        with patch.object(collectives_provider, "_Domain", side_effect=fake_domain):
            kernel = provider.prepare_all_gather(source, group)
        self.assertEqual(kernel.domain.buffer_mib, 64)
        provider._new_group.assert_called_once_with(
            group, collectives_provider._CCU_SCHED_EXPANSION, 64
        )

    def test_agree_domain_tier_coordinates_ranks_and_aborts_on_asymmetric_reject(self):
        class _FakeGroup:
            pass

        group = _FakeGroup()
        provider = self._make_provider(collectives_provider._AIV_QUERY_MODE, Path("."))
        provider._reference_group = lambda: group

        with (
            patch.object(collectives_provider.dist, "is_initialized", return_value=True),
            patch.object(collectives_provider.dist, "ProcessGroup", _FakeGroup),
        ):
            def agree_max(tensor, op, group):
                self.assertEqual(op, collectives_provider.dist.ReduceOp.MIN)
                # Simulate another rank requesting 64 MiB while local only needs 32 MiB.
                tensor[1] = -64

            with patch.object(collectives_provider.dist, "all_reduce", side_effect=agree_max):
                tier = provider._agree_domain_tier(
                    group, torch.bfloat16, True, 8 << 20, "cpu",
                )
            self.assertEqual(tier, 64)

            def another_rank_ineligible(tensor, op, group):
                tensor[0] = 0

            with (
                patch.object(collectives_provider.dist, "all_reduce", side_effect=another_rank_ineligible),
                self.assertRaises(NotImplementedError),
            ):
                provider._agree_domain_tier(group, torch.bfloat16, True, 8 << 20, "cpu")

    def test_prepare_all_reduce_queries_dedicated_aiv_group(self):
        group = object()
        aiv_group = Mock()
        aiv_group._get_backend.return_value.get_hccl_comm.return_value = 0x2000
        source = NS(dtype=torch.bfloat16, shape=(1, 6144), device=NS(type="npu", index=0),
                    numel=lambda: 6144, element_size=lambda: 2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact = root / "allreduce_twoshot_bfloat16.bin"
            artifact.write_bytes(b"bin")
            provider = self._make_provider(collectives_provider._AIV_QUERY_MODE, root)
            provider._eligible = Mock(return_value=True)
            provider._new_group = Mock(return_value=aiv_group)
            empty = torch.empty
            fake_npu = NS(device=lambda _dev: nullcontext())
            with (patch.object(collectives_provider, "_vector_core_count", return_value=64),
                  patch.object(collectives_provider, "child_vector_resources", return_value={"regs": 1}),
                  patch.object(collectives_provider.torch, "npu", fake_npu, create=True),
                  patch.object(collectives_provider.torch, "empty",
                               side_effect=lambda shape, dtype, device: empty(shape, dtype=dtype))):
                kernel = provider.prepare_all_reduce(source, group)
        self.assertTrue(provider.aiv_allreduce)
        self.assertIs(kernel.domain, aiv_group)
        self.assertEqual(kernel.entry, "mk_sdk_allreduce_twoshot_bfloat16")
        self.assertEqual(kernel.blocks, 64)
        self.assertEqual(kernel.artifact, artifact)
        self.assertEqual(kernel.resources, {"regs": 1})
        self.assertEqual(kernel.inputs[0].numel(), 16)
        self.assertTrue(kernel.sync_all)
        provider._new_group.assert_called_once_with(group, collectives_provider._AIV_EXPANSION, 32)
        provider._library.mk_sdk_hccl_query_mode.assert_called_once()

    def test_all_reduce_agrees_on_handle_failure_and_fatal_copy(self):
        group, source = object(), torch.ones(8, dtype=torch.bfloat16)
        with (tempfile.TemporaryDirectory() as tmp,
              patch.object(torch, "npu", NS(device=lambda _: nullcontext()), create=True),
              patch.object(collectives_provider, "_vector_core_count", return_value=64),
              patch.object(collectives_provider, "_hccl_comm_handle", return_value=1) as handle,
              patch.object(collectives_provider, "_agree_across_ranks", side_effect=lambda _, err: [err, None]) as vote,
              patch.object(collectives_provider, "child_vector_resources")):
            provider = self._make_provider(collectives_provider._AIV_QUERY_MODE, Path(tmp))
            provider._aiv_group = object()
            provider._eligible = Mock(return_value=True)
            provider.p2p_channel = Mock(return_value=(None, 0))
            (Path(tmp) / "allreduce_twoshot_bfloat16.bin").touch()
            handle.side_effect = RuntimeError("handle unavailable")
            with self.assertRaisesRegex(NotImplementedError, "handle unavailable"):
                provider.prepare_all_reduce(source, group)
            vote.assert_called_once()

            handle.side_effect = None
            provider._library.aclrtMemcpy.return_value = 7
            with self.assertRaisesRegex(RuntimeError, "aclrtMemcpy") as raised:
                provider.prepare_all_reduce(source, group)
            self.assertIs(type(raised.exception), RuntimeError)
            peer_error = vote.call_args.args[1]
            provider._library.aclrtMemcpy.return_value = 0
            vote.side_effect = lambda _, err: [err, peer_error]
            with self.assertRaisesRegex(RuntimeError, "aclrtMemcpy") as raised:
                provider.prepare_all_reduce(source, group)
            self.assertIs(type(raised.exception), RuntimeError)
            self.assertFalse(provider._aiv_parameters)

    def test_prepare_all_reduce_disables_and_destroys_non_aiv_group(self):
        group = object()
        aiv_group = Mock()
        aiv_group._get_backend.return_value.get_hccl_comm.return_value = 0x2000
        source = NS(dtype=torch.bfloat16, shape=(1, 6144), device=NS(type="npu", index=0),
                    numel=lambda: 6144, element_size=lambda: 2)
        with tempfile.TemporaryDirectory() as tmp:
            provider = self._make_provider(0, Path(tmp))
            provider._eligible = Mock(return_value=True)
            provider._new_group = Mock(return_value=aiv_group)
            fake_npu = NS(device=lambda _dev: nullcontext())
            with (patch.object(collectives_provider, "_vector_core_count", return_value=64),
                  patch.object(collectives_provider.torch, "npu", fake_npu, create=True),
                  patch.object(collectives_provider.dist, "destroy_process_group") as destroy):
                with self.assertRaises(NotImplementedError):
                    provider.prepare_all_reduce(source, group)
                with self.assertRaises(NotImplementedError):
                    provider.prepare_all_reduce(source, group)
        self.assertFalse(provider.aiv_allreduce)
        self.assertIsNone(provider._aiv_group)
        provider._new_group.assert_called_once()
        destroy.assert_called_once_with(aiv_group)

    def test_prepare_all_reduce_uses_p2p_for_small_bf16_and_falls_back_when_large(self):
        group = object()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p2p_bin = root / "p2p_allreduce_bfloat16.bin"
            p2p_bin.write_bytes(b"p2p")
            provider = self._make_provider(collectives_provider._AIV_QUERY_MODE, root)
            provider._eligible = Mock(return_value=True)
            provider._p2p_domain = object()
            provider._p2p_metas = {}
            provider._p2p_state = {
                "rank": 0,
                "local_ptr": None,
                "peer_ptrs": [0x1000 + i * 0x100 for i in range(8)],
                "imported_keys": [],
                "artifact": p2p_bin,
                "entry": "mk_p2p_allreduce_bfloat16",
                "resources": {"regs": 2},
            }
            small = NS(dtype=torch.bfloat16, shape=(8, 6144), device=torch.device("cpu"),
                       numel=lambda: 49152, element_size=lambda: 2)
            with patch.object(collectives_provider, "_vector_core_count", return_value=64):
                kernel = provider.prepare_all_reduce(small, group)
            self.assertEqual(kernel.entry, "mk_p2p_allreduce_bfloat16")
            self.assertEqual(kernel.artifact, p2p_bin)
            self.assertEqual(kernel.input_names, ["meta", "source"])
            self.assertIs(kernel.domain, provider._p2p_domain)
            self.assertFalse(kernel.sync_all)

            # Oversized (>768 KB) skips P2P and falls back to SDK path.
            provider.aiv_allreduce = False
            large = NS(dtype=torch.bfloat16, shape=(128, 6144), device=torch.device("cpu"),
                       numel=lambda: 128 * 6144, element_size=lambda: 2)
            with patch.object(collectives_provider, "_vector_core_count", return_value=64):
                with self.assertRaises(NotImplementedError):
                    provider.prepare_all_reduce(large, group)

    def test_ensure_p2p_falls_back_uniformly_when_peer_fails_and_cleans_up(self):
        import ctypes

        group = object()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "p2p_allreduce_bfloat16.bin").write_bytes(b"p2p")
            provider = self._make_provider(collectives_provider._AIV_QUERY_MODE, root)
            provider._p2p_state = None
            provider._p2p_domain = object()
            provider._p2p_metas = {}

            def fake_malloc(_size, out_ptr):
                out_ptr._obj.value = 0x5000
                return 0

            def fake_export(_ptr, _size, key_buf, _cap):
                key_buf.value = b"key0"
                return 0

            def fake_tgid(out_bare):
                out_bare._obj.value = 1234
                return 0

            provider._library.mk_p2p_malloc = Mock(side_effect=fake_malloc)
            provider._library.mk_p2p_memset = Mock(return_value=0)
            provider._library.mk_p2p_export = Mock(side_effect=fake_export)
            provider._library.mk_p2p_get_bare_tgid = Mock(side_effect=fake_tgid)
            provider._library.mk_p2p_free = Mock(return_value=0)
            provider._library.mk_p2p_close = Mock(return_value=0)

            def gather_with_peer_failure(out_list, local_item, group=None):
                out_list[0] = local_item
                out_list[1] = None  # peer rank failed init

            fake_npu = NS(device=lambda _dev: nullcontext())
            with (
                patch.object(collectives_provider, "child_vector_resources", return_value={"regs": 2}),
                patch.object(collectives_provider.dist, "get_rank", return_value=0),
                patch.object(collectives_provider.dist, "all_gather_object", side_effect=gather_with_peer_failure),
                patch.object(collectives_provider.torch, "npu", fake_npu, create=True),
            ):
                result = provider._ensure_p2p(group)

            self.assertIsNone(result)
            self.assertFalse(provider._p2p_state)
            provider._library.mk_p2p_free.assert_called_once()

    def test_ensure_p2p_falls_back_when_resource_metadata_fails(self):
        group = object()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "p2p_allreduce_bfloat16.bin").write_bytes(b"p2p")
            provider = self._make_provider(collectives_provider._AIV_QUERY_MODE, root)
            provider._p2p_state = None
            provider._p2p_domain = object()
            provider._p2p_metas = {}
            provider._library.mk_p2p_malloc = Mock(return_value=0)
            provider._library.mk_p2p_free = Mock(return_value=0)
            provider._library.mk_p2p_close = Mock(return_value=0)

            def gather_self(out_list, local_item, group=None):
                for i in range(len(out_list)):
                    out_list[i] = local_item

            fake_npu = NS(device=lambda _dev: nullcontext())
            with (
                patch.object(collectives_provider, "child_vector_resources", side_effect=RuntimeError("bad elf")),
                patch.object(collectives_provider.dist, "get_rank", return_value=0),
                patch.object(collectives_provider.dist, "all_gather_object", side_effect=gather_self),
                patch.object(collectives_provider.torch, "npu", fake_npu, create=True),
            ):
                result = provider._ensure_p2p(group)

            self.assertIsNone(result)
            self.assertFalse(provider._p2p_state)
            provider._library.mk_p2p_malloc.assert_not_called()

    def test_close_cleans_up_p2p_handles(self):
        import ctypes

        provider = self._make_provider(collectives_provider._AIV_QUERY_MODE, Path("."))
        provider._library.mk_p2p_free = Mock(return_value=0)
        provider._library.mk_p2p_close = Mock(return_value=0)
        provider._p2p_metas = {"k": "v"}
        local_ptr = ctypes.c_void_p(0x5000)
        provider._p2p_state = {
            "rank": 0,
            "local_ptr": local_ptr,
            "peer_ptrs": [0x5000],
            "imported_keys": [b"peer1", b"peer2"],
            "artifact": Path("p2p.bin"),
            "entry": "mk_p2p_allreduce_bfloat16",
            "resources": {},
        }
        provider.close()
        self.assertFalse(provider._p2p_state)
        self.assertEqual(provider._p2p_metas, {})
        self.assertEqual(provider._library.mk_p2p_close.call_count, 2)
        provider._library.mk_p2p_free.assert_called_once_with(local_ptr)

    def test_prepare_all_reduce_caps_p2p_blocks_and_guards_ub_and_epoch_lockstep(self):
        group = object()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p2p_bin = root / "p2p_allreduce_bfloat16.bin"
            p2p_bin.write_bytes(b"p2p")
            provider = self._make_provider(collectives_provider._AIV_QUERY_MODE, root)
            provider._eligible = Mock(return_value=True)
            provider._p2p_domain = object()
            provider._p2p_metas = {}
            provider.aiv_allreduce = False
            provider._p2p_state = {
                "rank": 0,
                "local_ptr": None,
                "peer_ptrs": [0x1000 + i * 0x100 for i in range(8)],
                "imported_keys": [],
                "artifact": p2p_bin,
                "entry": "mk_p2p_allreduce_bfloat16",
                "resources": {"regs": 2},
            }
            # 72-AIV chip must cap P2P launch blocks at 64 to avoid flag-slot aliasing.
            normal = NS(dtype=torch.bfloat16, shape=(8, 6144), device=torch.device("cpu"),
                        numel=lambda: 8 * 6144, element_size=lambda: 2)
            with patch.object(collectives_provider, "_vector_core_count", return_value=72):
                kernel = provider.prepare_all_reduce(normal, group)
            self.assertEqual(kernel.blocks, 64)
            self.assertEqual(int(kernel.inputs[0][10].item()), 64)

            # 54-AIV chip with BS16+MTP5 (96*6144 BF16) exceeds 248 KiB UB -> falls back.
            bs16_mtp5 = NS(dtype=torch.bfloat16, shape=(96, 6144), device=torch.device("cpu"),
                           numel=lambda: 96 * 6144, element_size=lambda: 2)
            with patch.object(collectives_provider, "_vector_core_count", return_value=54):
                with self.assertRaises(NotImplementedError):
                    provider.prepare_all_reduce(bs16_mtp5, group)

            # Tiny message (< p2p_blocks * 16) declines P2P so epochs stay lockstep.
            tiny = NS(dtype=torch.bfloat16, shape=(1, 256), device=torch.device("cpu"),
                      numel=lambda: 256, element_size=lambda: 2)
            with patch.object(collectives_provider, "_vector_core_count", return_value=64):
                with self.assertRaises(NotImplementedError):
                    provider.prepare_all_reduce(tiny, group)

    def test_hccl_comm_handle_rejects_non_int_wrapper(self):
        if not hasattr(torch, "npu"):
            self.enterContext(patch.object(torch, "device", side_effect=lambda kind, index: NS(type=kind, index=index)))
        fake_group = Mock()
        fake_group._get_backend.return_value.get_hccl_comm.return_value = object()
        with self.assertRaises(NotImplementedError):
            collectives_provider._hccl_comm_handle(fake_group, 0)
        fake_group._get_backend.return_value.get_hccl_comm.return_value = True
        with self.assertRaises(NotImplementedError):
            collectives_provider._hccl_comm_handle(fake_group, 0)
        fake_group._get_backend.return_value.get_hccl_comm.return_value = 0x1234
        self.assertEqual(collectives_provider._hccl_comm_handle(fake_group, 0), 0x1234)

    def test_p2p_enable_peer_failure_falls_back_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "p2p_allreduce_bfloat16.bin").write_bytes(b"bin")
            group = object()
            provider = self._make_provider(collectives_provider._AIV_QUERY_MODE, root)
            provider.world = 2
            provider._reference_group = lambda: group
            provider._p2p_state = None
            provider._p2p_domain = object()
            provider._p2p_metas = {}

            def fake_malloc(_size, out_ptr):
                out_ptr._obj.value = 0x5000
                return 0

            def fake_export(_ptr, _size, key_buf, _cap):
                key_buf.value = b"key0"
                return 0

            def fake_tgid(out_bare):
                out_bare._obj.value = 1234
                return 0

            provider._library.mk_p2p_malloc = Mock(side_effect=fake_malloc)
            provider._library.mk_p2p_memset = Mock(return_value=0)
            provider._library.mk_p2p_export = Mock(side_effect=fake_export)
            provider._library.mk_p2p_get_bare_tgid = Mock(side_effect=fake_tgid)
            provider._library.mk_p2p_set_import_pids = Mock(return_value=0)
            provider._library.mk_p2p_enable_peer = Mock(return_value=507001)
            provider._library.mk_p2p_import = Mock(return_value=0)
            provider._library.mk_p2p_free = Mock(return_value=0)
            provider._library.mk_p2p_close = Mock(return_value=0)

            call_idx = {"n": 0}

            def fake_gather(out_list, local_item, group=None):
                call_idx["n"] += 1
                if call_idx["n"] == 1:
                    out_list[:] = [local_item, (5678, 1, b"key1")]
                elif call_idx["n"] == 2:
                    out_list[:] = [local_item, True]
                else:
                    out_list[:] = [local_item, True]

            fake_npu = NS(device=lambda _dev: nullcontext())
            with (
                patch.object(collectives_provider, "child_vector_resources", return_value={"regs": 2}),
                patch.object(collectives_provider.dist, "get_rank", return_value=0),
                patch.object(collectives_provider.dist, "all_gather_object", side_effect=fake_gather),
                patch.object(collectives_provider.torch, "npu", fake_npu, create=True),
            ):
                self.assertIsNone(provider._ensure_p2p(group))
            self.assertFalse(provider._p2p_state)
            provider._library.mk_p2p_import.assert_not_called()
            provider._library.mk_p2p_free.assert_called_once()

    def test_aiv_probe_peer_failure_destroys_group_and_falls_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            group = object()
            provider = self._make_provider(collectives_provider._AIV_QUERY_MODE, root)
            provider.world = 2
            provider._reference_group = lambda: group
            provider._p2p_state = False
            aiv_group = NS(
                _get_backend=lambda _dev: NS(get_hccl_comm=lambda _d: 0x1234)
            )
            provider._new_group = Mock(return_value=aiv_group)

            def fake_query(_comm, mode_ptr):
                mode_ptr._obj.value = collectives_provider._AIV_QUERY_MODE
                return 0

            provider._library.mk_sdk_hccl_query_mode = Mock(side_effect=fake_query)
            source = NS(
                dtype=torch.bfloat16,
                shape=(8, 6144),
                device=NS(type="npu", index=0),
                numel=lambda: 8 * 6144,
                element_size=lambda: 2,
            )

            def peer_failed(out_list, local_item, group=None):
                out_list[:] = [local_item, "peer probe failed"]

            fake_npu = NS(device=lambda _dev: nullcontext())
            with (
                patch.object(provider, "_eligible", return_value=True),
                patch.object(collectives_provider, "_vector_core_count", return_value=64),
                patch.object(collectives_provider.dist, "is_initialized", return_value=True),
                patch.object(collectives_provider.dist, "ProcessGroup", object),
                patch.object(collectives_provider.dist, "get_world_size", return_value=2),
                patch.object(collectives_provider.dist, "all_gather_object", side_effect=peer_failed),
                patch.object(collectives_provider.dist, "destroy_process_group") as destroy,
                patch.object(collectives_provider.torch, "npu", fake_npu, create=True),
            ):
                with self.assertRaises(NotImplementedError):
                    provider.prepare_all_reduce(source, group)
            destroy.assert_called_once_with(aiv_group)
            self.assertIsNone(provider._aiv_group)
            self.assertFalse(provider.aiv_allreduce)


    def test_pre4_ub_includes_last_full_vector_load(self):
        # RowAlign uses registers only; Sinkhorn-tail Pre4 additionally accounts for MhcSinkhornTailUb.
        row_required = 64 + 8 * 64 + 256 + 128 + (2 * 8 + 8) * 512 + 4 * 512 * 2
        pre4_rms_required = row_required + 16 * 512 * 4 + (16 + 3 * 8 + 64) * 4 + 32 + 256 + 32 + 512 + 1024 + 3 * 4096 * 2 + 256
        for rows in (4, 5, 6, 7, 8):
            numel = rows * 4096
            for variant, req in (("oneshot_row", row_required), ("oneshot_row_pre4_rms", pre4_rms_required)):
                for budget, expected in ((req - 1, False), (req, True)):
                    with patch.object(collectives_provider, "_P2P_MAX_UB_BYTES", budget):
                        self.assertIs(NativeCollectives._mhc_post_ub_fits(variant, numel, 64, 8), expected)
        for bad_rows in (1, 2, 3, 9, 12):
            self.assertFalse(NativeCollectives._mhc_post_ub_fits("oneshot_row_pre4_rms", bad_rows * 4096, 64, 8))
            self.assertFalse(NativeCollectives._mhc_post_ub_fits("oneshot_row", bad_rows * 4096, 64, 8))

    def test_collective_creation_votes_before_hccl_warmup(self):
        group, agree, warmup = Mock(), Mock(return_value=False), Mock()
        with (
            patch.object(NativeCollectives, "supports_group", return_value=True),
            patch.object(torch, "npu", NS(current_device=lambda: 0), create=True),
            patch.multiple(torch, device=Mock(), zeros=Mock()),
            patch.multiple(collectives_provider, _toolkit=Mock(), _library=Mock(),
                           build_sdk_hccl=Mock(side_effect=[OSError("SDK missing"), Path(".")])),
            patch.multiple(torch.distributed, get_world_size=Mock(return_value=2), all_reduce=warmup),
        ):
            for error in (OSError, NotImplementedError):
                with self.subTest(error=error), self.assertRaises(error):
                    NativeCollectives.create(group, agree=agree)
            assert agree.call_args_list == [call("failed"), call("new")]
            warmup.assert_not_called()
            cached = NS(_aiv_group=None, domains={}, _p2p_state=None, _p2p_twoshot_state=None, _p2p_top1_state=None)
            with patch.object(collectives_provider, "_PROVIDERS", {group: {0: cached}}):
                assert NativeCollectives.create(group, agree=agree) is None
                agree.return_value = True
                assert NativeCollectives.create(group, agree=agree) is cached
                assert NativeCollectives.create(group) is cached

    def test_twoshot_cache_revalidates_dependencies_and_artifacts(self):
        build = collectives_provider.build_p2p_twoshot
        locks = Mock()
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp).resolve()
            compiler = home / "tools/bisheng_compiler/bin"
            compiler.mkdir(parents=True)
            for tool in ("ccec", "ld.lld"):
                (compiler / tool).touch()
            header = home / "input.h"
            header.write_text("version 1")

            def compile_unit(command, **kwargs):
                if "-MF" in command:
                    path = Path(command[command.index("-MF") + 1])
                    dependency = header.as_posix().replace(" ", "\\ ")
                    path.write_text(f"mk_sdk: {dependency}")
                if "-o" in command:
                    Path(command[-1]).write_bytes(b"compiled")

            with (patch.dict(build.__globals__, fcntl=locks),
                  patch.object(subprocess, "run", side_effect=compile_unit) as invoke):
                binary = build(tmp, tmp)
                assert binary.parent.parent == home / "native_hccl_twoshot"
                assert build(tmp, tmp) == binary and invoke.call_count == 3
                binary.write_bytes(b"corrupt")
                assert build(tmp, tmp).read_bytes() == b"compiled" and invoke.call_count == 6
                header.write_text("version 2")
                assert build(tmp, tmp) != binary and invoke.call_count == 9
                header.write_text("version 2b")
                locks.flock.side_effect = lambda *_: header.write_text("version 3")
                with self.assertRaisesRegex(RuntimeError, "TwoShot compilation dependencies changed while waiting"):
                    build(tmp, tmp)
                assert not (home / "native_hccl").exists()

            def fail(command, *, stdout, **kwargs):
                stdout.write("x" * 8192 + "compiler diagnostic")
                raise subprocess.CalledProcessError(1, command)

            with tempfile.TemporaryDirectory() as fail_tmp, patch.object(subprocess, "run", side_effect=fail):
                with self.assertRaises(SdkBuildError) as caught:
                    build(fail_tmp, fail_tmp)
                diagnostic = Path(fail_tmp) / "native_hccl_twoshot" / "last.failed.log"
                self.assertIsInstance(caught.exception, RuntimeError)
                self.assertIsInstance(caught.exception.__cause__, subprocess.CalledProcessError)
                self.assertEqual(caught.exception.returncode, 1)
                self.assertEqual(caught.exception.cmd, caught.exception.__cause__.cmd)
                self.assertEqual(caught.exception.diagnostic, diagnostic.resolve())
                self.assertEqual(caught.exception.stderr, diagnostic.read_text()[-8192:])
                self.assertIn(str(diagnostic.resolve()), str(caught.exception))
                self.assertIn("compiler diagnostic", str(caught.exception))

    def test_legacy_blade_cannot_silently_drop_peer_placement(self):
        kernel = CollectiveKernel(
            entry="peer", artifact="peer.o", blocks=64, resources={}, domain=object(),
            inputs=[], input_names=[], outputs=[("sum", (64,), torch.bfloat16)], fixed_vector_lanes=True,
        )
        capture = Mock()
        with patch.object(collectives, "native_kernel_bundle", return_value=NS()) as bundle:
            with self.assertRaisesRegex(collectives.UnsupportedNativeCapture, "matching Blade"):
                collectives._emit_collective_node(capture, "peer", "cpu", None, None, kernel)
            self.assertTrue(bundle.call_args.args[1]["kernel"]["fixed_vector_lanes"])
            capture.record_collective.assert_not_called()

    def _fake_tensor(self, shape, *, dtype=torch.bfloat16, device="cpu"):
        n, sz = 1, torch.empty((), dtype=dtype).element_size()
        for d in shape:
            n *= d
        return NS(dtype=dtype, shape=shape, device=device, numel=lambda: n, element_size=lambda: sz)

    def _p2p_state(self, artifact, *, entry="mk_p2p_allreduce_bfloat16", addr=0x1000, regs=2):
        return dict(rank=0, local_ptr=None, peer_ptrs=[addr + i * 0x100 for i in range(8)],
                    imported_keys=[], artifact=artifact, entry=entry, resources={"regs": regs})

    def test_tier_vote_uses_host_control_group_without_device_allocation(self):
        dist = collectives_provider.dist
        world, cpu = NS(), NS()
        provider = self._make_provider(collectives_provider._AIV_QUERY_MODE, Path("."))
        provider._reference_group = lambda: world
        with (patch.object(dist, "is_initialized", return_value=True),
              patch.object(dist, "ProcessGroup", NS),
              patch.object(collectives_provider, "_control_group", return_value=cpu),
              patch.object(dist, "all_reduce") as reduce):
            tier = provider._agree_domain_tier(world, torch.bfloat16, True, 8 << 20, "meta")
        self.assertEqual(tier, 32)
        self.assertIs(reduce.call_args.kwargs["group"], cpu)
        self.assertEqual(reduce.call_args.args[0].device.type, "cpu")

    def _make_p2p_ipc_provider(self, root, *, world=2, **lib_overrides):
        p = self._make_provider(collectives_provider._AIV_QUERY_MODE, root)
        p.world, p._p2p_state, p._p2p_twoshot_state, p._p2p_top1_state, p._p2p_domain, p._p2p_metas = world, None, None, None, object(), {}
        defaults = {
            "malloc": Mock(side_effect=lambda _n, ref: (setattr(ref._obj, "value", 0x5000) or 0)),
            "memset": Mock(return_value=0), "set_import_pids": Mock(return_value=0),
            "enable_peer": Mock(return_value=0), "free": Mock(return_value=0), "close": Mock(return_value=0),
            "export": Mock(side_effect=lambda _p, _n, buf, _sz: (setattr(buf, "value", b"key0") or 0)),
            "get_bare_tgid": Mock(side_effect=lambda ref: (setattr(ref._obj, "value", 1234) or 0)),
            "import": Mock(side_effect=lambda _k, ref: (setattr(ref._obj, "value", 0x6000) or 0)),
        }
        for k, v in defaults.items():
            setattr(p._library, f"mk_p2p_{k}", lib_overrides.get(k, v))
        return p

    def _p2p_provider(self, root=Path(".")):
        provider = self._make_provider(collectives_provider._AIV_QUERY_MODE, root)
        provider._eligible, provider.aiv_allreduce = Mock(return_value=True), False
        return provider

    def test_small_tp8_mhc_post_uses_ordinary_oneshot_on_non_64_core_devices(self):
        provider = self._p2p_provider()
        provider._p2p_state = dict(
            rank=0, peer_ptrs=[0x1000 + i * 256 for i in range(8)],
            entry="oneshot", artifact=Path("oneshot.bin"), resources={},
        )
        provider._p2p_domain, provider._p2p_metas = object(), {}
        provider._p2p_mhc_post_binaries = {
            "oneshot": (Path("mhc.bin"), "fused", {}), "oneshot_row": (Path("row.bin"), "row", {}),
        }
        with (patch.object(collectives_provider, "_vector_core_count") as cores,
              patch.object(collectives_provider, "tensor_layout", return_value="ND"),
              collectives_provider.use_prepared_collectives(p2p_fixed_lanes=True, p2p_max_bytes=192 << 10)):
            for blocks in (54, 72):
                cores.return_value = blocks
                for rows in range(4, 9):
                    x = torch.empty(rows, 4096, dtype=torch.bfloat16)
                    group = object()
                    args = (x, x.new_empty(rows, 4, 4096), torch.empty(rows, 16), torch.empty(rows, 4), group)
                    reduce = provider.prepare_all_reduce(x, group, prepare_mhc_post=True)
                    self.assertEqual(reduce.blocks, min(blocks, 64))
                    self.assertIsNotNone(provider.prepare_mhc_post(x))
                    kernel = provider.prepare_all_reduce_mhc_post(*args)
                    self.assertEqual((kernel.entry, kernel.blocks), ("fused", min(blocks, 64)))
                    with self.assertRaises(NotImplementedError):
                        provider.prepare_all_reduce_mhc_post(*args, row_align=True)
            self.assertEqual(provider.p2p_channel(x, 72, 8), (None, 72))

    def test_tp8_verify_p2p_channels(self):
        for limit in (0, 2 << 20):
            with collectives_provider.override_p2p_max_bytes(192 << 10, p2p_twoshot_max_bytes=limit):
                for bs in range(1, 17):
                    for steps in range(1, 8):
                        rows = bs * (steps + 1)
                        src = torch.empty(rows, 4096, dtype=torch.bfloat16)
                        expected = "oneshot" if rows <= 24 else None
                        if limit and rows > 24:
                            expected = "oneshot" if rows % 2 else "twoshot"
                        with self.subTest(limit=limit, bs=bs, steps=steps):
                            self.assertEqual(NativeCollectives.p2p_channel(src, 64, 8), (expected, 64))
                            if expected:
                                self.assertTrue(NativeCollectives._mhc_post_ub_fits(expected, src.numel(), 64, 8))

    def test_p2p_oneshot_ub_budget_and_twoshot_policy_alignment(self):
        """Verify OneShot UB budget, disjoint OneShot/TwoShot policy thresholds, and 64-lane SDK fallback."""
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(collectives_provider, "_vector_core_count", return_value=64) as cores,
        ):
            root = Path(tmp)
            provider, group = self._p2p_provider(root), object()
            override = collectives_provider.override_p2p_max_bytes
            provider._p2p_domain, provider._p2p_metas = object(), {}
            with patch.object(provider, "_ensure_p2p", return_value={}), patch.object(provider, "_p2p_kernel", return_value="oneshot"):
                for blocks, kib, world, fits in ((32, 1280, 8, False), (64, 1280, 8, True), (8, 192, 4, True)):
                    cores.return_value, provider.world = blocks, world
                    with override(1280 * 1024):
                        src = torch.empty(kib * 512, dtype=torch.bfloat16)
                        if fits:
                            self.assertEqual(provider.prepare_all_reduce(src, group), "oneshot")
                        else:
                            with self.assertRaises(NotImplementedError):
                                provider.prepare_all_reduce(src, group)

            provider.world, cores.return_value = 8, 64
            def channel(path, address, regs):
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(b"kernel")
                return dict(rank=0, local_ptr=None, peer_ptrs=[address + i * 256 for i in range(8)],
                            imported_keys=[], artifact=path, entry="mk_" + path.stem, resources={"regs": regs})

            reduce = lambda rows, width=4096: provider.prepare_all_reduce(torch.empty(rows, width, dtype=torch.bfloat16), group)
            one, two = "mk_p2p_allreduce_bfloat16", "mk_p2p_allreduce_push_twoshot_bfloat16"
            provider._p2p_twoshot_domain, provider._p2p_twoshot_metas = object(), {}
            provider._p2p_state = channel(root / "p2p_allreduce_bfloat16.bin", 0x1000, 2)
            provider._p2p_twoshot_state = channel(root / "isolated/p2p_allreduce_push_twoshot_bfloat16.bin", 0x9000, 3)
            with override(192 << 10, p2p_twoshot_max_bytes=2 << 20):
                k1, k2 = reduce(24), reduce(96)
                self.assertEqual((k1.entry, reduce(48).entry, k2.entry), (one, two, two))
                self.assertTrue(k2.fixed_vector_lanes and not k2.sync_all and k2.domain is not k1.domain)
                with collectives_provider.use_prepared_collectives(p2p_fixed_lanes=True):
                    self.assertTrue(reduce(24).fixed_vector_lanes)
                with patch.object(provider, "_p2p_state", False), self.assertRaises(NotImplementedError):
                    reduce(24)
                with self.assertRaises(NotImplementedError):
                    reduce(320, 4096)
            cores.return_value, provider.aiv_allreduce = 72, True
            provider._aiv_parameters[torch.bfloat16, 24 * 4096, 72, 72] = (None, "sdk", 72, None, None, None)
            with override(192 << 10, p2p_twoshot_max_bytes=2 << 20), patch.object(torch, "npu", NS(device=lambda _: nullcontext()), create=True):
                self.assertEqual((reduce(24).entry, reduce(24).blocks), ("sdk", 72))

    def test_tp8_mhc_twoshot_uses_fused_binary_for_both_shard_widths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            provider = self._p2p_provider(root)
            provider.world = 8
            state = dict(rank=0, peer_ptrs=[0x1000 + i * 256 for i in range(8)])
            provider._p2p_twoshot_domain, provider._p2p_twoshot_metas = object(), {}
            fused = "mk_p2p_allreduce_push_twoshot_mhc_post_bfloat16"
            with (
                patch.object(collectives_provider, "_vector_core_count", return_value=64),
                patch.object(collectives_provider, "tensor_layout", return_value="ND"),
                patch.object(provider, "_ensure_p2p_twoshot", return_value=state),
                patch.object(provider, "_resolve_mhc_post_binary", return_value=(root / "mhc.bin", fused, {})) as resolve,
                collectives_provider.override_p2p_max_bytes(192 << 10, p2p_twoshot_max_bytes=2 << 20),
            ):
                for rows, shard in ((48, 384), (42, 336)):
                    x = torch.empty(rows, 4096, dtype=torch.bfloat16)
                    kernel = provider.prepare_all_reduce_mhc_post(
                        x, x.new_empty(rows, 4, 4096), torch.empty(rows, 16), torch.empty(rows, 4), object(),
                    )
                    resolve.assert_called_with("twoshot")
                    self.assertEqual(kernel.entry, fused)
                    self.assertEqual(x.numel() // (kernel.blocks * provider.world), shard)
                    self.assertEqual(kernel.inputs[0][8:12].tolist(), [0, x.numel(), 64, 8])

    def test_twoshot_import_rollback(self):
        """Verify TwoShot P2P IPC rollback disables the channel on exchange failure without leaking export keys."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact = root / "p2p_allreduce_push_twoshot_bfloat16.bin"
            artifact.write_bytes(b"kernel")
            group, events = object(), []
            provider = self._make_p2p_ipc_provider(
                root,
                close=Mock(side_effect=lambda _a: events.append("close") or 0),
                free=Mock(side_effect=lambda _a: events.append("free") or 0),
            )

            def gather(out, local, group=None):
                events.append("vote")
                peer = next(peers)
                if isinstance(peer, Exception):
                    raise peer
                out[:] = [local, peer]

            with (
                patch.multiple(collectives_provider, build_p2p_twoshot=Mock(return_value=artifact),
                               _toolkit=Mock(return_value=root), child_vector_resources=Mock(return_value={"aiv_type": 1})),
                patch.object(torch, "npu", NS(device=lambda _: nullcontext(), is_initialized=lambda: True), create=True),
                patch.multiple(collectives_provider.dist, get_rank=Mock(return_value=0), all_gather_object=Mock(side_effect=gather)),
            ):
                failure = RuntimeError("exchange failed for key1")
                for stage, votes, tail in (
                    (None, (False, True), ["vote", "free"]),
                    ("import_exchange", (failure,), []),
                    ("close_exchange", (False, False), ["vote"]),
                ):
                    peers = iter(((True, 1235, 1, b"key1"), True, *votes))
                    events.clear()
                    provider._p2p_twoshot_state = None
                    with self.subTest(stage=stage), self.assertLogs(collectives_provider.logger, "INFO") if stage else nullcontext() as logs:
                        assert provider._ensure_p2p_twoshot(group) is None and provider._p2p_twoshot_state is False
                        assert events == ["vote"] * 3 + ["close"] + tail
                        if stage:
                            self.assertIn(f"stage={stage}", " ".join(logs.output))
                            self.assertNotRegex(" ".join(logs.output), "key0|key1")

    def test_use_prepared_collectives_blocks_rank_local_initialization(self):
        group = Mock()
        with tempfile.TemporaryDirectory() as tmp:
            provider = self._make_provider(collectives_provider._AIV_QUERY_MODE, Path(tmp))
            provider._eligible, provider._new_group, provider._p2p_state = Mock(return_value=True), Mock(), None
            src = NS(dtype=torch.bfloat16, shape=(64, 6144), device=NS(type="npu", index=0), numel=lambda: 64 * 6144, element_size=lambda: 2)
            with patch.object(collectives_provider, "_vector_core_count", return_value=64), patch.object(collectives_provider.torch, "npu", NS(device=lambda _d: nullcontext(), current_device=lambda: 0), create=True), collectives_provider.use_prepared_collectives():
                self.assertIsNone(NativeCollectives.create(group))
                for prepare in (provider.prepare_all_reduce, provider.prepare_all_gather):
                    with self.subTest(prepare=prepare.__name__), self.assertRaises(NotImplementedError):
                        prepare(src, group)
            provider._new_group.assert_not_called()

    def test_close_retains_failed_p2p_handles_for_retry_and_mhc_opt_in(self):
        """Verify failed P2P cleanup can be retried idempotently (M4) and plain AllReduce does not prewarm MhcPost by default (L1)."""
        import ctypes

        p = self._make_provider(collectives_provider._AIV_QUERY_MODE, Path("."))
        lib = p._library = Mock()
        lib.mk_p2p_close.side_effect = lib.mk_p2p_free.side_effect = [1, 0]
        p._p2p_state, p._p2p_metas = {"local_ptr": ctypes.c_void_p(0x7000), "imported_keys": [b"peer_retry"]}, {}
        p.close()
        assert p._p2p_pending_keys == [b"peer_retry"] and len(p._p2p_pending_exports) == 1
        p.close()
        assert not p._p2p_pending_keys and not p._p2p_pending_exports

        # L1: prepare_all_reduce defaults to prepare_mhc_post=False.
        p._eligible, p._p2p_domain, p._p2p_metas = Mock(return_value=True), object(), {}
        p._p2p_state = self._p2p_state(Path("p2p.bin"), regs=0)
        src = self._fake_tensor((4, 4096), device=torch.device("cpu"))
        with patch.object(collectives_provider, "_vector_core_count", return_value=64), patch.object(p, "_resolve_mhc_post_binary") as resolve_mhc:
            p.prepare_all_reduce(src, object())
            resolve_mhc.assert_not_called()
            p.prepare_all_reduce(src, object(), prepare_mhc_post=True)
            resolve_mhc.assert_called_once_with("oneshot")

    def test_fast_cache_invalidates_when_transitive_header_changes(self):
        """Verify the SDK fast cache invalidates on transitive header changes (M6) and degrades gracefully on malformed JSON field types (N4)."""
        import hashlib, json

        build_mod = collectives_provider.build_sdk_hccl.__globals__
        with tempfile.TemporaryDirectory() as tmp:
            cache, root, dep = Path(tmp), Path(tmp) / "abc", Path(tmp) / "sdk_dep.h"
            root.mkdir(); dep.write_text("v1"); (root / "host.so").write_bytes(b"so")
            (root / "artifacts.json").write_text(json.dumps({"host.so": hashlib.sha256(b"so").hexdigest()}))
            (root / "dependencies.json").write_text(json.dumps([str(dep)]))
            build_mod["_record_fast_cache"](cache, "k1", "abc", root)
            assert build_mod["_lookup_fast_cache"](cache, "k1", ("host.so",)) == root
            dep.write_text("v2-longer")
            assert build_mod["_lookup_fast_cache"](cache, "k1", ("host.so",)) is None
            for bad_meta in ([[None, 0, 0]], [[str(dep), True, 0]], [[str(dep), 0, False]], [["", 0, 0]]):
                assert not build_mod["_deps_meta_valid"](bad_meta)
                (cache / "fast_index.json").write_text(json.dumps({"k_bad": {"root": "abc", "deps_meta": bad_meta}}))
                assert build_mod["_lookup_fast_cache"](cache, "k_bad", ("host.so",)) is None

    def test_h3_gloo_tier_agreement_and_subgroup_prevote(self):
        """Verify non-WORLD TP subgroups negotiate CCU tiers over the Gloo control plane via bind_control_group and abort before HCCL on per-rank setup failure (H3)."""
        class _FakeSubGroup:
            pass

        dev_group, cpu_group = _FakeSubGroup(), object()
        provider = self._make_provider(collectives_provider._AIV_QUERY_MODE, Path("."))
        provider._reference_group, provider.world = (lambda: dev_group), 2
        fake_backend = lambda g: "gloo" if g is cpu_group else "hccl"
        fake_ranks = lambda g: [2, 3]
        fake_npu_c = NS(_C=NS(_distributed_c10d=NS(ProcessGroupHCCL=NS(Options=Mock(return_value=NS())))))

        def _gather(peer_val, log=None):
            def _fn(out, local, group=None):
                self.assertIs(group, cpu_group)
                if log is not None:
                    log.append(local)
                out[:] = [local, peer_val]
            return _fn

        @contextmanager
        def _ctx(*, backend=fake_backend, ranks=fake_ranks, gather=None, verified=False, extra=()):
            with (
                patch.object(collectives_provider.dist, "is_initialized", return_value=True),
                patch.object(collectives_provider.dist, "ProcessGroup", _FakeSubGroup),
                patch.object(collectives_provider.dist, "get_backend", side_effect=backend),
                patch.object(collectives_provider.dist, "get_process_group_ranks", side_effect=ranks),
                patch.object(collectives_provider.dist, "all_reduce") as hccl_reduce,
                patch.object(collectives_provider.dist, "new_group") as new_group_mock,
                patch.object(collectives_provider.dist, "all_gather_object", side_effect=gather) if gather else nullcontext(),
                collectives_provider.bind_control_group(dev_group, cpu_group, verified=verified),
            ):
                yield hccl_reduce, new_group_mock

        with _ctx(gather=_gather(64)) as (hccl_reduce, _):
            self.assertEqual(provider._agree_domain_tier(dev_group, torch.bfloat16, True, 8 << 20, "npu:0"), 64)
            hccl_reduce.assert_not_called()

        # With an explicitly bound control group, never silently fall back to the device group for HCCL all_reduce if rank lookup fails.
        with _ctx(ranks=RuntimeError("ranks query failed")) as (hccl_reduce, _), \
                self.assertRaisesRegex(RuntimeError, "Bound Gloo control group does not match"):
            provider._agree_domain_tier(dev_group, torch.bfloat16, True, 8 << 20, "npu:0")
        hccl_reduce.assert_not_called()

        # Under a verified=True binding, use cpu_group over Gloo even if both get_backend and get_process_group_ranks raise.
        with _ctx(backend=RuntimeError("backend query failed"), ranks=RuntimeError("ranks query failed"),
                  gather=_gather(64), verified=True) as (hccl_reduce, _), \
                patch.object(collectives_provider.torch, "tensor", side_effect=AssertionError("must not allocate device tensor")):
            self.assertEqual(provider._agree_domain_tier(dev_group, torch.bfloat16, True, 8 << 20, "npu:0"), 64)
            hccl_reduce.assert_not_called()

        # Under verified=True, _new_group pre-votes over the verified cpu_group when rank lookup raises and aborts before HCCL.
        voted = []
        with _ctx(backend=RuntimeError("backend query failed"), ranks=RuntimeError("ranks query failed"),
                  gather=_gather(True, voted), verified=True) as (hccl_reduce, new_group_mock), \
                patch.object(collectives_provider, "torch_npu", fake_npu_c, create=True), \
                self.assertRaisesRegex(RuntimeError, "ranks query failed"):
            provider._new_group(dev_group, collectives_provider._CCU_SCHED_EXPANSION, 32)
        self.assertEqual(voted, [False])
        new_group_mock.assert_not_called(); hccl_reduce.assert_not_called()

        # For a non-WORLD subgroup, peer failure in _new_group aborts via Gloo pre-vote without calling dist.new_group or all_reduce.
        with _ctx(gather=_gather(False)) as (hccl_reduce, new_group_mock), \
                patch.object(collectives_provider.torch, "zeros", return_value=torch.zeros(1)), \
                patch.object(collectives_provider, "torch_npu", fake_npu_c, create=True), \
                self.assertRaisesRegex(RuntimeError, "TP peer failed local setup"):
            provider._new_group(dev_group, collectives_provider._CCU_SCHED_EXPANSION, 32)
        new_group_mock.assert_not_called(); hccl_reduce.assert_not_called()

    def test_m4_p2p_rollback_pending_and_unconfirmed_export_isolation(self):
        """Verify failed rollback imports are queued as pending, unconfirmed exports are not freed by close(), and free errors do not re-close closed keys (M4)."""
        import ctypes

        p = self._make_provider(collectives_provider._AIV_QUERY_MODE, Path("."))
        lib = p._library = Mock()
        lib.mk_p2p_close.return_value, lib.mk_p2p_free.side_effect = 0, RuntimeError("free failed")
        assert not p._cleanup_p2p(ctypes.c_void_p(0x9000), [b"k_closed"], record_pending=True)
        assert getattr(p, "_p2p_pending_keys", []) == [] and len(p._p2p_pending_exports) == 1

        p._p2p_pending_exports = []
        lib.mk_p2p_free.reset_mock(side_effect=True); lib.mk_p2p_free.return_value = 0
        p._retain_pending_p2p(ctypes.c_void_p(0xA000), unconfirmed_export=True)
        p.close()
        lib.mk_p2p_free.assert_not_called()
        assert len(p._p2p_unconfirmed_exports) == 1

        p2 = self._make_p2p_ipc_provider(Path("."), close=Mock(return_value=1))
        with tempfile.TemporaryDirectory() as tmp:
            art = Path(tmp) / "p2p.bin"; art.write_bytes(b"bin")
            peers = iter(((True, 1235, 1, b"key1"), True, False, False))
            with (patch.multiple(collectives_provider, build_p2p_twoshot=Mock(return_value=art), _toolkit=Mock(return_value=Path(tmp)), child_vector_resources=Mock(return_value={"aiv_type": 1})),
                  patch.object(torch, "npu", NS(device=lambda _: nullcontext(), is_initialized=lambda: True), create=True),
                  patch.multiple(collectives_provider.dist, get_rank=Mock(return_value=0), all_gather_object=Mock(side_effect=lambda out, loc, group=None: out.__setitem__(slice(None), [loc, next(peers)])))):
                assert p2._ensure_p2p_twoshot(object()) is None
        assert p2._p2p_pending_keys == [b"key1"] and len(p2._p2p_unconfirmed_exports) == 1
        p2._library.mk_p2p_free.assert_not_called()
        p2.close()
        p2._library.mk_p2p_free.assert_not_called()

    def test_p2p_fatal_device_error_propagates_after_cleanup(self):
        """#6: P2P channel setup distinguishes unsupported ACLRT codes (degrade) from fatal error codes/OOM (cleanup then raise across ranks) across local, peer, PID, and import stages."""
        group, peer_ok = object(), (True, 1235, 1, b"peer")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "p2p_allreduce_bfloat16.bin").write_bytes(b"p2p")

            def _make_base_provider(**lib_overrides):
                return self._make_p2p_ipc_provider(root, **lib_overrides)

            with (
                patch.object(collectives_provider, "child_vector_resources", return_value={"regs": 2}),
                patch.object(collectives_provider.dist, "get_rank", return_value=0),
                patch.object(collectives_provider.torch, "npu", NS(device=lambda _d: nullcontext(), is_initialized=lambda: True), create=True),
            ):
                def _run(p, peers, err_regex=None):
                    it = iter(peers)
                    with (patch.object(collectives_provider.dist, "all_gather_object",
                                       side_effect=lambda out, loc, group=None: out.__setitem__(slice(None), [loc, next(it)])),
                          self.assertRaisesRegex(RuntimeError, err_regex) if err_regex else nullcontext()):
                        return p._ensure_p2p(group)

                # 1) ACL_ERROR_RT_FEATURE_NOT_SUPPORT (207000) degrades gracefully by returning None.
                p_unsup = _make_base_provider(malloc=Mock(return_value=207000))
                self.assertIsNone(_run(p_unsup, (peer_ok,)))
                self.assertFalse(p_unsup._p2p_state)

                # 2) Local fatal codes (100001/207001)/MemoryError, peer fatal, PID setup failure, and peer import failure clean up and raise across ranks.
                for overrides, peers, regex, expect_free in (
                    (dict(malloc=Mock(return_value=100001)), (peer_ok,), "fatal device error during local export", False),
                    (dict(malloc=Mock(return_value=207001)), (peer_ok,), "fatal device error during local export", False),
                    (dict(malloc=Mock(side_effect=MemoryError("device oom"))), (peer_ok,), "fatal device error during local export", False),
                    ({}, ((False, "fatal"),), "fatal device error during local export", True),
                    (dict(set_import_pids=Mock(return_value=507001)), (peer_ok, True), "fatal device error during PID setup", True),
                    (dict(enable_peer=Mock(return_value=507001)), (peer_ok, True, True, True), "fatal device error during peer import", True),
                    (dict(**{"import": Mock(return_value=507002)}), (peer_ok, True, True, True), "fatal device error during peer import", True),
                ):
                    p = _make_base_provider(**overrides)
                    _run(p, peers, regex)
                    self.assertFalse(p._p2p_state)
                    if expect_free:
                        p._library.mk_p2p_free.assert_called_once()

                # 3) Duplicate-enable status 207015 from enable_peer still establishes the channel.
                state = _run(_make_base_provider(enable_peer=Mock(return_value=207015)), (peer_ok, True, True))
                self.assertIsNotNone(state)
                self.assertEqual(state["peer_ptrs"], [0x5000, 0x6000])

    def test_resolve_mhc_post_binary_propagates_fatal_device_error(self):
        """#8: _resolve_mhc_post_binary must propagate fatal device/OOM errors instead of silently caching False."""
        with tempfile.TemporaryDirectory() as tmp:
            p = self._make_provider(collectives_provider._AIV_QUERY_MODE, Path(tmp))
            p._mhc_post_binaries = {}
            with (
                patch.object(collectives_provider, "build_p2p_mhc_post", side_effect=MemoryError("device oom")),
                patch.object(collectives_provider, "_toolkit", return_value=Path(tmp)),
                self.assertRaises(MemoryError),
            ):
                p._resolve_mhc_post_binary("oneshot")
            self.assertNotIn("oneshot", p._mhc_post_binaries)

    def test_new_group_post_warmup_gloo_vote_on_single_rank_sync_failure(self):
        """A single-rank synchronize() failure during _new_group warmup must exchange status over Gloo before raising."""
        provider = self._make_provider(collectives_provider._AIV_QUERY_MODE, Path("."))
        dev_group, cpu_group, hccl_group = object(), object(), object()
        fake_npu_c = NS(_C=NS(_distributed_c10d=NS(ProcessGroupHCCL=NS(Options=lambda: NS()))))

        for sync_side_effect, peer_second_vote, expect_regex in (
            (RuntimeError("async device fault"), True, "async device fault"),
            (None, False, "TP peer failed HCCL communicator warmup"),
        ):
            votes = []
            second_peer = iter((True, peer_second_vote))
            destroy_mock = Mock()

            def _gather(out, local, group=None):
                votes.append((group is cpu_group, local))
                out[:] = [local, next(second_peer)]

            with (
                patch.object(collectives_provider.dist, "is_initialized", return_value=True),
                patch.object(collectives_provider.dist, "get_process_group_ranks", return_value=[0, 1]),
                patch.object(collectives_provider.dist, "new_group", return_value=hccl_group),
                patch.object(collectives_provider.dist, "all_reduce"),
                patch.object(collectives_provider.dist, "destroy_process_group", destroy_mock),
                patch.object(collectives_provider.dist, "all_gather_object", side_effect=_gather),
                patch.object(collectives_provider.torch, "zeros", return_value=torch.zeros(1)),
                patch.object(collectives_provider.torch, "npu", NS(synchronize=Mock(side_effect=sync_side_effect)), create=True),
                patch.object(collectives_provider, "torch_npu", fake_npu_c, create=True),
                collectives_provider.bind_control_group(dev_group, cpu_group, verified=True),
                self.assertRaisesRegex(RuntimeError, expect_regex),
            ):
                provider._new_group(dev_group, collectives_provider._CCU_SCHED_EXPANSION, 32)
            self.assertEqual(votes, [(True, True), (True, sync_side_effect is None)])
            destroy_mock.assert_called_once_with(hccl_group)

    def test_mhc_post_reuse_only_and_sinkhorn_vocab_ag_contracts(self):
        from sgl_npu_mega.models.glm53_flash import glm53_flash_session as sess
        from sgl_npu_mega.operators.collectives import build as cbuild

        for key in ("mhc_row_moe", "twoshot_mhc_post_moe", "mhc_row_pre4_rms", "mhc_row_pre4_moe_rms",
                    "mhc_row_pre4_smx", "mhc_row_pre4_moe_smx", "mhc_row_pre4_dmx", "add_rms_dmx", "moe_add_rms_smx", "vocab_ag_fp32"):
            self.assertIn(key, cbuild._P2P_BINARY_SPECS)
        for bad_kw in (dict(row_align=False, fuse_pre4=True, sinkhorn_tail="rms"), dict(row_align=False, fuse_moe=True),
                       dict(row_align=True, fuse_pre4=True, sinkhorn_tail=None), dict(row_align=True, fuse_pre4=True, fuse_moe=True, sinkhorn_tail="dmx")):
            with self.assertRaises(ValueError):
                cbuild.build_p2p_mhc_post(Path("."), Path("."), **bad_kw)
        for fuse_moe, tail in ((False, "rms"), (True, "rms"), (True, "dmx")):
            with self.assertRaises(ValueError):
                cbuild.build_p2p_add_rms("/tmp", "/tmp", fuse_moe=fuse_moe, tail_mode=tail)
        self.assertTrue((Path(cbuild.__file__).with_name("sources") / cbuild._P2P_BINARY_SPECS["vocab_ag_fp32"][0]).is_file())
        self.assertTrue(NativeCollectives._p2p_vocab_ag_ub_fits(48, 19360, 64, 8) and NativeCollectives._p2p_vocab_ag_ub_fits(96, 19360, 64, 8) and not NativeCollectives._p2p_vocab_ag_ub_fits(129, 19360, 64, 8))
        sess._VERIFIED_P2P_VOCAB_AG_READY = True
        sess.clear_verified_tp_control_group("Verify")
        self.assertFalse(sess.verified_p2p_vocab_ag_ready())

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            provider = self._p2p_provider(root)
            provider.world = 8
            provider._p2p_state = dict(rank=0, peer_ptrs=[0x1000 + i * 256 for i in range(8)])
            provider._p2p_domain, provider._p2p_metas = object(), {}
            with (
                patch.object(collectives_provider, "build_p2p_mhc_post") as builder,
                collectives_provider.use_prepared_collectives(p2p_fixed_lanes=True, p2p_max_bytes=192 << 10),
            ):
                self.assertIsNone(provider._resolve_mhc_post_binary("oneshot_row_pre4_rms"))
                builder.assert_not_called()
                self.assertNotIn("oneshot_row_pre4_rms", provider.__dict__.get("_p2p_mhc_post_binaries", {}))

            rows = 6
            routed, shared = torch.empty(rows * 8, 4096, dtype=torch.bfloat16), torch.empty(rows, 4096, dtype=torch.bfloat16)
            weights, inv = torch.empty(rows, 8, dtype=torch.float32), torch.empty(rows * 8, dtype=torch.int32)
            res, h_res, h_post = torch.empty(rows, 4, 4096, dtype=torch.bfloat16), torch.empty(rows, 16), torch.empty(rows, 4)
            phi, alpha, bias, gamma = torch.empty(24, 16384), torch.empty(3), torch.empty(24), torch.empty(4096, dtype=torch.bfloat16)

            @contextmanager
            def _env(resolver, max_b=192 << 10):
                with (patch.object(collectives_provider, "_vector_core_count", return_value=64), patch.object(collectives_provider, "tensor_layout", return_value="ND"),
                      patch.object(provider, "_p2p_channel_state", return_value=(provider._p2p_state, provider._p2p_metas, provider._p2p_domain, True)),
                      patch.object(provider, "_resolve_mhc_post_binary", side_effect=resolver),
                      collectives_provider.override_p2p_max_bytes(max_b, p2p_twoshot_max_bytes=2 << 20)):
                    yield

            with _env(lambda v: (root / f"{v}.bin", collectives_provider._MHC_POST_SPECS[v][1], {"regs": 1})):
                for mode, use_moe, exp_out in (("rms", False, 2), ("smx", True, 4), ("dmx", False, 6)):
                    k = provider.prepare_all_reduce_mhc_post(shared, res, h_res, h_post, object(), row_align=True, next_phi=phi,
                                                             moe_finalize=(routed, shared, weights, inv) if use_moe else None,
                                                             sinkhorn_tail=(mode, alpha, bias, gamma, 1e-5, 1e-6, 1e-5))
                    self.assertEqual(len(k.outputs), exp_out)
                for bad_kw in (dict(row_align=True, next_phi=phi), dict(row_align=True, moe_finalize=(routed, shared.clone(), weights, inv)),
                               dict(row_align=False, next_phi=phi, sinkhorn_tail=("rms", alpha, bias, gamma, 1e-5, 1e-6, 1e-5)),
                               dict(row_align=True, next_phi=phi, sinkhorn_tail=("dmx", alpha, bias, gamma, 1e-5, 1e-6, 0.0))):
                    with self.assertRaises(NotImplementedError):
                        provider.prepare_all_reduce_mhc_post(shared, res, h_res, h_post, object(), **bad_kw)
            with _env(lambda _: None, max_b=0), self.assertRaisesRegex(NotImplementedError, "disabled"):
                provider.prepare_p2p_vocab_allgather_fp32(torch.empty(6, 19360, dtype=torch.bfloat16), object())

            x1 = torch.empty(1, 4096, dtype=torch.bfloat16)
            r8, w8, inv8 = torch.empty(8, 4096, dtype=torch.bfloat16), torch.empty(1, 8, dtype=torch.float32), torch.empty(8, dtype=torch.int32)
            for bad_s in (float("inf"), float("nan"), 1e39):
                with patch.object(collectives_provider, "_vector_core_count", return_value=64), patch.object(collectives_provider, "tensor_layout", return_value="ND"), self.assertRaises(NotImplementedError):
                    provider.prepare_all_reduce_add_rms(x1, x1, gamma, 1e-5, object(), tail_mode="smx", moe_finalize=(r8, x1, w8, inv8, bad_s))

            src_dir = root / "src"
            src_dir.mkdir()
            tpl, hdr, host_cpp = src_dir / "p2p_vocab_allgather_fp32.cpp.in", src_dir / "p2p_channel_layout.h", src_dir / "tiling.cpp"
            tpl.write_text("// v\n", encoding="utf-8")
            hdr.write_text("// l1\n", encoding="utf-8")
            host_cpp.write_text("// h1\n", encoding="utf-8")
            k1 = cbuild._fast_cache_key(root, src_dir, {tpl: tpl.read_bytes()}, (), (), (), include_host=False, extra_headers=(hdr,))
            host_cpp.write_text("// h2\n", encoding="utf-8")
            k2 = cbuild._fast_cache_key(root, src_dir, {tpl: tpl.read_bytes()}, (), (), (), include_host=False, extra_headers=(hdr,))
            hdr.write_text("// l2\n", encoding="utf-8")
            k3 = cbuild._fast_cache_key(root, src_dir, {tpl: tpl.read_bytes()}, (), (), (), include_host=False, extra_headers=(hdr,))
            self.assertTrue(k1 == k2 and k1 != k3)


if __name__ == "__main__":
    unittest.main()
