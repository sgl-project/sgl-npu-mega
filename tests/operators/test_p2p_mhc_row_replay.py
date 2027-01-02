"""Run with torchrun --nproc-per-node=8 on one leased Ascend 950 node."""

import os
import unittest
from contextlib import ExitStack


@unittest.skipUnless(os.environ.get("WORLD_SIZE") == "8" and "LOCAL_RANK" in os.environ,
                     "requires a TP8 torchrun job")
class RowReplayTests(unittest.TestCase):
    def test_alternating_six_and_eight_rows(self):
        import torch
        import torch.distributed as dist
        import torch_npu  # noqa: F401
        from bladert.graph.native import load_native

        from sgl_npu_mega.integration.policy import open_native_capture
        from sgl_npu_mega.operators.collectives import try_record_all_reduce_mhc_post
        from sgl_npu_mega.operators.collectives.provider import (
            NativeCollectives, override_p2p_max_bytes, use_prepared_collectives,
        )
        from sgl_npu_mega.paths import ensure_operator_home

        rank = int(os.environ["LOCAL_RANK"])
        torch.npu.set_device(rank)
        device = torch.device("npu", rank)
        ensure_operator_home()
        load_native()
        with ExitStack() as stack, torch.no_grad():
            dist.init_process_group("hccl")
            stack.callback(dist.destroy_process_group)
            group = dist.group.WORLD
            provider = NativeCollectives.create(group)
            self.assertIsNotNone(provider)
            stack.callback(provider.close)
            torch.manual_seed(143)
            source = torch.zeros((8, 4096), dtype=torch.bfloat16, device=device)
            residual = torch.randn((8, 4, 4096), dtype=torch.bfloat16, device=device)
            h_res = torch.softmax(torch.randn((8, 4, 4), device=device), dim=-1)
            post = torch.rand((8, 4), device=device)
            phi = torch.randn((24, 16384), device=device) * 0.02
            alpha = torch.full((3,), 0.2, device=device)
            bias = torch.zeros(24, device=device)
            gamma = torch.ones_like(source[0])
            tail = ("dmx", alpha, bias, gamma, 1e-5, 1e-5, 1e-5)
            with override_p2p_max_bytes(65536):
                provider.prepare_all_reduce(source, group)
                self.assertIsNotNone(provider.prepare_mhc_row_align(source, fuse_pre4=True, sinkhorn_tail="dmx"))

            graphs = {}
            for rows in (6, 8):
                args = (source[:rows], residual[:rows], h_res[:rows], post[:rows])
                with use_prepared_collectives(p2p_fixed_lanes=True, p2p_max_bytes=65536):
                    with open_native_capture() as capture:
                        out = try_record_all_reduce_mhc_post(
                            capture, *args, group.group_name, row_align=True, next_phi=phi, sinkhorn_tail=tail,
                        )
                        self.assertIsNotNone(out)
                        for tensor in out:
                            capture.retain_output(tensor)
                runtime = capture.build(device_id=rank)
                stack.callback(runtime.close)
                graphs[rows] = runtime, out

            # Eight rows use all lanes. The first six rows must agree in both
            # launch orders, including after an odd number of reduced-width calls.
            torch.manual_seed(830 + rank)
            for order in ((6, 8), (8, 6), (6, 6, 8), (8, 8, 6)) * 4:
                source.normal_(0, 0.25)
                for rows in order:
                    graphs[rows][0].run()
                torch.npu.synchronize()
                for actual, full in zip(graphs[6][1], graphs[8][1], strict=True):
                    self.assertTrue(torch.equal(actual.view(torch.uint8), full[:6].view(torch.uint8)))
            dist.barrier()


if __name__ == "__main__":
    unittest.main()
