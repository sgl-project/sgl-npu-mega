"""在单卡租约内检查 GLM-5.3-Flash 路由变化后 W2 是否复用了错误的任务。"""

import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch_npu"), "需要 Ascend 950 单卡环境")
class GroupedMlpReplayTests(unittest.TestCase):
    def test_dense_plan_rebuilt_on_replay(self):
        self._check_replay((384, 768, 1024), sparse=False)

    def test_sparse_projection_replay(self):
        self._check_replay((40, 48, 56, 64), sparse=True)

    @staticmethod
    def _routes(rows, sparse):
        if not sparse:
            # 满表覆盖每核第十项、最后一行和跨 32 行边界，再切到大量空专家。
            full = [rows - 287] + [1] * 287
            hot = [0] * 280 + [rows // 8] * 8
            yield from (full, hot, full[::-1], full)
            return

        # 同图切换单波、尾波的三档列切分、单专家跨 32 行分块，再回到单波。
        for active in (32, 33, 40, 41, 45, 46, rows, 1, 8, 32):
            if active <= rows:
                pairs = [[i * 4, 1] for i in range(active)]
                pairs[-1] = [287, rows - active + 1]
                yield pairs + [[0, 0]] * (288 - active)

    def _check_replay(self, sizes, *, sparse):
        import torch
        import torch_npu

        from sgl_npu_mega.integration.policy import open_native_capture
        from sgl_npu_mega.models.glm53_flash.glm53_flash_ops import _expert_ops
        from sgl_npu_mega.operators.ascendc.mx_ops import try_clipped_swiglu_mx, try_grouped_mlp

        if torch.npu.device_count() != 1:
            self.skipTest("需要单卡隔离")
        torch.npu.set_device(0)
        torch.manual_seed(731)
        device = torch.device("npu:0")
        fp8 = torch.float8_e4m3fn

        def quantize(rows, width):
            x = torch.randn((rows, width), device=device, dtype=torch.bfloat16) * 0.125
            q, s = torch_npu.npu_dynamic_mx_quant(x, dst_type=fp8, scale_alg=1)
            return q, s.view(torch.float8_e8m0fnu).reshape(rows, width // 64, 2)

        def weights(n, k):
            q, s = quantize(288 * n, k)
            nz = torch_npu.npu_format_cast(q.reshape(288, n, k), 29)
            return nz.transpose(1, 2), s.reshape(288, n, k // 64, 2).transpose(1, 2)

        w13, s13 = weights(512, 4096)
        w2, s2 = weights(4096, 256)
        group_list_type = 2 if sparse else 1
        for rows in sizes:
            with self.subTest(rows=rows):
                q, s = quantize(rows, 4096)
                counts = torch.zeros((288, 2) if sparse else (288,), dtype=torch.int64, device=device)
                extra_ops = {"npu::npu_grouped_matmul": _expert_ops(rows // 8)}
                with open_native_capture(extra_native_ops=extra_ops) as cap:
                    gu = torch_npu.npu_grouped_matmul(
                        [q], [w13], scale=[s13], per_token_scale=[s],
                        group_list=counts, split_item=3, group_type=0, group_list_type=group_list_type,
                        output_dtype=torch.bfloat16, scale_dtype=torch_npu.float8_e8m0fnu,
                        per_token_scale_dtype=torch_npu.float8_e8m0fnu,
                    )[0]
                    a, scale = try_clipped_swiglu_mx(gu, capture=cap)
                    ref = torch_npu.npu_grouped_matmul(
                        [a], [w2], scale=[s2], per_token_scale=[scale],
                        group_list=counts, split_item=3, group_type=0, group_list_type=group_list_type,
                        output_dtype=torch.bfloat16, scale_dtype=torch_npu.float8_e8m0fnu,
                        per_token_scale_dtype=torch_npu.float8_e8m0fnu,
                    )[0]
                    actual = try_grouped_mlp(cap, q, s, w13, s13, w2, s2, counts)
                    self.assertIsNotNone(actual)
                    cap.retain_output(ref)
                    cap.retain_output(actual)
                rt = cap.build(device_id=0)
                try:
                    for distribution in self._routes(rows, sparse):
                        counts.copy_(torch.tensor(distribution, dtype=torch.int64, device=device))
                        rt.run()
                        torch.npu.synchronize()
                        self.assertTrue(torch.equal(actual.view(torch.int16), ref.view(torch.int16)))
                finally:
                    rt.close()


if __name__ == "__main__":
    unittest.main()
