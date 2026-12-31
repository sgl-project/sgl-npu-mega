import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from sgl_npu_mega.models.dsv41_flash.pack_cache import PackCache, default_cache_base


class PackCacheTest(unittest.TestCase):
    def setUp(self):
        self._old = os.environ.get("SGLANG_NPU_DSV41_PACK_CACHE")

    def tearDown(self):
        if self._old is None:
            os.environ.pop("SGLANG_NPU_DSV41_PACK_CACHE", None)
        else:
            os.environ["SGLANG_NPU_DSV41_PACK_CACHE"] = self._old

    def test_roundtrip_and_flag_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "ckpt"
            model.mkdir()
            (model / "model.safetensors.index.json").write_text('{"weight_map": {}}', encoding="utf-8")
            cache_root = Path(tmp) / "cache"
            os.environ["SGLANG_NPU_DSV41_PACK_CACHE"] = str(cache_root)
            flags = {"normal_attn_pa": True, "indexed_hybrid": True, "fused_index_q": True}
            cache = PackCache.open(model, 3, world=8, flags=flags)
            self.assertIsNotNone(cache)
            weight = torch.arange(8, dtype=torch.uint8)
            cache.save_layer(0, {"b": weight})
            loaded = cache.load_layer(0, torch.device("cpu"))
            self.assertTrue(torch.equal(loaded["b"], weight))

            other = PackCache.open(
                model, 3, world=8, flags={**flags, "normal_attn_pa": False}
            )
            self.assertIsNone(other.load_layer(0, torch.device("cpu")))

    def test_shard_replacement_invalidates_fingerprint(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "ckpt"
            model.mkdir()
            shard = model / "model-00001-of-00001.safetensors"
            shard.write_bytes(b"v1-weights")
            (model / "model.safetensors.index.json").write_text(
                '{"weight_map": {"layers.0.weight": "model-00001-of-00001.safetensors"}}',
                encoding="utf-8",
            )
            os.environ["SGLANG_NPU_DSV41_PACK_CACHE"] = str(Path(tmp) / "cache")
            flags = {"normal_attn_pa": True}
            first = PackCache.open(model, 0, world=8, flags=flags)
            self.assertIsNotNone(first)
            first.save_layer(0, {"b": torch.arange(4, dtype=torch.uint8)})
            self.assertIsNotNone(first.load_layer(0, torch.device("cpu")))

            # Replace shard in place while keeping index.json untouched.
            shard.write_bytes(b"v2-weights-longer")
            second = PackCache.open(model, 0, world=8, flags=flags)
            self.assertIsNotNone(second)
            self.assertNotEqual(first.root, second.root)
            self.assertIsNone(second.load_layer(0, torch.device("cpu")))

    def test_disabled_cache(self):
        os.environ["SGLANG_NPU_DSV41_PACK_CACHE"] = "0"
        self.assertIsNone(PackCache.open("/no/such/model", 0, world=8, flags={}))

    def test_default_cache_skips_small_tmp(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
            model = Path(tmp) / "weights" / "ckpt"
            model.mkdir(parents=True)
            spacious = model.parent / ".dsv41_pack_cache"

            def free_bytes(path):
                if Path(path).resolve() == spacious.resolve():
                    return 400 * 1024**3
                return 0

            with mock.patch(
                "sgl_npu_mega.models.dsv41_flash.pack_cache._free_bytes",
                side_effect=free_bytes,
            ):
                chosen = default_cache_base(model)
            self.assertEqual(chosen, spacious)

    def test_readonly_cache_falls_back_or_disables_gracefully(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "ckpt"
            model.mkdir()
            fallback = Path(tmp) / "fallback"
            os.environ["SGLANG_NPU_DSV41_PACK_CACHE"] = str(Path(tmp) / "readonly")

            def writable(path):
                return Path(path) == fallback

            with (
                mock.patch(
                    "sgl_npu_mega.models.dsv41_flash.pack_cache._writable_dir",
                    side_effect=writable,
                ),
                mock.patch(
                    "sgl_npu_mega.models.dsv41_flash.pack_cache.default_cache_base",
                    return_value=fallback,
                ),
            ):
                cache = PackCache.open(model, 0, world=8, flags={})
            self.assertIsNotNone(cache)
            self.assertTrue(str(cache.root).startswith(str(fallback)))

            with (
                mock.patch(
                    "sgl_npu_mega.models.dsv41_flash.pack_cache._writable_dir",
                    return_value=False,
                ),
                mock.patch(
                    "sgl_npu_mega.models.dsv41_flash.pack_cache.default_cache_base",
                    return_value=None,
                ),
            ):
                self.assertIsNone(PackCache.open(model, 0, world=8, flags={}))

    def test_undersized_sibling_selects_spacious_alternative(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "weights" / "ckpt"
            model.mkdir(parents=True)
            sibling = model.parent / ".dsv41_pack_cache"
            alt = Path(tmp) / "big_disk" / "dsv41_pack_cache"
            os.environ.pop("SGLANG_NPU_DSV41_PACK_CACHE", None)

            def free_bytes(path):
                return 400 * 1024**3 if Path(path) == alt else 1 * 1024**3

            with (
                mock.patch(
                    "sgl_npu_mega.models.dsv41_flash.pack_cache._candidate_cache_bases",
                    return_value=[sibling, alt],
                ),
                mock.patch(
                    "sgl_npu_mega.models.dsv41_flash.pack_cache._free_bytes",
                    side_effect=free_bytes,
                ),
            ):
                chosen = default_cache_base(model)
                cache = PackCache.open(model, 0, world=8, flags={"k": 1})
            self.assertEqual(chosen, alt)
            self.assertIsNotNone(cache)
            self.assertTrue(cache.writable)
            self.assertTrue(str(cache.root).startswith(str(alt)))

    def test_all_low_space_disables_new_writes_but_allows_valid_reads(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "weights" / "ckpt"
            model.mkdir(parents=True)
            (model / "model.safetensors.index.json").write_text(
                '{"weight_map": {}}', encoding="utf-8"
            )
            sibling = model.parent / ".dsv41_pack_cache"
            alt = Path(tmp) / "alt_cache"
            flags = {"normal_attn_pa": True}

            # 1) Cold all-low-space setup: default_cache_base and PackCache.open disable writes.
            os.environ.pop("SGLANG_NPU_DSV41_PACK_CACHE", None)
            with (
                mock.patch(
                    "sgl_npu_mega.models.dsv41_flash.pack_cache._candidate_cache_bases",
                    return_value=[sibling, alt],
                ),
                mock.patch(
                    "sgl_npu_mega.models.dsv41_flash.pack_cache._free_bytes",
                    return_value=1 * 1024**3,
                ),
            ):
                self.assertIsNone(default_cache_base(model))
                self.assertIsNone(PackCache.open(model, 0, world=8, flags=flags))

            # 2) Pre-warm via explicit user override (kept separate from auto space check).
            os.environ["SGLANG_NPU_DSV41_PACK_CACHE"] = str(sibling)
            warm = PackCache.open(model, 0, world=8, flags=flags)
            self.assertIsNotNone(warm)
            self.assertTrue(warm.writable)
            expected = torch.tensor([1, 2, 3, 4], dtype=torch.uint8)
            warm.save_layer(0, {"b": expected})

            # 3) Automatic open under all-low-space reuses valid cache read-only, skipping writes.
            os.environ.pop("SGLANG_NPU_DSV41_PACK_CACHE", None)
            with (
                mock.patch(
                    "sgl_npu_mega.models.dsv41_flash.pack_cache._candidate_cache_bases",
                    return_value=[sibling, alt],
                ),
                mock.patch(
                    "sgl_npu_mega.models.dsv41_flash.pack_cache._free_bytes",
                    return_value=1 * 1024**3,
                ),
            ):
                ro = PackCache.open(model, 0, world=8, flags=flags)
            self.assertIsNotNone(ro)
            self.assertFalse(ro.writable)
            loaded = ro.load_layer(0, torch.device("cpu"))
            self.assertIsNotNone(loaded)
            self.assertTrue(torch.equal(loaded["b"], expected))
            ro.save_layer(1, {"b": expected})
            self.assertFalse(ro.layer_path(1).exists())

    def test_collective_pack_cache_recovers_from_single_rank_missing_layer(self):
        from sgl_npu_mega.models.dsv41_flash import target as dsv41_target

        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "ckpt"
            model.mkdir()
            (model / "model.safetensors.index.json").write_text(
                '{"weight_map": {}}', encoding="utf-8"
            )
            cache_root = Path(tmp) / "cache"
            os.environ["SGLANG_NPU_DSV41_PACK_CACHE"] = str(cache_root)
            flags = {"normal_attn_pa": True, "indexed_hybrid": True, "fused_index_q": True}
            world = 8
            n_layers = 2
            required = {"b", "sb"}

            def _cold_pack(layer_id: int, rank: int) -> dict[str, torch.Tensor]:
                base = layer_id * 100 + rank
                return {
                    "b": torch.arange(base, base + 4, dtype=torch.uint8),
                    "sb": torch.arange(base + 10, base + 14, dtype=torch.uint8),
                }

            def _run_tp8_startup(
                *, disabled_ranks: set[int] = frozenset(), fail_save_rank: int | None = None
            ):
                caches = [
                    None
                    if r in disabled_ranks
                    else PackCache.open(model, r, world=world, flags=flags)
                    for r in range(world)
                ]
                outputs = {r: {} for r in range(world)}
                repacked_layers = []
                for layer_id in range(n_layers):
                    # First pass determines each rank's local hit, simulating the TP8 MIN barrier.
                    pre_votes = [
                        (
                            caches[r] is not None
                            and (c := caches[r].load_layer(layer_id, torch.device("cpu")))
                            is not None
                            and required <= c.keys()
                        )
                        for r in range(world)
                    ]
                    agreed = all(pre_votes)
                    seen_votes: list[bool] = []

                    def _barrier_vote(local: bool) -> bool:
                        seen_votes.append(bool(local))
                        return agreed

                    results = []
                    with mock.patch.object(dsv41_target, "all_admit", side_effect=_barrier_vote):
                        for r in range(world):
                            results.append(
                                dsv41_target._collective_layer_cache_load(
                                    caches[r], layer_id, torch.device("cpu"), required
                                )
                            )
                    self.assertEqual(len(seen_votes), world)
                    hits = [hit for hit, _ in results]
                    self.assertEqual(len(set(hits)), 1)
                    if hits[0]:
                        for r in range(world):
                            outputs[r][layer_id] = results[r][1]
                    else:
                        # Unused cached tensors on locally-hitting ranks must be released.
                        for r in range(world):
                            self.assertIsNone(results[r][1])
                        repacked_layers.append(layer_id)
                        for r in range(world):
                            packed = _cold_pack(layer_id, r)
                            outputs[r][layer_id] = packed
                            if caches[r] is not None and caches[r].writable:
                                if fail_save_rank == r:
                                    caches[r].writable = False
                                else:
                                    caches[r].save_layer(layer_id, packed)
                return caches, outputs, repacked_layers

            # Warm all 8 ranks x 2 layers (cold pack).
            caches, cold_out, repacked = _run_tp8_startup()
            self.assertEqual(repacked, [0, 1])

            # Remove only rank 3's layer 1 file; layer 0 hits cache, layer 1 repacks on all 8 ranks.
            caches[3].layer_path(1).unlink()
            _, warm_out, repacked_after_unlink = _run_tp8_startup(fail_save_rank=5)
            self.assertEqual(repacked_after_unlink, [1])
            for r in range(world):
                for layer_id in range(n_layers):
                    for key in required:
                        self.assertTrue(
                            torch.equal(warm_out[r][layer_id][key], cold_out[r][layer_id][key])
                        )

            # Even if one rank disables caching completely, all 8 ranks still vote and repack cleanly.
            _, disabled_out, repacked_disabled = _run_tp8_startup(disabled_ranks={6})
            self.assertEqual(repacked_disabled, [0, 1])
            for r in range(world):
                for layer_id in range(n_layers):
                    for key in required:
                        self.assertTrue(
                            torch.equal(disabled_out[r][layer_id][key], cold_out[r][layer_id][key])
                        )


if __name__ == "__main__":
    unittest.main()
