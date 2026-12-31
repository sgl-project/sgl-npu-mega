# DeepSeek-V4.1-Flash NPU MegaKernel — Test Report

- Date: 2026-12-31 (UTC)
- Hardware / stack: Ascend950DT x 8 (TP 8, 96 GiB HBM/NPU), CANN 9.2.0 (`B060` on A5-9 for §3 GSM8K accuracy, `B061` on A5-3 for §4 `1K/4K` pure-decode performance, `B050` on A5-10 for §1 build/unit/contract, §2 operator/E2E checks, §4 `128K/1K` performance, and §5 `128K` memory); SGLang with [NPU MegaKernel interface](https://github.com/sgl-project/sglang/pull/51708), `bladert 0.3.2.dev20261218` (`SCHEDULING_MODE=static`), `sgl-npu-mega 0.3.2`
- Model: `DeepSeek-V4.1-Flash-1214` (native FP8/FP4 checkpoint, TP 8, KV cache `bfloat16`, page size 128, `context_length=8192` for §3 / `1K–4K` §4 and `135168` for `128K/1K` §4 and §5), DSPARK speculative decoding (`gamma=5`, verify width `6`)
- Sampling / cache: greedy (`temperature=0`, `top_k=1`), prompt seed 42, Radix Cache enabled (`ENABLE_RADIX_CACHE=1`), shared-prefix prefill cache warm-up for pure-decode perf (`99.71%` KV hit at `1K`, `99.93%` at `4K`, `99.9977%` at `128K`)
- `sglang_spec` baseline runs with `SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1`; `mega_spec_no_fuse_draft` runs with `SGLANG_ENABLE_OVERLAP_PLAN_STREAM=0` (both `scripts/launch.sh` defaults)

## 1. CPU gate and lint

| Check | Command | Result |
| --- | --- | --- |
| Wheel build and payload validation | `bash scripts/build.sh -c` | pass (`sgl_npu_mega-0.3.2-cp312-cp312-linux_aarch64.whl`, `1.76 MB`; bundles GLM-5.3 `ascendc_ops.so` + 2 `.o`, 4 runtime `operators/runtime/fused_ops/lib{moe,moe_mb,pa_kv_bridge,dsv41_opcmd}.so`, and 27 BladeRT ABI-4 `dsv41_*.o` ELFs) |
| CPU unit gate | `python3 scripts/ci/unit_tests.py` | 215 passed, 189 subtests passed in 27.2 s on Ascend 950 device stack (against `#51708` contract); GitHub Actions CPU-only runner (`Unit Test/unit`) passing |
| Lint (errors only) | `pylint --rcfile=.pylintrc --disable=all --enable=E --disable=import-error sgl_npu_mega scripts/ci/unit_tests.py tests/e2e tests/operators` and `--disable=import-error,no-member tests/unit` | 0 errors (`10.00/10`) |

## 2. Device cases

| Case | Command | Result |
| --- | --- | --- |
| BladeRT ABI-4 descriptor, 4-topology 1-segment DAG & compiled artifact gate | `python3 tests/operators/test_dsv41_bladert_ops.py --npu` | 6 passed in 0.01 s (verified 4 runtime `.so` and 27/27 BladeRT ABI-4 `.o` ELFs, Draft SB/MB 9-node and Target 40L SB 114-node / MB 113-node 1-segment DAGs, causal/non-causal SWA flags, and `TAIL_FLAG_TOP16`) |
| Server smoke (DSPARK target verify + draft, `BS=1/4/8`): `/health`, greedy completions across `BS=1/4/8`, 8-rank BladeRT dispatch, zero tracebacks | `MODEL=<ckpt> E2E_MODE=mega_spec_no_fuse_draft python3 -m pytest tests/e2e/test_dsv41_flash_server.py -v` | 1 passed, 3 subtests passed (`BS=1/4/8`) in 444.7 s on A5-10 (`dsv41_flash_bladert_target` + `dsv41_flash_bladert_draft` dispatched on 8/8 ranks, zero tracebacks; non-greedy eager fallback via `libmoe_mb.so` also verified) |
| Host contract (strict): plugin surface, 4 registered model architectures (GLM-5.3 + DeepSeek-V4.1-Flash), host NPU hook modules, and private host/BladeRT surfaces (`#51708`) | `SGLANG_NPU_MEGA_HOST_CONTRACT=1 python3 -m pytest tests/unit/test_sglang_contract.py -v` | 7 passed in 10.3 s |

Architecture notes:
- **BS=1 specialized vs. multi-batch kernels:** `BS=1` uses dedicated single-batch BladeRT ABI-4 kernels (`dsv41_target_attn_*_sb.o`, `dsv41_target_moe_sb.o`, `dsv41_draft_{attn,ffn,tail}_sb.o`, `libmoe.so`), while `BS>=2` uses multi-batch kernels (`dsv41_target_attn_normal_mb*.o`, `dsv41_attn_normal_mb_hc.o`, `dsv41_{target,draft}_moe_mb.o`, `dsv41_draft_tail_mx4_mb.o`, `libmoe_mb.so`), avoiding a `+13.4%–14.6%` (`+0.59 ms/step`) `BS=1` latency regression observed when routing `BS=1` through multi-batch kernels.
- **Open-source attribution:** The DeepSeek-V4.1-Flash native AscendC operators draw architectural inspiration from `yanghaomai/tpot41`, adapted here for SGLang paged-attention KV layout, TP8 multi-batch serving (BS 1–8), BladeRT ABI-4 static scheduling, `op_host`/`op_kernel` tiling separation, and unified CMake packaging.

## 3. GSM8K accuracy

GSM8K 4-shot, first 200 questions of the test split, greedy (`temperature=0`, `top_k=1`), Radix Cache enabled (`ENABLE_RADIX_CACHE=1`; note `README.md` / `scripts/launch.sh` default to `--disable-radix-cache` for cold-start runs), DSPARK `gamma=5` (verify width `6`), client concurrency equal to `BS`. All four `BS` points (1, 2, 4, 8) were measured on a single homogeneous node (**A5-9, `CANN 9.2.0 B060`**). `Steady TPOT` (`chunk_itl_p50 / accept_length`, ms) and `Steady TPS` (`1000 / Steady TPOT`) isolate prefill-free pure decode latency/throughput; `TPOT p50/p99`, `TTFT p50`, and `Decode TPS` (`1000 / TPOT p50`) are measured from the same run.

### DSPARK (`gamma=5`) — A5-9 (`CANN 9.2.0 B060`)

| BS | Accuracy `sglang_spec` | Accuracy `mega_spec_no_fuse_draft` | Accept length `sglang_spec` | Accept length `mega_spec_no_fuse_draft` | Steady TPOT ms `sglang_spec` | Steady TPOT ms `mega_spec_no_fuse_draft` | Steady TPS `sglang_spec` | Steady TPS `mega_spec_no_fuse_draft` | TPOT p50 ms `sglang_spec` | TPOT p50 ms `mega_spec_no_fuse_draft` | TPOT p99 ms `sglang_spec` | TPOT p99 ms `mega_spec_no_fuse_draft` | TTFT p50 ms `sglang_spec` | TTFT p50 ms `mega_spec_no_fuse_draft` | Decode TPS `sglang_spec` | Decode TPS `mega_spec_no_fuse_draft` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 98.50 (197/200) | 98.00 (196/200) | 4.25 | 4.23 | 4.12 | 1.04 | 242.8 | 966.2 | 4.13 | 1.02 | 6.10 | 1.38 | 229.5 | 160.1 | 241.9 | 984.3 |
| 2 | 97.50 (195/200) | 98.00 (196/200) | 4.24 | 4.23 | 4.52 | 1.47 | 221.1 | 679.6 | 5.98 | 2.51 | 13.62 | 4.41 | 243.1 | 165.1 | 167.2 | 398.6 |
| 4 | 97.00 (194/200) | 97.50 (195/200) | 4.27 | 4.24 | 5.10 | 1.99 | 196.2 | 502.2 | 9.78 | 5.21 | 21.75 | 9.55 | 279.9 | 199.2 | 102.3 | 192.1 |
| 8 | 97.50 (195/200) | 98.50 (197/200) | 4.22 | 4.29 | 6.07 | 2.67 | 164.9 | 374.8 | 14.37 | 9.16 | 23.16 | 15.20 | 549.4 | 375.8 | 69.6 | 109.2 |

## 4. Performance

Shared-prefix Radix Cache warmed before each point (`ENABLE_RADIX_CACHE=1`; prefill KV hits verified at `99.71%` for `1024/1024`, `99.93%` for `4096/2048`, and `99.9977%` for `131072/1024`; decode 100% live; greedy `temperature=0`, `top_k=1`, seed 42; DSPARK `gamma=5`). `1024/1024` and `4096/2048` were measured on A5-3 (`CANN 9.2.0 B061`, `context_length=8192`) and `131072/1024` on A5-10 (`CANN 9.2.0 B050`, `context_length=135168`, `MEM=0.80`). `TPOT ms` and `Decode TPS` are raw per-request metrics; `Steady TPOT ms` (`itl_p50 / accept_length`) and `Steady TPS` (`1000 / Steady TPOT`) use each stack's own measured accept length (consistent with §3) to isolate prefill-free pure decode throughput without crediting unemitted tokens.

### DSPARK (`gamma=5`)

| BS | ISL/OSL | Accept length `sglang_spec` | Accept length `mega_spec_no_fuse_draft` | TPOT ms `sglang_spec` | TPOT ms `mega_spec_no_fuse_draft` | Steady TPOT ms `sglang_spec` | Steady TPOT ms `mega_spec_no_fuse_draft` | Decode TPS `sglang_spec` | Decode TPS `mega_spec_no_fuse_draft` | Steady TPS `sglang_spec` | Steady TPS `mega_spec_no_fuse_draft` | Steady Ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1024/1024 | 2.69 | 2.60 | 6.53 | 1.69 | 6.52 | 1.69 | 153.2 | 590.5 | 153.3 | 591.0 | 3.86x |
| 1 | 4096/2048 | 2.54 | 2.90 | 6.96 | 1.53 | 6.95 | 1.53 | 143.7 | 652.2 | 143.8 | 652.4 | 4.54x |
| 1 | 131072/1024 | 2.64 | 2.76 | 6.72 | 1.89 | 6.71 | 1.89 | 148.8 | 529.9 | 149.0 | 530.6 | 3.56x |
| 2 | 1024/1024 | 2.77 | 2.69 | 7.35 | 2.40 | 6.96 | 2.32 | 136.0 | 416.1 | 143.7 | 430.8 | 3.00x |
| 2 | 4096/2048 | 2.66 | 2.82 | 7.29 | 2.28 | 7.24 | 2.24 | 137.2 | 438.9 | 138.2 | 445.8 | 3.23x |
| 2 | 131072/1024 | 2.75 | 2.90 | 7.05 | 3.05 | 7.03 | 2.79 | 141.9 | 327.4 | 142.3 | 358.3 | 2.52x |
| 4 | 1024/1024 | 2.68 | 2.67 | 8.12 | 3.52 | 8.14 | 3.21 | 123.1 | 284.1 | 122.8 | 311.5 | 2.54x |
| 4 | 4096/2048 | 2.71 | 2.71 | 8.50 | 3.19 | 8.03 | 3.21 | 117.6 | 313.2 | 124.5 | 311.6 | 2.50x |
| 4 | 131072/1024 | 2.79 | 2.57 | 7.85 | 4.90 | 7.87 | 4.60 | 127.3 | 204.3 | 127.0 | 217.6 | 1.71x |
| 8 | 1024/1024 | 2.68 | 2.67 | 10.70 | 4.41 | 9.56 | 4.31 | 93.4 | 226.6 | 104.7 | 232.2 | 2.22x |
| 8 | 4096/2048 | 2.80 | 2.74 | 9.10 | 4.64 | 9.15 | 4.32 | 109.9 | 215.5 | 109.2 | 231.7 | 2.12x |
| 8 | 131072/1024 | 2.76 | 2.93 | 9.38 | 6.21 | 9.46 | 6.18 | 106.7 | 161.0 | 105.7 | 161.9 | 1.53x |

Across all 12 points (`BS=1, 2, 4, 8 × {1024/1024, 4096/2048, 131072/1024}`), `mega_spec_no_fuse_draft` delivers `2.12x–4.54x` Steady TPS speedup at `1K–4K` (`591.0–652.4 tok/s/user` at `BS=1`, `231.7–232.2 tok/s/user` at `BS=8`) and `1.53x–3.56x` Steady TPS speedup at `128K/1K` (`530.6 tok/s/user` at `BS=1` through `161.9 tok/s/user` at `BS=8`), with precomputed RoPE tables dynamically sized to `min(max_position_embeddings, max(131072, context_len + 64))`.

## 5. Memory usage vs. baseline

Paired HBM (`npu-smi info`, `96.0 GiB`/NPU x 8 = `768 GiB` total, `CONTEXT_LENGTH=135168`, `MEM=0.80`, `CUDA_GRAPH_BS=1,2,4,8`, `ENABLE_RADIX_CACHE=1`) and Host RAM (`/proc/*/status` `VmRSS` / `VmHWM` across all server processes / 8 TP workers) measured on **A5-10 (`CANN 9.2.0 B050`)** during `BS=8` `131072/1024` serving.

| Milestone / Metric (per NPU unless noted) | `sglang_spec` | `mega_spec_no_fuse_draft` | Delta |
| --- | ---: | ---: | ---: |
| Target + Draft weights loaded (`TP0` SGLang, GB) | 67.72 + 1.15 | 67.72 + 1.15 | 0.00 |
| KV Cache pool (`TP0` usage GB / `max_total_num_tokens`) | 3.23 / 2,968,704 | 3.30 / 3,032,832 | +0.07 / +2.16% |
| MK weight replacement (freed MoE -> Target -> Draft, GiB) | — | 37.53 -> 74.32 -> 77.60 | — |
| Target graph capture (`BS=1,2,4,8`, GB / elapsed) | 1.32 / 254.8 s | 2.05 / 268.9 s | +0.73 GB |
| Draft graph capture (`BS=1,2,4,8`, GB / elapsed) | 0.19 / 1.0 s | 2.24 / 12.3 s | +2.05 GB |
| Final post-capture `available_gpu_mem` (`min..max`, GB) | 16.78..17.07 | 13.99..14.32 | -2.79 GB |
| **Post-ready live HBM (`npu-smi` avg / max, GiB)** | **79.00 / 79.22** | **81.78 / 82.01** | **+2.78 / +2.79** |
| **Active BS=8 `128K/1K` decode peak HBM (`npu-smi` avg / max, GiB)** | **87.55 / 93.59** | **94.04 / 95.73** | **+6.49 / +2.13** |
| Host RAM post-ready sum `VmRSS` (all procs, GiB) | 29.29 | 30.06 | +0.77 |
| Host RAM BS=8 peak sum `VmRSS` / `VmHWM` (GiB) | 30.16 / 250.07 | 30.87 / 243.77 | +0.71 / -6.30 |

Steady-state HBM overhead is `+2.78 / +2.79 GiB/NPU` (`+2.9%` of 96 GiB) with zero loss in KV cache capacity (`3,032,832` vs `2,968,704` tokens, `swa_tokens=34,048`): `Dsv41TargetRuntime` frees `37.53 GiB/rank` of SGLang's 320-padded Target MoE weights before allocating sym-288 packed Target weights (hitting `40/40` PackCache in `9.4 s`), keeping Target capture delta to `+0.73 GB` while Draft MK adds `+2.05 GB`. Active `BS=8` `128K/1K` serving completes with zero OOM at `MEM=0.80` (`95.73` vs `93.59 GiB` max HBM) and lowers Host RAM peak `VmHWM` by `6.30 GiB` (`243.77` vs `250.07 GiB`).

Scope notes: covers TP 8 greedy serving on Ascend 950DT at `context_length=8192` and `135168` (`128K/1K`) with DSPARK `gamma=5`; other ISL/OSL combinations, bounded SWA replay (`request_window`), `SGLANG_NPU_SHARE_DSPARK_GRAPH_POOL=1`, non-TP8, multi-node, and non-greedy sampling (which fails closed to SGLang native execution) are outside this report.
