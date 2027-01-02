# GLM-5.3-Flash NPU MegaKernel — Test Report

- Date: 2027-01-02 (UTC)
- Hardware / stack: Ascend950DT x 8 (TP 8); SGLang with [NPU MegaKernel interface](https://github.com/sgl-project/sglang/pull/51708), `bladert 0.3.2.*`, `CANN 9.2.0`, `sgl-kernel-npu 2026.11.0.post4`
- Model: GLM-5.3-Flash (`Glm5NextForConditionalGeneration` / `Glm5NextForConditionalGenerationNextN`, W8A8 MXFP8), KV cache `fp8_e4m3`, page size 512
- Sampling / cache: greedy (`temperature=0`, `top_k=1`), prompt seed 42, Radix Cache enabled (`ENABLE_RADIX_CACHE=1`), shared-prefix prefill cache warm-up for 128K pure-decode perf
- `sglang_spec` denotes the SGLang native speculative baseline; `mega_spec_fused_draft` denotes the MegaKernel target verify + fused NextN draft stack

## 1. CPU gate and packaging

| Check | Command | Result |
| --- | --- | --- |
| Wheel build, install and clean-environment validation | `bash scripts/build.sh` / `cmake --build` | pass (17 new / 19 total AscendC kernels, `enabled_kernels.txt` manifest and P2P `compiler_ub=0 / dynamic_ub=0` audit verified) |
| CPU unit gate | `python3 scripts/ci/unit_tests.py` | 228 passed, 491 subtests passed (27 unit test files, 0 failures) |
| Host contract (strict) | `SGLANG_NPU_MEGA_HOST_CONTRACT=1 python3 -m pytest tests/unit/test_sglang_contract.py -q` | 13 passed in 13.35 s |

## 2. GSM8K accuracy and decode speed

GSM8K 4-shot, greedy decoding (`temperature=0`, `top_k=1`, `seed=42`), Radix Cache enabled (`ENABLE_RADIX_CACHE=1`), FP8 E4M3 KV cache, client concurrency equal to `BS`. `Steady TPOT` (`itl_p50 / accept_length`, ms) and `Steady TPS` (`1000 / Steady TPOT`) isolate prefill-free steady-state decode latency/throughput. Across all tables below, `mega_spec_fused_draft` `Steady TPOT`, `Steady TPOT Reduction`, and `Steady TPS` are normalized by same-node `sglang_spec` `accept_length` (`MK_itl_p50 / Native_accept_length`, equivalent to comparing per-step `ITL p50` directly); `MTP 5` `BS=1/4/8/16` rows reflect the latest stack (`bladert cea6b3e08`, patched SGLang, and this PR head).

### MTP 5 (GSM8K-200 & GSM8K-1319)

| Dataset | BS | Accuracy `sglang_spec` | Accuracy `mega_spec_fused_draft` | Accept length `sglang_spec` | Accept length `mega_spec_fused_draft` | Steady TPOT ms `sglang_spec` | Steady TPOT ms `mega_spec_fused_draft` (Norm) | Steady TPOT Reduction (Accept-Len Norm) | Steady TPS `sglang_spec` | Steady TPS `mega_spec_fused_draft` (Norm) |
| --- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GSM8K-200 | 1 | 99.00% (198/200) | 99.00% (198/200) | 4.48 | 4.48 | 4.39 | **1.75** | **-60.2% (2.51x)** | 227.8 | **572.8** |
| GSM8K-200 | 4 | 99.00% (198/200) | 99.00% (198/200) | 4.48 | 4.44 | 5.49 | **3.11** | **-43.4% (1.77x)** | 182.2 | **321.7** |
| GSM8K-200 | 8 | 99.00% (198/200) | 99.00% (198/200) | 4.50 | 4.44 | 6.31 | **3.78** | **-40.1% (1.67x)** | 158.5 | **264.5** |
| GSM8K-200 | 16 | 99.00% (198/200) | 99.00% (198/200) | 4.49 | 4.48 | 7.87 | **5.17** | **-34.3% (1.52x)** | 127.0 | **193.5** |
| GSM8K-1319 | 16 | 97.35% (1284/1319) | 97.27% (1283/1319) | 4.53 | 4.54 | 7.77 | **5.50** | **-29.2% (1.41x)** | 128.8 | **181.7** |

Note: `MTP 5` `GSM8K-200` `BS=1/4/8/16` rows reflect the latest PR head (`19` AscendC kernels, `unparsed = 0`, 8/8 static graph hits, zero fallback); raw `Steady TPOT` values are `1.745 ms` (`BS=1`, Node A cross-check `1.715 ms`), `3.134 ms` (`BS=4`), `3.829 ms` (`BS=8`), and `5.175 ms` (`BS=16`, Node A cross-check `5.101 ms`). The `GSM8K-1319`, `MTP 7`, `128K`, memory, and `models/glm52/` tables below are retained from the earlier baseline commit (`1dcc4fa7`, McNemar `p = 1.000` on GSM8K-1319).

### MTP 7 (GSM8K-200)

| Dataset | BS | Accuracy `sglang_spec` | Accuracy `mega_spec_fused_draft` | Accept length `sglang_spec` | Accept length `mega_spec_fused_draft` | Steady TPOT ms `sglang_spec` | Steady TPOT ms `mega_spec_fused_draft` (Norm) | Steady TPOT Reduction (Accept-Len Norm) | Steady TPS `sglang_spec` | Steady TPS `mega_spec_fused_draft` (Norm) |
| --- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GSM8K-200 | 1 | 99.00% (198/200) | 99.00% (198/200) | 5.02 | 5.04 | 4.34 | **2.07** | **-52.3% (2.10x)** | 230.2 | **483.5** |
| GSM8K-200 | 4 | 99.00% (198/200) | 99.00% (198/200) | 5.01 | 5.04 | 5.23 | **3.38** | **-35.4% (1.55x)** | 191.2 | **295.8** |
| GSM8K-200 | 8 | 99.00% (198/200) | 99.00% (198/200) | 5.00 | 5.04 | 6.48 | **4.28** | **-33.9% (1.51x)** | 154.3 | **233.4** |
| GSM8K-200 | 16 | 99.00% (198/200) | 99.00% (198/200) | 5.01 | 5.01 | 8.03 | **5.64** | **-29.8% (1.42x)** | 124.5 | **177.3** |

## 3. Long-context 128K performance

Synthetic long-context decode (`ISL=131072`, `OSL=1024`, `ctx=139264`, `MTP=5`, FP8 E4M3 KV, `ENABLE_RADIX_CACHE=1`, `BENCH_SHARED_PREFIX=1`, greedy `seed=42`). All runs completed with zero failed requests (`8/0` and `16/0` ok) and 8/8 ranks hitting static graph capture and replay. `Steady TPOT` and `Steady TPS` for `mega_spec_fused_draft` are normalized by same-node `sglang_spec` `accept_length`.

| Node | BS | Accept length `sglang_spec` | Accept length `mega_spec_fused_draft` | ITL p50 ms `sglang_spec` | ITL p50 ms `mega_spec_fused_draft` | TPOT ms `sglang_spec` | TPOT ms `mega_spec_fused_draft` | Steady TPOT ms `sglang_spec` | Steady TPOT ms `mega_spec_fused_draft` (Norm) | Steady TPOT Reduction (Accept-Len Norm) | Steady TPS `sglang_spec` | Steady TPS `mega_spec_fused_draft` (Norm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Node B | 8 | 3.10 | 3.40 | 30.2 | **20.4** | 9.80 | **6.10** | 9.74 | **6.58** | **-32.5% (1.48x)** | 102.7 | **152.0** |
| Node A | 8 | 3.12 | 3.31 | 30.7 | **20.8** | 12.00 | **7.50** | 9.83 | **6.66** | **-32.2% (1.48x)** | 101.8 | **150.1** |
| Node A | 16 | 3.13 | 3.26 | 37.1 | **26.5** | 12.40 | **9.40** | 11.85 | **8.46** | **-28.6% (1.40x)** | 84.4 | **118.1** |

## 4. Memory usage vs. baseline

Same-node paired measurement on Ascend 950DT x 8 (96 GiB/card, `mem_fraction_static=0.65`, `ctx=32768`, `graph_bs=[1, 4, 8]`, `MTP=5`, `fp8_e4m3` KV cache). Weights are zero-copy shared (`40.13 GB` target + `2.31 GB` draft, `+0.00 GB` overhead).

| Metric | `sglang_spec` (Baseline) | `mega_spec_fused_draft` (This PR) | Delta |
| --- | ---: | ---: | ---: |
| KV Cache `max_total_num_tokens` (Target `14.07 GB` + Draft `1.28 GB`) | 2,447,360 | 2,447,360 | **0.00%** |
| Post-ready live HBM (`npu-smi` avg / max across 8 cards) | 66.06 / 66.29 GiB | 68.08 / 68.31 GiB | +2.02 / +2.02 GiB |
| BS=8 decode peak HBM (`4196 -> 256 x 8`, `npu-smi` avg / max) | 67.82 / 68.05 GiB | 69.04 / 69.78 GiB | +1.22 / +1.74 GiB |

## 5. GLM-5.3 (`models/glm52/`) non-regression

Atlas A5 TP8, MTP 5, `mega_spec_fused_draft` (same-node paired `Steady TPOT` in ms vs upstream baseline `8f9c4a92`; `models/glm52/` untouched, 8/8 static graph hits across all points):

| BS (Ctx) | ISL / OSL | Upstream Steady TPOT (ms) | This PR Steady TPOT (ms) | Delta |
| --- | --- | ---: | ---: | ---: |
| 1 (256K) | 1024/1024 / 4096/2048 / 16384/1024 | 6.64 / 5.31 / 6.67 | 6.70 / 5.33 / 6.67 | +0.9% / +0.5% / 0.0% |
| 4 (64K) | 1024/1024 / 4096/2048 / 16384/1024 | 9.65 / 7.91 / 9.09 | 9.68 / 7.93 / 9.09 | +0.3% / +0.3% / 0.0% |
| 8 (32K) | 1024/1024 / 4096/2048 / 16384/1024 | 11.89 / 10.68 / 11.51 | 11.74 / 10.66 / 11.27 | -1.3% / -0.2% / -2.0% |
| 16 (16K) | 1024/1024 / 4096/2048 | 15.27 / 14.55 | 15.30 / 14.61 | +0.2% / +0.4% |

Scope notes: covers Ascend 950DT TP 8 greedy serving with FP8 E4M3 KV cache on CANN 9.2.0; BF16 KV end-to-end latency, CANN 9.2.1 hardware runs, non-TP8, multi-node, and non-greedy sampling are outside this report.
