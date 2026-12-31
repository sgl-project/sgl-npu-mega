# Environment Variables

Runtime and build environment variables read or enforced by `sgl-npu-mega`.

## 1. Plugin mode, routing, and warmup

| Variable | Default | Reader | Description |
| --- | --- | --- | --- |
| `SGLANG_NPU_MK_DRAFT_DECODE` | `1` | `integration/policy.py`, `models/dsv41_flash/` | Enable MegaKernel execution for NextN / DSPARK draft (boolean via `env_flag(..., strict=True)`; must be enabled when fused draft is enabled). |
| `SGLANG_NPU_FUSE_DRAFT_DECODE` | `1` | `integration/policy.py` | Fused whole-round draft when true, stepwise single-step draft when false (boolean via `env_flag(..., strict=True)`). |
| `SGLANG_NPU_MK_TP_VOTE` | `replicated` | `integration/binding.py` | Per-step TP vote policy (`replicated`, `auto`, or `always`; parsed via `env_choice`, PD decode forces `always`). |
| `SGLANG_NPU_MK_STAGE_PREWARM` | `1` | `integration/graph_backend.py` | Prewarm serving metadata staging after capture (boolean via `env_flag(..., default=True)`). |
| `SGLANG_NPU_MK_SESSION_WARMUP` | `1` | `integration/graph_backend.py` | Replay each Session once on temporary KV before publication (boolean via `env_flag(..., default=True)`). |
| `SGLANG_NPU_MK_SESSION_WARMUP_COUNT` | `1` | `integration/graph_backend.py` | Number of capture-time warmup replays (non-negative integer). |
| `MK_PROFILE_FOLLOW_SGLANG` | `1` | `integration/profile_follow.py` | Follow SGLang `/start_profile` / `/stop_profile` windows to capture BladeRT traces (boolean via `env_flag(..., strict=True)`). |
| `SGLANG_PROFILE_V2` | `0` | `integration/profile_follow.py` | Host SGLang v2 profiler switch; when enabled, `profile_follow` disables itself cleanly because only SGLang v1 profiling is supported. |
| `MK_PROFILE_MAX_STEPS` | `2` | `integration/profile_follow.py` | Max MK steps captured per profile-follow window (unsigned integer; `0` disables step limit). |
| `MK_PROFILE_DIR` | `<operator_home>/tools/profile` | `integration/graph_registry.py` | Directory for legacy `dag_nodes_*.txt` dumps. |
| `MK_FUSED_DRAFT`, `SGLANG_ASCEND_DRAFT_MODE` | Unset (retired) | `integration/policy.py` | Retired switches; setting either raises `ValueError` directing callers to `SGLANG_NPU_FUSE_DRAFT_DECODE`. |

## 2. Host and BladeRT contract

| Variable | Default | Reader | Description |
| --- | --- | --- | --- |
| `SGLANG_PLUGINS` | Unset | SGLang `srt/plugins` | Plugin allowlist; when set, must include `npu_megakernel`. |
| `SGLANG_ENABLE_OVERLAP_PLAN_STREAM` | `0` | `integration/binding.py` | Must be `0` for MegaKernel admission (set to `0` by `scripts/launch.sh`). |
| `SGLANG_ENABLE_EMBED_REPLICATION` | `1` (launch) | SGLang embedding layer | Input embeddings must be replicated across TP ranks. |
| `SCHEDULING_MODE` | `static` | `bladert` / `integration/policy.py` | BladeRT scheduling mode on Ascend 950 (`static` or `dynamic`; read once at import). |
| `MK_CACHE_DIR` | `${XDG_CACHE_HOME:-~/.cache}/megakernel` | `bladert` | Persistent native sub-function compilation cache root. |
| `MK_DISABLE_MEMORY_REUSE` | Unset | `bladert` | Set to `1` to disable intra-graph/workspace memory reuse. |
| `MK_LOG_PATH` | Unset | `bladert` | Host C++ runtime `PK_ERR` log path (split per PID). |

## 3. DeepSeek-V4.1-Flash fused AscendC megakernels

`scripts/launch.sh` enables the DeepSeek-V4.1-Flash megakernel and DSPARK serving
defaults for `dsv41_flash` MegaKernel modes while leaving `sglang_spec` untouched.
Every switch can be overridden in the environment.

| Variable | Default | Reader | Description |
| --- | --- | --- | --- |
| `SGLANG_NPU_DSV41_LIB_DIR` | Auto (wheel `operators/runtime/fused_ops`, then `output/ascendc/fused_ops`) | `models/dsv41_flash/weights.py` | Override directory containing compiled DeepSeek-V4.1-Flash runtime `lib*.so` libraries (`libmoe.so`, `libmoe_mb.so`, `libpa_kv_bridge.so`, `libdsv41_opcmd.so`). |
| `SGLANG_NPU_DSV41_PACK_CACHE` | Auto (`>=320 GiB` free: sibling -> `~/.cache` -> `/tmp`) | `models/dsv41_flash/pack_cache.py` | Per-rank disk cache directory for packed TP8 target weights (`0`/`off`/`false` disables caching; automatic mode disables writes when all candidates lack free space while reusing valid caches read-only; explicit paths override space selection). |
| `SGLANG_NPU_SHARE_DSPARK_GRAPH_POOL` | `0` (`launch.sh`) | `models/dsv41_flash/bridge.py` | Must be `0` for DeepSeek-V4.1-Flash admission because SGLang #59147 pool sharing reverses Target/Draft capture order. |
| `DSPARK_BLOCK_SIZE` | Checkpoint or `5` | `scripts/launch.sh` | DSPARK speculative block size (gamma); sets `--speculative-dspark-block-size` and verify window `gamma + 1`. |
| `SGLANG_NPU_DSV41_BLADERT_TARGET` | `1` | `models/dsv41_flash/graph_strategy.py` | Enable 0-break 1-segment BladeRT execution for 40L Target Verify (`BS=1,2,4,8`); set `0` to fall back to native NPUGraph. |
| `SGLANG_NPU_DSV41_BLADERT_DRAFT` | `1` | `models/dsv41_flash/graph_strategy.py` | Enable 0-break 1-segment BladeRT execution for 3-Stage DSPARK Draft (`BS=1,2,4,8`); set `0` to fall back to native NPUGraph. |
| `SGLANG_NPU_DSV41_BLADERT_TARGET_MIN_BS` | `1` | `models/dsv41_flash/target.py` | Minimum batch size routed to BladeRT Target Verify (default `1` covers all `BS=1..8`). |
| `SGLANG_NPU_DSV41_BLADERT_DRAFT_MIN_BS` | `1` | `models/dsv41_flash/draft.py` | Minimum batch size routed to BladeRT DSPARK Draft (default `1` covers all `BS=1..8`). |
| `SGLANG_NPU_DSV41_BLADERT_SYNC_ALL` | `1` | `models/dsv41_flash/{target,draft}.py` | Emit inter-node synchronization across native ABI-4 nodes inside BladeRT `GraphUnit`. |
| `MK_DRAFT_NATIVE_DIR` | Auto (`output/ascendc/kernels`) | `operators/ascendc/_dsv41_abi4.py` | Override directory containing compiled BladeRT native ABI-4 `dsv41_*.o` kernel ELFs. |

## 4. Troubleshooting and audit (off by default)

Do not enable these switches during latency benchmarks or production serving:

| Variable | Default | Reader | Description |
| --- | --- | --- | --- |
| `MK_AUDIT_DIR` | Unset | `integration/binding.py` | Writes weight and KV binding layout snapshots to `<dir>/tp<rank>/bind-<role>.json` at build time. |
| `MK_DISPATCH_LOG_EVERY` | `0` | `integration/binding.py` | Logs cumulative route counts every N dispatches (`0` disables). |
| `MK_VOTE_TIMING` | Unset | `integration/routing.py` | Logs TP vote `all_reduce` duration (read once at import). |
| `MK_GLM52_MTP_DEBUG` | Unset | `models/glm52/glm5_2_mtp_graph.py` | Prints `ForwardBatchInfo` shape fingerprints during MTP graph capture. |

## 5. Build, launch, and test scripts

| Script | Variables |
| --- | --- |
| `scripts/build.sh` | `PYTHON`, `JOBS`, `ENABLE_PRE_DISPATCH`, `ENABLE_PLATFORM_A5` |
| `scripts/set_env.sh` | `CANN_DIR`, `ASCEND_TOOLKIT_HOME`, `SG`, `ARCH_PREFIX`, `PYTHONPATH`, `SCHEDULING_MODE` |
| `scripts/launch.sh` | `MODEL` (required), `MODEL_PROFILE`, `SPECULATIVE_ALGORITHM`, `DSPARK_BLOCK_SIZE`, `STEPS`, `MEM`, `CONTEXT_LENGTH`, `HOST`, `PORT`, `PYTHON`, `MAX_RUNNING_REQUESTS`, `CUDA_GRAPH_BS` |
| `tests/operators` / `tests/e2e` | `DEVICE_ID`, `MODEL`, `E2E_MODE`, `SGLANG_NPU_MEGA_HOST_CONTRACT` |

Boolean switches in `sgl-npu-mega` are parsed uniformly via `sgl_npu_mega.integration.env.env_flag` (`1/true/yes/y/on` and `0/false/no/n/off`; empty values count as unset). Integer switches use `env_int`, and enum switches (`SGLANG_NPU_MK_TP_VOTE`) use `env_choice`.
