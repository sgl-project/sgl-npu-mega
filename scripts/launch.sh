#!/usr/bin/env bash
# Unified launcher for Ascend 950 GLM-5.3 and DeepSeek-V4.1-Flash serving modes.
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: scripts/launch.sh [--print-config] [mode] [extra sglang.launch_server args...]

Modes:
  sglang_nospec            target=sglang, spec=off, draft=none
  sglang_spec              target=sglang, spec=on,  draft=sglang
  mega_nospec              target=mega,   spec=off, draft=none
  mega_spec_sglang_draft   target=mega,   spec=on,  draft=sglang
  mega_spec_fused_draft    target=mega,   spec=on,  draft=mega,   fused (all draft steps in one graph). DEFAULT
  mega_spec_no_fuse_draft  target=mega,   spec=on,  draft=mega,   stepwise (one MK graph per step)

The two draft dimensions are separate switches:
  SGLANG_NPU_MK_DRAFT_DECODE=1   MK executes the draft model
  SGLANG_NPU_FUSE_DRAFT_DECODE=1 the recurrent steps are fused into one graph
Fusing requires MK to own the draft model. In the stepwise mode SGLang keeps
driving the loop and its full sampler (top-k / top-p / temperature); the fused
mode only supports top-1.

--print-config  Print resolved flags and exit without starting the server.
                Fields: target_impl, draft_impl, draft_fused, supported, model_profile,
                speculative_algorithm, dspark_block_size.

Environment: MODEL (required), STEPS, MEM, CONTEXT_LENGTH, HOST, PORT, PYTHON,
             MAX_RUNNING_REQUESTS (default 1), CUDA_GRAPH_BS (default 1),
             MODEL_PROFILE (auto, glm53, or dsv41_flash),
             SPECULATIVE_ALGORITHM (NEXTN|EAGLE|DSPARK; dsv41_flash defaults to DSPARK),
             DSPARK_BLOCK_SIZE (DSPARK gamma, default from checkpoint or 5).
The internal draft mode (integration/policy.py) is selected by
SGLANG_NPU_FUSE_DRAFT_DECODE and is not a launch mode alias.
EOF
}

canonical_mode() {
  case "$1" in
    sglang_nospec|sglang_spec|mega_nospec|mega_spec_sglang_draft|\
    mega_spec_fused_draft|mega_spec_no_fuse_draft) printf '%s\n' "$1" ;;
    *) return 1 ;;
  esac
}

detect_model_profile() {
  local req=${MODEL_PROFILE:-auto}
  case "$req" in
    glm53|dsv41_flash) printf '%s\n' "$req"; return 0 ;;
    auto|"") ;;
    *) echo "Unknown MODEL_PROFILE: $req (expected auto|glm53|dsv41_flash)" >&2; exit 2 ;;
  esac
  if [[ -n "${MODEL:-}" && -f "$MODEL/config.json" ]]; then
    if python3 - "$MODEL/config.json" <<'PY' 2>/dev/null
import json, sys
cfg = json.load(open(sys.argv[1], encoding="utf-8"))
tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}
archs = set(cfg.get("architectures") or [])
mts = {m for m in (cfg.get("model_type"), tc.get("model_type")) if m is not None}
if not ({"DeepseekV41ForCausalLM"} & archs or {"deepseek_v41", "deepseek_v41_text"} & mts):
    raise SystemExit(1)
expected = {
    "hidden_size": 5120,
    "moe_intermediate_size": 2304,
    "n_routed_experts": 384,
    "num_hidden_layers": 40,
}
for k, want in expected.items():
    val = cfg.get(k) if cfg.get(k) is not None else tc.get(k)
    if val is not None and int(val) != want:
        raise SystemExit(1)
raise SystemExit(0)
PY
    then
      printf 'dsv41_flash\n'
      return 0
    fi
  fi
  printf 'glm53\n'
}

resolve_speculative_algorithm() {
  local req=${SPECULATIVE_ALGORITHM:-}
  if [[ -n "$req" ]]; then
    case "$req" in
      NEXTN|EAGLE|DSPARK) printf '%s\n' "$req"; return 0 ;;
      *) echo "Unknown SPECULATIVE_ALGORITHM: $req (expected NEXTN|EAGLE|DSPARK)" >&2; exit 2 ;;
    esac
  fi
  if [[ "$model_profile" == "dsv41_flash" ]]; then
    printf 'DSPARK\n'
  else
    printf 'NEXTN\n'
  fi
}

resolve_dspark_block_size() {
  if [[ -n "${DSPARK_BLOCK_SIZE:-}" ]]; then
    printf '%s\n' "$DSPARK_BLOCK_SIZE"
    return 0
  fi
  if [[ -n "${MODEL:-}" && -f "$MODEL/config.json" ]]; then
    python3 - "$MODEL/config.json" <<'PY'
import json, sys
cfg = json.load(open(sys.argv[1], encoding="utf-8"))
for obj in (cfg, cfg.get("text_config") or {}):
    value = obj.get("dspark_block_size")
    if value:
        print(int(value))
        raise SystemExit
print(5)
PY
    return 0
  fi
  printf '5\n'
}

enable_dsv41_runtime_env() {
  # Enable DeepSeek-V4.1-Flash megakernel and DSPARK serving defaults for MegaKernel modes only;
  # every variable remains overridable in the environment.
  export SGLANG_PLUGINS="${SGLANG_PLUGINS:-npu_megakernel}"
  export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-1}"
  export HCCL_OP_EXPANSION_MODE="${HCCL_OP_EXPANSION_MODE:-AIV}"
  export HCCL_BUFFSIZE="${HCCL_BUFFSIZE:-512}"
  export ASCEND_USE_FIA="${ASCEND_USE_FIA:-0}"
  # SGLang #59147 reverses Target/Draft capture order when pool sharing is on.
  export SGLANG_NPU_SHARE_DSPARK_GRAPH_POOL="${SGLANG_NPU_SHARE_DSPARK_GRAPH_POOL:-0}"
  export SGLANG_DSPARK_USE_GREEDY_DRAFT="${SGLANG_DSPARK_USE_GREEDY_DRAFT:-1}"
  export SGLANG_OPT_DSV41_DSPARK_POST_FOLD="${SGLANG_OPT_DSV41_DSPARK_POST_FOLD:-1}"
  export SGLANG_OPT_DSV41_DSPARK_MID_FOLD="${SGLANG_OPT_DSV41_DSPARK_MID_FOLD:-1}"
  export SGLANG_OPT_DSV41_DSPARK_PREPARE_INPUTS_ONCE="${SGLANG_OPT_DSV41_DSPARK_PREPARE_INPUTS_ONCE:-1}"
  export SGLANG_OPT_DSV41_POST_FORWARD_CUDA_GRAPH="${SGLANG_OPT_DSV41_POST_FORWARD_CUDA_GRAPH:-1}"
  export SGLANG_OPT_FREEZE_ENV_READS="${SGLANG_OPT_FREEZE_ENV_READS:-1}"
  export SGLANG_OPT_DSV41_DSPARK_SKIP_PREFILLED_INPUTS="${SGLANG_OPT_DSV41_DSPARK_SKIP_PREFILLED_INPUTS:-1}"
  export SGLANG_OPT_SCHEDULER_SHM_SYNC="${SGLANG_OPT_SCHEDULER_SHM_SYNC:-1}"
  export SGLANG_OPT_SPEC_RELAY_IN_PLACE="${SGLANG_OPT_SPEC_RELAY_IN_PLACE:-1}"
  export SGLANG_OPT_SMALL_FIELD_COPY_VECTORIZED="${SGLANG_OPT_SMALL_FIELD_COPY_VECTORIZED:-1}"
  export SGLANG_OPT_SPEC_VERIFY_REUSE_STAGED_INPUTS="${SGLANG_OPT_SPEC_VERIFY_REUSE_STAGED_INPUTS:-1}"
  export SGLANG_OPT_CUDA_GRAPH_FILL_FAST_PATH="${SGLANG_OPT_CUDA_GRAPH_FILL_FAST_PATH:-1}"
  export SGLANG_OPT_SKIP_GLUED_REPLAY_VIEW="${SGLANG_OPT_SKIP_GLUED_REPLAY_VIEW:-1}"
  export SGLANG_OPT_SPEC_POST_VERIFY_ONE_LAUNCH_LOAD="${SGLANG_OPT_SPEC_POST_VERIFY_ONE_LAUNCH_LOAD:-1}"
  # Leave SGLANG_NPU_DSV41_PACK_CACHE unset unless explicitly overridden by the
  # caller so PackCache.open() uses its space-aware candidate selector.
}

print_config=0
case "${1:-}" in
  -h|--help) usage; exit 0 ;;
  --print-config) print_config=1; shift ;;
esac
mode=${1:-mega_spec_fused_draft}
if (( $# )); then shift; fi

canonical=$(canonical_mode "$mode") || {
  echo "Unknown launch mode: $mode" >&2
  usage >&2
  exit 2
}

model_profile=$(detect_model_profile)
speculative_algorithm=$(resolve_speculative_algorithm)
dspark_block_size=$(resolve_dspark_block_size)

# Two independent dimensions: who executes the models, and whether the
# recurrent draft steps are fused. `supported` marks what the serving path
# can actually run today.
supported=1
case "$canonical" in
  sglang_nospec)            use_plugin=0; use_spec=0; mk_draft=0; fuse_draft=0
                            target_impl=sglang; draft_impl=none;   draft_fused=0 ;;
  sglang_spec)              use_plugin=0; use_spec=1; mk_draft=0; fuse_draft=0
                            target_impl=sglang; draft_impl=sglang; draft_fused=0 ;;
  mega_nospec)              use_plugin=1; use_spec=0; mk_draft=0; fuse_draft=0
                            target_impl=mega;    draft_impl=none;   draft_fused=0 ;;
  mega_spec_sglang_draft)   use_plugin=1; use_spec=1; mk_draft=0; fuse_draft=0
                            target_impl=mega;    draft_impl=sglang; draft_fused=0 ;;
  mega_spec_fused_draft)    use_plugin=1; use_spec=1; mk_draft=1; fuse_draft=1
                            target_impl=mega;    draft_impl=mega;   draft_fused=1 ;;
  mega_spec_no_fuse_draft)  use_plugin=1; use_spec=1; mk_draft=1; fuse_draft=0
                            target_impl=mega;    draft_impl=mega;   draft_fused=0 ;;
esac

if (( use_spec )) && [[ "$speculative_algorithm" == "DSPARK" ]]; then
  [[ "$dspark_block_size" =~ ^[1-9][0-9]*$ ]] || {
    echo "Invalid DSPARK_BLOCK_SIZE: $dspark_block_size" >&2
    exit 2
  }
fi

if (( print_config )); then
  printf 'mode=%s plugin=%s spec=%s mk_draft=%s fuse_draft=%s target_impl=%s draft_impl=%s draft_fused=%s supported=%s model_profile=%s speculative_algorithm=%s dspark_block_size=%s\n' \
    "$canonical" "$use_plugin" "$use_spec" "$mk_draft" "$fuse_draft" \
    "$target_impl" "$draft_impl" "$draft_fused" "$supported" "$model_profile" \
    "$speculative_algorithm" "$dspark_block_size"
  exit 0
fi

: "${MODEL:?Set MODEL to the model checkpoint path}"

export SCHEDULING_MODE="${SCHEDULING_MODE:-static}"
export SGLANG_NPU_MK_DRAFT_DECODE=$mk_draft
export SGLANG_NPU_FUSE_DRAFT_DECODE=$fuse_draft
export SGLANG_ENABLE_EMBED_REPLICATION=1
# The SGLang paths run the plan stream beside the main stream; the MK modes
# keep it off, because plan kernels cannot overlap the persistent capture path.
if (( use_plugin )); then
  export SGLANG_ENABLE_OVERLAP_PLAN_STREAM="${SGLANG_ENABLE_OVERLAP_PLAN_STREAM:-0}"
else
  export SGLANG_ENABLE_OVERLAP_PLAN_STREAM="${SGLANG_ENABLE_OVERLAP_PLAN_STREAM:-1}"
fi
if [[ "$model_profile" == "dsv41_flash" ]] && (( use_plugin )); then
  enable_dsv41_runtime_env
fi

plugin=()
spec=()
quant_args=(--quantization modelslim)
if [[ "$model_profile" == "dsv41_flash" ]]; then
  # Reduce fragmentation during MXFP4 padding and format conversion before KV sizing.
  export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
  # Native FP8/FP4 checkpoint: leave quantization, KV dtype and page size to SGLang.
  # DeepSeek-V4.1-Flash checkpoints carry image_token_id in config.json, which otherwise
  # triggers VLM image warmup on text-only serving.
  tp_size=${TP_SIZE:-8}
  chunk_size=${CHUNKED_PREFILL_SIZE:-8192}
  context_length=${CONTEXT_LENGTH:-8192}
  mem=${MEM:-0.80}
  cache_args=(--skip-server-warmup)
  draft_args=()
  quant_args=()
else
  tp_size=8
  chunk_size=8192
  context_length=${CONTEXT_LENGTH:-16384}
  mem=${MEM:-0.67}
  cache_args=(--kv-cache-dtype fp8_e4m3 --page-size 128)
  draft_args=(--speculative-draft-model-quantization modelslim --speculative-draft-kv-cache-dtype fp8_e4m3)
fi

if (( use_plugin )); then
  plugin+=(--enable-npu-megakernel)
fi
if (( use_spec )); then
  if [[ "$speculative_algorithm" == "DSPARK" ]]; then
    spec+=(--speculative-algorithm DSPARK
      --speculative-dspark-block-size "$dspark_block_size"
      --speculative-num-steps 1
      --speculative-num-draft-tokens "$((dspark_block_size + 1))")
  else
    n=${STEPS:-7}
    spec+=(--speculative-algorithm "$speculative_algorithm" --speculative-eagle-topk 1
      --speculative-num-steps "$n" --speculative-num-draft-tokens "$((n+1))")
  fi
  if (( ${#draft_args[@]} )); then
    spec+=("${draft_args[@]}")
  fi
fi

# Concurrency and the captured batch sizes travel together: a batch size that
# is served but never captured runs eager, which is an order of magnitude
# slower and not comparable to the captured lane.
max_running=${MAX_RUNNING_REQUESTS:-1}
graph_bs=${CUDA_GRAPH_BS:-1}
radix=()
if [[ "${ENABLE_RADIX_CACHE:-0}" != "1" ]]; then
  radix+=(--disable-radix-cache)
fi
exec "${PYTHON:-python3}" -m sglang.launch_server --model-path "$MODEL" --trust-remote-code \
  --device npu --tp-size "$tp_size" --pp-size 1 --attention-backend ascend \
  ${quant_args[@]+"${quant_args[@]}"} \
  ${cache_args[@]+"${cache_args[@]}"} --context-length "$context_length" \
  --max-running-requests "$max_running" \
  --chunked-prefill-size "$chunk_size" ${radix[@]+"${radix[@]}"} --mem-fraction-static "$mem" \
  --cuda-graph-config "{\"decode\":{\"backend\":\"full\",\"bs\":[${graph_bs}]}}" \
  --host "${HOST:-127.0.0.1}" --port "${PORT:-18333}" ${plugin[@]+"${plugin[@]}"} ${spec[@]+"${spec[@]}"} "$@"
