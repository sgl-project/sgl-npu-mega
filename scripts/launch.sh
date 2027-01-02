#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: scripts/launch.sh [MODE] [SGLANG ARGS...]
       scripts/launch.sh --print-config [MODE]
       scripts/launch.sh --help

A MODE names two INDEPENDENT things:
  (1) which implementation runs target and draft model compute (sglang|mega)
  (2) whether the recurrent draft steps are fused into one MK graph (fused|unfused)

Fusing is only meaningful when the draft model also runs on MK. "MK target +
SGLang draft" and "MK target + MK draft, unfused" are different modes, not aliases.

  sglang_nospec            target=sglang, spec=off, draft=none
  sglang_spec              target=sglang, spec=on,  draft=sglang (host EAGLE, stepwise)
  mega_nospec              target=mega,   spec=off, draft=none
  mega_spec_sglang_draft   target=mega,   spec=on,  draft=sglang (host EAGLE, stepwise)
  mega_spec_fused_draft    target=mega,   spec=on,  draft=mega,   fused (N-1 steps in one graph). DEFAULT
  mega_spec_no_fuse_draft  target=mega,   spec=on,  draft=mega,   stepwise (one MK graph per step)

The two draft dimensions are separate switches:
  SGLANG_NPU_MK_DRAFT_DECODE=1   MK executes the draft model
  SGLANG_NPU_FUSE_DRAFT_DECODE=1 the recurrent steps are fused into one graph
Fusing requires MK to own the draft model. In the stepwise mode SGLang keeps
driving the loop and its full sampler (top-k / top-p / temperature); the fused
mode only supports top-1.

--print-config  Print resolved flags and exit without starting the server.
                Fields: target_impl, draft_impl, draft_fused, supported,
                model_profile, page_size, kv_cache_dtype, tp_size (plus reason
                when unsupported).

Environment: MODEL (required), STEPS, MEM, CONTEXT_LENGTH, HOST, PORT, PYTHON,
             MAX_RUNNING_REQUESTS (default 1), CUDA_GRAPH_BS (default 1),
             MODEL_PROFILE (default auto; supported: glm53, glm53_flash),
             KV_CACHE_DTYPE (optional override when supported by the profile).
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

SUPPORTED_MODEL_PROFILES="glm53|glm53_flash"

is_disabled() {
  [[ "${1,,}" =~ ^[[:space:]]*(0|false|no|n|off)?[[:space:]]*$ ]]
}

detect_model_profile() {
  local req=${MODEL_PROFILE:-auto}
  case "$req" in
    glm53|glm53_flash) printf '%s\n' "$req"; return 0 ;;
    auto|"") ;;
    *) echo "Unknown MODEL_PROFILE: $req (expected auto|${SUPPORTED_MODEL_PROFILES})" >&2; exit 2 ;;
  esac
  if [[ -n "${MODEL:-}" && -f "$MODEL/config.json" ]]; then
    if grep -qE 'Glm5NextForConditionalGeneration|"model_type"[[:space:]]*:[[:space:]]*"glm5_next"' "$MODEL/config.json" 2>/dev/null; then
      printf 'glm53_flash\n'
      return 0
    fi
    if grep -qE 'GlmMoeDsaForCausalLM|"model_type"[[:space:]]*:[[:space:]]*"glm_moe_dsa"' "$MODEL/config.json" 2>/dev/null; then
      printf 'glm53\n'
      return 0
    fi
    echo "Warning: MODEL_PROFILE=auto could not identify the model architecture in $MODEL/config.json, falling back to glm53." >&2
  fi
  printf 'glm53\n'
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

model_profile=$(detect_model_profile)
tp_size=8
quant_args=(--quantization modelslim)
reason=
if (( use_spec )); then
  steps_val=${STEPS-7}
  if ! [[ "$steps_val" =~ ^[0-9]+$ ]] || (( 10#$steps_val < 1 )); then
    reason=requires_positive_integer_STEPS
  else
    n=$((10#$steps_val))
  fi
fi
case "$model_profile" in
  glm53)
    kv_page_size=128
    kv_cache_dtype=fp8_e4m3
    context_length=${CONTEXT_LENGTH:-16384}
    mem=${MEM:-0.67}
    cache_args=(--kv-cache-dtype "$kv_cache_dtype" --page-size "$kv_page_size")
    draft_args=(--speculative-draft-model-quantization modelslim --speculative-draft-kv-cache-dtype "$kv_cache_dtype")
    watchdog=()
    if (( use_plugin && use_spec )) && [[ -z "$reason" ]] && (( n < 2 )); then
      reason=requires_STEPS_at_least_2
    fi
    ;;
  glm53_flash)
    kv_page_size=512
    kv_cache_dtype=${KV_CACHE_DTYPE:-bfloat16}
    case "$kv_cache_dtype" in
      bfloat16|fp8_e4m3) ;;
      *) echo "Profile glm53_flash requires KV_CACHE_DTYPE to be bfloat16 or fp8_e4m3" >&2; exit 2 ;;
    esac
    if ! is_disabled "${SGLANG_OPT_FUSE_MHC_POST_PRE:-}"; then
      echo "Profile glm53_flash on NPU requires SGLANG_OPT_FUSE_MHC_POST_PRE=0" >&2
      exit 2
    fi
    if ! is_disabled "${SGLANG_OPT_USE_TILELANG_MHC_PRE:-}" || ! is_disabled "${SGLANG_OPT_USE_TILELANG_MHC_POST:-}"; then
      echo "Profile glm53_flash on NPU requires SGLANG_OPT_USE_TILELANG_MHC_PRE=0 and SGLANG_OPT_USE_TILELANG_MHC_POST=0" >&2
      exit 2
    fi
    export SGLANG_OPT_FUSE_MHC_POST_PRE=0
    export SGLANG_OPT_USE_TILELANG_MHC_PRE=0
    export SGLANG_OPT_USE_TILELANG_MHC_POST=0
    context_length=${CONTEXT_LENGTH:-131072}
    mem=${MEM:-0.65}
    cache_args=(--dtype bfloat16 --kv-cache-dtype "$kv_cache_dtype" --page-size "$kv_page_size" --mamba-track-interval 512)
    draft_args=(--speculative-draft-kv-cache-dtype "$kv_cache_dtype")
    watchdog=(--watchdog-timeout 600)
    if (( use_plugin )); then
      if [[ "${SCHEDULING_MODE:-static}" != static ]]; then
        reason=requires_SCHEDULING_MODE_static
      elif (( use_spec )) && [[ -z "$reason" ]]; then
        min_steps=$(( mk_draft ? 2 : 1 ))
        if (( n < min_steps )); then
          reason="requires_STEPS_at_least_${min_steps}"
        elif (( n > 7 )); then
          reason=requires_STEPS_at_most_7
        fi
      fi
    fi
    ;;
  *)
    echo "Unsupported MODEL_PROFILE: $model_profile" >&2
    exit 2
    ;;
esac
if [[ -n "$reason" ]]; then
  supported=0
fi

if (( print_config )); then
  printf 'mode=%s plugin=%s spec=%s mk_draft=%s fuse_draft=%s target_impl=%s draft_impl=%s draft_fused=%s supported=%s model_profile=%s page_size=%s kv_cache_dtype=%s tp_size=%s%s\n' \
    "$canonical" "$use_plugin" "$use_spec" "$mk_draft" "$fuse_draft" \
    "$target_impl" "$draft_impl" "$draft_fused" "$supported" "$model_profile" "$kv_page_size" "$kv_cache_dtype" "$tp_size" "${reason:+ reason=$reason}"
  exit 0
fi

if (( ! supported )); then
  echo "Unsupported launch configuration for profile=$model_profile mode=$canonical (${reason:-unsupported})" >&2
  exit 2
fi

: "${MODEL:?Set MODEL to the model checkpoint directory}"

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
plugin=()
spec=()

if (( use_plugin )); then
  plugin+=(--enable-npu-megakernel)
fi
if (( use_spec )); then
  spec+=(--speculative-algorithm NEXTN --speculative-eagle-topk 1
    --speculative-num-steps "$n" --speculative-num-draft-tokens "$((n+1))" "${draft_args[@]}")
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
  --device npu --tp-size "$tp_size" --pp-size 1 --attention-backend ascend ${quant_args[@]+"${quant_args[@]}"} \
  "${cache_args[@]}" --context-length "$context_length" --max-running-requests "$max_running" \
  --chunked-prefill-size 8192 ${radix[@]+"${radix[@]}"} --mem-fraction-static "$mem" \
  --cuda-graph-config "{\"decode\":{\"backend\":\"full\",\"bs\":[${graph_bs}]}}" \
  ${watchdog[@]+"${watchdog[@]}"} --host "${HOST:-127.0.0.1}" --port "${PORT:-18333}" \
  ${plugin[@]+"${plugin[@]}"} ${spec[@]+"${spec[@]}"} "$@"
