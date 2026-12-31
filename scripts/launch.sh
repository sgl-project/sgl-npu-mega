#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: scripts/launch.sh [MODE] [--speculative-expert-pool-config JSON] [SGLANG ARGS...]
       scripts/launch.sh --print-config [MODE] [--speculative-expert-pool-config JSON]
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

--speculative-expert-pool-config '{"protected_positions":2,"suffix_experts":2}'
    MK target verification only. Protect 1..STEPS+1 positions (including the
    anchor) and contribute 0..8 experts per suffix position. Overrides
    SGLANG_NPU_MK_EXPERT_POOL. Off by default.
--print-config  Print resolved flags, including expert_pool, and exit.

Environment: MODEL (required), STEPS, MEM, CONTEXT_LENGTH, HOST, PORT, PYTHON,
             MAX_RUNNING_REQUESTS (default 1), CUDA_GRAPH_BS (default 1).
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

print_config=0
case "${1:-}" in
  -h|--help) usage; exit 0 ;;
  --print-config) print_config=1; shift ;;
esac
mode=mega_spec_fused_draft
if (( $# )) && [[ $1 != --* ]]; then mode=$1; shift; fi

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

# Consume the plugin-only option. Leave the remaining arguments for SGLang.
pool_args=()
extra=()
steps=${STEPS:-7}
draft_tokens=
while (( $# )); do
  case $1 in
    --speculative-expert-pool-config|--speculative-expert-pool-config=*)
      if (( !use_plugin || !use_spec || ${#pool_args[@]} )); then
        echo "Pass --speculative-expert-pool-config once, only with an MK speculative mode" >&2
        exit 2
      fi
      if [[ $1 == *=* ]]; then
        pool_args=("${1#*=}")
      else
        shift
        pool_args=("${1:?Missing expert pool JSON}")
      fi
      shift
      continue ;;
    --speculative-num-steps) steps=${2:?Missing speculative steps} ;;
    --speculative-num-steps=*) steps=${1#*=} ;;
    --speculative-num-draft-tokens) draft_tokens=${2:?Missing draft token count} ;;
    --speculative-num-draft-tokens=*) draft_tokens=${1#*=} ;;
  esac
  extra+=("$1")
  shift
done
set -- "${extra[@]}"

pool=0
if (( use_plugin && use_spec )) && [[ ${#pool_args[@]} != 0 || ${SGLANG_NPU_MK_EXPERT_POOL:-0} != 0 ]]; then
  [[ $steps =~ ^[1-9][0-9]*$ ]] || { echo "Invalid speculative steps: $steps" >&2; exit 2; }
  if [[ -n $draft_tokens && $draft_tokens != "$((steps+1))" ]]; then
    echo "Expert pooling requires --speculative-num-draft-tokens=$((steps+1)) for $steps steps" >&2
    exit 2
  fi
  pool=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && "${PYTHON:-python3}" - "$steps" "${pool_args[@]}" <<'PYTHON'
import sys
from sgl_npu_mega.integration.policy import expert_pool_config
from sgl_npu_mega.integration.supported_models import GLM52

try:
    cfg = expert_pool_config(
        constraints=GLM52, steps=int(sys.argv[1]), config=sys.argv[2] if len(sys.argv) > 2 else None
    )
except ValueError as exc:
    sys.exit(str(exc))
print("P%dE%d" % cfg if cfg else "0")
PYTHON
  )
  STEPS=$steps
fi
export SGLANG_NPU_MK_EXPERT_POOL=$pool

if (( print_config )); then
  printf 'mode=%s plugin=%s spec=%s mk_draft=%s fuse_draft=%s target_impl=%s draft_impl=%s draft_fused=%s supported=%s expert_pool=%s\n' \
    "$canonical" "$use_plugin" "$use_spec" "$mk_draft" "$fuse_draft" \
    "$target_impl" "$draft_impl" "$draft_fused" "$supported" "$pool"
  exit 0
fi

: "${MODEL:?Set MODEL to the GLM-5.2 ModelSlim checkpoint}"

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
  n=${STEPS:-7}
  spec+=(--speculative-algorithm NEXTN --speculative-eagle-topk 1
    --speculative-num-steps "$n" --speculative-num-draft-tokens "$((n+1))"
    --speculative-draft-model-quantization modelslim --speculative-draft-kv-cache-dtype fp8_e4m3)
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
  --device npu --tp-size 8 --pp-size 1 --attention-backend ascend --quantization modelslim \
  --kv-cache-dtype fp8_e4m3 --page-size 128 --context-length "${CONTEXT_LENGTH:-16384}" \
  --max-running-requests "$max_running" \
  --chunked-prefill-size 8192 ${radix[@]+"${radix[@]}"} --mem-fraction-static "${MEM:-0.67}" \
  --cuda-graph-config "{\"decode\":{\"backend\":\"full\",\"bs\":[${graph_bs}]}}" \
  --host "${HOST:-127.0.0.1}" --port "${PORT:-18333}" ${plugin[@]+"${plugin[@]}"} ${spec[@]+"${spec[@]}"} "$@"
