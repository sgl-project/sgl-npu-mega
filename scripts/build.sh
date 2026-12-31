#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)

clean=0
no_install=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        -c|--clean) clean=1; shift ;;
        --no-install) no_install=1; shift ;;
        -h|--help)
            echo "Usage: scripts/build.sh [-c|--clean] [--no-install]"
            echo "  -c, --clean   Remove CMake, output, and wheel trees, then rebuild."
            echo "  --no-install  Build the wheel into dist/ without installing it into the active environment."
            exit 0
            ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done

python=${PYTHON:-python3}
python=$("$python" -c 'import sys; print(sys.executable)')
# set_env.sh probes `python3` for bladert.env; make it see the same interpreter.
PATH="$(dirname "$python"):$PATH"
export PATH
# shellcheck disable=SC1091
source "$root/scripts/set_env.sh"
: "${ASCEND_TOOLKIT_HOME:?source scripts/set_env.sh first}"
export ENABLE_PLATFORM_A5=ON ENABLE_PLATFORM_A3=OFF
export ENABLE_PRE_DISPATCH=${ENABLE_PRE_DISPATCH:-ON}
export PIP_DISABLE_PIP_VERSION_CHECK=${PIP_DISABLE_PIP_VERSION_CHECK:-1}
# CMake installs here. Not exported: setup.py already defaults to this
# directory, and a sourced set_env.sh must not point serving at it.
operator_home="$root/output/ascendc"
if [[ "$clean" -eq 1 ]]; then
    echo "Removing CMake, install, and wheel build trees"
    rm -rf "$root/build" "$root/output" "$root/dist"
    find "$root" -maxdepth 1 -type d -name '*.egg-info' -exec rm -rf {} +
fi
# The BladeRT runtime comes from an installed bladert wheel. No third-party header
# tree is needed: the remaining kernels include neither Catlass nor SHMEM.
cmake -S "$root" -B "$root/build" -DCMAKE_BUILD_TYPE=Release -DAICORE_ARCH=c310 \
    -DPython3_EXECUTABLE="$python"
cmake --build "$root/build" --parallel "${JOBS:-8}"
# Refresh installed kernel and fused-op outputs when operators change between builds.
rm -rf "$operator_home/kernels" "$operator_home/fused_ops"
cmake --install "$root/build"
# libmega / libaicpu_manager now come from the bladert wheel, not from this build.
for path in ascendc_ops.so kernels/moe_init_routing.o kernels/pack_scatter_dsa_c8_kv.o; do
    test -s "$operator_home/$path" || { echo "Missing $operator_home/$path" >&2; exit 1; }
done
for name in \
    dsv41_attn_normal_mb_hc dsv41_draft_attn_sb dsv41_draft_ffn_sb dsv41_draft_moe_mb \
    dsv41_draft_tail_mx4_mb dsv41_draft_tail_sb dsv41_dspark_seed_mx8_mb \
    dsv41_dspark_static_epilogue dsv41_engram_hash_gather dsv41_head_input \
    dsv41_indexed_q_prologue_mb dsv41_indexed_q_prologue_sb dsv41_kv_compressor \
    dsv41_low_ratio_k_epilogue dsv41_mhc_boundary dsv41_quant_lightning_indexer \
    dsv41_quant_sparse_lightning_indexer \
    dsv41_replay_meta_batch dsv41_sharded_embed_mte64 dsv41_target_attn_hc_pa_ori_sb \
    dsv41_target_attn_normal_mb dsv41_target_attn_normal_mb_hc \
    dsv41_target_attn_pa_ori_sb dsv41_target_moe_mb dsv41_target_moe_sb \
    dsv41_verify_in_graph_meta dsv41_vocab_top1_mx4_mb; do
    test -s "$operator_home/kernels/${name}.o" || {
        echo "Missing $operator_home/kernels/${name}.o" >&2
        exit 1
    }
done
fused_ops_dir="$operator_home/fused_ops"
for name in moe moe_mb pa_kv_bridge dsv41_opcmd; do
    test -s "$fused_ops_dir/lib${name}.so" || {
        echo "Missing $fused_ops_dir/lib${name}.so" >&2
        exit 1
    }
done
wheels=$(mktemp -d)
trap 'rm -rf "$wheels"' EXIT
wheel_args=(--no-build-isolation --no-deps)
if [[ "$clean" -eq 1 ]]; then
    wheel_args+=(--no-cache-dir)
fi
env -u MEGA_KERNEL_HOME \
    "$python" -m pip wheel "${wheel_args[@]}" -w "$wheels" "$root"
if [[ "$no_install" -eq 0 ]]; then
    (cd "$wheels" && env -u PYTHONPATH \
        "$python" -m pip install --force-reinstall --no-deps "$wheels"/*.whl)
    # Import from the wheel only (no dev-tree PYTHONPATH or operator-home environment override).
    (cd "$wheels" && env -u PYTHONPATH -u MEGA_KERNEL_HOME -u SGLANG_NPU_DSV41_LIB_DIR "$python" -c '
import importlib.util
import json
from bladert.graph.constants import operator_home
from bladert.graph.native import load_native
load_native()
import sgl_npu_mega.paths as paths
payload = paths.packaged_ascendc_root()
assert payload, "wheel missing sgl_npu_mega/operators/runtime"
home = paths.ensure_operator_home()
assert operator_home() == home, (
    f"operator_home()={operator_home()} != {home}"
)
so_path = paths.ascendc_payload_so()
assert so_path.name == paths.PAYLOAD_SO_NAME, (
    f"payload library is {so_path.name}, expected {paths.PAYLOAD_SO_NAME}"
)
assert so_path.parent in (home, home / "lib"), (
    f"{paths.PAYLOAD_SO_NAME}={so_path} does not belong to operator home {home}"
)
manifest = json.loads((payload / "artifacts.json").read_text())
assert manifest.get("operator_so") == paths.PAYLOAD_SO_NAME.removesuffix(".so"), (
    f"artifacts.json operator_so={manifest.get('operator_so')!r} does not name the payload library"
)
for name in ("moe_init_routing", "pack_scatter_dsa_c8_kv"):
    assert name in manifest.get("kernels", {}), (
        f"wheel payload is missing the {name} kernel"
    )
from sgl_npu_mega import operators
from sgl_npu_mega.operators.ascendc import _payload
assert _payload.ASCENDC_OPS is not None, "ascendc_ops.so failed to load from the installed wheel"
if importlib.util.find_spec("sglang") is not None:
    from sgl_npu_mega.integration.graph_backend import MegaGraphBackend
from sgl_npu_mega.models.glm52.adapter import Target, NextN
from sgl_npu_mega.models.dsv41_flash.weights import resolve_fused_ops_dir
fused_ops_dir = resolve_fused_ops_dir()
expected_fused = (payload / "fused_ops").resolve()
assert fused_ops_dir == expected_fused, (
    f"resolved fused_ops_dir={fused_ops_dir}, expected {expected_fused}"
)
assert (fused_ops_dir / "libmoe.so").is_file() and (fused_ops_dir / "libdsv41_opcmd.so").is_file(), (
    f"wheel missing DeepSeek-V4.1-Flash fused megakernel libraries under {fused_ops_dir}"
)
')
fi
mkdir -p "$root/dist"
rm -f "$root"/dist/sgl_npu_mega-*.whl "$root"/dist/sgl-npu-mega-*.whl
cp -f "$wheels"/*.whl "$root/dist/"
