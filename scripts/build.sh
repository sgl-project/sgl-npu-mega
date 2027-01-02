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
export ENABLE_PLATFORM_A3=OFF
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
# Preserve precompiled objects when kernel compilation is disabled.
if ! grep -Eiq '^BUILD_KERNELS:BOOL=(OFF|FALSE|0|NO|N|IGNORE|NOTFOUND|.*-NOTFOUND|)$' "$root/build/CMakeCache.txt"; then
    rm -rf "$operator_home/kernels"
fi
cmake --install "$root/build"
# libmega / libaicpu_manager now come from the bladert wheel, not from this build.
test -s "$operator_home/ascendc_ops.so" || { echo "Missing $operator_home/ascendc_ops.so" >&2; exit 1; }
test -s "$operator_home/enabled_kernels.txt" || { echo "Missing $operator_home/enabled_kernels.txt" >&2; exit 1; }
while IFS= read -r name; do
    [[ -n "$name" ]] || continue
    test -s "$operator_home/kernels/${name}.o" || { echo "Missing $operator_home/kernels/${name}.o" >&2; exit 1; }
done < "$operator_home/enabled_kernels.txt"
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
    (cd "$wheels" && env -u PYTHONPATH -u MEGA_KERNEL_HOME \
        ENABLED_KERNELS_FILE="$operator_home/enabled_kernels.txt" "$python" -c '
import importlib.util
import json
import os
from pathlib import Path
from bladert.graph.constants import operator_home
from bladert.graph.native import load_native
load_native()
import sgl_npu_mega.paths as paths
payload = paths.packaged_ascendc_root()
assert payload, "wheel missing sgl_npu_mega/operators/runtime"
home = paths.ensure_operator_home()
assert operator_home() == home, f"operator_home()={operator_home()} != {home}"
so_path = paths.ascendc_payload_so()
assert so_path.name == paths.PAYLOAD_SO_NAME and so_path.parent in (home, home / "lib")
manifest = json.loads((payload / "artifacts.json").read_text())
assert manifest.get("operator_so") == paths.PAYLOAD_SO_NAME.removesuffix(".so")
enabled_kernels = [
    line.strip() for line in Path(os.environ["ENABLED_KERNELS_FILE"]).read_text().splitlines() if line.strip()
]
assert enabled_kernels and set(manifest["kernels"]) == set(enabled_kernels), "Wheel and CMake kernel lists differ"
from sgl_npu_mega.operators import TORCH_CAPTURE
assert TORCH_CAPTURE, "Native capture operators failed to register"
from sgl_npu_mega.operators.ascendc import _payload
assert _payload.has_kernels(*enabled_kernels), "AscendC payload failed to load or lacks kernel objects"
if importlib.util.find_spec("sglang") is not None:
    from sgl_npu_mega.integration.supported_models import SUPPORTED_MODELS
    for architecture, provider in SUPPORTED_MODELS.items():
        module, attr = provider.spec_path.split(":", 1)
        spec = getattr(importlib.import_module(module), attr)
        role = "nextn" if architecture.endswith("NextN") else "target"
        assert spec is not None and spec.role == role, f"Invalid {role} spec for {architecture}"
from sgl_npu_mega.models.glm52.adapter import Target, NextN
')
fi
mkdir -p "$root/dist"
rm -f "$root"/dist/sgl_npu_mega-*.whl "$root"/dist/sgl-npu-mega-*.whl
cp -f "$wheels"/*.whl "$root/dist/"
