#!/usr/bin/env python3
"""Package sgl-npu-mega, with an optional built AscendC payload."""

from __future__ import annotations

import json
import os
import shutil
import warnings
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py
from setuptools.dist import Distribution

ROOT = Path(__file__).resolve().parent


def _artifact_home() -> Path:
    override = os.environ.get("MEGA_KERNEL_HOME")
    if override:
        return Path(override).expanduser().resolve()
    ascendc = ROOT / "output" / "ascendc"
    return ascendc if ascendc.is_dir() else ROOT / "output"


#: Payload library name written into the wheel.
PAYLOAD_SO_NAME = "ascendc_ops.so"

#: Required DeepSeek-V4.1-Flash host-runtime libraries when fused_ops/ is built.
DSV41_FUSED_OPS = (
    "libdsv41_opcmd.so",
    "libmoe.so",
    "libmoe_mb.so",
    "libpa_kv_bridge.so",
)

#: Required DeepSeek-V4.1-Flash BladeRT ABI-4 native kernel objects when fused_ops/ is built.
DSV41_NATIVE_KERNELS = (
    "dsv41_attn_normal_mb_hc",
    "dsv41_draft_attn_sb",
    "dsv41_draft_ffn_sb",
    "dsv41_draft_moe_mb",
    "dsv41_draft_tail_mx4_mb",
    "dsv41_draft_tail_sb",
    "dsv41_dspark_seed_mx8_mb",
    "dsv41_dspark_static_epilogue",
    "dsv41_engram_hash_gather",
    "dsv41_head_input",
    "dsv41_indexed_q_prologue_mb",
    "dsv41_indexed_q_prologue_sb",
    "dsv41_kv_compressor",
    "dsv41_low_ratio_k_epilogue",
    "dsv41_mhc_boundary",
    "dsv41_quant_lightning_indexer",
    "dsv41_quant_sparse_lightning_indexer",
    "dsv41_replay_meta_batch",
    "dsv41_sharded_embed_mte64",
    "dsv41_target_attn_hc_pa_ori_sb",
    "dsv41_target_attn_normal_mb",
    "dsv41_target_attn_normal_mb_hc",
    "dsv41_target_attn_pa_ori_sb",
    "dsv41_target_moe_mb",
    "dsv41_target_moe_sb",
    "dsv41_verify_in_graph_meta",
    "dsv41_vocab_top1_mx4_mb",
)


def _locate_ascendc_sources(home: Path) -> tuple[Path, Path, Path | None]:
    if (home / PAYLOAD_SO_NAME).is_file():
        return home, home / PAYLOAD_SO_NAME, home / "kernels"
    if (home / "lib" / PAYLOAD_SO_NAME).is_file():
        return home, home / "lib" / PAYLOAD_SO_NAME, home / "examples" / "operators"
    if (home / "ascendc" / PAYLOAD_SO_NAME).is_file():
        sub = home / "ascendc"
        return sub, sub / PAYLOAD_SO_NAME, sub / "kernels"
    raise FileNotFoundError(
        f"No AscendC payload under {home}. Expected output/ascendc after cmake install."
    )


def _ascendc_payload() -> tuple[Path, Path, Path | None] | None:
    home = _artifact_home()
    try:
        return _locate_ascendc_sources(home)
    except FileNotFoundError:
        incomplete = (
            os.environ.get("MEGA_KERNEL_HOME")
            or (ROOT / "output" / "ascendc").is_dir()
            or (home / PAYLOAD_SO_NAME).is_file()
            or (home / "kernels").is_dir()
            or (home / "lib").is_dir()
        )
        if incomplete:
            raise
        return None


class BuildPyWithAscendc(build_py):
    """Copy the prebuilt AscendC runtime and kernel objects into the wheel."""

    def run(self) -> None:
        # Rebuild the staging tree so removed operators stay out of the wheel.
        package = Path(self.build_lib) / "sgl_npu_mega"
        source_package = ROOT / "sgl_npu_mega"
        if package.resolve() == source_package:
            raise ValueError("The wheel staging directory overlaps the package source")
        if package.exists():
            shutil.rmtree(package)
        super().run()
        payload = _ascendc_payload()
        if payload is None:
            warnings.warn(
                "Building sgl-npu-mega without an AscendC payload (output/ascendc "
                "absent); run scripts/build.sh to bundle ascendc_ops.so.",
                UserWarning,
                stacklevel=2,
            )
            return
        ascendc_root, so_src, kernels_src = payload
        dest = Path(self.build_lib) / "sgl_npu_mega" / "operators" / "runtime"
        kernels_dest = dest / "kernels"
        kernels_dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(so_src, dest / PAYLOAD_SO_NAME)

        manifest: dict[str, str] = {}
        if kernels_src and kernels_src.is_dir():
            flat = sorted(kernels_src.glob("*.o"))
            if flat:
                for obj in flat:
                    shutil.copy2(obj, kernels_dest / obj.name)
                    manifest[obj.stem] = f"kernels/{obj.name}"
            else:
                for op_dir in sorted(kernels_src.iterdir()):
                    if not op_dir.is_dir():
                        continue
                    for obj in sorted(op_dir.glob("*.o")):
                        shutil.copy2(obj, kernels_dest / obj.name)
                        manifest[obj.stem] = f"kernels/{obj.name}"
        if not manifest:
            raise FileNotFoundError(f"No kernel .o files next to {kernels_src}")

        fused_ops: list[str] = []
        fused_src = ascendc_root / "fused_ops"
        if not fused_src.is_dir():
            candidate = ROOT / "output" / "ascendc" / "fused_ops"
            if candidate.is_dir():
                fused_src = candidate
        if fused_src.is_dir():
            missing_so = [
                name for name in DSV41_FUSED_OPS if not (fused_src / name).is_file()
            ]
            if missing_so:
                raise FileNotFoundError(
                    f"Incomplete DeepSeek-V4.1-Flash fused_ops under {fused_src}; "
                    f"missing: {', '.join(missing_so)}"
                )
            missing_obj = [
                f"{name}.o" for name in DSV41_NATIVE_KERNELS if name not in manifest
            ]
            if missing_obj:
                raise FileNotFoundError(
                    f"Incomplete DeepSeek-V4.1-Flash BladeRT kernels under {kernels_src}; "
                    f"missing: {', '.join(missing_obj)}"
                )
            fused_dest = dest / "fused_ops"
            fused_dest.mkdir(parents=True, exist_ok=True)
            for name in DSV41_FUSED_OPS:
                shutil.copy2(fused_src / name, fused_dest / name)
            fused_ops = list(DSV41_FUSED_OPS)

        artifacts: dict[str, object] = {
            "version": 1,
            # BladeRT resolves the library through this field, so the
            # payload no longer depends on its legacy default name.
            "operator_so": PAYLOAD_SO_NAME.removesuffix(".so"),
            "kernels": manifest,
        }
        if fused_ops:
            artifacts["fused_ops"] = fused_ops
        (dest / "artifacts.json").write_text(
            json.dumps(artifacts, indent=2) + "\n",
            encoding="utf-8",
        )


class BinaryDistribution(Distribution):
    """Mark the wheel as platform-specific when an AscendC payload is bundled."""

    def has_ext_modules(self) -> bool:
        """Report the wheel as non-pure when an AscendC payload is bundled."""
        return _ascendc_payload() is not None


setup(
    cmdclass={"build_py": BuildPyWithAscendc},
    distclass=BinaryDistribution,
    zip_safe=False,
)
