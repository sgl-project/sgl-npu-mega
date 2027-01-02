"""Static AST guardrails enforcing package layer boundaries."""

from __future__ import annotations

import ast
import re
import unittest
from importlib.util import resolve_name
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[2] / "sgl_npu_mega"


def _imported_modules(py_file: Path) -> list[tuple[int, str]]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    imports: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom):
            package = ".".join(py_file.parent.relative_to(PACKAGE_ROOT.parent).parts)
            module = resolve_name("." * node.level + (node.module or ""), package)
            imports.extend((node.lineno, f"{module}.{alias.name}") for alias in node.names)
    return imports


def _collect_violations(subdir: str, forbidden_prefixes: tuple[str, ...]) -> list[str]:
    base = PACKAGE_ROOT / subdir
    violations: list[str] = []
    for path in [base] if base.is_file() else sorted(base.rglob("*.py")):
        rel = path.relative_to(PACKAGE_ROOT.parent)
        for lineno, module in _imported_modules(path):
            if any(
                module == prefix or module.startswith(prefix + ".")
                for prefix in forbidden_prefixes
            ):
                violations.append(f"{rel}:{lineno} imports {module}")
    return violations


class LayerBoundaryTests(unittest.TestCase):
    def test_integration_has_no_models_directory_or_imports(self):
        self.assertFalse(
            (PACKAGE_ROOT / "integration" / "models").exists(),
            "integration/ must not contain a models/ subdirectory",
        )
        violations = _collect_violations("integration", ("sgl_npu_mega.models",))
        self.assertEqual(violations, [], "\n".join(violations))

    def test_layers_does_not_import_models_or_integration(self):
        violations = _collect_violations(
            "layers",
            ("sgl_npu_mega.models", "sgl_npu_mega.integration", "sglang"),
        )
        self.assertEqual(violations, [], "\n".join(violations))

    def test_operators_does_not_import_higher_layers(self):
        violations = _collect_violations(
            "operators",
            (
                "sgl_npu_mega.models",
                "sgl_npu_mega.integration",
                "sgl_npu_mega.layers",
            ),
        )
        self.assertEqual(violations, [], "\n".join(violations))

    def test_collectives_provider_does_not_import_native(self):
        violations = _collect_violations("operators/collectives/provider.py", ("sgl_npu_mega.operators.native",))
        self.assertEqual(violations, [], "\n".join(violations))

    def test_operator_configuration_is_model_independent(self):
        model_name = r"(?i)glm[-_]?5[.]?3[-_]?flash"
        for path in (PACKAGE_ROOT / "operators").rglob("*"):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            self.assertNotRegex(path.relative_to(PACKAGE_ROOT).as_posix(), model_name)
            if path.suffix not in {".py", ".cpp", ".h", ".in", ".txt", ".hpp", ".cc"}:
                continue
            source = path.read_text(encoding="utf-8")
            self.assertNotRegex(source, model_name, str(path))

    def test_fused_kernel_registration_names(self):
        root = PACKAGE_ROOT / "operators" / "ascendc"
        self.assertFalse(
            (root / "src/register_ops.cpp").exists(),
            "AscendC registrations must live inside each operator directory, not in a monolithic src/register_ops.cpp",
        )
        cmake = (root / "src/CMakeLists.txt").read_text(encoding="utf-8")
        build = (PACKAGE_ROOT.parent / "scripts/build.sh").read_text(encoding="utf-8")
        entries = re.findall(
            r"^\s*mk_add_operator\((\w+)\s+(?:vec|cube|mix)(?:\s+(\w+))?(?:\s+(\w+))?",
            cmake,
            re.M,
        )
        wrapper_src = "\n".join(p.read_text(encoding="utf-8") for p in sorted(root.glob("*.py")))
        for name, alias_dir, src_stem in entries:
            with self.subTest(kernel=name):
                src_dir = alias_dir or name
                reg_dir = root / "src" / src_dir / "register"
                reg_files = [
                    p for p in (reg_dir / f"register_{name}.cpp", reg_dir / f"register_{src_dir}.cpp")
                    if p.is_file()
                ]
                self.assertTrue(
                    reg_files,
                    f"Missing per-operator registration file under {reg_dir} for {name}",
                )
                reg_src = "\n".join(
                    p.read_text(encoding="utf-8")
                    for p in sorted(reg_dir.glob("register*.cpp")) + sorted(reg_dir.glob("register*.h"))
                )
                device = (reg_dir / "op_kernel" / f"{src_stem or name}.cpp").read_text(encoding="utf-8")
                self.assertRegex(reg_src, rf"\bMK_(?:DECLARE_OP|REGISTER_(?:VEC|CUBE|MIX)_OP(?:_SRC)?)\({name},")
                self.assertIn(f'schemaBuilder("{name}")', reg_src)
                self.assertIn(f"{name}_impl_v2(", device)
                if f'kernel = "{name}"' not in wrapper_src:
                    self.assertIn(f'"{name}"', wrapper_src)
        names = [name for name, _, _ in entries]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(len(names), 19)
        self.assertIn("mx_grouped_mlp", names)
        self.assertIn("mhc_cube_dual_mx", names)
        self.assertIn("kda_fg_conv_recurrent_onorm", names)
        self.assertIn("kda_qkvbfg_proj", names)
        registration = (root / "src/registration.cpp").read_text(encoding="utf-8")
        self.assertIn("PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)", registration)
        self.assertIn("--whole-archive mk_operators -Wl,--no-whole-archive", cmake)
        self.assertIn("_payload.has_kernels(*enabled_kernels)", build)
        self.assertIn("enabled_kernels.txt", cmake)
        self.assertIn("enabled_kernels.txt", build)

    def test_operators_do_not_read_env(self):
        """Operator modules must not directly read or write os.environ / os.getenv."""
        violations: list[str] = []
        for path in sorted((PACKAGE_ROOT / "operators").rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            os_aliases = {"os"}
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "os":
                            os_aliases.add(alias.asname or "os")
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                    if node.value.id in os_aliases and node.attr in ("environ", "getenv", "putenv"):
                        violations.append(f"{path.relative_to(PACKAGE_ROOT.parent)}:{node.lineno} accesses {node.value.id}.{node.attr}")
                elif isinstance(node, ast.ImportFrom) and node.module == "os":
                    for alias in node.names:
                        if alias.name in ("environ", "getenv", "putenv"):
                            violations.append(f"{path.relative_to(PACKAGE_ROOT.parent)}:{node.lineno} imports os.{alias.name}")
        self.assertEqual(violations, [], "\n".join(violations))

    def test_triton_operators_keep_pure_tensor_boundary(self):
        """Public entry points in operators/triton/ must keep pure-tensor signatures without coupling to model-layer objects or private methods."""
        src = (PACKAGE_ROOT / "operators" / "triton" / "metadata_refresh.py").read_text(encoding="utf-8")
        for forbidden in ("_stage_seed_and_tail", "vectorized_buffers", "kpool_write_plan", "bound_inputs"):
            self.assertNotIn(forbidden, src)

    def test_flash_modules_stay_in_the_model_package(self):
        model = PACKAGE_ROOT / "models" / "glm53_flash"
        self.assertTrue((model / "__init__.py").is_file())
        for module in model.glob("*.py"):
            if module.name == "__init__.py":
                continue
            self.assertTrue(module.name.startswith("glm53_flash_"), module.name)

    def test_parallel_module_is_standalone(self):
        from sgl_npu_mega.parallel import ExpertPartition, ParallelTopology

        topo = ParallelTopology.from_coords(ep_size=1, ep_rank=0, tp_size=8, tp_rank=3)
        self.assertEqual((topo.world_size, topo.world_rank), (8, 3))
        part = ExpertPartition(num_experts=256, ep_size=4, ep_rank=2)
        self.assertEqual((part.start, part.stop, part.local_id(130)), (128, 192, 2))


if __name__ == "__main__":
    unittest.main()
