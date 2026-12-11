from __future__ import annotations

import ast
from pathlib import Path
import tomllib

from setuptools import find_namespace_packages

from src.vde_core.cycles import list_cycle_names, load_cycle_csv


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_CYCLES = {
    "FTP75",
    "FTP75_HWFET",
    "FTP_75_3BAGs",
    "HWFET",
    "WLTP_Class3ab",
}


def test_pyproject_preserves_namespaces_and_excludes_runtime_test_packages():
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    discovery = metadata["tool"]["setuptools"]["packages"]["find"]
    packages = set(
        find_namespace_packages(
            where=str(ROOT),
            include=tuple(discovery["include"]),
            exclude=tuple(discovery["exclude"]),
        )
    )

    assert "src.vde_core" in packages
    assert "src.vde_core.estimation" in packages
    assert "src.vde_app" in packages
    assert "capabilities.technical_research" in packages
    assert not any(package == "tests" or package.endswith(".tests") for package in packages)


def test_core_compact_state_has_no_application_layer_import():
    path = ROOT / "src" / "vde_core" / "vde_request_compact_state.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imported_modules = {
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module
    }
    assert not any(module.startswith("src.vde_app") for module in imported_modules)


def test_application_domain_editor_path_remains_compatible():
    from src.vde_app.components import vde_request_domain_editors as app_helpers
    from src.vde_core import vde_request_domain_editors as core_helpers

    assert app_helpers.resolve_domain_display is core_helpers.resolve_domain_display
    assert app_helpers.sanitize_domain_inputs is core_helpers.sanitize_domain_inputs


def test_packaged_cycles_match_source_tree_bytes():
    source_dir = ROOT / "data" / "cycles"
    packaged_dir = ROOT / "src" / "vde_core" / "resources" / "cycles"
    assert {path.stem for path in packaged_dir.glob("*.csv")} == EXPECTED_CYCLES
    for cycle_name in EXPECTED_CYCLES:
        assert (packaged_dir / f"{cycle_name}.csv").read_bytes() == (source_dir / f"{cycle_name}.csv").read_bytes()


def test_packaged_inertia_table_matches_source_tree_content():
    source = ROOT / "data" / "standards" / "inertia_classes_by_mass.csv"
    packaged = (
        ROOT / "src" / "vde_core" / "resources" / "standards" / "inertia_classes_by_mass.csv"
    )
    assert packaged.read_text(encoding="utf-8") == source.read_text(encoding="utf-8")


def test_cycle_loader_uses_packaged_resource_outside_source_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert set(list_cycle_names()) == EXPECTED_CYCLES
    cycle = load_cycle_csv("FTP75_HWFET")
    assert len(cycle) == 2139
    assert {"t", "v", "phase"} <= set(cycle.columns)


def test_unrelated_working_directory_cannot_shadow_canonical_cycle(tmp_path, monkeypatch):
    unrelated_cycles = tmp_path / "data" / "cycles"
    unrelated_cycles.mkdir(parents=True)
    (unrelated_cycles / "FTP75_HWFET.csv").write_text("t,v\n0,999\n", encoding="utf-8")

    monkeypatch.chdir(tmp_path)
    cycle = load_cycle_csv("FTP75_HWFET")

    assert len(cycle) == 2139
    assert float(cycle["v"].max()) < 999.0
