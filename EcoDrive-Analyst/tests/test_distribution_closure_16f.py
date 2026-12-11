from __future__ import annotations

import json
from pathlib import Path
import zipfile

import pytest

from scripts.validate_distribution_closure import build_distribution_manifest, sanitize_quality_gate


def _wheel(path: Path, members: dict[str, bytes]) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in members.items():
            archive.writestr(name, content)


def test_wheel_inventory_comparison_ignores_record_but_rejects_functional_change(tmp_path, monkeypatch):
    primary = tmp_path / "primary"
    rebuilt = tmp_path / "rebuilt"
    primary.mkdir()
    rebuilt.mkdir()
    common = {"src/vde_core/__init__.py": b"same", "pkg.dist-info/METADATA": b"same"}
    _wheel(primary / "pkg.whl", {**common, "pkg.dist-info/RECORD": b"one"})
    _wheel(rebuilt / "pkg.whl", {**common, "pkg.dist-info/RECORD": b"two"})
    (primary / "pkg.tar.gz").write_bytes(b"placeholder")
    monkeypatch.setattr("scripts.validate_distribution_closure._inspect", lambda path: {"artifact": path.name})

    result = build_distribution_manifest(primary, rebuilt, "abc123")
    assert result["status"] == "PASS"
    assert result["comparison"]["functional_member_count"] == 2

    _wheel(rebuilt / "pkg.whl", {**common, "src/vde_core/__init__.py": b"changed"})
    with pytest.raises(ValueError, match="changed"):
        build_distribution_manifest(primary, rebuilt, "abc123")


def test_quality_gate_public_evidence_replaces_private_paths(tmp_path):
    private_root = r"C:\Users\Example\repo"
    source = tmp_path / "raw.json"
    output = tmp_path / "public.json"
    source.write_text(
        json.dumps(
            {
                "overall_status": "PASS",
                "project_root": private_root,
                "commands": [[private_root + r"\.venv\python.exe"]],
            }
        ),
        encoding="utf-8",
    )

    result = sanitize_quality_gate(source, output, [(private_root, "<project-root>")])

    assert result["project_root"] == "<project-root>"
    assert private_root not in output.read_text(encoding="utf-8")
    assert result["evidence_visibility"] == "PUBLIC_SANITIZED"
