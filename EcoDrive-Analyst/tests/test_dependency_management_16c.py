from __future__ import annotations

from pathlib import Path
import tomllib


ROOT = Path(__file__).resolve().parents[1]


def test_dependency_groups_are_explicit_and_keep_verified_versions():
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = metadata["project"]
    extras = project["optional-dependencies"]

    assert set(extras) == {"app", "api", "ml", "research", "etl", "dev"}
    assert "pydantic==2.13.5" in extras["research"]
    assert "openpyxl==3.1.5" in extras["etl"]
    assert "matplotlib==3.11.2" in extras["etl"]
    assert "setuptools==65.5.0" in extras["dev"]
    assert "pip==26.1.2" in extras["dev"]
    assert "pip-tools==7.5.3" in extras["dev"]
    assert "build==1.6.1" in extras["dev"]
    assert "pytest==9.1.1" in extras["dev"]
    assert "ipykernel==6.29.2" in extras["dev"]
    assert project["requires-python"] == ">=3.11,<3.12"


def test_legacy_requirements_remain_available_during_transition():
    for filename in ("requirements.txt", "requirements-ml.txt", "requirements-research.txt"):
        assert (ROOT / filename).is_file()
