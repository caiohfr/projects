from __future__ import annotations

from pathlib import Path
import tomllib

from setuptools import find_namespace_packages


ROOT = Path(__file__).resolve().parents[1]


def test_api_package_is_discovered_for_distribution() -> None:
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    discovery = metadata["tool"]["setuptools"]["packages"]["find"]
    packages = set(
        find_namespace_packages(
            where=str(ROOT),
            include=tuple(discovery["include"]),
            exclude=tuple(discovery["exclude"]),
        )
    )
    assert "src.vde_api" in packages


def test_base_profile_does_not_include_api_ui_or_ml_dependencies() -> None:
    lock = (ROOT / "requirements" / "locks" / "base-py311-windows.txt").read_text(encoding="utf-8").lower()
    for distribution in ("fastapi==", "pydantic==", "uvicorn==", "streamlit==", "xgboost=="):
        assert distribution not in lock


def test_api_profile_and_full_profile_are_registered() -> None:
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert metadata["project"]["optional-dependencies"]["api"] == [
        "fastapi==0.167.0",
        "pydantic==2.13.5",
        "uvicorn==0.56.0",
    ]
    assert (ROOT / "requirements" / "locks" / "api-py311-windows.txt").is_file()
