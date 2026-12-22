from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile
import zipfile


FORBIDDEN_SUFFIXES = {".db", ".sqlite", ".sqlite3", ".joblib", ".pkl", ".pickle", ".ipynb"}
FORBIDDEN_DIRECTORY_NAMES = {"models", "notebooks"}
FORBIDDEN_DIRECTORY_PAIRS = {("data", "images"), ("data", "db")}
FORBIDDEN_NAME_FRAGMENTS = {"credential", "private_config", "secrets"}
REQUIRED_CYCLES = {
    "FTP75.csv",
    "FTP75_HWFET.csv",
    "FTP_75_3BAGs.csv",
    "HWFET.csv",
    "WLTP_Class3ab.csv",
}
ALLOWED_TRUSTED_MODEL_MEMBERS = {
    "models",
    "models/__init__.py",
    "models/powertrain_scenario_ml.joblib",
    "models/powertrain_scenario_ml.manifest.json",
}


def _is_allowed_trusted_model_member(member: str) -> bool:
    normalized = member.replace("\\", "/").lower().lstrip("./")
    return any(normalized == allowed or normalized.endswith(f"/{allowed}") for allowed in ALLOWED_TRUSTED_MODEL_MEMBERS)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _members(path: Path) -> list[str]:
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as archive:
            return archive.namelist()
    with tarfile.open(path, "r:gz") as archive:
        return archive.getnames()


def _inspect(path: Path) -> dict:
    members = _members(path)
    normalized = [member.replace("\\", "/") for member in members]
    forbidden = []
    for member in normalized:
        if _is_allowed_trusted_model_member(member):
            continue
        lower = member.lower()
        member_path = PurePosixPath(lower)
        suffix = member_path.suffix
        parts = member_path.parts
        adjacent_parts = set(zip(parts, parts[1:]))
        forbidden_directory = bool(FORBIDDEN_DIRECTORY_NAMES.intersection(parts)) or bool(
            FORBIDDEN_DIRECTORY_PAIRS.intersection(adjacent_parts)
        )
        forbidden_name = member_path.name == ".env" or any(
            fragment in member_path.name for fragment in FORBIDDEN_NAME_FRAGMENTS
        )
        if suffix in FORBIDDEN_SUFFIXES or forbidden_directory or forbidden_name:
            forbidden.append(member)
    cycle_members = {
        PurePosixPath(member).name
        for member in normalized
        if "/src/vde_core/resources/cycles/" in f"/{member}" or member.startswith("src/vde_core/resources/cycles/")
    }
    missing = sorted(REQUIRED_CYCLES - cycle_members)
    if path.suffix == ".whl":
        required_fragments = (
            "src/vde_core/__init__.py",
            "src/vde_core/estimation/",
            "src/vde_app/__init__.py",
            "capabilities/technical_research/__init__.py",
            ".dist-info/METADATA",
        )
    else:
        required_fragments = ("/pyproject.toml", "/README.md", "/src/vde_core/__init__.py")
    absent_fragments = [
        fragment for fragment in required_fragments if not any(fragment in member for member in normalized)
    ]
    if path.suffix == ".whl":
        runtime_exclusions = [
            member
            for member in normalized
            if member.startswith(("tests/", "etl/", "models/", "notebooks/", "scripts/"))
            and not _is_allowed_trusted_model_member(member)
        ]
    else:
        runtime_exclusions = []
    if forbidden or missing or absent_fragments or runtime_exclusions:
        raise SystemExit(
            json.dumps(
                {
                    "artifact": str(path),
                    "forbidden": forbidden,
                    "missing_cycles": missing,
                    "missing_required_fragments": absent_fragments,
                    "wheel_runtime_exclusions": runtime_exclusions,
                },
                indent=2,
            )
        )
    return {
        "artifact": path.name,
        "size_bytes": path.stat().st_size,
        "sha256": _sha256(path),
        "member_count": len(members),
        "cycle_resources": sorted(cycle_members),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dist_dir", type=Path)
    args = parser.parse_args()
    artifacts = sorted([*args.dist_dir.glob("*.whl"), *args.dist_dir.glob("*.tar.gz")])
    if len(artifacts) != 2:
        raise SystemExit(f"Expected one wheel and one sdist in {args.dist_dir}; found {len(artifacts)}")
    print(json.dumps([_inspect(path) for path in artifacts], indent=2))


if __name__ == "__main__":
    main()
