from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any
import zipfile

try:
    from scripts.inspect_distribution_artifacts import _inspect
except ModuleNotFoundError:  # Direct execution adds scripts/, not the repository root, to sys.path.
    from inspect_distribution_artifacts import _inspect


IGNORED_WHEEL_MEMBERS = {"RECORD"}


def _sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _wheel_inventory(path: Path) -> dict[str, str]:
    with zipfile.ZipFile(path) as archive:
        return {
            name: _sha256_bytes(archive.read(name))
            for name in sorted(archive.namelist())
            if not any(name.endswith(f".dist-info/{ignored}") for ignored in IGNORED_WHEEL_MEMBERS)
            and not name.endswith("/")
        }


def build_distribution_manifest(primary_dir: Path, rebuilt_dir: Path, commit_sha: str) -> dict[str, Any]:
    primary_wheels = sorted(primary_dir.glob("*.whl"))
    sdists = sorted(primary_dir.glob("*.tar.gz"))
    rebuilt_wheels = sorted(rebuilt_dir.glob("*.whl"))
    if (len(primary_wheels), len(sdists), len(rebuilt_wheels)) != (1, 1, 1):
        raise ValueError("Expected one primary wheel, one primary sdist, and one rebuilt wheel.")

    primary_wheel, sdist, rebuilt_wheel = primary_wheels[0], sdists[0], rebuilt_wheels[0]
    inspected = {
        "primary_wheel": _inspect(primary_wheel),
        "source_distribution": _inspect(sdist),
        "sdist_rebuilt_wheel": _inspect(rebuilt_wheel),
    }
    primary_inventory = _wheel_inventory(primary_wheel)
    rebuilt_inventory = _wheel_inventory(rebuilt_wheel)
    missing = sorted(set(primary_inventory) - set(rebuilt_inventory))
    unexpected = sorted(set(rebuilt_inventory) - set(primary_inventory))
    changed = sorted(
        name
        for name in set(primary_inventory) & set(rebuilt_inventory)
        if primary_inventory[name] != rebuilt_inventory[name]
    )
    if missing or unexpected or changed:
        raise ValueError(
            json.dumps(
                {"missing_from_rebuilt": missing, "unexpected_in_rebuilt": unexpected, "changed": changed},
                indent=2,
            )
        )
    return {
        "schema_version": 1,
        "commit_sha": commit_sha,
        "status": "PASS",
        "comparison": {
            "status": "FUNCTIONALLY_IDENTICAL",
            "ignored_members": sorted(IGNORED_WHEEL_MEMBERS),
            "functional_member_count": len(primary_inventory),
            "functional_content_sha256": _sha256_bytes(
                json.dumps(primary_inventory, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ),
        },
        "artifacts": inspected,
        "functional_inventory": primary_inventory,
    }


def _sanitize(value: Any, replacements: list[tuple[str, str]]) -> Any:
    if isinstance(value, dict):
        return {key: _sanitize(item, replacements) for key, item in value.items()}
    if isinstance(value, list):
        return [_sanitize(item, replacements) for item in value]
    if isinstance(value, str):
        sanitized = value
        for raw, label in replacements:
            sanitized = sanitized.replace(raw, label).replace(raw.replace("\\", "/"), label)
        return sanitized
    return value


def sanitize_quality_gate(source: Path, destination: Path, replacements: list[tuple[str, str]]) -> dict[str, Any]:
    raw = json.loads(source.read_text(encoding="utf-8"))
    public = _sanitize(raw, replacements)
    public["evidence_visibility"] = "PUBLIC_SANITIZED"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(public, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return public


def main() -> None:
    parser = argparse.ArgumentParser(description="Sprint 16F distribution closure evidence tools.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    manifest = subparsers.add_parser("manifest")
    manifest.add_argument("--primary-dir", type=Path, required=True)
    manifest.add_argument("--rebuilt-dir", type=Path, required=True)
    manifest.add_argument("--commit-sha", required=True)
    manifest.add_argument("--output", type=Path, required=True)
    sanitize = subparsers.add_parser("sanitize-quality-gate")
    sanitize.add_argument("--source", type=Path, required=True)
    sanitize.add_argument("--output", type=Path, required=True)
    sanitize.add_argument("--replace", action="append", default=[], metavar="PATH=LABEL")
    args = parser.parse_args()

    if args.command == "manifest":
        result = build_distribution_manifest(args.primary_dir, args.rebuilt_dir, args.commit_sha)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    else:
        replacements = []
        for replacement in args.replace:
            raw, separator, label = replacement.partition("=")
            if not separator or not raw or not label:
                raise SystemExit("Each --replace must use PATH=LABEL.")
            replacements.append((raw, label))
        result = sanitize_quality_gate(args.source, args.output, replacements)
    print(json.dumps({"status": result.get("status", result.get("overall_status")), "output": args.output.name}))


if __name__ == "__main__":
    main()
