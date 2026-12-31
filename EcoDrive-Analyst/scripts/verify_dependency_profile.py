from __future__ import annotations

import argparse
import importlib
from importlib import metadata
import json
from pathlib import Path
import re
import sys


PROFILE_IMPORTS = {
    "base": ("numpy", "pandas", "scipy", "src.vde_core"),
    "app": ("plotly", "streamlit", "httpx", "pydantic", "src.vde_app.api_client"),
    "api": ("fastapi", "pydantic", "uvicorn", "src.vde_api"),
    "ml": ("joblib", "sklearn", "xgboost"),
    "research": ("bs4", "certifi", "ddgs", "langchain_openai", "langgraph", "pydantic", "pypdf", "requests"),
    "etl": ("matplotlib", "openpyxl", "sklearn"),
    "dev": ("build", "httpx", "piptools", "pytest", "IPython"),
}

PIN_RE = re.compile(r"^([A-Za-z0-9_.-]+)==([^\s\\]+)")


def _normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def parse_lock(path: Path) -> dict[str, str]:
    pins: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        match = PIN_RE.match(raw_line.strip())
        if match:
            pins[_normalize(match.group(1))] = match.group(2)
    if not pins:
        raise SystemExit(f"No exact pins found in lock file: {path}")
    return pins


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify an installed EcoDrive dependency profile.")
    parser.add_argument("--profile", choices=tuple(PROFILE_IMPORTS), required=True)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--include", action="append", choices=tuple(PROFILE_IMPORTS), default=[])
    args = parser.parse_args()

    pins = parse_lock(args.lock)
    installed = {_normalize(dist.metadata["Name"]): dist.version for dist in metadata.distributions()}
    mismatches = {
        name: {"expected": expected, "actual": installed.get(name)}
        for name, expected in pins.items()
        if installed.get(name) != expected
    }

    profiles = list(dict.fromkeys(["base", args.profile, *args.include]))
    imported: list[str] = []
    import_errors: dict[str, str] = {}
    for profile in profiles:
        for module_name in PROFILE_IMPORTS[profile]:
            if module_name in imported:
                continue
            try:
                importlib.import_module(module_name)
                imported.append(module_name)
            except Exception as exc:  # pragma: no cover - exercised by profile environments
                import_errors[module_name] = f"{type(exc).__name__}: {exc}"

    result = {
        "python": sys.version.split()[0],
        "profile": args.profile,
        "included_profiles": profiles,
        "lock": str(args.lock),
        "locked_distributions": len(pins),
        "installed_distributions": len(installed),
        "mismatches": mismatches,
        "imported": imported,
        "import_errors": import_errors,
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    if mismatches or import_errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
