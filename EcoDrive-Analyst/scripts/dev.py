from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
from typing import Iterator, Sequence


ROOT = Path(__file__).resolve().parents[1]
FULL_LOCK = ROOT / "requirements" / "locks" / "dev-full-py311-windows.txt"
ALL_EXTRAS = ".[app,api,ml,research,etl,dev]"
SUPPORTED_PYTHON = (3, 11)
LOCK_PROFILES = {
    "base": (),
    "app": ("app",),
    "api": ("api",),
    "ml": ("ml",),
    "research": ("research",),
    "etl": ("etl",),
    "dev-full": ("app", "api", "ml", "research", "etl", "dev"),
}
FAST_TESTS = (
    "tests/test_dev_cli_16d.py",
    "tests/test_dev_cli_16e.py",
    "tests/test_dependency_management_16c.py",
    "tests/test_api_18a.py",
    "tests/test_api_packaging_18a.py",
    "tests/test_ml_artifact_integrity_16c.py",
    "tests/test_ml_artifact_safety_16e.py",
    "tests/test_packaging_16b.py",
    "tests/test_quality_gate_16e.py",
)
RUFF_TARGETS = (
    "app.py",
    "pages",
    "src/vde_core",
    "src/vde_app",
    "src/vde_api",
    "capabilities/technical_research",
    "scripts/dev.py",
)
CLEAN_TARGETS = {
    "build": ROOT / "build",
    "dist": ROOT / "dist",
    "egg-info": ROOT / "ecodrive_analyst.egg-info",
    "pytest-cache": ROOT / ".pytest_cache",
}
LOCK_CONSTRAINTS = (
    Path("requirements.txt"),
    Path("requirements-ml.txt"),
    Path("requirements-research.txt"),
    Path("requirements/research-compatibility-py311-windows.txt"),
)


class DevError(RuntimeError):
    def __init__(self, message: str, *, exit_code: int = 1):
        super().__init__(message)
        self.exit_code = int(exit_code)


def _print_command(command: Sequence[str]) -> None:
    print("+ " + subprocess.list2cmdline([str(part) for part in command]), flush=True)


def run_command(
    command: Sequence[str | Path],
    *,
    env: dict[str, str] | None = None,
    check: bool = True,
) -> int:
    normalized = [str(part) for part in command]
    _print_command(normalized)
    completed = subprocess.run(normalized, cwd=ROOT, env=env, check=False)
    if check and completed.returncode:
        raise DevError(
            f"Command failed with exit code {completed.returncode}: {normalized[0]}",
            exit_code=completed.returncode,
        )
    return completed.returncode


def _venv_python(venv: Path) -> Path:
    candidates = (venv / "Scripts" / "python.exe", venv / "bin" / "python")
    for candidate in candidates:
        if candidate.is_file():
            # Preserve the venv invocation path.  On POSIX this is commonly a
            # symlink to the global interpreter; resolving it would make later
            # commands bypass the selected environment.
            return candidate.absolute()
    raise DevError(f"No Python interpreter found in virtual environment: {venv}")


def _require_venv_membership(python: Path, venv: Path) -> None:
    try:
        python.absolute().relative_to(venv.absolute())
    except ValueError as exc:
        raise DevError(f"Selected interpreter is outside the requested virtual environment: {python}") from exc
    details = _python_details(python)
    if not details["is_venv"] or Path(str(details["prefix"])).resolve() != venv.resolve():
        raise DevError(f"Selected interpreter does not report membership in the requested virtual environment: {venv}")


def selected_python(args: argparse.Namespace, *, require_venv: bool = False) -> Path:
    if args.venv is not None:
        venv = args.venv.expanduser().resolve()
        python = _venv_python(venv)
        _require_venv_membership(python, venv)
        return python
    if require_venv:
        raise DevError("This command requires an explicit --venv PATH.")
    if args.python is not None:
        candidate = args.python.expanduser().resolve()
        if not candidate.is_file():
            raise DevError(f"Selected Python interpreter does not exist: {candidate}")
        return candidate
    return Path(sys.executable).resolve()


def _require_supported_runtime(python: Path) -> None:
    probe = subprocess.run(
        [
            str(python),
            "-c",
            "import json,platform,struct,sys; "
            "print(json.dumps({'version': platform.python_version(), "
            "'implementation': platform.python_implementation(), 'bits': struct.calcsize('P') * 8})); "
            "raise SystemExit(not (sys.version_info[:2] == (3, 11) "
            "and platform.python_implementation() == 'CPython' and struct.calcsize('P') * 8 == 64))",
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    details = probe.stdout.strip() or "unknown"
    if probe.returncode:
        raise DevError(f"EcoDrive requires 64-bit CPython 3.11; selected interpreter reports {details}.")


def _python_details(python: Path) -> dict[str, object]:
    source = (
        "import json,platform,sys; "
        "print(json.dumps({'version': platform.python_version(), 'implementation': platform.python_implementation(), "
        "'executable': sys.executable, 'prefix': sys.prefix, 'base_prefix': sys.base_prefix, "
        "'is_venv': sys.prefix != sys.base_prefix}))"
    )
    probe = subprocess.run(
        [str(python), "-c", source],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    if probe.returncode:
        raise DevError(f"Unable to inspect selected interpreter: {python}")
    return json.loads(probe.stdout)


def _require_windows_lock() -> None:
    if platform.system() != "Windows":
        raise DevError(
            "Committed dependency locks support only 64-bit Windows/CPython 3.11. "
            "Refusing an unlocked resolution on this platform."
        )


def _strip_separator(extra: Sequence[str]) -> list[str]:
    result = list(extra)
    if result[:1] == ["--"]:
        return result[1:]
    return result


@contextmanager
def isolated_database(python: Path) -> Iterator[dict[str, str]]:
    with tempfile.TemporaryDirectory(prefix="ecodrive-dev-qa-") as temp_dir:
        database = Path(temp_dir) / "synthetic-qa.db"
        env = os.environ.copy()
        env["ECO_DRIVE_DB_PATH"] = str(database)
        env["ECO_DRIVE_QA_DB_PATH"] = str(database)
        env["ECODRIVE_QA_MODE"] = "1"
        run_command(
            [python, ROOT / "scripts" / "create_qa_mock_dbs.py", "--output", database],
            env=env,
        )
        print(f"Synthetic QA database: {database}")
        yield env


def command_setup(args: argparse.Namespace) -> int:
    _require_windows_lock()
    if args.venv is None:
        raise DevError("setup requires --venv PATH so an existing environment is never selected implicitly.")
    venv = args.venv.expanduser().resolve()
    bootstrap = selected_python(argparse.Namespace(venv=None, python=args.python))
    _require_supported_runtime(bootstrap)
    if venv.exists():
        python = _venv_python(venv)
        print(f"Reusing existing virtual environment: {venv}")
    else:
        print(f"Creating virtual environment: {venv}")
        run_command([bootstrap, "-m", "venv", venv])
        python = _venv_python(venv)
    _require_venv_membership(python, venv)
    _require_supported_runtime(python)
    run_command([python, "-m", "pip", "install", "--require-hashes", "-r", FULL_LOCK])
    run_command([python, "-m", "pip", "install", "--no-deps", "--no-build-isolation", "-e", ALL_EXTRAS])
    run_command([python, "-m", "pip", "check"])
    run_command(
        [
            python,
            ROOT / "scripts" / "verify_dependency_profile.py",
            "--profile",
            "dev",
            "--lock",
            FULL_LOCK,
            "--include",
            "app",
            "--include",
            "api",
            "--include",
            "ml",
            "--include",
            "research",
            "--include",
            "etl",
        ]
    )
    return 0


def command_doctor(args: argparse.Namespace) -> int:
    python = selected_python(args)
    _require_supported_runtime(python)
    python_details = _python_details(python)
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    payload = {
        "project_root": str(ROOT),
        "project": project["name"],
        "project_version": project["version"],
        "interpreter": str(python),
        "python_version": python_details["version"],
        "python_implementation": python_details["implementation"],
        "virtual_environment": python_details["prefix"] if python_details["is_venv"] else None,
        "platform": platform.platform(),
        "supported_lock": str(FULL_LOCK),
        "database_override": os.environ.get("ECO_DRIVE_DB_PATH"),
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    run_command([python, "-m", "pip", "check"])
    if args.verify_pins:
        run_command(
            [
                python,
                ROOT / "scripts" / "verify_dependency_profile.py",
                "--profile",
                "dev",
                "--lock",
                FULL_LOCK,
                "--include",
                "app",
                "--include",
                "api",
                "--include",
                "ml",
                "--include",
                "research",
                "--include",
                "etl",
            ]
        )
    return 0


def command_run(args: argparse.Namespace) -> int:
    python = selected_python(args)
    env = os.environ.copy()
    if args.db is not None:
        database = args.db.expanduser().resolve()
        env["ECO_DRIVE_DB_PATH"] = str(database)
        print(f"Application database override: {database}")
    command = [python, "-m", "streamlit", "run", ROOT / "app.py", *_strip_separator(args.extra)]
    return run_command(command, env=env, check=False)


def command_run_api(args: argparse.Namespace) -> int:
    python = selected_python(args)
    command = [
        python,
        "-m",
        "uvicorn",
        "src.vde_api.main:app",
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        *_strip_separator(args.extra),
    ]
    return run_command(command, check=False)


def _run_tests(args: argparse.Namespace, selection: Sequence[str]) -> int:
    python = selected_python(args)
    with isolated_database(python) as env:
        return run_command(
            [python, "-m", "pytest", *selection, "-q", "--tb=short", *_strip_separator(args.extra)],
            env=env,
            check=False,
        )


def command_test(args: argparse.Namespace) -> int:
    return _run_tests(args, ("tests",))


def command_test_fast(args: argparse.Namespace) -> int:
    print("Fast deterministic subset (not the complete regression suite):")
    for test_path in FAST_TESTS:
        print(f"  - {test_path}")
    return _run_tests(args, FAST_TESTS)


def command_lint(args: argparse.Namespace) -> int:
    python = selected_python(args)
    return run_command([python, "-m", "ruff", "check", *RUFF_TARGETS], check=False)


def command_format_check(args: argparse.Namespace) -> int:
    python = selected_python(args)
    return run_command([python, "-m", "ruff", "format", "--check", *RUFF_TARGETS], check=False)


def command_build(args: argparse.Namespace) -> int:
    python = selected_python(args)
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    return run_command([python, "-m", "build", "--no-isolation", "--outdir", output], check=False)


def command_verify_artifacts(args: argparse.Namespace) -> int:
    python = selected_python(args)
    return run_command(
        [python, ROOT / "scripts" / "inspect_distribution_artifacts.py", args.dist_dir.expanduser().resolve()],
        check=False,
    )


def command_verify_ml(args: argparse.Namespace) -> int:
    python = selected_python(args)
    source = (
        "import json; from src.vde_core.ml_artifact_integrity import verify_trusted_ml_artifact; "
        f"print(json.dumps(verify_trusted_ml_artifact(root={str(ROOT)!r}, check_runtime=True), indent=2, sort_keys=True))"
    )
    return run_command([python, "-c", source], check=False)


def _lock_command(python: Path, profile: str) -> list[str | Path]:
    command: list[str | Path] = [
        python,
        "-m",
        "piptools",
        "compile",
        "--allow-unsafe",
        "--generate-hashes",
        "--strip-extras",
    ]
    for constraint in LOCK_CONSTRAINTS:
        command.extend(("--constraint", constraint))
    for extra in LOCK_PROFILES[profile]:
        command.extend(("--extra", extra))
    command.extend(
        (
            "--output-file",
            Path("requirements/locks") / f"{profile}-py311-windows.txt",
            Path("pyproject.toml"),
        )
    )
    return command


def command_lock(args: argparse.Namespace) -> int:
    _require_windows_lock()
    python = selected_python(args)
    _require_supported_runtime(python)
    profiles = LOCK_PROFILES if args.profile == "all" else (args.profile,)
    for profile in profiles:
        run_command(_lock_command(python, profile))
    return 0


def command_clean(args: argparse.Namespace) -> int:
    for name in args.targets:
        target = CLEAN_TARGETS[name]
        absolute = target.absolute()
        resolved = target.resolve()
        if not absolute.parent.exists() or not os.path.samefile(absolute.parent, ROOT.resolve()):
            raise DevError(f"Refusing unsafe clean target outside the project root: {resolved}")
        if not resolved.exists():
            print(f"Already absent: {resolved}")
            continue
        attributes = int(getattr(absolute.lstat(), "st_file_attributes", 0))
        if absolute.is_symlink() or attributes & 0x400:
            raise DevError(f"Refusing redirected clean target: {resolved}")
        relative = resolved.relative_to(ROOT.resolve())
        tracked = subprocess.run(
            ["git", "-C", str(ROOT), "ls-files", "--", relative.as_posix()],
            check=False,
            capture_output=True,
            text=True,
        )
        if tracked.stdout.strip():
            raise DevError(f"Refusing to remove tracked content below clean target: {relative}")
        if resolved.is_dir():
            shutil.rmtree(resolved)
        else:
            resolved.unlink()
        print(f"Removed allowlisted generated output: {resolved}")
    return 0


def command_verify(args: argparse.Namespace) -> int:
    steps = (
        ("test-fast", command_test_fast),
        ("lint", command_lint),
        ("format-check", command_format_check),
        ("verify-ml", command_verify_ml),
        ("build", command_build),
        ("verify-artifacts", command_verify_artifacts),
    )
    shared = argparse.Namespace(
        venv=args.venv,
        python=args.python,
        extra=[],
        output=ROOT / "dist",
        dist_dir=ROOT / "dist",
    )
    for name, function in steps:
        print(f"\n== verify: {name} ==", flush=True)
        code = function(shared)
        if code:
            print(f"Verification stopped: {name} returned {code}.", file=sys.stderr)
            return code
    return 0


def _dependency_pin_command(python: Path) -> list[str | Path]:
    return [
        python,
        ROOT / "scripts" / "verify_dependency_profile.py",
        "--profile",
        "dev",
        "--lock",
        FULL_LOCK,
        "--include",
        "app",
        "--include",
        "api",
        "--include",
        "ml",
        "--include",
        "research",
        "--include",
        "etl",
    ]


def _mandatory_test_command(python: Path, node_id: str) -> list[str | Path]:
    module_path, separator, function_name = node_id.partition("::")
    if not separator or not module_path.endswith(".py") or not function_name.isidentifier():
        raise DevError(f"Invalid mandatory test node ID: {node_id}")
    module_name = module_path[:-3].replace("/", ".").replace("\\", ".")
    source = (
        f"from {module_name} import {function_name} as mandatory_test; "
        "mandatory_test(); print('MANDATORY_TEST_EXECUTED=YES')"
    )
    return [python, "-c", source]


def _git_commit() -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    commit = completed.stdout.strip()
    return commit if completed.returncode == 0 and commit else "UNKNOWN"


def _gate_result(name: str, commands: Sequence[Sequence[str | Path]]) -> dict[str, object]:
    return {
        "name": name,
        "status": "NOT_RUN",
        "duration_seconds": 0.0,
        "commands": [[str(part) for part in command] for command in commands],
        "exit_code": None,
    }


def _execute_gate(result: dict[str, object], *, env: dict[str, str] | None = None) -> int:
    started = time.perf_counter()
    exit_code = 0
    try:
        for command in result["commands"]:
            exit_code = run_command(command, env=env, check=False)
            if exit_code:
                break
    except Exception as exc:
        print(f"Gate {result['name']} failed before completion: {exc}", file=sys.stderr)
        exit_code = exc.exit_code if isinstance(exc, DevError) else 1
    result["duration_seconds"] = round(time.perf_counter() - started, 3)
    result["exit_code"] = int(exit_code)
    result["status"] = "PASS" if exit_code == 0 else "FAIL"
    return int(exit_code)


def command_quality_gate(args: argparse.Namespace) -> int:
    python = selected_python(args, require_venv=True)
    summary_path = args.summary.expanduser().resolve()
    runtime_probe = (
        "import platform,struct,sys; "
        "raise SystemExit(not (sys.version_info[:2] == (3,11) and "
        "platform.python_implementation() == 'CPython' and struct.calcsize('P') * 8 == 64))"
    )
    ml_reference = "tests/test_ml_artifact_integrity_16c.py::test_committed_artifact_hash_load_and_reference_inference"

    with tempfile.TemporaryDirectory(prefix="ecodrive-quality-build-") as build_temp:
        build_output = Path(build_temp) / "dist"
        gates = [
            _gate_result("supported_runtime", ([python, "-c", runtime_probe],)),
            _gate_result(
                "dependency_integrity",
                ([python, "-m", "pip", "check"], _dependency_pin_command(python)),
            ),
            _gate_result("ruff_lint", ([python, "-m", "ruff", "check", *RUFF_TARGETS],)),
            _gate_result("ruff_format", ([python, "-m", "ruff", "format", "--check", *RUFF_TARGETS],)),
            _gate_result("full_regression", ([python, "-m", "pytest", "tests", "-q", "--tb=short"],)),
            _gate_result("canonical_ml_reference", (_mandatory_test_command(python, ml_reference),)),
            _gate_result(
                "distribution_build",
                ([python, "-m", "build", "--no-isolation", "--outdir", build_output],),
            ),
            _gate_result(
                "distribution_inspection",
                ([python, ROOT / "scripts" / "inspect_distribution_artifacts.py", build_output],),
            ),
        ]

        first_failure = 0
        isolated_env: dict[str, str] | None = None
        try:
            for result in gates:
                if first_failure:
                    continue
                print(f"\n== quality-gate: {result['name']} ==", flush=True)
                if result["name"] == "full_regression":
                    with isolated_database(python) as isolated_env:
                        first_failure = _execute_gate(result, env=isolated_env)
                else:
                    first_failure = _execute_gate(result)
        finally:
            summary = {
                "schema_version": 2,
                "overall_status": "PASS" if not first_failure and all(g["status"] == "PASS" for g in gates) else "FAIL",
                "project_root": str(ROOT),
                "interpreter": str(python),
                "commit_sha": _git_commit(),
                "gates": gates,
            }
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            print(f"Quality-gate summary: {summary_path}")

    return first_failure or (0 if summary["overall_status"] == "PASS" else 1)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dev.py",
        description="EcoDrive developer operations (Windows/CPython 3.11 lock baseline).",
    )
    parser.add_argument("--venv", type=Path, help="Explicit virtual-environment directory.")
    parser.add_argument("--python", type=Path, help="Explicit Python executable when no --venv is selected.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("setup", help="Create/reuse --venv and install the approved full lock.")
    doctor = subparsers.add_parser("doctor", help="Report environment and dependency diagnostics.")
    doctor.add_argument("--verify-pins", action="store_true", help="Also compare the environment to the full lock.")
    run = subparsers.add_parser("run", help="Launch the source-tree Streamlit application.")
    run.add_argument("--db", type=Path, help="Explicit database override for this process.")
    run.add_argument("extra", nargs=argparse.REMAINDER, help="Arguments forwarded to Streamlit after --.")
    run_api = subparsers.add_parser("run-api", help="Launch the local engineering API on 127.0.0.1:8000.")
    run_api.add_argument("extra", nargs=argparse.REMAINDER, help="Arguments forwarded to Uvicorn after --.")
    test = subparsers.add_parser("test", help="Run the established tests/ regression with a disposable QA database.")
    test.add_argument("extra", nargs=argparse.REMAINDER, help="Arguments forwarded to pytest after --.")
    test_fast = subparsers.add_parser("test-fast", help="Run the documented deterministic fast subset only.")
    test_fast.add_argument("extra", nargs=argparse.REMAINDER, help="Arguments forwarded to pytest after --.")
    subparsers.add_parser("lint", help="Run non-mutating Ruff lint checks.")
    subparsers.add_parser("format-check", help="Run non-mutating Ruff formatting checks.")
    build = subparsers.add_parser("build", help="Build wheel and sdist with the approved toolchain.")
    build.add_argument("--output", type=Path, default=ROOT / "dist")
    artifacts = subparsers.add_parser("verify-artifacts", help="Run the existing distribution inspector.")
    artifacts.add_argument("--dist-dir", type=Path, default=ROOT / "dist")
    subparsers.add_parser("verify-ml", help="Verify only the committed canonical ML artifact.")
    lock = subparsers.add_parser("lock", help="Explicitly regenerate selected Windows lock files.")
    lock.add_argument("--profile", choices=(*LOCK_PROFILES, "all"), default="all")
    subparsers.add_parser("verify", help="Run the documented stop-on-failure developer verification sequence.")
    quality_gate = subparsers.add_parser("quality-gate", help="Run all mandatory release-candidate quality gates.")
    quality_gate.add_argument(
        "--summary",
        type=Path,
        default=ROOT / "artifacts" / "quality-gate-summary.json",
        help="Machine-readable JSON result path.",
    )
    clean = subparsers.add_parser("clean", help="Remove only selected allowlisted generated outputs.")
    clean.add_argument("targets", nargs="+", choices=tuple(CLEAN_TARGETS))
    subparsers.add_parser("help", help="Show this command reference.")
    return parser


COMMANDS = {
    "setup": command_setup,
    "doctor": command_doctor,
    "run": command_run,
    "run-api": command_run_api,
    "test": command_test,
    "test-fast": command_test_fast,
    "lint": command_lint,
    "format-check": command_format_check,
    "build": command_build,
    "verify-artifacts": command_verify_artifacts,
    "verify-ml": command_verify_ml,
    "lock": command_lock,
    "verify": command_verify,
    "quality-gate": command_quality_gate,
    "clean": command_clean,
}


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "help":
        parser.print_help()
        return 0
    try:
        return COMMANDS[args.command](args)
    except DevError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return exc.exit_code
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
