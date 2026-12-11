from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("ecodrive_dev", ROOT / "scripts" / "dev.py")
assert SPEC and SPEC.loader
dev = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(dev)


class DevCli16DTests(unittest.TestCase):
    def test_root_is_resolved_from_script_not_working_directory(self) -> None:
        self.assertEqual(dev.ROOT, ROOT)

    def test_help_and_all_required_commands_parse(self) -> None:
        parser = dev.build_parser()
        commands = (
            "setup",
            "doctor",
            "run",
            "run-api",
            "test",
            "test-fast",
            "lint",
            "format-check",
            "build",
            "verify-artifacts",
            "verify-ml",
            "lock",
            "verify",
            "quality-gate",
            "clean",
            "help",
        )
        for command in commands:
            argv = [command, "build"] if command == "clean" else [command]
            self.assertEqual(parser.parse_args(argv).command, command)
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(dev.main(["help"]), 0)
        self.assertIn("test-fast", output.getvalue())

    def test_venv_python_supports_windows_and_posix_layouts(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            windows = root / "windows" / "Scripts" / "python.exe"
            windows.parent.mkdir(parents=True)
            windows.touch()
            self.assertTrue(dev._venv_python(root / "windows").samefile(windows))
            posix = root / "posix" / "bin" / "python"
            posix.parent.mkdir(parents=True)
            posix.touch()
            self.assertTrue(dev._venv_python(root / "posix").samefile(posix))

    def test_python_details_detects_selected_virtual_environment(self) -> None:
        details = dev._python_details(Path(sys.executable))
        self.assertEqual(details["version"], ".".join(map(str, sys.version_info[:3])))
        self.assertEqual(details["is_venv"], sys.prefix != sys.base_prefix)

    def test_setup_requires_explicit_venv(self) -> None:
        args = argparse.Namespace(venv=None, python=Path(sys.executable))
        with mock.patch.object(dev, "_require_windows_lock"):
            with self.assertRaisesRegex(dev.DevError, "requires --venv"):
                dev.command_setup(args)

    def test_setup_editable_install_disables_resolution_and_build_isolation(self) -> None:
        args = argparse.Namespace(venv=Path("selected-venv"), python=Path(sys.executable))
        selected = Path(sys.executable)
        commands = []
        with (
            mock.patch.object(dev, "_require_windows_lock"),
            mock.patch.object(dev, "selected_python", return_value=selected),
            mock.patch.object(dev, "_venv_python", return_value=selected),
            mock.patch.object(dev, "_require_venv_membership"),
            mock.patch.object(dev, "_require_supported_runtime"),
            mock.patch.object(Path, "exists", return_value=True),
            mock.patch.object(dev, "run_command", side_effect=lambda command, **_: commands.append(command) or 0),
        ):
            self.assertEqual(dev.command_setup(args), 0)
        editable = next(command for command in commands if "-e" in command)
        self.assertIn("--no-deps", editable)
        self.assertIn("--no-build-isolation", editable)

    def test_unsupported_lock_platform_fails_clearly(self) -> None:
        with mock.patch.object(dev.platform, "system", return_value="Linux"):
            with self.assertRaisesRegex(dev.DevError, "only 64-bit Windows"):
                dev._require_windows_lock()

    def test_subprocess_failure_is_preserved(self) -> None:
        completed = subprocess.CompletedProcess(["python"], 23)
        with mock.patch.object(dev.subprocess, "run", return_value=completed):
            self.assertEqual(dev.run_command(["python"], check=False), 23)
            with self.assertRaisesRegex(dev.DevError, "23"):
                dev.run_command(["python"], check=True)

    def test_test_command_constructs_isolated_environment(self) -> None:
        args = argparse.Namespace(venv=None, python=Path(sys.executable), extra=[])
        isolated_env = {"ECO_DRIVE_DB_PATH": "synthetic.db"}
        context = mock.MagicMock()
        context.__enter__.return_value = isolated_env
        context.__exit__.return_value = False
        with (
            mock.patch.object(dev, "isolated_database", return_value=context),
            mock.patch.object(dev, "run_command", return_value=0) as runner,
        ):
            self.assertEqual(dev.command_test(args), 0)
        command = runner.call_args.args[0]
        self.assertIn("tests", command)
        self.assertEqual(runner.call_args.kwargs["env"], isolated_env)

    def test_fast_selection_is_explicit_and_includes_tooling_tests(self) -> None:
        self.assertEqual(dev.FAST_TESTS[0], "tests/test_dev_cli_16d.py")
        self.assertIn("tests/test_packaging_16b.py", dev.FAST_TESTS)

    def test_verify_stops_at_first_failed_mandatory_step(self) -> None:
        args = argparse.Namespace(venv=None, python=Path(sys.executable))
        with (
            mock.patch.object(dev, "command_test_fast", return_value=7),
            mock.patch.object(dev, "command_lint") as lint,
        ):
            self.assertEqual(dev.command_verify(args), 7)
        lint.assert_not_called()

    def test_clean_parser_rejects_unsafe_target(self) -> None:
        stderr = io.StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as raised:
            dev.build_parser().parse_args(["clean", "data"])
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("invalid choice", stderr.getvalue())

    def test_clean_removes_only_allowlisted_root_output(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            target = Path(temp_dir) / "build"
            target.mkdir()
            (target / "generated.txt").write_text("generated", encoding="utf-8")
            with (
                mock.patch.dict(dev.CLEAN_TARGETS, {"build": target}, clear=True),
                mock.patch.object(dev, "ROOT", Path(temp_dir)),
            ):
                self.assertEqual(dev.command_clean(argparse.Namespace(targets=["build"])), 0)
            self.assertFalse(target.exists())

    def test_verify_ml_does_not_accept_an_artifact_path(self) -> None:
        parser = dev.build_parser()
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parser.parse_args(["verify-ml", "--artifact", "untrusted.joblib"])

    def test_powershell_wrapper_is_thin_and_preserves_exit_status(self) -> None:
        wrapper = (ROOT / "dev.ps1").read_text(encoding="utf-8")
        self.assertIn("scripts\\dev.py", wrapper)
        self.assertIn("@DevArguments", wrapper)
        self.assertIn("exit $LASTEXITCODE", wrapper)
        self.assertIn("Position = 0, ValueFromRemainingArguments = $true", wrapper)

    def test_makefile_targets_delegate_to_central_runner(self) -> None:
        makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
        self.assertIn("DEV := $(PYTHON) scripts/dev.py", makefile)
        self.assertIn(".PHONY:", makefile)
        self.assertNotIn("pip install", makefile)
        self.assertNotIn("python -m pytest", makefile)

    def test_lock_command_uses_relative_reproducible_paths(self) -> None:
        command = [str(part) for part in dev._lock_command(Path(sys.executable), "dev-full")]
        self.assertIn("requirements\\locks\\dev-full-py311-windows.txt", command)
        self.assertIn("pyproject.toml", command)
        self.assertFalse(any(str(ROOT) in part for part in command))


if __name__ == "__main__":
    unittest.main()
