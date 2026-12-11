from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest import mock

import pytest

from tests.test_dev_cli_16d import dev


def test_posix_venv_interpreter_keeps_invocation_symlink() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        venv = Path(temp_dir) / "venv"
        candidate = venv / "bin" / "python"
        candidate.parent.mkdir(parents=True)
        try:
            candidate.symlink_to(Path(sys.executable))
        except OSError:
            pytest.skip("symbolic-link creation is unavailable on this platform")

        assert dev._venv_python(venv) == candidate.absolute()
        assert dev._venv_python(venv) != candidate.resolve()


@pytest.mark.skipif(os.name == "nt", reason="native POSIX venv smoke")
def test_real_posix_venv_reports_membership() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        venv = Path(temp_dir) / "venv"
        subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True)
        candidate = dev._venv_python(venv)
        assert candidate == (venv / "bin" / "python").absolute()
        dev._require_venv_membership(candidate, venv)


def test_selected_venv_requires_reported_membership() -> None:
    venv = Path("selected-venv").resolve()
    candidate = venv / "Scripts" / "python.exe"
    args = argparse.Namespace(venv=venv, python=None)
    with (
        mock.patch.object(dev, "_venv_python", return_value=candidate),
        mock.patch.object(
            dev,
            "_python_details",
            return_value={"is_venv": True, "prefix": str(venv), "base_prefix": "base"},
        ),
    ):
        assert dev.selected_python(args) == candidate

    with (
        mock.patch.object(dev, "_venv_python", return_value=candidate),
        mock.patch.object(
            dev,
            "_python_details",
            return_value={"is_venv": False, "prefix": str(venv), "base_prefix": str(venv)},
        ),
        pytest.raises(dev.DevError, match="does not report membership"),
    ):
        dev.selected_python(args)


def test_checked_subprocess_exit_code_reaches_cli() -> None:
    def failing_command(_args: argparse.Namespace) -> int:
        dev.run_command(["child"], check=True)
        return 0

    parser_args = argparse.Namespace(command="failure")
    completed = subprocess.CompletedProcess(["child"], 23)
    with (
        mock.patch.object(dev, "build_parser") as parser,
        mock.patch.dict(dev.COMMANDS, {"failure": failing_command}, clear=True),
        mock.patch.object(dev.subprocess, "run", return_value=completed),
    ):
        parser.return_value.parse_args.return_value = parser_args
        assert dev.main([]) == 23


def test_isolated_database_overrides_inherited_runtime_target() -> None:
    inherited = str(Path("data/db/staging/eco_drive_canonical_candidate.db").resolve())
    inherited_qa = str(Path("data/db/eco_drive_qa.db").resolve())
    calls = []

    def capture(command, **kwargs):
        calls.append((command, kwargs))
        return 0

    with (
        mock.patch.dict(
            os.environ,
            {
                "ECO_DRIVE_DB_PATH": inherited,
                "ECO_DRIVE_QA_DB_PATH": inherited_qa,
                "ECODRIVE_QA_MODE": "0",
            },
            clear=False,
        ),
        mock.patch.object(dev, "run_command", side_effect=capture),
        dev.isolated_database(Path(sys.executable)) as env,
    ):
        selected = Path(env["ECO_DRIVE_DB_PATH"])
        assert selected.name == "synthetic-qa.db"
        assert selected != Path(inherited)
        assert env["ECO_DRIVE_QA_DB_PATH"] == str(selected)
        assert env["ECODRIVE_QA_MODE"] == "1"
        assert calls[0][1]["env"] is env
        assert calls[0][1]["env"]["ECO_DRIVE_DB_PATH"] == str(selected)


def _mandatory_skip_probe() -> None:
    pytest.skip("simulated unavailable mandatory inference dependency")


def test_mandatory_test_command_treats_skip_as_failure() -> None:
    command = dev._mandatory_test_command(
        Path(sys.executable),
        "tests/test_dev_cli_16e.py::_mandatory_skip_probe",
    )
    assert dev.run_command(command, check=False) != 0


def test_clean_rejects_redirected_target_without_deleting_destination() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        destination = root / "protected"
        destination.mkdir()
        protected = destination / "keep.txt"
        protected.write_text("keep", encoding="utf-8")
        redirected = root / "build"
        try:
            redirected.symlink_to(destination, target_is_directory=True)
        except OSError:
            pytest.skip("symbolic-link creation is unavailable on this platform")

        with (
            mock.patch.object(dev, "ROOT", root),
            mock.patch.dict(dev.CLEAN_TARGETS, {"build": redirected}, clear=True),
            pytest.raises(dev.DevError, match="unsafe clean target|redirected clean target"),
        ):
            dev.command_clean(argparse.Namespace(targets=["build"]))
        assert protected.read_text(encoding="utf-8") == "keep"


def test_clean_rejects_tracked_content() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        target = root / "build"
        target.mkdir()
        tracked = subprocess.CompletedProcess(["git"], 0, stdout="build/tracked.py\n", stderr="")
        with (
            mock.patch.object(dev, "ROOT", root),
            mock.patch.dict(dev.CLEAN_TARGETS, {"build": target}, clear=True),
            mock.patch.object(dev.subprocess, "run", return_value=tracked),
            pytest.raises(dev.DevError, match="tracked content"),
        ):
            dev.command_clean(argparse.Namespace(targets=["build"]))
        assert target.exists()
