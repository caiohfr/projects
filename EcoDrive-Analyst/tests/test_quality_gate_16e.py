from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from unittest import mock

from tests.test_dev_cli_16d import dev


def _args(tmp_path: Path) -> argparse.Namespace:
    return argparse.Namespace(
        venv=tmp_path / "venv",
        python=None,
        summary=tmp_path / "quality-gate.json",
    )


def test_quality_gate_records_all_mandatory_passes(tmp_path):
    args = _args(tmp_path)
    context = mock.MagicMock()
    context.__enter__.return_value = {"ECO_DRIVE_DB_PATH": str(tmp_path / "synthetic.db")}
    context.__exit__.return_value = False

    with (
        mock.patch.object(dev, "selected_python", return_value=Path(sys.executable)),
        mock.patch.object(dev, "isolated_database", return_value=context),
        mock.patch.object(dev, "run_command", return_value=0),
    ):
        assert dev.command_quality_gate(args) == 0

    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    assert summary["overall_status"] == "PASS"
    assert len(summary["gates"]) == 8
    assert {gate["status"] for gate in summary["gates"]} == {"PASS"}
    assert all(gate["exit_code"] == 0 for gate in summary["gates"])
    assert all(gate["commands"] for gate in summary["gates"])
    assert summary["schema_version"] == 2
    assert summary["commit_sha"]
    ml_command = next(gate for gate in summary["gates"] if gate["name"] == "canonical_ml_reference")["commands"][0]
    assert ml_command[1] == "-c"
    assert "MANDATORY_TEST_EXECUTED=YES" in ml_command[2]


def test_quality_gate_propagates_failure_and_marks_remaining_not_run(tmp_path):
    args = _args(tmp_path)

    def fail_pip_check(command, **_kwargs):
        return 23 if command[1:4] == ["-m", "pip", "check"] else 0

    with (
        mock.patch.object(dev, "selected_python", return_value=Path(sys.executable)),
        mock.patch.object(dev, "run_command", side_effect=fail_pip_check),
    ):
        assert dev.command_quality_gate(args) == 23

    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    assert summary["overall_status"] == "FAIL"
    assert summary["gates"][0]["status"] == "PASS"
    assert summary["gates"][1]["status"] == "FAIL"
    assert summary["gates"][1]["exit_code"] == 23
    assert all(gate["status"] == "NOT_RUN" for gate in summary["gates"][2:])
    assert all(gate["exit_code"] is None for gate in summary["gates"][2:])
