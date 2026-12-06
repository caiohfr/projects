from __future__ import annotations

import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from src.vde_core.ml_artifact_integrity import (
    MlArtifactVerificationError,
    load_verified_ml_artifact,
    verify_trusted_ml_artifact,
)


ROOT = Path(__file__).resolve().parents[1]


def _write_manifest(root: Path, *, size: int, sha256: str) -> None:
    manifest_path = root / "models" / "powertrain_scenario_ml.manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "artifact": {
                    "path": "models/powertrain_scenario_ml.joblib",
                    "size_bytes": size,
                    "sha256": sha256,
                },
                "validated_runtime": {"python": "3.11", "packages": {}},
                "model": {"version": "test"},
            }
        ),
        encoding="utf-8",
    )


def test_missing_trusted_artifact_fails_before_deserialization(tmp_path):
    _write_manifest(tmp_path, size=1, sha256="0" * 64)
    with pytest.raises(MlArtifactVerificationError, match="artifact is missing") as caught:
        load_verified_ml_artifact(root=tmp_path)
    assert caught.value.code == "artifact_missing"


def test_hash_mismatch_fails_before_joblib_load(tmp_path):
    artifact_path = tmp_path / "models" / "powertrain_scenario_ml.joblib"
    artifact_path.parent.mkdir(parents=True)
    artifact_path.write_bytes(b"tampered")
    _write_manifest(tmp_path, size=artifact_path.stat().st_size, sha256="0" * 64)

    joblib = pytest.importorskip("joblib")
    with patch.object(joblib, "load") as mocked_load:
        with pytest.raises(MlArtifactVerificationError) as caught:
            load_verified_ml_artifact(root=tmp_path)

    assert caught.value.code == "artifact_hash_mismatch"
    mocked_load.assert_not_called()


def test_noncanonical_path_is_rejected_by_trusted_verifier(tmp_path):
    artifact_path = tmp_path / "models" / "powertrain_scenario_ml.joblib"
    artifact_path.parent.mkdir(parents=True)
    artifact_path.write_bytes(b"trusted")
    digest = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
    _write_manifest(tmp_path, size=artifact_path.stat().st_size, sha256=digest)

    other_path = tmp_path / "outside.joblib"
    other_path.write_bytes(b"other")
    with pytest.raises(MlArtifactVerificationError) as caught:
        verify_trusted_ml_artifact(
            root=tmp_path,
            artifact_path=other_path,
            check_runtime=False,
        )
    assert caught.value.code == "untrusted_artifact_path"


def test_committed_artifact_hash_load_and_reference_inference():
    pytest.importorskip("joblib")
    pytest.importorskip("sklearn")
    pytest.importorskip("xgboost")

    loaded, verification = load_verified_ml_artifact(root=ROOT)
    assert verification["status"] == "verified"
    assert verification["sha256"] == "6826516f4fb256b9765958d52974df0660a6c585c5e56ae9b5f7a443ed2aee2d"
    assert verification["size_bytes"] == 17_461_719

    predictor = loaded["predictor"]
    feature_row = {
        "category": "Compact",
        "make": "Synthetic",
        "year": 2024,
        "engine_size_l": 2.0,
        "transmission_type": "Automatic",
        "drive_type": "FWD",
        "electrification": "ICE",
        "gear_count": 8,
        "final_drive_ratio": 3.5,
        "coast_A_N": 120.0,
        "coast_B_N_per_kph": 0.8,
        "coast_C_N_per_kph2": 0.025,
        "vde_net_mj_per_km": 0.5,
        "vde_urb_mj_per_km": 0.6,
        "vde_hw_mj_per_km": 0.4,
    }
    prediction = predictor(
        {"powertrain_features": {"fuel_type": "Gasoline", "gCO2_per_L": 2310.0}},
        feature_row,
        {},
    )

    assert prediction["model_version"] == "notebook_export_20260630T030228Z"
    assert prediction["fuel_l_100km"] == pytest.approx(6.212344646453857, abs=1e-12)
    assert prediction["fuel_l_per_100km_urb"] == pytest.approx(7.804624557495117, abs=1e-12)
    assert prediction["fuel_l_per_100km_hw"] == pytest.approx(4.317347526550293, abs=1e-12)
    assert prediction["gco2_km"] == pytest.approx(143.50516133308412, abs=1e-12)
