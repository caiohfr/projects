from __future__ import annotations

import pickle
from unittest.mock import patch

import pytest

from src.vde_core.ml_prediction import load_ml_predictor


@pytest.mark.parametrize("suffix", [".joblib", ".pkl", ".pickle"])
def test_untrusted_explicit_artifact_is_rejected_before_deserialization(tmp_path, suffix):
    artifact = tmp_path / f"untrusted{suffix}"
    artifact.write_bytes(b"not a serialized model")

    joblib = pytest.importorskip("joblib")
    with patch.object(joblib, "load") as joblib_load, patch.object(pickle, "load") as pickle_load:
        result = load_ml_predictor(model_artifact_path=str(artifact))

    assert result["status"] == "untrusted_artifact_rejected"
    assert result["integrity_status"] == "untrusted_explicit_override"
    assert result["predictor"] is None
    assert result["warnings"] == ["ml_artifact_untrusted_explicit_override_rejected"]
    joblib_load.assert_not_called()
    pickle_load.assert_not_called()


def test_injected_predictor_remains_available_without_deserialization():
    def predictor(*_args, **_kwargs):
        return {"fuel_l_100km": 1.0}

    result = load_ml_predictor(model_artifact_path="ignored.joblib", predictor=predictor)

    assert result["status"] == "available"
    assert result["predictor"] is predictor
    assert result["model_version"] == "injected_runtime_predictor"
