from scripts.inspect_distribution_artifacts import _is_allowed_trusted_model_member


def test_distribution_allows_only_canonical_trusted_model_members() -> None:
    assert _is_allowed_trusted_model_member("ecodrive-analyst-0.7.2/models")
    assert _is_allowed_trusted_model_member("models/__init__.py")
    assert _is_allowed_trusted_model_member("models/powertrain_scenario_ml.joblib")
    assert _is_allowed_trusted_model_member("ecodrive-analyst-0.7.2/models/powertrain_scenario_ml.manifest.json")
    assert not _is_allowed_trusted_model_member("models/untrusted.joblib")
    assert not _is_allowed_trusted_model_member("models/scripts/export_powertrain_ml_artifact.py")
    assert not _is_allowed_trusted_model_member("notebooks/model.pkl")
