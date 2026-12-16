from __future__ import annotations

import sqlite3
from pathlib import Path
from unittest import mock

import pytest
from fastapi.testclient import TestClient

from src.vde_api.engineering_schemas import LoadCaseBaselineContext
from src.vde_api.main import create_app
from src.vde_core.qa_mock_data import build_vde_seed_rows
from src.vde_core.rolling_rrc_prior import DEFAULT_RRC_PRIOR_PATH
from src.vde_core.vehicle_demand import (
    FixedSpeedSpec,
    LoadCaseAnalysisMode,
    LoadCaseMass,
    LoadCaseMassMode,
    LoadCaseTrailer,
    RoadloadLoadCaseRequest,
    calculate_roadload_load_case,
    to_serializable,
)


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def client() -> TestClient:
    with TestClient(create_app(), raise_server_exceptions=False) as test_client:
        yield test_client


def _baseline(**changes) -> dict:
    row = next(row for row in build_vde_seed_rows() if row["source_record_id"] == "VDE-QA-001")
    selected = {name: row.get(name) for name in LoadCaseBaselineContext.model_fields if row.get(name) is not None}
    selected.update(changes)
    return selected


def _payload(*, baseline: dict | None = None, mass: dict | None = None, trailer: dict | None = None) -> dict:
    return {
        "contract_version": "0.5",
        "baseline": baseline or _baseline(),
        "analysis_mode": "FIXED_SPEED",
        "fixed_speed": {"speed_kph": 90.0},
        "mass": mass or {"mode": "INHERIT"},
        "trailer": trailer or {"enabled": False},
    }


def _direct_fixed(payload: dict):
    mass = payload["mass"]
    trailer = payload["trailer"]
    request = RoadloadLoadCaseRequest(
        baseline_vde_id=payload["baseline"].get("id"),
        analysis_mode=LoadCaseAnalysisMode.FIXED_SPEED,
        fixed_speed=FixedSpeedSpec(payload["fixed_speed"]["speed_kph"]),
        mass=LoadCaseMass(
            mode=LoadCaseMassMode(mass["mode"]),
            custom_vehicle_mass_kg=mass.get("custom_vehicle_mass_kg"),
            gvwr_kg=mass.get("gvwr_kg"),
            gcwr_kg=mass.get("gcwr_kg"),
            use_estimated_rrc_prior=mass.get("use_estimated_rrc_prior", True),
        ),
        trailer=LoadCaseTrailer(
            enabled=trailer.get("enabled", False),
            mass_kg=trailer.get("mass_kg"),
            A_N=trailer.get("A_N"),
            B_N_per_kph=trailer.get("B_N_per_kph"),
            C_N_per_kph2=trailer.get("C_N_per_kph2"),
        ),
    )
    return calculate_roadload_load_case(payload["baseline"], request)


def test_rrc_prior_packaged_resource_matches_canonical_source() -> None:
    canonical = ROOT / "data" / "standards" / "vde_defaults_by_category_trans_elec.csv"
    packaged = ROOT / "src" / "vde_core" / "resources" / "standards" / canonical.name
    assert DEFAULT_RRC_PRIOR_PATH.resolve() == packaged.resolve()
    assert canonical.read_text(encoding="utf-8").splitlines() == packaged.read_text(encoding="utf-8").splitlines()


@pytest.mark.parametrize(
    ("enabled", "category", "status", "source"),
    [
        (True, "Midsize Cars", "APPLIED", "RULE_ESTIMATED"),
        (True, "Unknown", "UNAVAILABLE", "NONE"),
        (False, "Midsize Cars", "DISABLED", "NONE"),
    ],
)
def test_rrc_prior_http_core_equivalence_and_outcomes(
    client: TestClient, enabled: bool, category: str, status: str, source: str
) -> None:
    baseline = _baseline(
        rrc_N_per_kN=None,
        category=category,
        electrification="BEV",
        transmission_type="AUTOMATIC",
        gears=1,
    )
    payload = _payload(
        baseline=baseline,
        mass={
            "mode": "CUSTOM",
            "custom_vehicle_mass_kg": 2000.0,
            "use_estimated_rrc_prior": enabled,
        },
    )
    direct = _direct_fixed(payload)
    response = client.post("/api/v1/load-cases/calculate", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["rolling_correction_status"] == status == direct.rolling_correction_status
    assert body["rolling_rrc_source"] == source == direct.rolling_rrc_source
    assert body["rolling_rrc_value"] == direct.rolling_rrc_value
    assert body["rolling_rrc_rule_key"] == direct.rolling_rrc_rule_key
    assert body["rolling_delta_abc"] == to_serializable(direct.rolling_delta_abc)


def test_speed_sweep_canonical_500_point_boundary(client: TestClient) -> None:
    payload = {
        "contract_version": "0.5",
        "baseline": _baseline(),
        "analysis_mode": "SPEED_SWEEP",
        "speed_sweep": {"start_kph": 1.0, "end_kph": 500.0, "increment_kph": 1.0, "max_points": 500},
    }
    exact = client.post("/api/v1/load-cases/calculate", json=payload)
    assert exact.status_code == 200
    assert len(exact.json()["steady_state_points"]) == 500

    payload["speed_sweep"]["end_kph"] = 501.0
    too_many = client.post("/api/v1/load-cases/calculate", json=payload)
    assert too_many.status_code == 422
    assert too_many.json()["error"]["code"] == "invalid_load_case_request"

    payload["speed_sweep"]["end_kph"] = 500.0
    payload["speed_sweep"]["max_points"] = 501
    client_limit = client.post("/api/v1/load-cases/calculate", json=payload)
    assert client_limit.status_code == 422
    assert client_limit.json()["error"]["code"] == "validation_error"


def test_roadload_improvement_is_aggregate_and_trailer_flag_is_warning_only(client: TestClient) -> None:
    payload = {
        "baseline": {"A": 100.0, "B": 2.0, "C": 0.01, "mass_kg": 1600.0},
        "operating": {"trailer": True},
        "components": {"aero": {"mode": "improve", "improve_pct": 10.0}},
    }
    response = client.post("/api/v1/roadload/calculate", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert (body["A"], body["B"], body["C"]) == pytest.approx((90.0, 1.8, 0.009))
    assert [row["name"] for row in body["component_table"]] == ["roadload_total"]
    assert body["mass_kg"] == 1600.0
    assert "Trailer flag is set, but trailer physics are not implemented yet." in body["warnings"]


@pytest.mark.parametrize(
    ("mass", "trailer"),
    [
        ({"mode": "GVWR", "gvwr_kg": 2400.0, "use_estimated_rrc_prior": False}, {"enabled": False}),
        (
            {"mode": "GCWR", "gcwr_kg": 3200.0, "use_estimated_rrc_prior": False},
            {"enabled": True, "mass_kg": 500.0, "A_N": 20.0, "B_N_per_kph": 0.1, "C_N_per_kph2": 0.002},
        ),
    ],
)
def test_gvwr_and_gcwr_http_core_equivalence(client: TestClient, mass: dict, trailer: dict) -> None:
    payload = _payload(mass=mass, trailer=trailer)
    direct = _direct_fixed(payload)
    response = client.post("/api/v1/load-cases/calculate", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["scenario_calculation_mass_kg"] == direct.scenario_calculation_mass_kg
    assert body["scenario_system_mass_kg"] == direct.scenario_system_mass_kg
    assert body["scenario_mass_basis"] == direct.scenario_mass_basis
    assert body["steady_state_points"] == to_serializable(direct.steady_state_points)


def test_tire_pressure_unavailable_path_never_opens_database(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sqlite3, "connect", lambda *_a, **_k: pytest.fail("SQLite access is forbidden"))
    baseline = _baseline(rrc_N_per_kN=None)
    baseline.pop("front_pressure_psi", None)
    baseline.pop("rear_pressure_psi", None)
    payload = _payload(
        baseline=baseline,
        mass={"mode": "CUSTOM", "custom_vehicle_mass_kg": 2000.0, "use_estimated_rrc_prior": False},
    )
    payload["environment"] = {"tire_pressure_delta_kPa": 10.0}
    response = client.post("/api/v1/load-cases/calculate", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["provenance"]["tire_pressure_delta"] == "UNAVAILABLE"
    assert body["tire_delta_roadload"] is None
    assert any("Tire-pressure correction unavailable" in warning for warning in body["warnings"])


@pytest.mark.parametrize(
    ("target", "path", "payload", "error"),
    [
        (
            "src.vde_api.engineering_service.run_roadload_scenario",
            "/api/v1/roadload/calculate",
            {"baseline": {"A": 100.0, "B": 1.0, "C": 0.01, "mass_kg": 1600.0}},
            ValueError(r"unexpected C:\\secret\\roadload.csv"),
        ),
        (
            "src.vde_api.engineering_service.calculate_roadload_load_case",
            "/api/v1/load-cases/calculate",
            _payload(),
            TypeError(r"unexpected C:\\secret\\loadcase.json"),
        ),
    ],
)
def test_unexpected_builtin_errors_are_internal_and_sanitized(
    client: TestClient, target: str, path: str, payload: dict, error: Exception
) -> None:
    with mock.patch(target, side_effect=error):
        response = client.post(path, json=payload)
    assert response.status_code == 500
    assert response.json()["error"] == {
        "code": "internal_server_error",
        "message": "The request could not be completed.",
        "details": [],
    }
    assert "secret" not in response.text
