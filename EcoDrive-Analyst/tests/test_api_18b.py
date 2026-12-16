from __future__ import annotations

import ast
import json
import sqlite3
from pathlib import Path
from unittest import mock

import pytest
from fastapi.testclient import TestClient

from src.vde_api.engineering_schemas import LoadCaseBaselineContext
from src.vde_api.main import create_app
from src.vde_core.cycles import load_cycle_csv
from src.vde_core.qa_mock_data import build_vde_seed_rows
from src.vde_core.roadload import (
    BaselineInput,
    ComponentChange,
    ComponentChanges,
    RoadLoadRequest,
    run_roadload_scenario,
)
from src.vde_core.vehicle_demand import (
    FixedSpeedSpec,
    LoadCaseAnalysisMode,
    RoadloadBasis,
    RoadloadLoadCaseRequest,
    build_vehicle_demand_profile,
    calculate_roadload_load_case,
    to_serializable,
)
from src.vde_core.vehicle_demand.adapters import build_vehicle_demand_request


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def client() -> TestClient:
    with TestClient(create_app(), raise_server_exceptions=False) as test_client:
        yield test_client


def _qa_row() -> dict:
    return next(row for row in build_vde_seed_rows() if row["source_record_id"] == "VDE-QA-001")


def _vehicle_payload(*, basis: str = "TOTAL") -> dict:
    payload = to_serializable(build_vehicle_demand_request(_qa_row()))
    payload["roadload_basis"] = basis
    return payload


def _baseline_context(**changes) -> dict:
    row = _qa_row()
    selected = {name: row.get(name) for name in LoadCaseBaselineContext.model_fields if row.get(name) is not None}
    selected.update(changes)
    return selected


def _load_case_payload(*, mode: str = "FIXED_SPEED", **changes) -> dict:
    payload = {
        "contract_version": "0.5",
        "baseline": _baseline_context(),
        "analysis_mode": mode,
    }
    if mode == "FIXED_SPEED":
        payload["fixed_speed"] = {"speed_kph": 90.0}
    elif mode == "SPEED_SWEEP":
        payload["speed_sweep"] = {
            "start_kph": 20.0,
            "end_kph": 100.0,
            "increment_kph": 20.0,
            "max_points": 500,
        }
    payload.update(changes)
    return payload


def test_total_and_net_profiles_match_direct_core_and_keep_alignment(client: TestClient) -> None:
    request = build_vehicle_demand_request(_qa_row())
    cycle = load_cycle_csv(request.cycle_name)
    for basis in (RoadloadBasis.TOTAL, RoadloadBasis.NET):
        direct = to_serializable(build_vehicle_demand_profile(request, cycle, basis))
        response = client.post("/api/v1/vehicle-demand/profile", json=_vehicle_payload(basis=basis.value))
        assert response.status_code == 200
        profile = response.json()["profile"]
        assert profile == direct
        length = len(profile["time_s"])
        assert length > 0
        for field in (
            "speed_mps",
            "accel_mps2",
            "authoritative_roadload_force_N",
            "inertial_force_N",
            "tractive_force_N",
            "authoritative_roadload_power_W",
            "inertial_power_W",
            "tractive_power_W",
            "energy_mode",
        ):
            assert len(profile[field]) == length
        assert min(profile["tractive_force_N"]) < 0
        assert min(profile["tractive_power_W"]) < 0
        json.dumps(response.json(), allow_nan=False)


def test_unavailable_net_profile_is_explicit_client_result(client: TestClient) -> None:
    payload = _vehicle_payload(basis="NET")
    payload["roadload_net"] = None
    response = client.post("/api/v1/vehicle-demand/profile", json=payload)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "roadload_boundary_unavailable"


def test_summary_endpoint_remains_backward_compatible(client: TestClient) -> None:
    payload = _vehicle_payload()
    payload.pop("roadload_basis")
    response = client.post("/api/v1/vehicle-demand/calculate", json=payload)
    assert response.status_code == 200
    assert set(response.json()) == {"total_summary", "net_summary", "metadata"}


def test_roadload_unmodified_and_component_change_match_direct_core(client: TestClient) -> None:
    payload = {
        "baseline": {
            "A": 100.0,
            "B": 1.0,
            "C": 0.01,
            "mass_kg": 1600.0,
            "legislation": "WLTP",
            "category": "QA",
        },
        "components": {"aero": {"mode": "delta_cda", "delta_cda_m2": -0.1}},
    }
    direct = run_roadload_scenario(
        RoadLoadRequest(
            BaselineInput(A=100.0, B=1.0, C=0.01, mass_kg=1600.0, legislation="WLTP", category="QA"),
            components=ComponentChanges(aero=ComponentChange(mode="delta_cda", delta_cda_m2=-0.1)),
        )
    ).to_dict()
    response = client.post("/api/v1/roadload/calculate", json=payload)
    assert response.status_code == 200
    assert response.json() == direct
    assert response.json()["C"] < payload["baseline"]["C"]


def test_roadload_preserves_warnings_and_rejects_invalid_mode(client: TestClient) -> None:
    payload = {"baseline": {"A": 100.0, "B": 1.0, "C": 0.01, "mass_kg": 1600.0}}
    response = client.post("/api/v1/roadload/calculate", json=payload)
    assert response.status_code == 200
    assert response.json()["warnings"] == [
        "Baseline legislation is not defined.",
        "Baseline category is not defined.",
    ]
    payload["components"] = {"aero": {"mode": "invent"}}
    invalid = client.post("/api/v1/roadload/calculate", json=payload)
    assert invalid.status_code == 422
    assert invalid.json()["error"]["code"] == "validation_error"


def test_load_case_fixed_speed_matches_direct_core(client: TestClient) -> None:
    payload = _load_case_payload()
    response = client.post("/api/v1/load-cases/calculate", json=payload)
    direct = calculate_roadload_load_case(
        payload["baseline"],
        RoadloadLoadCaseRequest(
            baseline_vde_id=payload["baseline"]["id"],
            analysis_mode=LoadCaseAnalysisMode.FIXED_SPEED,
            fixed_speed=FixedSpeedSpec(90.0),
        ),
    )
    assert response.status_code == 200
    body = response.json()
    assert body["steady_state_points"] == to_serializable(direct.steady_state_points)
    assert body["force_curve_points"] == to_serializable(direct.force_curve_points)
    assert body["baseline_calculation_mass_kg"] == direct.baseline_calculation_mass_kg
    assert body["baseline_mass_source_field"] == direct.baseline_mass_source_field


def test_load_case_drive_cycle_mass_changes_profile_and_energy(client: TestClient) -> None:
    payload = _load_case_payload(
        mode="DRIVE_CYCLE",
        baseline=_baseline_context(rrc_N_per_kN=None),
        mass={"mode": "CUSTOM", "custom_vehicle_mass_kg": 2200.0, "use_estimated_rrc_prior": False},
    )
    response = client.post("/api/v1/load-cases/calculate", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["baseline_total_profile"] is not None
    assert body["scenario_total_profile"] is not None
    assert body["baseline_total_profile"]["tractive_force_N"] != body["scenario_total_profile"]["tractive_force_N"]
    assert (
        body["baseline_result"]["total_summary"]["vde_mj_per_km"]
        != body["scenario_result"]["total_summary"]["vde_mj_per_km"]
    )
    assert all(
        point["baseline_force_N"] == pytest.approx(point["scenario_force_N"]) for point in body["force_curve_points"]
    )


def test_load_case_speed_sweep_limit_and_mode_combinations(client: TestClient) -> None:
    valid = client.post("/api/v1/load-cases/calculate", json=_load_case_payload(mode="SPEED_SWEEP"))
    assert valid.status_code == 200
    assert len(valid.json()["steady_state_points"]) == 5

    too_many = _load_case_payload(mode="SPEED_SWEEP")
    too_many["speed_sweep"] = {"start_kph": 0.0, "end_kph": 600.0, "increment_kph": 1.0, "max_points": 500}
    response = client.post("/api/v1/load-cases/calculate", json=too_many)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_load_case_request"

    incompatible = _load_case_payload()
    incompatible["speed_sweep"] = {"start_kph": 10.0, "end_kph": 20.0, "increment_kph": 5.0}
    response = client.post("/api/v1/load-cases/calculate", json=incompatible)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_load_case_grade_trailer_ambient_rolling_and_tire_provenance(client: TestClient) -> None:
    payload = _load_case_payload(
        route={"grade_pct": 5.0},
        mass={"mode": "CUSTOM", "custom_vehicle_mass_kg": 2000.0},
        trailer={"enabled": True, "mass_kg": 400.0, "A_N": 20.0, "B_N_per_kph": 0.1, "C_N_per_kph2": 0.002},
        environment={"air_density_kg_m3": 1.1, "tire_pressure_delta_kPa": 10.0},
    )
    response = client.post("/api/v1/load-cases/calculate", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["grade_force_N"] > 0
    assert body["trailer_state"]["status"] == "RESOLVED"
    assert body["scenario_system_mass_kg"] == 2400.0
    assert body["rolling_correction_status"] == "APPLIED"
    assert body["provenance"]["ambient_aero_delta"] in {"CALCULATED", "UNAVAILABLE"}
    assert body["provenance"]["tire_pressure_delta"] == "UNAVAILABLE"
    assert any("Tire-pressure correction unavailable" in warning for warning in body["warnings"])


def test_load_case_missing_net_stays_missing(client: TestClient) -> None:
    baseline = _baseline_context()
    baseline.pop("trans_A_coef_N", None)
    baseline.pop("trans_B_coef_Npkph", None)
    baseline.pop("trans_C_coef_Npkph2", None)
    response = client.post("/api/v1/load-cases/calculate", json=_load_case_payload(baseline=baseline))
    assert response.status_code == 200
    body = response.json()
    assert body["baseline_request"]["roadload_net"] is None
    assert body["steady_state_points"][0]["net"] is None


def test_missing_cycle_resource_is_internal_and_sanitized(client: TestClient) -> None:
    payload = _vehicle_payload()
    payload.pop("roadload_basis")
    with mock.patch("src.vde_api.service.load_cycle_csv", side_effect=FileNotFoundError(r"C:\secret\cycles\FTP75.csv")):
        response = client.post("/api/v1/vehicle-demand/calculate", json=payload)
    assert response.status_code == 500
    assert response.json()["error"]["code"] == "internal_server_error"
    assert "secret" not in response.text


def test_known_domain_error_is_stable_and_does_not_echo_core_text(client: TestClient) -> None:
    payload = {
        "baseline": {"A": 100.0, "B": 1.0, "C": 0.01, "mass_kg": 100.0},
        "operating": {"delta_mass_kg": -200.0},
    }
    response = client.post("/api/v1/roadload/calculate", json=payload)
    assert response.status_code == 422
    assert response.json()["error"] == {
        "code": "invalid_roadload_request",
        "message": "The request violates the canonical engineering contract.",
        "details": [],
    }


@pytest.mark.parametrize(
    ("path", "payload"),
    [
        ("/api/v1/vehicle-demand/profile", lambda: _vehicle_payload()),
        (
            "/api/v1/roadload/calculate",
            lambda: {"baseline": {"A": float("inf"), "B": 1.0, "C": 0.01, "mass_kg": 1600.0}},
        ),
        (
            "/api/v1/load-cases/calculate",
            lambda: _load_case_payload(route={"grade_pct": float("nan")}),
        ),
    ],
)
def test_nonfinite_inputs_are_rejected(client: TestClient, path: str, payload) -> None:
    data = payload()
    if path.endswith("profile"):
        data["test_mass_kg"] = float("nan")
    response = client.post(path, content=json.dumps(data), headers={"content-type": "application/json"})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_stateless_endpoints_do_not_connect_to_sqlite(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sqlite3, "connect", lambda *_a, **_k: pytest.fail("SQLite access is forbidden"))
    assert client.post("/api/v1/vehicle-demand/profile", json=_vehicle_payload()).status_code == 200
    roadload = {"baseline": {"A": 100.0, "B": 1.0, "C": 0.01, "mass_kg": 1600.0}}
    assert client.post("/api/v1/roadload/calculate", json=roadload).status_code == 200
    assert client.post("/api/v1/load-cases/calculate", json=_load_case_payload()).status_code == 200


def test_multiple_requests_have_no_shared_mutable_state(client: TestClient) -> None:
    first = _load_case_payload(route={"grade_pct": 6.0})
    second = _load_case_payload(route={"grade_pct": 0.0})
    assert client.post("/api/v1/load-cases/calculate", json=first).json()["grade_force_N"] > 0
    assert client.post("/api/v1/load-cases/calculate", json=second).json()["grade_force_N"] == 0.0


def test_openapi_includes_typed_engineering_routes(client: TestClient) -> None:
    schema = client.get("/openapi.json").json()
    for route in (
        "/api/v1/vehicle-demand/profile",
        "/api/v1/roadload/calculate",
        "/api/v1/load-cases/calculate",
    ):
        operation = schema["paths"][route]["post"]
        assert operation["requestBody"]["content"]["application/json"]["schema"]
        assert operation["responses"]["200"]["content"]["application/json"]["schema"]


def test_api_imports_remain_streamlit_and_database_independent() -> None:
    forbidden = ("streamlit", "src.vde_app", "src.vde_core.db")
    for path in (ROOT / "src" / "vde_api").glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        imports = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.append(node.module)
        assert not any(name.startswith(forbidden) for name in imports), (path, imports)
