from __future__ import annotations

from unittest import mock

import pytest
from fastapi.testclient import TestClient

from src.vde_api.main import create_app
from src.vde_core.fuel_estimation import FuelEstimateRequest, run_fuel_estimation
from src.vde_core.quick_scenario import (
    MassQuickChange,
    QuickScenario,
    ScalarChange,
    ScalarChangeMode,
    VehicleQuickOverrides,
    resolve_quick_vehicle_scenario,
)


client = TestClient(create_app())


def _vde_context() -> dict:
    return {
        "id": 1,
        "legislation": "EPA",
        "mass_kg": 1500.0,
        "test_mass_kg": 1644.0,
        "inertia_class": 1644.0,
        "coast_A_N": 118.0,
        "coast_B_N_per_kph": 0.02,
        "coast_C_N_per_kph2": 0.009,
        "trans_A_coef_N": 8.5,
        "trans_B_coef_Npkph": 0.004,
        "trans_C_coef_Npkph2": 0.0008,
        "rrc_N_per_kN": 8.0,
        "cda_m2": 0.62,
        "front_pressure_psi": 32.0,
        "rear_pressure_psi": 32.0,
    }


def _quick_payload() -> dict:
    return {
        "source_identity": "vde:1",
        "slot": 1,
        "source_vde": _vde_context(),
        "overrides": {"mass_change": {"curb_change": {"mode": "DELTA", "value": 10.0}}},
    }


def _powertrain_payload() -> dict:
    return {
        "energy_basis": "VDE_TOTAL",
        "vehicle_features": {"electrification": "ICE", "vde_total_mj_per_km": 0.4},
        "powertrain_features": {"fuel_type": "Gasoline", "eta_pt_est": 0.3},
        "method": "physics_simple",
    }


def _system_payload() -> dict:
    return {
        "contract_version": "0.1",
        "scenario_id": "api-system-1",
        "role": "CURRENT",
        "vehicle_demand": {
            "source_identity": "vde:1",
            "total_summary": {"roadload_basis": "TOTAL", "vde_mj_per_km": 0.4},
            "net_summary": {"roadload_basis": "NET", "vde_mj_per_km": 0.35},
        },
        "domains": [
            {"domain": "ARCHITECTURE", "configuration": {"architecture_class": "ICE"}},
            {
                "domain": "ENGINE_FUEL_CONVERTER",
                "configuration": {"fuel_type": "Gasoline"},
                "proposal_id": "engine-api-1",
                "l0_effective_assumption": {"eta_pt_est": 0.3},
            },
        ],
        "powertrain": _powertrain_payload(),
    }


def test_quick_scenario_matches_direct_canonical_core() -> None:
    response = client.post("/api/v1/quick-scenarios/calculate", json=_quick_payload())
    assert response.status_code == 200
    body = response.json()
    direct = resolve_quick_vehicle_scenario(
        QuickScenario(
            source_identity="vde:1",
            slot=1,
            vehicle_overrides=VehicleQuickOverrides(
                mass_change=MassQuickChange(curb_change=ScalarChange(ScalarChangeMode.DELTA, 10.0))
            ),
        ),
        source_vde_row=_vde_context(),
    )
    assert body["resolved"]["curb_mass_kg"] == direct.resolved_curb_mass_kg
    assert body["vde_total_mj_per_km"] == direct.vde_total_mj_per_km
    assert body["vehicle_demand_result"]["total_summary"]["vde_mj_per_km"] == pytest.approx(
        direct.vehicle_demand_result.total_summary.vde_mj_per_km
    )


def test_quick_scenario_explicit_context_never_fetches_database() -> None:
    with (
        mock.patch(
            "src.vde_core.quick_scenario.resolver._fetch_source_vde_row",
            side_effect=AssertionError("database fetch forbidden"),
        ),
        mock.patch(
            "src.vde_core.quick_scenario.resolver.get_tire_by_id",
            side_effect=AssertionError("tire lookup forbidden"),
        ),
    ):
        response = client.post("/api/v1/quick-scenarios/calculate", json=_quick_payload())
    assert response.status_code == 200


def test_quick_current_tire_pressure_override_is_explicit_and_db_free() -> None:
    payload = _quick_payload()
    payload["overrides"] = {
        "tire_change": {
            "source": "CURRENT",
            "transform_mode": "PRESSURE_DELTA",
            "pressure_delta": {
                "front_delta_psi": 2.0,
                "reference_pressure_psi": 32.0,
                "reference_pressure_provenance": "USER_PROVIDED",
            },
        }
    }
    with mock.patch(
        "src.vde_core.quick_scenario.resolver.get_tire_by_id",
        side_effect=AssertionError("tire lookup forbidden"),
    ):
        response = client.post("/api/v1/quick-scenarios/calculate", json=payload)
    assert response.status_code == 200
    assert response.json()["resolved"]["reference_pressure_provenance"] == "USER_PROVIDED"


def test_quick_tire_db_lookup_is_not_exposed() -> None:
    payload = _quick_payload()
    payload["overrides"] = {"tire_change": {"source": "TIRE_DB", "transform_mode": "NONE"}}
    assert client.post("/api/v1/quick-scenarios/calculate", json=payload).status_code == 422


def test_powertrain_physics_matches_direct_canonical_core() -> None:
    response = client.post("/api/v1/powertrain/estimate", json=_powertrain_payload())
    assert response.status_code == 200
    direct = run_fuel_estimation(
        FuelEstimateRequest(
            energy_basis="VDE_TOTAL",
            vehicle_features={"electrification": "ICE", "vde_total_mj_per_km": 0.4, "phase_outputs": {}},
            powertrain_features={"fuel_type": "Gasoline", "eta_pt_est": 0.3},
            method="physics_simple",
        )
    )
    assert response.json()["fuel_l_100km"] == pytest.approx(direct.fuel_l_100km)
    assert response.json()["gco2_km"] == pytest.approx(direct.gco2_km)


def test_powertrain_manual_import_preserves_provenance() -> None:
    payload = {
        "energy_basis": "IMPORTED_MEASURED_ENERGY",
        "vehicle_features": {"electrification": "ICE"},
        "method": "manual_imported",
        "manual_inputs": {"source": "certification report", "fuel_l_100km": 6.2},
    }
    response = client.post("/api/v1/powertrain/estimate", json=payload)
    assert response.status_code == 200
    assert response.json()["fuel_l_100km"] == 6.2
    assert response.json()["assumptions"]["source"] == "certification report"


@pytest.mark.parametrize(
    "extra",
    [
        {"method": "regression_existing"},
        {"model_options": {"ml_artifact_path": "C:/client/model.joblib"}},
        {"model_options": {"ml_predictor": "callable"}},
    ],
)
def test_powertrain_rejects_untrusted_execution_controls(extra: dict) -> None:
    payload = _powertrain_payload()
    payload.update(extra)
    assert client.post("/api/v1/powertrain/estimate", json=payload).status_code == 422


def test_powertrain_ml_is_structured_unavailable_without_db_or_client_path() -> None:
    payload = _powertrain_payload()
    payload["method"] = "ml_prediction"
    with mock.patch(
        "src.vde_api.scenario_service.run_fuel_estimation",
        side_effect=AssertionError("unavailable ML must not enter repository-backed Core path"),
    ):
        response = client.post("/api/v1/powertrain/estimate", json=payload)
    assert response.status_code == 200
    assert response.json()["capability_status"] == "unavailable"
    assert response.json()["warnings"] == ["trusted_ml_api_execution_unavailable"]


def test_system_scenario_runs_canonical_l0_and_applies_assumption_once() -> None:
    response = client.post("/api/v1/system-scenarios/calculate", json=_system_payload())
    assert response.status_code == 200
    body = response.json()
    assert body["readiness"] == "READY"
    assert body["effective_assumptions"] == {"eta_pt_est": 0.3}
    assert body["fuel_estimate_result"]["fuel_l_100km"] == pytest.approx((0.4 / 0.3) / 32.0 * 100.0)
    contributions = body["resolved_scenario"]["l0_assumption_contributions"]
    assert [item["key"] for item in contributions] == ["eta_pt_est"]


def test_system_configuration_only_transmission_does_not_change_l0_result() -> None:
    baseline = _system_payload()
    changed = _system_payload()
    changed["domains"].append(
        {
            "domain": "TRANSMISSION_DRIVELINE",
            "configuration": {"transmission_type": "AT", "gear_count": 8},
            "proposal_id": "trans-api-1",
            "requested_changes": {"gear_count": 10},
        }
    )
    baseline_response = client.post("/api/v1/system-scenarios/calculate", json=baseline)
    changed_response = client.post("/api/v1/system-scenarios/calculate", json=changed)
    assert baseline_response.status_code == changed_response.status_code == 200
    assert changed_response.json()["fuel_estimate_result"]["fuel_l_100km"] == pytest.approx(
        baseline_response.json()["fuel_estimate_result"]["fuel_l_100km"]
    )
    assert changed_response.json()["fidelity_manifest"]["per_domain"]["TRANSMISSION_DRIVELINE"] == "CONFIGURATION_ONLY"


def test_system_rejects_duplicate_domains_and_non_l0_method() -> None:
    duplicate = _system_payload()
    duplicate["domains"].append(duplicate["domains"][0].copy())
    assert client.post("/api/v1/system-scenarios/calculate", json=duplicate).status_code == 422
    invalid_method = _system_payload()
    invalid_method["powertrain"]["method"] = "manual_imported"
    invalid_method["powertrain"]["manual_inputs"] = {"source": "x", "fuel_l_100km": 1.0}
    assert client.post("/api/v1/system-scenarios/calculate", json=invalid_method).status_code == 422


def test_openapi_publishes_all_three_sprint_18c_routes() -> None:
    schema = client.get("/openapi.json").json()
    for path in (
        "/api/v1/quick-scenarios/calculate",
        "/api/v1/powertrain/estimate",
        "/api/v1/system-scenarios/calculate",
    ):
        assert path in schema["paths"]
        assert "post" in schema["paths"][path]
