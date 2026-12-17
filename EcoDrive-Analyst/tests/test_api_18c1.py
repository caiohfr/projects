from __future__ import annotations

import copy
import json
import sqlite3
from unittest import mock

import pytest
from fastapi.testclient import TestClient

from src.vde_api.main import create_app
from src.vde_core.fuel_estimation import FuelEstimateRequest, run_fuel_estimation


client = TestClient(create_app())


def _epa_context(*, include_id: bool = True) -> dict:
    row = {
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
    if include_id:
        row["id"] = 1
    return row


def _wltp_context() -> dict:
    return {
        "id": 2,
        "legislation": "WLTP",
        "category": "QA_WLTP",
        "wltp_category": "M1",
        "mass_kg": 1600.0,
        "test_mass_kg": 1780.0,
        "payload_kg": 180.0,
        "options_kg": 0.0,
        "coast_A_N": 115.0,
        "coast_B_N_per_kph": 0.019,
        "coast_C_N_per_kph2": 0.0088,
        "trans_A_coef_N": 8.2,
        "trans_B_coef_Npkph": 0.0039,
        "trans_C_coef_Npkph2": 0.0008,
        "rrc_N_per_kN": 8.0,
        "cda_m2": 0.60,
    }


def _quick_payload(*, context: dict | None = None, identity: str = "vde:1", overrides: dict | None = None) -> dict:
    return {
        "source_identity": identity,
        "slot": 1,
        "source_vde": context or _epa_context(),
        "overrides": overrides or {},
    }


def _powertrain_payload(
    basis: str = "VDE_TOTAL",
    *,
    electrification: str = "ICE",
    manual_inputs: dict | None = None,
    powertrain_features: dict | None = None,
    method: str = "physics_simple",
) -> dict:
    payload = {
        "energy_basis": basis,
        "vehicle_features": {
            "electrification": electrification,
            "vde_total_mj_per_km": 0.4,
            "vde_net_mj_per_km": 0.35,
        },
        "powertrain_features": powertrain_features or {"fuel_type": "Gasoline", "eta_pt_est": 0.3},
        "method": method,
    }
    if manual_inputs is not None:
        payload["manual_inputs"] = manual_inputs
    return payload


def _system_payload(*, basis: str = "VDE_TOTAL", include_net: bool = True) -> dict:
    vehicle_demand = {
        "source_identity": "vde:1",
        "total_summary": {"roadload_basis": "TOTAL", "vde_mj_per_km": 0.4},
    }
    if include_net:
        vehicle_demand["net_summary"] = {"roadload_basis": "NET", "vde_mj_per_km": 0.35}
    return {
        "contract_version": "0.1",
        "scenario_id": "api-system-18c1",
        "role": "CURRENT",
        "vehicle_demand": vehicle_demand,
        "domains": [
            {"domain": "ARCHITECTURE", "configuration": {"architecture_class": "ICE"}},
            {
                "domain": "ENGINE_FUEL_CONVERTER",
                "configuration": {"fuel_type": "Gasoline"},
                "proposal_id": "engine-18c1",
                "l0_effective_assumption": {"eta_pt_est": 0.3},
            },
        ],
        "powertrain": _powertrain_payload(basis),
    }


@pytest.mark.parametrize(
    ("basis", "manual_inputs"),
    [
        ("VDE_TOTAL", None),
        ("VDE_NET", None),
        ("CYCLE_PHASE_VDE", {"source": "cycle phase", "phase_vde_mj_per_km": 0.3}),
        ("IMPORTED_MEASURED_ENERGY", {"source": "test report", "vde_mj_per_km": 0.32}),
        ("MANUAL_VALUE", {"source": "engineering input", "vde_mj_per_km": 0.31}),
    ],
)
def test_physics_simple_supported_energy_basis_matches_core(basis: str, manual_inputs: dict | None) -> None:
    payload = _powertrain_payload(basis, manual_inputs=manual_inputs)
    response = client.post("/api/v1/powertrain/estimate", json=payload)
    assert response.status_code == 200
    direct = run_fuel_estimation(
        FuelEstimateRequest(
            energy_basis=basis,
            vehicle_features={
                "electrification": "ICE",
                "vde_total_mj_per_km": 0.4,
                "vde_net_mj_per_km": 0.35,
                "phase_outputs": {},
            },
            powertrain_features={"fuel_type": "Gasoline", "eta_pt_est": 0.3},
            method="physics_simple",
            manual_inputs=dict(manual_inputs or {}),
        )
    )
    body = response.json()
    assert body["energy_basis_used"] == direct.energy_basis_used
    assert body["fuel_l_100km"] == pytest.approx(direct.fuel_l_100km)
    assert body["gco2_km"] == pytest.approx(direct.gco2_km)


@pytest.mark.parametrize(
    "payload",
    [
        _powertrain_payload("CYCLE_PHASE_VDE"),
        _powertrain_payload("MANUAL_VALUE"),
        _powertrain_payload("VDE_TOTAL", manual_inputs={"source": "unused", "vde_mj_per_km": 0.2}),
        _powertrain_payload("VDE_TOTAL", method="manual_imported", manual_inputs={"source": "report"}),
    ],
)
def test_unsupported_method_basis_combinations_are_http_422(payload: dict) -> None:
    assert client.post("/api/v1/powertrain/estimate", json=payload).status_code == 422


def test_system_l0_rejects_non_total_net_energy_basis() -> None:
    payload = _system_payload()
    payload["powertrain"]["energy_basis"] = "MANUAL_VALUE"
    payload["powertrain"]["manual_inputs"] = {"source": "x", "vde_mj_per_km": 0.4}
    assert client.post("/api/v1/system-scenarios/calculate", json=payload).status_code == 422


@pytest.mark.parametrize(
    "identity",
    ["vde:", "vde:0", "vde:-1", "vde:1x", "vde:1:2", "VDE:1", "fc:1", "quick:vde:1:1"],
)
def test_quick_rejects_malformed_identity(identity: str) -> None:
    payload = _quick_payload(identity=identity)
    assert client.post("/api/v1/quick-scenarios/calculate", json=payload).status_code == 422


def test_quick_rejects_mismatched_source_id_but_allows_optional_baseline_id() -> None:
    mismatch = _quick_payload()
    mismatch["source_vde"]["id"] = 2
    assert client.post("/api/v1/quick-scenarios/calculate", json=mismatch).status_code == 422

    optional_id = _quick_payload(context=_epa_context(include_id=False))
    response = client.post("/api/v1/quick-scenarios/calculate", json=optional_id)
    assert response.status_code == 200
    assert response.json()["readiness"]["all_ready"] is True


def test_missing_proposal_id_is_sanitized_http_422() -> None:
    payload = _system_payload()
    payload["domains"].append(
        {
            "domain": "TRANSMISSION_DRIVELINE",
            "configuration": {"gear_count": 8},
            "requested_changes": {"gear_count": 9},
        }
    )
    response = client.post("/api/v1/system-scenarios/calculate", json=payload)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_client_domain_configuration_uses_assumed_provenance() -> None:
    response = client.post("/api/v1/system-scenarios/calculate", json=_system_payload())
    assert response.status_code == 200
    configuration = response.json()["provenance"]["configuration"]
    assert configuration["ARCHITECTURE"]["provenance"] == "ASSUMED"
    assert configuration["ENGINE_FUEL_CONVERTER"]["based_on"] == "ASSUMED"


@pytest.mark.parametrize(
    ("electrification", "features"),
    [
        ("BEV", {"bev_eff_drive": 0.9, "grid_gco2_per_kwh": 100.0}),
        ("PHEV", {"fuel_type": "Gasoline", "eta_pt_est": 0.3, "bev_eff_drive": 0.9, "utility_factor": 0.5}),
    ],
)
def test_bev_and_supported_hybrid_physics_match_core(electrification: str, features: dict) -> None:
    payload = _powertrain_payload(electrification=electrification, powertrain_features=features)
    response = client.post("/api/v1/powertrain/estimate", json=payload)
    assert response.status_code == 200
    direct = run_fuel_estimation(
        FuelEstimateRequest(
            energy_basis="VDE_TOTAL",
            vehicle_features={
                "electrification": electrification,
                "vde_total_mj_per_km": 0.4,
                "vde_net_mj_per_km": 0.35,
                "phase_outputs": {},
            },
            powertrain_features=features,
            method="physics_simple",
        )
    )
    body = response.json()
    assert body["fuel_l_100km"] == direct.fuel_l_100km
    assert body["energy_Wh_km"] == direct.energy_Wh_km
    assert body["gco2_km"] == direct.gco2_km


def test_system_missing_net_is_not_ready_without_total_fallback() -> None:
    response = client.post(
        "/api/v1/system-scenarios/calculate", json=_system_payload(basis="VDE_NET", include_net=False)
    )
    assert response.status_code == 200
    body = response.json()
    assert body["readiness"] == "NOT_READY"
    assert body["fuel_estimate_result"] is None
    assert "vde_net_mj_per_km_missing" in body["warnings"]


def test_quick_epa_twc_shift_and_wltp_mass_resolution() -> None:
    epa = client.post(
        "/api/v1/quick-scenarios/calculate",
        json=_quick_payload(overrides={"mass_change": {"twc_shift_steps": 1.0, "twc_shift_side": "Up"}}),
    )
    assert epa.status_code == 200
    assert epa.json()["resolved"]["vde_mass_basis"] == "EPA_TWC"
    assert epa.json()["resolved"]["vde_calculation_mass_kg"] != 1644.0

    wltp = client.post(
        "/api/v1/quick-scenarios/calculate",
        json=_quick_payload(
            context=_wltp_context(),
            identity="vde:2",
            overrides={
                "mass_change": {
                    "curb_change": {"mode": "DELTA", "value": 20.0},
                    "wltp_line_type": "TML",
                }
            },
        ),
    )
    assert wltp.status_code == 200
    assert wltp.json()["resolved"]["vde_mass_basis"] == "WLTP_TML"
    assert wltp.json()["resolved"]["curb_mass_kg"] == 1620.0


def test_quick_aero_change_is_applied_without_mutating_source_payload() -> None:
    payload = _quick_payload(overrides={"cda_change": {"mode": "DELTA", "value": -0.05}})
    original = copy.deepcopy(payload)
    response = client.post("/api/v1/quick-scenarios/calculate", json=payload)
    assert response.status_code == 200
    assert response.json()["resolved"]["cda_m2"] == pytest.approx(0.57)
    assert payload == original


@pytest.mark.parametrize(
    "tire_change",
    [
        {"source": "CURRENT", "transform_mode": "NONE"},
        {"source": "CURRENT", "transform_mode": "TARGET_RRC", "target_rrc_n_per_kn": 7.5},
        {"source": "CURRENT", "transform_mode": "RRC_DELTA", "rrc_delta_n_per_kn": -0.5},
        {"source": "CURRENT", "transform_mode": "IMPROVEMENT_PCT", "improvement_pct": 5.0},
        {
            "source": "CURRENT",
            "transform_mode": "PRESSURE_DELTA",
            "pressure_delta": {
                "front_delta_psi": 2.0,
                "reference_pressure_psi": 32.0,
                "reference_pressure_provenance": "USER_PROVIDED",
            },
        },
    ],
)
def test_supported_current_tire_transformations_are_ready(tire_change: dict) -> None:
    response = client.post(
        "/api/v1/quick-scenarios/calculate",
        json=_quick_payload(overrides={"tire_change": tire_change}),
    )
    assert response.status_code == 200
    assert response.json()["readiness"]["tire"] == "READY"


def test_explicit_technology_delta_is_applied_exactly_once() -> None:
    payload = _system_payload()
    payload["domains"].append(
        {
            "domain": "TRANSMISSION_DRIVELINE",
            "configuration": {"transmission_type": "AT", "gear_count": 8},
            "proposal_id": "trans-delta-18c1",
            "technology_deltas": [
                {
                    "name": "Transmission fuel improvement",
                    "effect_basis": "fuel_percent_delta",
                    "effect_value": -10.0,
                }
            ],
        }
    )
    response = client.post("/api/v1/system-scenarios/calculate", json=payload)
    assert response.status_code == 200
    body = response.json()
    delta = body["technology_delta_result"]
    assert len(delta["applied_deltas"]) == 1
    assert len(body["provenance"]["technology_deltas"]) == 1
    assert delta["proposal"]["fuel_l_100km"] == pytest.approx(body["fuel_estimate_result"]["fuel_l_100km"] * 0.9)


def test_system_unavailable_required_architecture_is_structured_not_ready() -> None:
    payload = _system_payload()
    payload["domains"] = [payload["domains"][1]]
    response = client.post("/api/v1/system-scenarios/calculate", json=payload)
    assert response.status_code == 200
    assert response.json()["readiness"] == "NOT_READY"
    assert "architecture_class_missing" in response.json()["warnings"]


def test_no_sqlite_and_finite_json_across_supported_stateless_paths() -> None:
    requests = [
        ("/api/v1/quick-scenarios/calculate", _quick_payload()),
        (
            "/api/v1/quick-scenarios/calculate",
            _quick_payload(
                overrides={
                    "tire_change": {
                        "source": "CURRENT",
                        "transform_mode": "TARGET_RRC",
                        "target_rrc_n_per_kn": 7.5,
                    }
                }
            ),
        ),
        ("/api/v1/powertrain/estimate", _powertrain_payload()),
        (
            "/api/v1/powertrain/estimate",
            _powertrain_payload("MANUAL_VALUE", manual_inputs={"source": "engineering input", "vde_mj_per_km": 0.31}),
        ),
        ("/api/v1/system-scenarios/calculate", _system_payload()),
        ("/api/v1/system-scenarios/calculate", _system_payload(basis="VDE_NET")),
    ]
    with mock.patch.object(sqlite3, "connect", side_effect=AssertionError("SQLite access forbidden")):
        responses = [client.post(path, json=payload) for path, payload in requests]
    assert all(response.status_code == 200 for response in responses)
    for response in responses:
        json.dumps(response.json(), allow_nan=False)
