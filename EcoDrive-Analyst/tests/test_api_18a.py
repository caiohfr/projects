from __future__ import annotations

import ast
import json
from pathlib import Path
from unittest import mock

import pytest
from fastapi.testclient import TestClient

from src.vde_api.main import create_app
from src.vde_core.cycles import list_cycle_names, load_cycle_csv
from src.vde_core.qa_mock_data import build_vde_seed_rows
from src.vde_core.vehicle_demand import calculate_vehicle_demand, to_serializable
from src.vde_core.vehicle_demand.adapters import build_vehicle_demand_request
from src.vde_core.vehicle_demand.contracts import VEHICLE_DEMAND_CONTRACT_VERSION
from src.vde_core.vehicle_demand.engine import VEHICLE_DEMAND_ENGINE_VERSION


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_CYCLES = {"FTP75", "FTP75_HWFET", "FTP_75_3BAGs", "HWFET", "WLTP_Class3ab"}


def _qa_request_and_payload() -> tuple[object, dict]:
    row = next(row for row in build_vde_seed_rows() if row["source_record_id"] == "VDE-QA-001")
    request = build_vehicle_demand_request(row)
    return request, to_serializable(request)


@pytest.fixture
def client() -> TestClient:
    with TestClient(create_app(), raise_server_exceptions=False) as test_client:
        yield test_client


def test_application_startup_and_openapi_routes(client: TestClient) -> None:
    assert client.get("/openapi.json").status_code == 200
    assert client.get("/docs").status_code == 200
    assert client.get("/redoc").status_code == 200


def test_health_does_not_claim_database_or_ml_readiness(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_metadata_separates_api_application_contract_and_engine_versions(client: TestClient) -> None:
    response = client.get("/api/v1/meta")
    assert response.status_code == 200
    assert response.json() == {
        "api_version": "v1",
        "application_version": "0.7.2",
        "vehicle_demand_contract_version": VEHICLE_DEMAND_CONTRACT_VERSION,
        "vehicle_demand_engine_version": VEHICLE_DEMAND_ENGINE_VERSION,
    }


def test_cycle_catalog_uses_canonical_loader(client: TestClient) -> None:
    response = client.get("/api/v1/cycles")
    assert response.status_code == 200
    assert response.json()["cycles"] == list_cycle_names()
    assert set(response.json()["cycles"]) == EXPECTED_CYCLES


def test_vehicle_demand_matches_direct_core_and_reference(client: TestClient) -> None:
    request, payload = _qa_request_and_payload()
    direct = to_serializable(calculate_vehicle_demand(request, load_cycle_csv(request.cycle_name)))

    response = client.post("/api/v1/vehicle-demand/calculate", json=payload)

    assert response.status_code == 200
    body = response.json()
    assert body["total_summary"]["distance_km"] == pytest.approx(28.497)
    assert body["total_summary"]["vde_mj_per_km"] == pytest.approx(0.29647580978462595)
    assert body["net_summary"]["vde_mj_per_km"] == pytest.approx(0.2865426973814091)
    assert body["total_summary"]["positive_tractive_energy_MJ"] == pytest.approx(8.448671151432485)
    for boundary in ("total_summary", "net_summary"):
        assert body[boundary]["roadload_basis"] == direct[boundary]["roadload_basis"]
        assert body[boundary]["vde_mj_per_km"] == pytest.approx(direct[boundary]["vde_mj_per_km"])
        assert body[boundary]["provenance"] == direct[boundary]["provenance"]
    assert body["metadata"] == direct["metadata"]
    json.dumps(body, allow_nan=False)


def test_missing_net_stays_null_without_total_fallback(client: TestClient) -> None:
    _request, payload = _qa_request_and_payload()
    payload["roadload_net"] = None
    response = client.post("/api/v1/vehicle-demand/calculate", json=payload)
    assert response.status_code == 200
    assert response.json()["net_summary"] is None
    assert response.json()["total_summary"]["roadload_basis"] == "TOTAL"


def test_unavailable_and_resolved_zero_remain_distinct(client: TestClient) -> None:
    _request, payload = _qa_request_and_payload()
    payload["rrc_n_per_kn"] = None
    payload["cda_m2"] = 0.0
    payload["ambient"]["air_density_kg_m3"] = 1.2
    payload["ambient"]["density_basis"] = "SOURCE"
    response = client.post("/api/v1/vehicle-demand/calculate", json=payload)
    assert response.status_code == 200
    summary = response.json()["total_summary"]
    assert summary["known_rolling_energy_MJ"] is None
    assert summary["known_aero_energy_MJ"] == 0.0


def test_total_and_net_coefficients_are_not_interchanged(client: TestClient) -> None:
    _request, payload = _qa_request_and_payload()
    baseline = client.post("/api/v1/vehicle-demand/calculate", json=payload).json()
    payload["roadload_net"]["A_N"] = payload["roadload_net"]["A_N"] - 20.0
    changed = client.post("/api/v1/vehicle-demand/calculate", json=payload).json()
    assert changed["total_summary"]["vde_mj_per_km"] == baseline["total_summary"]["vde_mj_per_km"]
    assert changed["net_summary"]["vde_mj_per_km"] != baseline["net_summary"]["vde_mj_per_km"]


@pytest.mark.parametrize(
    ("mutation", "expected_code"),
    [
        (lambda payload: payload.update({"cycle_name": "../FTP75_HWFET"}), "unsupported_cycle"),
        (lambda payload: payload.update({"cycle_name": "UNKNOWN"}), "unsupported_cycle"),
        (lambda payload: payload.update({"test_mass_kg": "1644"}), "validation_error"),
        (lambda payload: payload.update({"test_mass_kg": 0.0}), "validation_error"),
        (lambda payload: payload.update({"contract_version": "99"}), "validation_error"),
        (lambda payload: payload.update({"unexpected": True}), "validation_error"),
    ],
)
def test_invalid_requests_use_stable_error_contract(client: TestClient, mutation, expected_code: str) -> None:
    _request, payload = _qa_request_and_payload()
    mutation(payload)
    response = client.post("/api/v1/vehicle-demand/calculate", json=payload)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == expected_code
    assert set(response.json()["error"]) == {"code", "message", "details"}


def test_malformed_json_and_nonfinite_numbers_are_rejected(client: TestClient) -> None:
    malformed = client.post(
        "/api/v1/vehicle-demand/calculate",
        content=b'{"contract_version":',
        headers={"content-type": "application/json"},
    )
    assert malformed.status_code == 422
    assert malformed.json()["error"]["code"] == "validation_error"

    _request, payload = _qa_request_and_payload()
    encoded = json.dumps(payload).replace('"test_mass_kg": 1644.0', '"test_mass_kg": NaN')
    nonfinite = client.post(
        "/api/v1/vehicle-demand/calculate",
        content=encoded,
        headers={"content-type": "application/json"},
    )
    assert nonfinite.status_code == 422
    assert nonfinite.json()["error"]["code"] == "validation_error"


def test_signed_roadload_coefficients_are_not_speculatively_rejected(client: TestClient) -> None:
    _request, payload = _qa_request_and_payload()
    payload["roadload_total"]["B_N_per_kph"] = -0.01
    response = client.post("/api/v1/vehicle-demand/calculate", json=payload)
    assert response.status_code == 200


def test_unexpected_error_is_distinct_and_sanitized(client: TestClient) -> None:
    _request, payload = _qa_request_and_payload()
    with mock.patch(
        "src.vde_api.main.calculate_vehicle_demand_http", side_effect=RuntimeError("C:\\secret\\db.sqlite")
    ):
        response = client.post("/api/v1/vehicle-demand/calculate", json=payload)
    assert response.status_code == 500
    assert response.json()["error"]["code"] == "internal_server_error"
    assert "secret" not in response.text
    assert "traceback" not in response.text.lower()


def test_api_boundary_has_no_streamlit_application_or_database_imports() -> None:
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


def test_vehicle_demand_endpoint_performs_no_database_access(client: TestClient) -> None:
    _request, payload = _qa_request_and_payload()
    with mock.patch("sqlite3.connect", side_effect=AssertionError("database access is forbidden")):
        response = client.post("/api/v1/vehicle-demand/calculate", json=payload)
    assert response.status_code == 200
