from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from unittest import mock

import pytest
from fastapi.testclient import TestClient

from src.vde_api.main import create_app
from src.vde_api.repository import ApiDependencies, ReadOnlySqliteRepository
from src.vde_core.quick_scenario import QuickScenario, resolve_quick_vehicle_scenario


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture()
def repository_db(tmp_path: Path) -> Path:
    path = tmp_path / "repository.db"
    vde_columns = """
        id INTEGER PRIMARY KEY, legislation TEXT, category TEXT, electrification TEXT,
        transmission_type TEXT, mass_kg REAL, test_mass_kg REAL, inertia_class REAL,
        tire_load_mass_basis TEXT, tire_load_mass_used_kg REAL, weight_dist_fr_pct REAL,
        coast_A_N REAL, coast_B_N_per_kph REAL, coast_C_N_per_kph2 REAL,
        trans_A_coef_N REAL, trans_B_coef_Npkph REAL, trans_C_coef_Npkph2 REAL,
        rrc_N_per_kN REAL, tire_A_final REAL, tire_B_final REAL, tire_C_final REAL,
        front_pressure_psi REAL, rear_pressure_psi REAL, cda_m2 REAL,
        vde_total_mj_per_km REAL, vde_net_mj_per_km REAL, record_status TEXT
    """
    with sqlite3.connect(path) as connection:
        connection.execute(f"CREATE TABLE vde_db ({vde_columns})")
        connection.execute(
            """INSERT INTO vde_db VALUES (
                1, 'EPA', 'M1', 'ICE', 'AT', 1500, 1644, 1644,
                'TWC', 1644, 55, 118, 0.02, 0.009, 8.5, 0.004, 0.0008,
                8.0, 50, 0.01, 0.001, 38, 38, 0.62, 0.4, 0.35, 'ACTIVE'
            )"""
        )
        connection.execute(
            """INSERT INTO vde_db VALUES (
                2, 'EPA', 'M1', 'ICE', 'AT', 1450, 1588, 1588,
                'TWC', 1588, 55, 112, 0.018, 0.008, 8, 0.003, 0.0007,
                7.8, 48, 0.009, 0.0009, 36, 36, 0.59, 0.36, 0.31, 'ACTIVE'
            )"""
        )
        connection.execute(
            """CREATE TABLE fuelcons_db (
                id INTEGER PRIMARY KEY, vde_id INTEGER, electrification TEXT,
                fuel_type TEXT, fuel_l_per_100km REAL, energy_Wh_per_km REAL,
                energy_basis TEXT, assumptions_json TEXT, provenance_json TEXT,
                record_status TEXT
            )"""
        )
        connection.execute(
            "INSERT INTO fuelcons_db VALUES (10, 1, 'ICE', 'Gasoline', 6.5, NULL, 'VDE_TOTAL', '{}', '{}', 'ACTIVE')"
        )
        connection.execute(
            "INSERT INTO fuelcons_db VALUES (11, 2, 'ICE', 'Gasoline', 5.8, NULL, 'VDE_TOTAL', '{}', '{}', 'ACTIVE')"
        )
        connection.execute(
            "INSERT INTO fuelcons_db VALUES (12, 999, 'ICE', 'Gasoline', 7.0, NULL, 'VDE_TOTAL', '{}', '{}', 'ACTIVE')"
        )
        connection.execute(
            """CREATE TABLE tire_roadload_db (
                id INTEGER PRIMARY KEY, tire_test_code TEXT, standard_family TEXT,
                rr_n_per_kn REAL, test_pressure_value REAL, pressure_unit TEXT,
                is_active INTEGER
            )"""
        )
        connection.execute("INSERT INTO tire_roadload_db VALUES (99, 'ISO-99', 'ISO', 8.6, 36, 'psi', 1)")
    return path


@pytest.fixture()
def client(repository_db: Path) -> TestClient:
    dependencies = ApiDependencies(repository=ReadOnlySqliteRepository(repository_db))
    return TestClient(create_app(dependencies=dependencies))


def _payload(identity: str = "fc:10") -> dict:
    return {
        "source_identity": identity,
        "slot": 1,
        "overrides": {"mass_change": {"curb_change": {"mode": "DELTA", "value": 10.0}}},
        "efficiency_inputs": {},
    }


def test_repository_fc_identity_resolves_explicit_relationship_and_matches_core(
    client: TestClient, repository_db: Path
) -> None:
    before = _digest(repository_db)
    response = client.post("/api/v1/repository/quick-scenarios/calculate", json=_payload())
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["source_identity"] == "fc:10"
    assert body["source_vde_identity"] == "vde:1"
    assert body["source_fuelcons_status"] == "available"
    assert body["efficiency"]["current_pse"]["status"] == "available"
    assert json.dumps(body, allow_nan=False)

    with sqlite3.connect(f"file:{repository_db.as_posix()}?mode=ro", uri=True) as connection:
        connection.row_factory = sqlite3.Row
        source = dict(connection.execute("SELECT * FROM vde_db WHERE id = 1").fetchone())
    direct = resolve_quick_vehicle_scenario(
        QuickScenario(source_identity="fc:10", slot=1),
        source_vde_row=source,
    )
    unchanged = client.post(
        "/api/v1/repository/quick-scenarios/calculate",
        json={"source_identity": "fc:10", "overrides": {}, "efficiency_inputs": {}},
    ).json()
    assert unchanged["vehicle"]["vde_total_mj_per_km"] == pytest.approx(direct.vde_total_mj_per_km)
    assert _digest(repository_db) == before


def test_vde_identity_does_not_guess_a_fuelcons_baseline(client: TestClient) -> None:
    response = client.post("/api/v1/repository/quick-scenarios/calculate", json=_payload("vde:1"))
    assert response.status_code == 200
    body = response.json()
    assert body["source_fuelcons_status"] == "not_applicable"
    assert body["efficiency"]["current_pse"]["status"] == "unavailable"


def test_repository_tire_selection_and_benchmark_use_only_injected_reads(client: TestClient) -> None:
    payload = _payload()
    payload["overrides"] = {
        "tire_change": {
            "source": "TIRE_DB",
            "tire_db_id": 99,
            "transform_mode": "IMPROVEMENT_PCT",
            "improvement_pct": 5.0,
        }
    }
    payload["efficiency_inputs"] = {"benchmark_source_identity": "fc:11"}
    with (
        mock.patch(
            "src.vde_core.quick_scenario.resolver.get_tire_by_id",
            side_effect=AssertionError("global tire lookup forbidden"),
        ),
        mock.patch(
            "src.vde_core.quick_scenario.efficiency_resolver.get_record",
            side_effect=AssertionError("global fuelcons lookup forbidden"),
        ),
        mock.patch(
            "src.vde_core.pwt_fuel_energy_service.fetch_vde_row",
            side_effect=AssertionError("global VDE lookup forbidden"),
        ),
    ):
        response = client.post("/api/v1/repository/quick-scenarios/calculate", json=payload)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["vehicle"]["readiness"]["tire"] == "READY"
    assert body["efficiency"]["benchmark_pse"]["status"] == "available"
    assert body["efficiency"]["benchmark_pse"]["donor_source_identity"] == "fc:11"


@pytest.mark.parametrize("identity", ["fc:999", "vde:999"])
def test_missing_source_is_404(client: TestClient, identity: str) -> None:
    response = client.post("/api/v1/repository/quick-scenarios/calculate", json=_payload(identity))
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "source_not_found"


def test_missing_linked_vde_is_explicitly_unavailable(client: TestClient) -> None:
    response = client.post("/api/v1/repository/quick-scenarios/calculate", json=_payload("fc:12"))
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "source_relationship_unavailable"


@pytest.mark.parametrize("identity", ["10", "fc:0", "quick:fc:10:1", "vde:abc"])
def test_invalid_identity_is_422(client: TestClient, identity: str) -> None:
    response = client.post("/api/v1/repository/quick-scenarios/calculate", json=_payload(identity))
    assert response.status_code == 422


def test_repository_endpoint_rejects_client_database_controls(client: TestClient) -> None:
    response = client.post(
        "/api/v1/repository/quick-scenarios/calculate?db_path=client.db",
        json=_payload(),
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "client_repository_control_forbidden"


def test_repository_unavailable_is_503() -> None:
    client = TestClient(create_app())
    response = client.post("/api/v1/repository/quick-scenarios/calculate", json=_payload())
    assert response.status_code == 503
