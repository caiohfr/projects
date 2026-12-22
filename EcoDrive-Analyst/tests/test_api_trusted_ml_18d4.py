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


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "powertrain_scenario_ml.joblib"


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture()
def peer_db(tmp_path: Path) -> Path:
    path = tmp_path / "peers.db"
    with sqlite3.connect(path) as connection:
        connection.execute(
            """CREATE TABLE vde_db (
                id INTEGER PRIMARY KEY, make TEXT, model TEXT, year INTEGER,
                category TEXT, legislation TEXT, mass_kg REAL, engine_size_l REAL,
                transmission_type TEXT, drive_type TEXT, coast_A_N REAL,
                coast_B_N_per_kph REAL, coast_C_N_per_kph2 REAL,
                vde_total_mj_per_km REAL, vde_net_mj_per_km REAL
            )"""
        )
        connection.executemany(
            "INSERT INTO vde_db VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (1, "Peer", "One", 2023, "M1", "EPA", 1550, 2.0, "AT", "FWD", 115, 0.02, 0.009, 0.4, 0.35),
                (2, "Peer", "Two", 2024, "M1", "EPA", 1650, 2.0, "AT", "FWD", 120, 0.02, 0.01, 0.42, 0.37),
            ],
        )
        connection.execute(
            """CREATE TABLE fuelcons_db (
                id INTEGER PRIMARY KEY, vde_id INTEGER, electrification TEXT,
                fuel_type TEXT, fuel_l_per_100km REAL, energy_basis TEXT
            )"""
        )
        connection.executemany(
            "INSERT INTO fuelcons_db VALUES (?, ?, ?, ?, ?, ?)",
            [(10, 1, "ICE", "Gasoline", 6.2, "VDE_TOTAL"), (11, 2, "ICE", "Gasoline", 6.5, "VDE_TOTAL")],
        )
    return path


def _payload() -> dict:
    return {
        "energy_basis": "VDE_TOTAL",
        "vehicle_features": {
            "electrification": "ICE",
            "vde_total_mj_per_km": 0.4,
            "vde_net_mj_per_km": 0.35,
            "category": "M1",
            "legislation": "EPA",
            "mass_kg": 1600.0,
            "engine_size_l": 2.0,
            "year": 2024,
            "fuel_type": "Gasoline",
            "transmission_type": "AT",
            "drive_type": "FWD",
            "make": "Peer",
            "model": "Target",
            "coast_A_N": 118.0,
            "coast_B_N_per_kph": 0.02,
            "coast_C_N_per_kph2": 0.009,
        },
        "powertrain_features": {"fuel_type": "Gasoline"},
        "method": "ml_prediction",
    }


def test_trusted_api_executes_real_verified_artifact_with_injected_peers(peer_db: Path) -> None:
    before_model = _digest(MODEL_PATH)
    before_db = _digest(peer_db)
    dependencies = ApiDependencies(
        repository=ReadOnlySqliteRepository(peer_db),
        trusted_ml_root=PROJECT_ROOT,
    )
    client = TestClient(create_app(dependencies=dependencies))
    with mock.patch(
        "src.vde_core.ml_prediction.load_peer_candidates",
        side_effect=AssertionError("global peer lookup forbidden"),
    ):
        response = client.post("/api/v1/powertrain/estimate", json=_payload())
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["capability_status"] == "executed"
    assert body["fuel_l_100km"] == pytest.approx(6.753773212432861)
    assert body["gco2_km"] == pytest.approx(156.0121612071991)
    assert body["assumptions"]["integration_status"] == "available"
    assert body["assumptions"]["model_version"] == "notebook_export_20260630T030228Z"
    assert body["assumptions"]["nearest_peers_available"] is True
    assert json.dumps(body, allow_nan=False)
    serialized = json.dumps(body).lower()
    assert "artifact_path" not in serialized
    assert "manifest_path" not in serialized
    assert "notebook_path" not in serialized
    assert "c:\\" not in serialized
    assert _digest(MODEL_PATH) == before_model
    assert _digest(peer_db) == before_db


def test_missing_server_model_configuration_is_explicitly_unavailable(peer_db: Path) -> None:
    dependencies = ApiDependencies(repository=ReadOnlySqliteRepository(peer_db))
    response = TestClient(create_app(dependencies=dependencies)).post("/api/v1/powertrain/estimate", json=_payload())
    assert response.status_code == 200
    assert response.json()["capability_status"] == "unavailable"
    assert response.json()["warnings"] == ["trusted_ml_artifact_unavailable"]


def test_missing_peer_repository_preserves_stateless_unavailable_contract() -> None:
    dependencies = ApiDependencies(trusted_ml_root=PROJECT_ROOT)
    response = TestClient(create_app(dependencies=dependencies)).post("/api/v1/powertrain/estimate", json=_payload())
    assert response.status_code == 200
    assert response.json()["capability_status"] == "unavailable"
    assert response.json()["warnings"] == ["trusted_ml_api_execution_unavailable"]
