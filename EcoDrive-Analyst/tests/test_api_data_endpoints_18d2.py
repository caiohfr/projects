from __future__ import annotations

import json
from pathlib import Path
import sqlite3

import pytest
from fastapi.testclient import TestClient

from src.vde_api.main import create_app
from src.vde_api.repository import ApiDependencies, ReadOnlySqliteRepository
from src.vde_core import db as db_module


def _repository_database(path: Path) -> Path:
    with sqlite3.connect(path) as connection:
        connection.executescript(
            """
            CREATE TABLE vde_db (
                id INTEGER PRIMARY KEY,
                legislation TEXT,
                category TEXT,
                make TEXT,
                model TEXT,
                mass_kg REAL,
                record_status TEXT,
                record_origin TEXT,
                source_name TEXT,
                source_record_id TEXT
            );
            CREATE TABLE fuelcons_db (
                id INTEGER PRIMARY KEY,
                vde_id INTEGER,
                electrification TEXT,
                fuel_type TEXT,
                fuel_l_per_100km REAL,
                record_status TEXT,
                provenance_json TEXT,
                FOREIGN KEY(vde_id) REFERENCES vde_db(id)
            );
            CREATE TABLE tire_roadload_db (
                id INTEGER PRIMARY KEY,
                tire_test_code TEXT,
                manufacturer TEXT,
                model TEXT,
                size_code TEXT,
                standard_family TEXT,
                rr_n_per_kn REAL,
                is_active INTEGER,
                record_origin TEXT
            );
            CREATE TABLE component_db (
                id INTEGER PRIMARY KEY,
                domain TEXT,
                component_code TEXT,
                component_name TEXT,
                equivalent_A_N REAL,
                record_status TEXT,
                record_origin TEXT,
                source_name TEXT,
                source_record_id TEXT
            );
            """
        )
        connection.executemany(
            "INSERT INTO vde_db VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (2, "WLTP", "M1", "Beta", "Two", 1700.0, "ARCHIVED", "IMPORTED", "public", "v2"),
                (1, "EPA", "LDV", "Alpha", "One", 1500.0, "ACTIVE", "QA", "fixture", "v1"),
                (3, "EPA", "LDV", "Alpha", "Three", 1600.0, "ACTIVE", "QA", "fixture", "v3"),
            ],
        )
        connection.execute(
            "INSERT INTO fuelcons_db VALUES (?, ?, ?, ?, ?, ?, ?)",
            (10, 1, "ICE", "Gasoline", 6.2, "ACTIVE", '{"source":"test"}'),
        )
        connection.execute(
            "INSERT INTO tire_roadload_db VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (20, "T-20", "TireCo", "Eco", "205/55R16", "ISO", 7.1, 1, "IMPORTED"),
        )
        connection.execute(
            "INSERT INTO component_db VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (30, "brake", "BR-30", "Brake drag", 4.5, "ACTIVE", "IMPORTED", "public", "c30"),
        )
    return path


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    repository = ReadOnlySqliteRepository(_repository_database(tmp_path / "data.db"))
    return TestClient(create_app(dependencies=ApiDependencies(repository=repository)))


def test_vde_list_has_typed_filters_bounded_pagination_and_deterministic_order(client: TestClient) -> None:
    response = client.get("/api/v1/data/vdes", params={"legislation": "EPA", "offset": 0, "limit": 1})

    assert response.status_code == 200
    body = response.json()
    assert body["page"] == {"offset": 0, "limit": 1, "total": 2}
    assert [row["id"] for row in body["records"]] == [1]
    assert body["records"][0]["canonical_identity"] == "vde:1"
    assert client.get("/api/v1/data/vdes", params={"limit": 101}).status_code == 422
    assert client.get("/api/v1/data/vdes", params={"offset": -1}).status_code == 422


@pytest.mark.parametrize(
    ("path", "identity", "relationship"),
    [
        ("/api/v1/data/vdes/1", "vde:1", ("record_status", "ACTIVE")),
        ("/api/v1/data/fuelcons/10", "fc:10", ("vde_id", 1)),
        ("/api/v1/data/tires/20", "tire:20", ("rr_n_per_kn", 7.1)),
        ("/api/v1/data/components/BR-30", "component:BR-30", ("equivalent_A_N", 4.5)),
    ],
)
def test_detail_endpoints_preserve_identity_relationship_units_and_status(
    client: TestClient,
    path: str,
    identity: str,
    relationship: tuple[str, object],
) -> None:
    response = client.get(path)

    assert response.status_code == 200
    body = response.json()
    assert body["identity"] == identity
    assert body["record"][relationship[0]] == relationship[1]
    json.dumps(body, allow_nan=False)


def test_all_list_endpoints_are_parameterized_filtered_and_finite(client: TestClient) -> None:
    cases = [
        ("/api/v1/data/fuelcons", {"vde_id": 1, "electrification": "ICE"}, "fc:10"),
        ("/api/v1/data/tires", {"manufacturer": "TireCo", "record_status": "ACTIVE"}, "tire:20"),
        ("/api/v1/data/components", {"domain": "brake", "record_status": "ACTIVE"}, "component:BR-30"),
    ]
    for path, params, identity in cases:
        response = client.get(path, params=params)
        assert response.status_code == 200
        body = response.json()
        assert body["records"][0]["canonical_identity"] == identity
        json.dumps(body, allow_nan=False)


def test_missing_record_is_sanitized_404_and_missing_repository_is_503(client: TestClient) -> None:
    missing = client.get("/api/v1/data/vdes/999")
    unavailable = TestClient(create_app()).get("/api/v1/data/vdes")

    assert missing.status_code == 404
    assert missing.json() == {
        "error": {"code": "record_not_found", "message": "The requested vde record was not found.", "details": []}
    }
    assert unavailable.status_code == 503
    assert unavailable.json()["error"]["code"] == "repository_unavailable"


@pytest.mark.parametrize("key", ["database_path", "db_path", "table", "table_name", "sql", "raw_sql"])
def test_client_controlled_repository_inputs_are_rejected(client: TestClient, key: str) -> None:
    response = client.get("/api/v1/data/vdes", params={key: "forbidden"})

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "client_repository_control_forbidden"


def test_data_reads_do_not_change_global_database_or_fixture_mode(client: TestClient) -> None:
    original_path = db_module.current_db_path()
    original_fixture = db_module.LEGACY_FIXTURE_MODE

    assert client.get("/api/v1/data/vdes").status_code == 200

    assert db_module.current_db_path() == original_path
    assert db_module.LEGACY_FIXTURE_MODE is original_fixture
