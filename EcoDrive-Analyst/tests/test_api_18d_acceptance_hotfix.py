from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sqlite3
from unittest import mock

import pytest
from fastapi.testclient import TestClient

from src.vde_api.data_repository import EngineeringDataRepository
from src.vde_api.main import create_app
from src.vde_api.repository import ApiDependencies, ReadOnlySqliteRepository
from src.vde_core.fuel_estimation import FuelEstimateRequest, run_fuel_estimation


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _canonical_qa_database(path: Path, *, marker: int = 1) -> Path:
    """Disposable QA database using the Sprint 12 canonical component schema."""

    with sqlite3.connect(path) as connection:
        connection.executescript(
            """
            CREATE TABLE vde (
                id INTEGER PRIMARY KEY, legislation TEXT, category TEXT,
                make TEXT, model TEXT, year INTEGER, engine_type TEXT,
                engine_size_l REAL, transmission_type TEXT, drive_type TEXT,
                mass_kg REAL, test_mass_kg REAL, inertia_class REAL,
                tire_load_mass_basis TEXT, tire_load_mass_used_kg REAL,
                weight_dist_fr_pct REAL, coast_A_N REAL,
                coast_B_N_per_kph REAL, coast_C_N_per_kph2 REAL,
                trans_A_coef_N REAL, trans_B_coef_Npkph REAL,
                trans_C_coef_Npkph2 REAL, rrc_N_per_kN REAL,
                tire_A_final REAL, tire_B_final REAL, tire_C_final REAL,
                front_tire_id INTEGER, front_pressure_psi REAL,
                rear_pressure_psi REAL, cda_m2 REAL,
                vde_total_mj_per_km REAL, vde_net_mj_per_km REAL,
                record_status TEXT, record_origin TEXT
            );
            CREATE TABLE fuelcons (
                id INTEGER PRIMARY KEY, created_at TEXT, vde_id INTEGER,
                electrification TEXT, fuel_type TEXT, engine_method TEXT,
                engine_max_power_kw REAL, gear_count INTEGER,
                final_drive_ratio REAL, energy_Wh_per_km REAL,
                fuel_l_per_100km REAL, gco2_per_km REAL,
                fuel_ftp75_l_per_100km REAL, fuel_hwfet_l_per_100km REAL,
                energy_ftp75_Wh_per_km REAL, energy_hwfet_Wh_per_km REAL,
                energy_basis TEXT, assumptions_json TEXT,
                provenance_json TEXT, record_status TEXT
            );
            CREATE TABLE tire_db (
                id INTEGER PRIMARY KEY, tire_test_code TEXT,
                manufacturer TEXT, model TEXT, size_code TEXT,
                standard_family TEXT, rr_n_per_kn REAL,
                test_pressure_value REAL, pressure_unit TEXT,
                is_active INTEGER, record_origin TEXT
            );
            CREATE TABLE component_db (
                component_id TEXT PRIMARY KEY,
                component_domain TEXT NOT NULL CHECK (
                    component_domain IN (
                        'ENGINE','TRANSMISSION','EMOTOR','BATTERY','BRAKE',
                        'AXLE_HUBS','PARASITIC','OTHER'
                    )
                ),
                manufacturer TEXT, model TEXT,
                custom_properties_json TEXT,
                provenance_json TEXT NOT NULL,
                source_name TEXT, source_record_id TEXT,
                record_status TEXT NOT NULL DEFAULT 'ACTIVE',
                review_status TEXT NOT NULL DEFAULT 'CURRENT',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT
            );
            CREATE VIEW vde_db AS SELECT * FROM vde;
            CREATE VIEW fuelcons_db AS SELECT * FROM fuelcons;
            """
        )
        rows = [
            (
                marker,
                "EPA",
                "M1",
                f"QA-{marker}",
                "Target",
                2024,
                "ICE",
                2.0,
                "AT",
                "FWD",
                1500.0 + marker,
                1644.0,
                1644.0,
                "TWC",
                1644.0,
                55.0,
                118.0,
                0.02,
                0.009,
                8.5,
                0.004,
                0.0008,
                8.0,
                50.0,
                0.01,
                0.001,
                404,
                38.0,
                38.0,
                0.62,
                0.4,
                0.35,
                "ACTIVE",
                "QA",
            ),
            (
                marker + 1,
                "EPA",
                "M1",
                "QA-PEER",
                "Peer",
                2023,
                "ICE",
                2.0,
                "AT",
                "FWD",
                1550.0,
                1644.0,
                1644.0,
                "TWC",
                1644.0,
                55.0,
                115.0,
                0.02,
                0.009,
                8.0,
                0.003,
                0.0007,
                7.8,
                48.0,
                0.009,
                0.0009,
                None,
                36.0,
                36.0,
                0.59,
                0.36,
                0.31,
                "ACTIVE",
                "QA",
            ),
            (
                marker + 2,
                "WLTP",
                "M2",
                "QA-OTHER",
                "Filtered",
                2022,
                "BEV",
                None,
                "EV",
                "AWD",
                1900.0,
                2000.0,
                2000.0,
                "TML",
                2000.0,
                50.0,
                130.0,
                0.03,
                0.011,
                9.0,
                0.005,
                0.001,
                7.0,
                55.0,
                0.01,
                0.001,
                None,
                40.0,
                40.0,
                0.70,
                0.5,
                0.45,
                "ACTIVE",
                "QA",
            ),
        ]
        connection.executemany(
            "INSERT INTO vde VALUES (" + ",".join("?" for _ in range(34)) + ")",
            rows,
        )
        connection.executemany(
            "INSERT INTO fuelcons VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [
                (
                    10 + marker,
                    "2026-01-03",
                    marker,
                    "ICE",
                    "Gasoline",
                    "observed",
                    120,
                    8,
                    3.2,
                    None,
                    6.5,
                    150,
                    7.0,
                    5.8,
                    None,
                    None,
                    "VDE_TOTAL",
                    "{}",
                    "{}",
                    "ACTIVE",
                ),
                (
                    20 + marker,
                    "2026-01-02",
                    marker + 1,
                    "ICE",
                    "Gasoline",
                    "observed",
                    118,
                    8,
                    3.1,
                    None,
                    5.8,
                    135,
                    6.2,
                    5.3,
                    None,
                    None,
                    "VDE_TOTAL",
                    "{}",
                    "{}",
                    "ACTIVE",
                ),
                (
                    30 + marker,
                    "2026-01-01",
                    marker + 2,
                    "BEV",
                    "Electricity",
                    "observed",
                    None,
                    1,
                    9.0,
                    165,
                    None,
                    0,
                    None,
                    None,
                    170,
                    160,
                    "VDE_TOTAL",
                    "{}",
                    "{}",
                    "ACTIVE",
                ),
                (
                    40 + marker,
                    "2026-01-04",
                    999999,
                    "ICE",
                    "Gasoline",
                    "observed",
                    100,
                    6,
                    3.0,
                    None,
                    7.0,
                    165,
                    None,
                    None,
                    None,
                    None,
                    "VDE_TOTAL",
                    "{}",
                    "{}",
                    "ACTIVE",
                ),
            ],
        )
        connection.execute(
            "INSERT INTO tire_db VALUES (99, 'ISO-99', 'QA Tire', 'Eco', '205/55R16', 'ISO', 8.6, 36, 'psi', 1, 'QA')"
        )
        connection.executemany(
            "INSERT INTO component_db (component_id,component_domain,manufacturer,model,custom_properties_json,provenance_json,source_name,source_record_id) VALUES (?,?,?,?,?,?,?,?)",
            [
                ("BRAKE-QA", "BRAKE", "QA", "Brake", "{}", '{"synthetic":true}', "QA", "brake-1"),
                ("HUB-QA", "AXLE_HUBS", "QA", "Hub", "{}", '{"synthetic":true}', "QA", "hub-1"),
            ],
        )
    return path


@pytest.fixture()
def canonical_db(tmp_path: Path) -> Path:
    return _canonical_qa_database(tmp_path / "canonical-qa.db")


def _client(path: Path, *, trusted_ml: bool = False) -> TestClient:
    return TestClient(
        create_app(
            dependencies=ApiDependencies(
                repository=ReadOnlySqliteRepository(path),
                trusted_ml_root=PROJECT_ROOT if trusted_ml else None,
            )
        )
    )


def _quick_payload(source_identity: str = "fc:11") -> dict:
    return {"source_identity": source_identity, "overrides": {}, "efficiency_inputs": {}}


def test_component_domain_filter_uses_sprint12_canonical_storage_values(canonical_db: Path) -> None:
    client = _client(canonical_db)

    brake = client.get("/api/v1/data/components", params={"domain": "brake"})
    hubs = client.get("/api/v1/data/components", params={"domain": "axle_hubs"})

    assert brake.status_code == hubs.status_code == 200
    assert [row["component_id"] for row in brake.json()["records"]] == ["BRAKE-QA"]
    assert [row["component_id"] for row in hubs.json()["records"]] == ["HUB-QA"]


def test_powertrain_ml_preserves_canonical_peer_filters_and_core_parity(canonical_db: Path) -> None:
    repository = EngineeringDataRepository(ReadOnlySqliteRepository(canonical_db))
    filters = {"legislation": "EPA", "electrification": "ICE", "category": "M1", "exclude_vde_id": 1}
    injected_peers = repository.peer_candidates(filters)
    assert [row["vde_id"] for row in injected_peers] == [2]

    request = FuelEstimateRequest(
        vde_id=1,
        energy_basis="VDE_TOTAL",
        method="ml_prediction",
        vehicle_features={
            "legislation": "EPA",
            "electrification": "ICE",
            "category": "M1",
            "mass_kg": 1501.0,
            "vde_total_mj_per_km": 0.4,
            "vde_net_mj_per_km": 0.35,
            "engine_size_l": 2.0,
            "year": 2024,
            "transmission_type": "AT",
            "drive_type": "FWD",
        },
        powertrain_features={"fuel_type": "Gasoline"},
        model_options={"trusted_ml_root": PROJECT_ROOT},
    )

    def canonical_fetchall(sql: str, params=()):
        with sqlite3.connect(canonical_db) as connection:
            connection.row_factory = sqlite3.Row
            return [dict(row) for row in connection.execute(sql, tuple(params)).fetchall()]

    with mock.patch("src.vde_core.nearest_peers.fetchall", side_effect=canonical_fetchall):
        canonical = run_fuel_estimation(request)
    injected_request = FuelEstimateRequest(
        **{**request.to_dict(), "model_options": {"trusted_ml_root": PROJECT_ROOT, "peer_candidates": injected_peers}}
    )
    injected = run_fuel_estimation(injected_request)

    assert injected.confidence == canonical.confidence
    assert injected.assumptions["nearest_peer_summary"] == canonical.assumptions["nearest_peer_summary"]
    assert injected.assumptions["peer_group_quality"] == canonical.assumptions["peer_group_quality"]

    payload = {
        "vde_id": 1,
        "energy_basis": "VDE_TOTAL",
        "vehicle_features": request.vehicle_features,
        "powertrain_features": request.powertrain_features,
        "method": "ml_prediction",
    }
    original_peer_candidates = EngineeringDataRepository.peer_candidates
    with mock.patch.object(
        EngineeringDataRepository,
        "peer_candidates",
        autospec=True,
        side_effect=lambda instance, active_filters=None: original_peer_candidates(instance, active_filters),
    ) as peer_spy:
        response = _client(canonical_db, trusted_ml=True).post("/api/v1/powertrain/estimate", json=payload)
    assert response.status_code == 200
    assert peer_spy.call_args.args[1] == filters


def test_explicit_missing_tire_never_calls_global_lookup(canonical_db: Path) -> None:
    payload = _quick_payload()
    payload["overrides"] = {
        "tire_change": {"source": "CURRENT", "transform_mode": "TARGET_RRC", "target_rrc_n_per_kn": 7.5}
    }
    with mock.patch("src.vde_core.vde_tire_proposal_resolver.get_tire_by_id") as global_lookup:
        response = _client(canonical_db).post("/api/v1/repository/quick-scenarios/calculate", json=payload)
    assert response.status_code == 200, response.text
    global_lookup.assert_not_called()


def test_explicit_missing_benchmark_vde_never_calls_global_lookup(canonical_db: Path) -> None:
    payload = _quick_payload()
    payload["efficiency_inputs"] = {"benchmark_source_identity": "fc:41"}
    with mock.patch("src.vde_core.pwt_fuel_energy_service.fetch_vde_row") as global_lookup:
        response = _client(canonical_db).post("/api/v1/repository/quick-scenarios/calculate", json=payload)
    assert response.status_code == 200, response.text
    assert response.json()["efficiency"]["benchmark_pse"]["status"] == "unavailable"
    global_lookup.assert_not_called()


def test_quick_ml_is_structurally_unavailable_without_trusted_configuration(canonical_db: Path) -> None:
    payload = _quick_payload()
    payload["efficiency_inputs"] = {"request_ml_recommendation": True}
    with (
        mock.patch("src.vde_core.ml_prediction.find_ml_artifact_paths") as global_artifact,
        mock.patch("src.vde_core.ml_prediction.load_peer_candidates") as global_peers,
    ):
        response = _client(canonical_db).post("/api/v1/repository/quick-scenarios/calculate", json=payload)
    assert response.status_code == 200, response.text
    recommendation = response.json()["efficiency"]["ml_recommendation"]
    assert recommendation["status"] == "unavailable"
    assert "trusted_ml_artifact_unavailable" in recommendation["warnings"]
    global_artifact.assert_not_called()
    global_peers.assert_not_called()


def test_repository_quick_all_supported_paths_and_trusted_ml(canonical_db: Path) -> None:
    client = _client(canonical_db, trusted_ml=True)
    combined = _quick_payload()
    combined["overrides"] = {
        "mass_change": {"curb_change": {"mode": "DELTA", "value": 10.0}},
        "cda_change": {"mode": "DELTA", "value": -0.01},
        "tire_change": {
            "source": "TIRE_DB",
            "tire_db_id": 99,
            "transform_mode": "IMPROVEMENT_PCT",
            "improvement_pct": 5.0,
        },
    }
    combined["efficiency_inputs"] = {
        "benchmark_source_identity": "fc:21",
        "request_ml_recommendation": True,
        "technology_deltas": [{"name": "QA efficiency", "effect_basis": "pse_percent_delta", "effect_value": 2.0}],
    }
    combined["final_pse_percent"] = 28.0
    combined["pse_provenance"] = "BENCHMARK_ACCEPTED"

    response = client.post("/api/v1/repository/quick-scenarios/calculate", json=combined)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["vehicle"]["readiness"]["all_ready"] is True
    assert body["efficiency"]["benchmark_pse"]["status"] == "available"
    assert body["efficiency"]["ml_recommendation"]["status"] == "available"
    assert body["efficiency"]["tech_delta_suggestion"]["applied_count"] == 1
    assert body["efficiency"]["final_pse_provenance"] == "BENCHMARK_ACCEPTED"
    assert body["efficiency"]["fuel_estimate_result"] is not None
    json.dumps(body, allow_nan=False)

    vde_source = client.post("/api/v1/repository/quick-scenarios/calculate", json=_quick_payload("vde:1"))
    assert vde_source.status_code == 200
    assert vde_source.json()["source_fuelcons_status"] == "not_applicable"


def test_distinct_concurrent_api_instances_keep_repository_isolation(tmp_path: Path) -> None:
    first_db = _canonical_qa_database(tmp_path / "first.db", marker=1)
    second_db = _canonical_qa_database(tmp_path / "second.db", marker=101)
    first = _client(first_db)
    second = _client(second_db)

    with ThreadPoolExecutor(max_workers=2) as executor:
        responses = list(
            executor.map(
                lambda pair: pair[0].post("/api/v1/repository/quick-scenarios/calculate", json=_quick_payload(pair[1])),
                [(first, "fc:11"), (second, "fc:111")],
            )
        )

    assert [response.status_code for response in responses] == [200, 200]
    assert [response.json()["source_vde_identity"] for response in responses] == ["vde:1", "vde:101"]
    assert first.get("/api/v1/data/vdes/101").status_code == 404
    assert second.get("/api/v1/data/vdes/1").status_code == 404
