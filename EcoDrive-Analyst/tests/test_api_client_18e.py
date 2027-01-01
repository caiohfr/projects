from __future__ import annotations

import sqlite3
from unittest import mock

import httpx
import pytest
from fastapi.testclient import TestClient

from src.vde_api.data_repository import EngineeringDataRepository
from src.vde_api.main import create_app
from src.vde_api.repository import ApiDependencies, ReadOnlySqliteRepository
from src.vde_app.api_client import EcoDriveApiClient, EcoDriveApiError
from src.vde_app.execution import ApiClientConfig, api_mode
from src.vde_core.vehicle_demand.load_case import (
    FixedSpeedSpec,
    LoadCaseAnalysisMode,
    LoadCaseEnvironment,
    LoadCaseMass,
    LoadCaseMassMode,
    LoadCaseRoute,
    LoadCaseTrailer,
    RoadloadLoadCaseRequest,
    SpeedSweepSpec,
    calculate_roadload_load_case,
)
from src.vde_core.vehicle_demand.serialization import to_serializable
from test_api_18d_acceptance_hotfix import _canonical_qa_database


@pytest.fixture
def repository(tmp_path):
    path = _canonical_qa_database(tmp_path / "synthetic.db")
    with sqlite3.connect(path) as connection:
        connection.execute("UPDATE vde SET record_origin='SYNTHETIC_QA'")
        connection.execute("ALTER TABLE vde ADD COLUMN rear_tire_id INTEGER")
        connection.execute("UPDATE vde SET front_tire_id=99, rear_tire_id=99 WHERE id=1")
    return ReadOnlySqliteRepository(path)


def client_for(dependencies, *, page_size=1):
    asgi = TestClient(create_app(dependencies=dependencies), raise_server_exceptions=False)

    def handle(request):
        response = asgi.request(request.method, str(request.url), content=request.content, headers=request.headers)
        return httpx.Response(response.status_code, content=response.content, headers=response.headers)

    return EcoDriveApiClient(ApiClientConfig(page_size=page_size), transport=httpx.MockTransport(handle))


@pytest.mark.parametrize("entity", ["vde", "fuelcons", "tire", "component"])
def test_client_read_only_catalog_pagination_and_details(repository, entity):
    with client_for(ApiDependencies(repository=repository)) as client:
        rows = client.list_records(entity)
        assert rows
        for row in rows:
            identity = row["canonical_identity"]
            assert client.get_record(entity, identity.split(":", 1)[1]) == row


@pytest.mark.parametrize("mode", list(LoadCaseAnalysisMode))
@pytest.mark.parametrize(
    "mass",
    [
        LoadCaseMass(),
        LoadCaseMass(mode=LoadCaseMassMode.PAYLOAD_DELTA, payload_delta_kg=0.0),
        LoadCaseMass(mode=LoadCaseMassMode.PAYLOAD_DELTA, payload_delta_kg=100.0),
        LoadCaseMass(mode=LoadCaseMassMode.TARGET_PAYLOAD, target_payload_kg=300.0),
        LoadCaseMass(mode=LoadCaseMassMode.CUSTOM, custom_vehicle_mass_kg=1800.0),
        LoadCaseMass(mode=LoadCaseMassMode.GVWR, gvwr_kg=2200.0),
        LoadCaseMass(mode=LoadCaseMassMode.GCWR, gcwr_kg=3000.0),
    ],
)
def test_repository_load_case_full_numerical_parity(repository, mode, mass):
    request = RoadloadLoadCaseRequest(
        baseline_vde_id=1,
        analysis_mode=mode,
        mass=mass,
        route=LoadCaseRoute(3.0),
        environment=LoadCaseEnvironment(temperature_C=25.0, pressure_kPa=95.0, tire_pressure_delta_kPa=0.0),
        trailer=LoadCaseTrailer(enabled=True, mass_kg=500.0, A_N=10.0, B_N_per_kph=0.01, C_N_per_kph2=0.001),
        fixed_speed=FixedSpeedSpec(90.0) if mode is LoadCaseAnalysisMode.FIXED_SPEED else None,
        speed_sweep=SpeedSweepSpec(20.0, 100.0, 20.0) if mode is LoadCaseAnalysisMode.SPEED_SWEEP else None,
    )
    data = EngineeringDataRepository(repository)
    baseline = data.get_record("vde", 1)
    context = data.list_records("fuelcons", filters={"vde_id": 1}, offset=0, limit=100).records
    # The local execution path uses its legacy repository owner; bind that
    # owner to this same fixture, rather than the developer's global DB.
    with mock.patch(
        "src.vde_core.tire_roadload_service.get_tire_roadload_by_id",
        side_effect=lambda tire_id: data.get_record("tire", tire_id) or {},
    ):
        direct = calculate_roadload_load_case(baseline, request, rolling_prior_context=context)
    with client_for(ApiDependencies(repository=repository)) as client:
        response = client.repository_load_case(to_serializable(request))
    # Contract equality preserves set semantics for availability flags. Every
    # numeric scalar/profile sample is still compared exactly (no tolerance).
    assert response.result == direct


def test_repository_load_case_tire_pressure_and_mass_never_use_global_lookup(repository):
    with sqlite3.connect(repository.database_path) as connection:
        connection.execute("UPDATE vde SET rrc_N_per_kN=NULL WHERE id=1")
    with client_for(ApiDependencies(repository=repository)) as client:
        with mock.patch(
            "src.vde_core.tire_roadload_service.get_tire_roadload_by_id",
            side_effect=AssertionError("global tire repository"),
        ):
            response = client.repository_load_case(
                {
                    "contract_version": "0.5",
                    "baseline_vde_id": 1,
                    "analysis_mode": "FIXED_SPEED",
                    "fixed_speed": {"speed_kph": 90.0},
                    "mass": {"mode": "CUSTOM", "custom_vehicle_mass_kg": 1800.0},
                    "environment": {"tire_pressure_delta_kPa": 10.0},
                }
            )
    assert response.result.rolling_rrc_source == "TIRE_DB"


def test_repository_load_case_prior_requires_linked_context_and_preserves_conflict(repository):
    with sqlite3.connect(repository.database_path) as connection:
        connection.execute(
            "UPDATE vde SET rrc_N_per_kN=NULL, engine_type=NULL, category='Compact Cars', front_tire_id=NULL, rear_tire_id=NULL WHERE id=1"
        )
    request = RoadloadLoadCaseRequest(
        baseline_vde_id=1,
        analysis_mode=LoadCaseAnalysisMode.FIXED_SPEED,
        fixed_speed=FixedSpeedSpec(90.0),
        mass=LoadCaseMass(mode=LoadCaseMassMode.CUSTOM, custom_vehicle_mass_kg=1800.0),
    )
    with client_for(ApiDependencies(repository=repository)) as client:
        result = client.repository_load_case(to_serializable(request)).result
    assert result.rolling_rrc_source == "RULE_ESTIMATED"
    assert result.rolling_state.diagnostic.resolved_electrification == "ICE"
    with sqlite3.connect(repository.database_path) as connection:
        connection.execute("INSERT INTO fuelcons(id,vde_id,electrification,gear_count) VALUES (999,1,'BEV',8)")
    with client_for(ApiDependencies(repository=repository)) as client:
        conflict = client.repository_load_case(to_serializable(request)).result
    assert conflict.rolling_state.diagnostic.status == "UNAVAILABLE"
    assert conflict.rolling_state.diagnostic.electrification_source.endswith("CONFLICT")


@pytest.mark.parametrize("identity", ["vde:1", "fc:11"])
def test_quick_client_preserves_readiness_benchmark_accepted_provenance_and_ml_unavailable(repository, identity):
    with client_for(ApiDependencies(repository=repository)) as client:
        response = client.quick_scenario(
            {
                "source_identity": identity,
                "overrides": {"mass_change": {"curb_change": {"mode": "DELTA", "value": 0.0}}},
                "final_pse_percent": 28.0,
                "pse_provenance": "BENCHMARK_ACCEPTED",
                "efficiency_inputs": {
                    "benchmark_source_identity": "fc:21",
                    "request_ml_recommendation": True,
                    **(
                        {
                            "powertrain_context_assumption": {
                                "electrification": "ICE",
                                "fuel_type": "Gasoline",
                                "reason": "Synthetic QA explicit fuel assumption",
                            }
                        }
                        if identity == "vde:1"
                        else {}
                    ),
                },
            }
        )
        assert response.vehicle.readiness.all_ready
        assert response.efficiency.final_pse_provenance.value == "BENCHMARK_ACCEPTED"
        assert response.efficiency.benchmark_pse.donor_source_identity == "fc:21"
        assert response.efficiency.benchmark_pse.is_available
        assert response.efficiency.ml_recommendation.status == "unavailable"
        assert "trusted_ml_artifact_unavailable" in response.efficiency.ml_recommendation.warnings
        assert response.efficiency.is_ready
        zero = client.quick_scenario(
            {"source_identity": identity, "final_pse_percent": 0.0, "pse_provenance": "USER_PROVIDED"}
        )
        assert zero.efficiency.readiness.value == "INVALID"
        assert zero.efficiency.final_pse_percent == 0.0


def test_missing_repository_is_structured_and_never_falls_back():
    with client_for(ApiDependencies()) as client:
        with pytest.raises(EcoDriveApiError) as error:
            client.list_records("vde")
        assert error.value.code == "repository_unavailable"
        assert error.value.status_code == 503


@pytest.mark.parametrize("invalid", ["unknown_status", "inconsistent_ready"])
def test_invalid_quick_response_readiness_is_structured(repository, invalid):
    with client_for(ApiDependencies(repository=repository)) as server:
        body = server.quick_scenario({"source_identity": "vde:1"}).model_dump(mode="json")
    if invalid == "unknown_status":
        body["vehicle"]["readiness"]["mass"] = "UNRECOGNIZED"
    else:
        body["vehicle"]["readiness"]["all_ready"] = False
    with EcoDriveApiClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=body))) as client:
        with pytest.raises(EcoDriveApiError) as error:
            client.quick_scenario({"source_identity": "vde:1"})
        assert error.value.code == "invalid_response"


@pytest.mark.parametrize(
    "failure,code",
    [
        (httpx.ConnectError("offline"), "server_unavailable"),
        (httpx.ReadTimeout("slow"), "timeout"),
        (httpx.ConnectTimeout("slow connect"), "timeout"),
    ],
)
def test_transport_failure_never_falls_back(failure, code):
    def handle(_request):
        raise failure

    with EcoDriveApiClient(transport=httpx.MockTransport(handle)) as client:
        with mock.patch("sqlite3.connect", side_effect=AssertionError("local repository")):
            with pytest.raises(EcoDriveApiError) as error:
                client.list_records("vde")
            assert error.value.code == code


@pytest.mark.parametrize(
    "content,status,code",
    [
        ("<html>bad gateway</html>", 502, "invalid_response"),
        ('{"status":"ok","extra":1}', 200, "invalid_response"),
        ('{"status":NaN}', 200, "invalid_response"),
        ('{"status":1e999}', 200, "invalid_response"),
        ("{}", 200, "invalid_response"),
        ("{}", 503, "http_error"),
    ],
)
def test_invalid_responses_are_structured(content, status, code):
    with EcoDriveApiClient(transport=httpx.MockTransport(lambda _: httpx.Response(status, text=content))) as client:
        with pytest.raises(EcoDriveApiError) as error:
            client.health()
        assert error.value.code == code


def test_invalid_request_never_reaches_transport():
    with EcoDriveApiClient(transport=httpx.MockTransport(lambda _: pytest.fail("invalid request sent"))) as client:
        with pytest.raises(EcoDriveApiError) as error:
            client.quick_scenario({"source_identity": "1", "database_path": "client.db"})
        assert error.value.code == "invalid_request"


@pytest.mark.parametrize("change", ["offset", "limit", "total", "empty", "identity"])
def test_inconsistent_pagination_is_rejected(change):
    page = {
        "entity": "vde",
        "records": [{"canonical_identity": "vde:1"}],
        "page": {"offset": 0, "limit": 1, "total": 1},
    }
    if change == "empty":
        page["records"] = []
    elif change == "identity":
        page["records"][0].clear()
    else:
        page["page"][change] = 2
    with EcoDriveApiClient(
        ApiClientConfig(page_size=1), transport=httpx.MockTransport(lambda _: httpx.Response(200, json=page))
    ) as client:
        with pytest.raises(EcoDriveApiError):
            client.list_records("vde")


def test_local_default_and_invalid_mode(monkeypatch):
    monkeypatch.delenv("ECODRIVE_EXECUTION_MODE", raising=False)
    assert not api_mode()
    monkeypatch.setenv("ECODRIVE_EXECUTION_MODE", "typo")
    with pytest.raises(ValueError):
        api_mode()


@pytest.mark.parametrize(
    "config",
    [
        {"timeout_seconds": 0},
        {"timeout_seconds": float("nan")},
        {"connect_timeout_seconds": -1},
        {"page_size": 101},
        {"base_url": "file:///db"},
        {"base_url": "http://user:pass@host"},
    ],
)
def test_invalid_configuration_is_rejected(config):
    with pytest.raises(ValueError):
        ApiClientConfig(**config)
