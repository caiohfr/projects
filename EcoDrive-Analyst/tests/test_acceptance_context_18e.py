import hashlib
import sqlite3
from unittest import mock

from src.vde_api.data_repository import EngineeringDataRepository
from src.vde_api.repository import ApiDependencies, ReadOnlySqliteRepository
from src.vde_app.api_client import EcoDriveApiClient
from src.vde_core.fuel_estimation import run_fuel_estimation
from src.vde_core.quick_scenario.powertrain_context import PowertrainContextAssumption, resolve_quick_powertrain_context
from src.vde_core.quick_scenario.serialization import quick_scenario_from_dict, to_serializable
from test_api_client_18e import client_for
from test_api_repository_scenarios_18d3 import repository_db  # noqa: F401
from test_api_runtime_18e import ROOT, running_server, forbid_client_execution


import pytest
from src.vde_core.quick_scenario import (
    QuickScenario,
    PseProvenance,
    EfficiencyQuickInputs,
    resolve_quick_vehicle_scenario,
    resolve_quick_efficiency_scenario,
)


@pytest.mark.parametrize(
    "architecture,fuel", [("ICE", "Diesel"), ("BEV", None), ("HEV", "Gasoline"), ("PHEV", "E10"), (None, None)]
)
def test_vde_only_explicit_context(architecture, fuel):
    row = dict(
        id=1,
        legislation="EPA",
        mass_kg=1500.0,
        inertia_class=1644.0,
        coast_A_N=118.0,
        coast_B_N_per_kph=0.02,
        coast_C_N_per_kph2=0.009,
        electrification=architecture,
        fuel_type=fuel,
    )
    scenario = QuickScenario(
        source_identity="vde:1",
        slot=1,
        final_pse_percent=30.0,
        pse_provenance=PseProvenance.USER_PROVIDED,
        efficiency_inputs=EfficiencyQuickInputs(request_ml_recommendation=True),
    )
    vehicle = resolve_quick_vehicle_scenario(scenario, source_vde_row=row, tire_lookup=lambda _: None)
    result = resolve_quick_efficiency_scenario(
        scenario, vehicle, source_vde_row=row, source_fuelcons_row=None, ml_unavailable_warning="test_no_artifact"
    )
    if architecture is None:
        assert result.fuel_estimate_result is None
        assert result.readiness.value == "MISSING"
    else:
        assert result.fuel_estimate_result.assumptions["electrification"] == architecture
        if fuel:
            assert result.fuel_estimate_result.assumptions["fuel_type"] == fuel
        if architecture == "BEV":
            assert result.fuel_estimate_result.fuel_l_100km is None
            assert result.fuel_estimate_result.energy_Wh_km > 0


def configure_vde_only(path, architecture, fuel, *, engine=None):
    with sqlite3.connect(path) as connection:
        connection.execute("ALTER TABLE vde_db ADD COLUMN engine_type TEXT")
        connection.execute("ALTER TABLE vde_db ADD COLUMN fuel_type TEXT")
        connection.execute("DELETE FROM fuelcons_db")
        connection.execute(
            "UPDATE vde_db SET electrification=?, fuel_type=?, engine_type=? WHERE id=1", (architecture, fuel, engine)
        )
    return dict(EngineeringDataRepository(ReadOnlySqliteRepository(path)).get_record("vde", 1))


def payload(assumption=None):
    return dict(
        source_identity="vde:1",
        slot=1,
        final_pse_percent=30.0,
        pse_provenance="USER_PROVIDED",
        efficiency_inputs=dict(request_ml_recommendation=True, powertrain_context_assumption=assumption),
    )


def local_result(row, body, **kwargs):
    scenario = quick_scenario_from_dict(body)
    vehicle = resolve_quick_vehicle_scenario(scenario, source_vde_row=row, tire_lookup=lambda _: None)
    return resolve_quick_efficiency_scenario(scenario, vehicle, source_vde_row=row, source_fuelcons_row=None, **kwargs)


@pytest.mark.parametrize(
    "architecture,fuel", [("ICE", "Diesel"), ("BEV", None), ("HEV", "Gasoline"), ("PHEV", "E10"), (None, None)]
)
def test_vde_only_api_parity_shared_ml_context_and_isolation(repository_db, architecture, fuel):  # noqa: F811
    row = configure_vde_only(repository_db, architecture, fuel)
    before = hashlib.sha256(repository_db.read_bytes()).hexdigest()
    dependencies = ApiDependencies(repository=ReadOnlySqliteRepository(repository_db), trusted_ml_root="missing")
    body = payload()
    direct = local_result(row, body, ml_model_options={"trusted_ml_root": "missing", "peer_candidates": []})
    with (
        mock.patch("src.vde_api.scenario_service.EngineeringDataRepository.peer_candidates", return_value=[]) as peers,
        mock.patch(
            "src.vde_core.quick_scenario.efficiency_resolver.run_fuel_estimation", wraps=run_fuel_estimation
        ) as estimator,
        mock.patch(
            "src.vde_core.quick_scenario.efficiency_resolver.get_record", side_effect=AssertionError("global DB")
        ),
        mock.patch("src.vde_core.quick_scenario.resolver.get_record", side_effect=AssertionError("global DB")),
        mock.patch("src.vde_core.nearest_peers.load_peer_candidates", side_effect=AssertionError("global peers")),
    ):
        with client_for(dependencies) as client:
            result = client.quick_scenario(body)
    assert to_serializable(result.efficiency) == to_serializable(direct)
    assert result.source_fuelcons_status == "not_applicable"
    if architecture:
        assert peers.call_args.args[0]["electrification"] == architecture
        assert estimator.call_count == 2
        for call in estimator.call_args_list:
            request = call.args[0]
            assert request.vehicle_features["electrification"] == architecture
            assert request.powertrain_features["fuel_type"] == (fuel or "Electricity")
        assert direct.powertrain_context.provenance == "vde_metadata"
    else:
        peers.assert_not_called()
        estimator.assert_not_called()
        assert result.efficiency.ml_recommendation.status == "unavailable"
        assert result.efficiency.fuel_estimate_result is None
    assert hashlib.sha256(repository_db.read_bytes()).hexdigest() == before


@pytest.mark.parametrize(
    "architecture,fuel", [("ICE", "Diesel"), ("BEV", None), ("HEV", "Gasoline"), ("PHEV", "E10"), (None, None)]
)
def test_vde_only_real_http_parity_and_client_isolation(repository_db, tmp_path, monkeypatch, architecture, fuel):  # noqa: F811
    row = configure_vde_only(repository_db, architecture, fuel)
    body = payload()
    direct = local_result(row, body, ml_unavailable_warning="trusted_ml_artifact_unavailable")
    with running_server(repository_db, ROOT) as config:
        forbid_client_execution(monkeypatch)
        with EcoDriveApiClient(config) as client:
            result = client.quick_scenario(body)
    assert to_serializable(result.efficiency) == to_serializable(direct)


@pytest.mark.parametrize(
    "engine,architecture,fuel",
    [("BEV", "BEV", "Electricity"), ("Diesel", "ICE", "Diesel"), ("HEV", "HEV", "E10"), ("PHEV", "PHEV", "Gasoline")],
)
def test_vde_engine_metadata(engine, architecture, fuel):
    row = dict(engine_type=engine, fuel_type=None if architecture in {"ICE", "BEV"} else fuel)
    context = resolve_quick_powertrain_context(None, row)
    assert context.is_available
    assert (context.electrification, context.fuel_type) == (architecture, fuel)


@pytest.mark.parametrize(
    "row",
    [
        {},
        {"electrification": "UNKNOWN"},
        {"engine_type": "ICE"},
        {"electrification": "HEV"},
        {"electrification": "ICE", "fuel_type": "Hydrogen"},
    ],
)
def test_ambiguous_context_requires_explicit_assumption(row):
    assert not resolve_quick_powertrain_context(None, row).is_available
    # An unknown, explicitly unsupported fuel cannot be silently relabeled.
    if row.get("fuel_type"):
        return
    assumption = PowertrainContextAssumption(
        row.get("electrification") if row.get("electrification") in {"HEV", "ICE"} else "ICE",
        "Gasoline",
        "Synthetic QA user assumption",
    )
    context = resolve_quick_powertrain_context(None, row, assumption)
    assert context.is_available
    assert context.provenance == "explicit_assumption"
    assert assumption.reason in context.warnings[0]


@pytest.mark.parametrize(
    "row",
    [
        dict(electrification="BEV", engine_type="ICE"),
        dict(electrification="BEV", fuel_type="Diesel"),
        dict(electrification="HEV", engine_type="PHEV"),
    ],
)
def test_conflicting_metadata_stays_unavailable(row):
    assert not resolve_quick_powertrain_context(None, row).is_available
    assert not resolve_quick_powertrain_context(
        None, row, PowertrainContextAssumption("ICE", "Gasoline", "QA contradiction")
    ).is_available


def test_explicit_assumption_api_roundtrip_parity(repository_db):  # noqa: F811
    row = configure_vde_only(repository_db, None, None)
    body = payload(dict(electrification="ICE", fuel_type="Diesel", reason="Synthetic QA explicitly assumed diesel"))
    direct = local_result(row, body, ml_unavailable_warning="trusted_ml_artifact_unavailable")
    with client_for(ApiDependencies(repository=ReadOnlySqliteRepository(repository_db))) as client:
        result = client.quick_scenario(body)
    assert to_serializable(result.efficiency) == to_serializable(direct)
    assert result.efficiency.powertrain_context.provenance == "explicit_assumption"
    assert result.efficiency.is_ready


def test_local_omitted_vde_uses_resolved_vehicle_metadata():
    row = dict(
        id=1,
        legislation="EPA",
        mass_kg=1500.0,
        inertia_class=1644.0,
        coast_A_N=118.0,
        coast_B_N_per_kph=0.02,
        coast_C_N_per_kph2=0.009,
        engine_type="BEV",
    )
    scenario = quick_scenario_from_dict(payload())
    vehicle = resolve_quick_vehicle_scenario(scenario, source_vde_row=row, tire_lookup=lambda _: None)
    result = resolve_quick_efficiency_scenario(
        scenario, vehicle, source_fuelcons_row=None, ml_unavailable_warning="test"
    )
    assert result.powertrain_context.electrification == "BEV"
    assert result.fuel_estimate_result.energy_Wh_km > 0
