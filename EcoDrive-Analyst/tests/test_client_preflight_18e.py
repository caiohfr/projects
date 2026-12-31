from unittest import mock

from fastapi.testclient import TestClient

from src.vde_api.main import create_app
from src.vde_api.repository import ApiDependencies, ReadOnlySqliteRepository
from src.vde_core.quick_scenario import QuickScenario, resolve_quick_vehicle_scenario
from src.vde_core.quick_scenario.efficiency_resolver import _build_fuel_estimate_request
from src.vde_core.quick_scenario.resolver import _canonical_tire_call, _source_tire_record
from src.vde_core.tire_roadload_service import get_tire_by_id
from src.vde_core.vehicle_demand import RoadloadBasis
from test_api_repository_scenarios_18d3 import repository_db  # noqa: F401


def test_legacy_code_only_tire_lookup_and_injected_lookup_isolation():
    tire = {"standard_family": "ISO", "rr_n_per_kn": 8.6, "tire_test_code": "QA-CODE"}
    row = {"mass_kg": 1500.0, "tire_code": "QA-CODE"}
    with mock.patch("src.vde_core.vde_tire_proposal_resolver.get_tire_by_code", return_value=tire) as lookup:
        _canonical_tire_call(row, row, "INHERIT", {}, get_tire_by_id)
        assert lookup.called
    with mock.patch(
        "src.vde_core.vde_tire_proposal_resolver.get_tire_by_code", side_effect=AssertionError("global lookup")
    ):
        _canonical_tire_call(row, row, "INHERIT", {}, lambda _id: None)
    with mock.patch("src.vde_core.quick_scenario.resolver.get_tire_by_code", return_value=tire) as code_lookup:
        assert _source_tire_record(row, get_tire_by_id) == tire
        code_lookup.assert_called_once_with("QA-CODE")
    with mock.patch(
        "src.vde_core.quick_scenario.resolver.get_tire_by_code", side_effect=AssertionError("global lookup")
    ):
        assert _source_tire_record(row, lambda _id: None) is None


def test_vde_only_peer_filter_uses_resolved_powertrain_context(repository_db):  # noqa: F811
    import sqlite3

    with sqlite3.connect(repository_db) as connection:
        connection.execute("UPDATE vde_db SET electrification = 'BEV' WHERE id = 1")
    dependencies = ApiDependencies(repository=ReadOnlySqliteRepository(repository_db), trusted_ml_root="missing")
    with mock.patch("src.vde_api.scenario_service.EngineeringDataRepository.peer_candidates", return_value=[]) as peers:
        response = TestClient(create_app(dependencies=dependencies)).post(
            "/api/v1/repository/quick-scenarios/calculate",
            json={"source_identity": "vde:1", "efficiency_inputs": {"request_ml_recommendation": True}},
        )
    assert response.status_code == 200
    # Missing FuelCons means the canonical Quick efficiency context is ICE,
    # even if the VDE happens to carry another engine/electrification label.
    from src.vde_core.quick_scenario.efficiency_resolver import _powertrain_context

    assert peers.call_args.args[0]["electrification"] == _powertrain_context(None)[0]


def test_proposed_mass_is_sent_to_ml_peer_analysis():
    from src.vde_core.quick_scenario import MassQuickChange, ScalarChange, ScalarChangeMode, VehicleQuickOverrides

    row = {
        "id": 1,
        "legislation": "EPA",
        "mass_kg": 1500.0,
        "inertia_class": 1644.0,
        "coast_A_N": 118.0,
        "coast_B_N_per_kph": 0.02,
        "coast_C_N_per_kph2": 0.009,
    }
    scenario = QuickScenario(
        source_identity="vde:1",
        slot=1,
        vehicle_overrides=VehicleQuickOverrides(
            mass_change=MassQuickChange(curb_change=ScalarChange(ScalarChangeMode.DELTA, 100.0))
        ),
    )
    vehicle = resolve_quick_vehicle_scenario(scenario, source_vde_row=row)
    request = _build_fuel_estimate_request(
        vehicle, None, RoadloadBasis.TOTAL, method="ml_prediction", source_vde_row=row
    )
    assert vehicle.resolved_curb_mass_kg == 1600.0
    assert request.vehicle_features["mass_kg"] == vehicle.resolved_curb_mass_kg
