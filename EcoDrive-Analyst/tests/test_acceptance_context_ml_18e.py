"""Supplemental acceptance checks: real predictor feature context and additive contracts."""

from unittest import mock
import pytest

from src.vde_core.quick_scenario import EfficiencyQuickInputs
from src.vde_core.quick_scenario.efficiency_resolution import QuickEfficiencyResolution
from test_acceptance_context_18e import local_result, payload


@pytest.mark.parametrize(
    "architecture,fuel", [("ICE", "Diesel"), ("BEV", None), ("HEV", "Gasoline"), ("PHEV", "E10"), (None, None)]
)
def test_vde_only_predictor_features_match_deterministic_context(architecture, fuel):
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
    predictor = mock.Mock(spec=[], return_value={"fuel_l_100km": 6.0, "energy_Wh_km": 150.0, "confidence": "medium"})
    with (
        mock.patch("src.vde_core.ml_prediction.load_peer_candidates", side_effect=AssertionError("global peers")),
        mock.patch("src.vde_core.nearest_peers.load_peer_candidates", side_effect=AssertionError("global peers")),
    ):
        result = local_result(row, payload(), ml_model_options={"ml_predictor": predictor, "peer_candidates": []})
    if architecture is None:
        predictor.assert_not_called()
        assert result.fuel_estimate_result is None
        assert result.ml_recommendation.status == "unavailable"
    else:
        predictor.assert_called_once()
        request, features, _ = predictor.call_args.args
        assert features["electrification"] == architecture
        assert request["vehicle_features"]["electrification"] == architecture
        assert request["powertrain_features"]["fuel_type"] == (fuel or "Electricity")
        deterministic = result.fuel_estimate_result.request
        assert deterministic.vehicle_features["electrification"] == architecture
        assert deterministic.powertrain_features["fuel_type"] == (fuel or "Electricity")


def test_additive_context_fields_preserve_positional_contracts():
    inputs = EfficiencyQuickInputs("fc:11", True, ())
    assert inputs.benchmark_source_identity == "fc:11"
    assert inputs.request_ml_recommendation
    assert inputs.powertrain_context_assumption is None
    # Existing positional field order remains unchanged.
    assert list(QuickEfficiencyResolution.__dataclass_fields__)[-2:] == ["fuel_estimate_result", "powertrain_context"]


@pytest.mark.parametrize(
    "row", [dict(engine_type="Other"), dict(engine_type="Diesel", fuel_type="Gasoline", electrification="ICE")]
)
def test_ambiguous_engine_and_conflicting_fuel_metadata_are_unavailable(row):
    from src.vde_core.quick_scenario.powertrain_context import resolve_quick_powertrain_context

    assert not resolve_quick_powertrain_context(None, row).is_available
