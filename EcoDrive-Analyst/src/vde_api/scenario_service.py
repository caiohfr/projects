from __future__ import annotations

from typing import Any

from src.vde_core.fuel_estimation import FuelEstimateRequest, run_fuel_estimation
from src.vde_core.quick_scenario.contracts import (
    MassQuickChange,
    QuickScenario,
    ReferencePressureProvenance,
    ScalarChange,
    ScalarChangeMode,
    TirePressureDelta,
    TireQuickChange,
    TireSource,
    TireTransformMode,
    VehicleQuickOverrides,
)
from src.vde_core.quick_scenario.resolver import resolve_quick_vehicle_scenario
from src.vde_core.system_scenario.contracts import (
    DomainKind,
    DomainProposalIdentity,
    DomainSourceState,
    ProvenanceKind,
    SystemScenarioDefinition,
    SystemScenarioIdentity,
    SystemScenarioRole,
    resolve_effective_domain_state,
)
from src.vde_core.system_scenario.domain_resolution import resolve_domain_proposal
from src.vde_core.system_scenario.legacy_adapter import vehicle_demand_domain_state_from_result
from src.vde_core.system_scenario.resolver import run_system_scenario
from src.vde_core.system_scenario.serialization import domain_configuration_from_dict
from src.vde_core.technology_delta import tech_delta_assumption_from_dict
from src.vde_core.vehicle_demand import RoadloadBasis, VehicleDemandResult, VehicleDemandSummary
from src.vde_core.vehicle_demand.serialization import to_serializable

from .engineering_service import _raise_classified_contract_error, _require_finite_json
from .scenario_schemas import (
    PowertrainEstimateRequest,
    PowertrainEstimateResponse,
    QuickScenarioCalculateRequest,
    QuickScenarioCalculateResponse,
    SystemScenarioCalculateRequest,
    SystemScenarioCalculateResponse,
)


def _scalar_change(value: Any | None) -> ScalarChange | None:
    if value is None:
        return None
    return ScalarChange(mode=ScalarChangeMode(value.mode), value=value.value)


def _quick_overrides(payload: QuickScenarioCalculateRequest) -> VehicleQuickOverrides:
    source = payload.overrides
    mass = None
    if source.mass_change is not None:
        mass = MassQuickChange(
            curb_change=_scalar_change(source.mass_change.curb_change),
            twc_shift_steps=source.mass_change.twc_shift_steps,
            twc_shift_side=source.mass_change.twc_shift_side,
            twc_curb_position=source.mass_change.twc_curb_position,
            wltp_line_type=source.mass_change.wltp_line_type,
        )
    tire = None
    if source.tire_change is not None:
        pressure = source.tire_change.pressure_delta
        tire = TireQuickChange(
            source=TireSource.CURRENT,
            transform_mode=TireTransformMode(source.tire_change.transform_mode),
            target_rrc_n_per_kn=source.tire_change.target_rrc_n_per_kn,
            rrc_delta_n_per_kn=source.tire_change.rrc_delta_n_per_kn,
            improvement_pct=source.tire_change.improvement_pct,
            pressure_delta=(
                None
                if pressure is None
                else TirePressureDelta(
                    front_delta_psi=pressure.front_delta_psi,
                    rear_delta_psi=pressure.rear_delta_psi,
                    reference_pressure_psi=pressure.reference_pressure_psi,
                    reference_pressure_provenance=(
                        None
                        if pressure.reference_pressure_provenance is None
                        else ReferencePressureProvenance(pressure.reference_pressure_provenance)
                    ),
                )
            ),
        )
    return VehicleQuickOverrides(
        mass_change=mass,
        cda_change=_scalar_change(source.cda_change),
        aero_reference_cda_m2=source.aero_reference_cda_m2,
        aero_reference_cda_provenance=(
            None
            if source.aero_reference_cda_provenance is None
            else ReferencePressureProvenance(source.aero_reference_cda_provenance)
        ),
        tire_change=tire,
    )


def calculate_quick_scenario_http(payload: QuickScenarioCalculateRequest) -> QuickScenarioCalculateResponse:
    try:
        scenario = QuickScenario(
            source_identity=payload.source_identity,
            slot=payload.slot,
            label=payload.label,
            vehicle_overrides=_quick_overrides(payload),
        )
        result = resolve_quick_vehicle_scenario(
            scenario,
            source_vde_row=payload.source_vde.model_dump(mode="python", exclude_none=True),
        )
    except (TypeError, ValueError) as exc:
        _raise_classified_contract_error("invalid_quick_scenario", exc)

    response = {
        "quick_scenario_identity": result.quick_scenario_identity,
        "readiness": {
            "mass": result.readiness.mass.value,
            "aero": result.readiness.aero.value,
            "tire": result.readiness.tire.value,
            "all_ready": str(result.readiness.all_ready).lower(),
        },
        "issues": list(result.issues),
        "resolved": {
            "curb_mass_kg": result.resolved_curb_mass_kg,
            "vde_calculation_mass_kg": result.resolved_vde_calculation_mass_kg,
            "vde_mass_basis": result.resolved_vde_mass_basis,
            "cda_m2": result.resolved_cda_m2,
            "rrc_n_per_kn": result.resolved_rrc_n_per_kn,
            "front_pressure_psi": result.resolved_front_pressure_psi,
            "rear_pressure_psi": result.resolved_rear_pressure_psi,
            "reference_pressure_provenance": result.reference_pressure_provenance,
            "tire_load_mass_basis": result.tire_load_mass_basis,
            "tire_load_mass_used_kg": result.tire_load_mass_used_kg,
        },
        "abc_total": to_serializable(result.abc_total),
        "abc_net": to_serializable(result.abc_net),
        "vde_total_mj_per_km": result.vde_total_mj_per_km,
        "vde_net_mj_per_km": result.vde_net_mj_per_km,
        "vehicle_demand_request": to_serializable(result.vehicle_demand_request),
        "vehicle_demand_result": to_serializable(result.vehicle_demand_result),
    }
    return QuickScenarioCalculateResponse.model_validate(_require_finite_json(response))


def _fuel_request(payload: PowertrainEstimateRequest) -> FuelEstimateRequest:
    return FuelEstimateRequest(
        vde_id=payload.vde_id,
        energy_basis=payload.energy_basis,
        cycle=payload.cycle,
        vehicle_features=payload.vehicle_features.model_dump(mode="python", exclude_none=True),
        powertrain_features=payload.powertrain_features.model_dump(mode="python", exclude_none=True),
        method=payload.method,
        model_options={},
        manual_inputs=(
            {} if payload.manual_inputs is None else payload.manual_inputs.model_dump(mode="python", exclude_none=True)
        ),
    )


def estimate_powertrain_http(payload: PowertrainEstimateRequest) -> PowertrainEstimateResponse:
    if payload.method == "ml_prediction":
        return PowertrainEstimateResponse.model_validate(
            {
                "method": "ml_prediction",
                "energy_basis_used": payload.energy_basis,
                "fuel_l_100km": None,
                "energy_Wh_km": None,
                "gco2_km": None,
                "confidence": "unavailable",
                "warnings": ["trusted_ml_api_execution_unavailable"],
                "assumptions": {
                    "integration_status": "unavailable",
                    "reason": "The canonical ML path requires repository-backed peer analysis; client artifact paths are forbidden.",
                },
                "phase_outputs": {},
                "capability_status": "unavailable",
            }
        )
    try:
        result = run_fuel_estimation(_fuel_request(payload))
    except (TypeError, ValueError) as exc:
        _raise_classified_contract_error("invalid_powertrain_request", exc)
    serialized = result.to_dict()
    response = {
        key: serialized[key]
        for key in (
            "method",
            "energy_basis_used",
            "fuel_l_100km",
            "energy_Wh_km",
            "gco2_km",
            "confidence",
            "warnings",
            "assumptions",
            "phase_outputs",
        )
    }
    response["capability_status"] = "executed"
    return PowertrainEstimateResponse.model_validate(_require_finite_json(response))


def _summary(data: Any, basis: RoadloadBasis) -> VehicleDemandSummary:
    values = data.model_dump(mode="python")
    values["roadload_basis"] = basis
    values["availability"] = frozenset(values["availability"])
    values["warnings"] = tuple(values["warnings"])
    return VehicleDemandSummary(**values)


def calculate_system_scenario_http(payload: SystemScenarioCalculateRequest) -> SystemScenarioCalculateResponse:
    try:
        vehicle_result = VehicleDemandResult(
            total_summary=_summary(payload.vehicle_demand.total_summary, RoadloadBasis.TOTAL),
            net_summary=(
                None
                if payload.vehicle_demand.net_summary is None
                else _summary(payload.vehicle_demand.net_summary, RoadloadBasis.NET)
            ),
            metadata=payload.vehicle_demand.metadata,
        )
        vehicle_source = vehicle_demand_domain_state_from_result(
            vehicle_result, source_identity=payload.vehicle_demand.source_identity
        )
        slots = {DomainKind.VEHICLE_DEMAND: resolve_effective_domain_state(vehicle_source)}
        for item in payload.domains:
            domain = DomainKind(item.domain)
            configuration = domain_configuration_from_dict(
                domain, item.configuration.model_dump(mode="python", exclude_none=True)
            )
            source = DomainSourceState(
                domain=domain,
                configuration=configuration,
                provenance=ProvenanceKind.SOURCE_OBSERVED,
            )
            effective = resolve_effective_domain_state(source)
            if item.proposal_id is None:
                if item.requested_changes or item.l0_effective_assumption or item.technology_deltas:
                    raise ValueError("proposal_id is required when a domain proposal contains changes or effects.")
                slots[domain] = effective
            else:
                slots[domain] = resolve_domain_proposal(
                    DomainProposalIdentity(domain=domain, proposal_id=item.proposal_id),
                    effective,
                    item.requested_changes,
                    l0_effective_assumption=item.l0_effective_assumption,
                    technology_deltas=tuple(
                        tech_delta_assumption_from_dict(delta.model_dump(mode="python"))
                        for delta in item.technology_deltas
                    ),
                )
        definition = SystemScenarioDefinition(
            identity=SystemScenarioIdentity(
                scenario_id=payload.scenario_id,
                role=SystemScenarioRole(payload.role),
                proposal_index=payload.proposal_index,
            ),
            slots=slots,
            label=payload.label,
        )
        result = run_system_scenario(definition, request_template=_fuel_request(payload.powertrain))
    except (TypeError, ValueError) as exc:
        _raise_classified_contract_error("invalid_system_scenario", exc)

    serialized = _require_finite_json(to_serializable(result))
    return SystemScenarioCalculateResponse.model_validate(serialized)


__all__ = ["calculate_quick_scenario_http", "calculate_system_scenario_http", "estimate_powertrain_http"]
