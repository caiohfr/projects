from __future__ import annotations

import math
from numbers import Real
from typing import Any

from src.vde_core.fuel_estimation import FuelEstimateRequest, run_fuel_estimation
from src.vde_core.quick_scenario.contracts import (
    EfficiencyQuickInputs,
    MassQuickChange,
    PseProvenance,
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
from src.vde_core.quick_scenario.powertrain_context import PowertrainContextAssumption, resolve_quick_powertrain_context
from src.vde_core.quick_scenario.efficiency_resolver import resolve_quick_efficiency_scenario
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
from src.vde_core.vehicle_demand import RoadloadBasis
from src.vde_core.vehicle_demand.serialization import to_serializable, vehicle_demand_result_from_dict

from .engineering_service import _raise_classified_contract_error, _require_finite_json
from .data_repository import EngineeringDataRepository
from .errors import ApiNotFoundError, ApiUnavailableError
from .repository import ApiDependencies, RepositoryContractError, RepositoryUnavailableError
from .scenario_schemas import (
    PowertrainEstimateRequest,
    PowertrainEstimateResponse,
    QuickScenarioCalculateRequest,
    QuickScenarioCalculateResponse,
    RepositoryQuickScenarioRequest,
    RepositoryQuickScenarioResponse,
    SystemScenarioCalculateRequest,
    SystemScenarioCalculateResponse,
)


def _scalar_change(value: Any | None) -> ScalarChange | None:
    if value is None:
        return None
    return ScalarChange(mode=ScalarChangeMode(value.mode), value=value.value)


def _quick_overrides(payload: QuickScenarioCalculateRequest | RepositoryQuickScenarioRequest) -> VehicleQuickOverrides:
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
            source=TireSource(source.tire_change.source),
            transform_mode=TireTransformMode(source.tire_change.transform_mode),
            tire_db_id=getattr(source.tire_change, "tire_db_id", None),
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


def _quick_vehicle_response(result: Any) -> QuickScenarioCalculateResponse:
    response = {
        "quick_scenario_identity": result.quick_scenario_identity,
        "readiness": {
            "mass": result.readiness.mass.value,
            "aero": result.readiness.aero.value,
            "tire": result.readiness.tire.value,
            "all_ready": result.readiness.all_ready,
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

    return _quick_vehicle_response(result)


def calculate_repository_quick_scenario_http(
    payload: RepositoryQuickScenarioRequest,
    dependencies: ApiDependencies | None,
) -> RepositoryQuickScenarioResponse:
    configured = dependencies or ApiDependencies()
    reader = configured.repository
    if reader is None:
        raise ApiUnavailableError("repository_unavailable", "The configured data repository is unavailable.")
    repository = EngineeringDataRepository(reader)
    namespace, raw_id = payload.source_identity.split(":", maxsplit=1)
    source_id = int(raw_id)
    try:
        if namespace == "vde":
            source_vde = repository.get_record("vde", source_id)
            if source_vde is None:
                raise ApiNotFoundError("source_not_found", "The requested source VDE was not found.")
            source_fuelcons = None
            source_fuelcons_status = "not_applicable"
        else:
            source_fuelcons = repository.get_record("fuelcons", source_id)
            if source_fuelcons is None:
                raise ApiNotFoundError("source_not_found", "The requested source FuelCons was not found.")
            linked_vde_id = source_fuelcons.get("vde_id")
            if linked_vde_id is None:
                raise ApiUnavailableError(
                    "source_relationship_unavailable",
                    "The requested FuelCons has no explicit source VDE relationship.",
                )
            source_vde = repository.get_record("vde", linked_vde_id)
            if source_vde is None:
                raise ApiUnavailableError(
                    "source_relationship_unavailable",
                    "The requested FuelCons source VDE is unavailable.",
                )
            source_fuelcons_status = "available"

        benchmark_identity = payload.efficiency_inputs.benchmark_source_identity
        benchmark_fuelcons = None
        benchmark_vde = None
        if benchmark_identity is not None:
            benchmark_fuelcons = repository.get_record("fuelcons", int(benchmark_identity.split(":", maxsplit=1)[1]))
            if benchmark_fuelcons is not None and benchmark_fuelcons.get("vde_id") is not None:
                benchmark_vde = repository.get_record("vde", benchmark_fuelcons["vde_id"])

        scenario = QuickScenario(
            source_identity=payload.source_identity,
            slot=payload.slot,
            label=payload.label,
            vehicle_overrides=_quick_overrides(payload),
            efficiency_inputs=EfficiencyQuickInputs(
                powertrain_context_assumption=(
                    None
                    if payload.efficiency_inputs.powertrain_context_assumption is None
                    else PowertrainContextAssumption(
                        **payload.efficiency_inputs.powertrain_context_assumption.model_dump()
                    )
                ),
                benchmark_source_identity=benchmark_identity,
                request_ml_recommendation=payload.efficiency_inputs.request_ml_recommendation,
                technology_deltas=tuple(
                    tech_delta_assumption_from_dict(delta.model_dump(mode="python"))
                    for delta in payload.efficiency_inputs.technology_deltas
                ),
            ),
            final_pse_percent=payload.final_pse_percent,
            pse_provenance=None if payload.pse_provenance is None else PseProvenance(payload.pse_provenance),
        )
        vehicle_result = resolve_quick_vehicle_scenario(
            scenario,
            source_vde_row=dict(source_vde),
            tire_lookup=lambda tire_id: repository.get_record("tire", tire_id),
        )
        context = resolve_quick_powertrain_context(
            source_fuelcons, source_vde, scenario.efficiency_inputs.powertrain_context_assumption
        )
        ml_model_options = None
        ml_unavailable_warning = None
        if payload.efficiency_inputs.request_ml_recommendation and context.is_available:
            if configured.trusted_ml_root is None:
                ml_unavailable_warning = "trusted_ml_artifact_unavailable"
            else:
                peer_filters = {
                    "legislation": source_vde.get("legislation"),
                    "electrification": context.electrification,
                    "category": source_vde.get("category"),
                    "exclude_vde_id": source_vde.get("vde_id", source_vde.get("id")),
                }
                try:
                    peer_candidates = repository.peer_candidates(peer_filters)
                except (RepositoryUnavailableError, RepositoryContractError):
                    ml_unavailable_warning = "trusted_ml_peer_repository_unavailable"
                else:
                    ml_model_options = {
                        "trusted_ml_root": configured.trusted_ml_root,
                        "peer_candidates": peer_candidates,
                    }
        efficiency_result = resolve_quick_efficiency_scenario(
            scenario,
            vehicle_result,
            source_fuelcons_row=None if source_fuelcons is None else dict(source_fuelcons),
            source_vde_row=dict(source_vde),
            benchmark_fuelcons_row=None if benchmark_fuelcons is None else dict(benchmark_fuelcons),
            benchmark_vde_row=None if benchmark_vde is None else dict(benchmark_vde),
            energy_basis=RoadloadBasis(payload.energy_basis),
            powertrain_context=context,
            ml_model_options=ml_model_options,
            ml_unavailable_warning=ml_unavailable_warning,
        )
    except (ApiNotFoundError, ApiUnavailableError):
        raise
    except RepositoryUnavailableError as exc:
        raise ApiUnavailableError("repository_unavailable", "The configured data repository is unavailable.") from exc
    except RepositoryContractError as exc:
        raise ApiUnavailableError(
            "repository_contract_unavailable", "The configured repository cannot satisfy this request."
        ) from exc
    except (TypeError, ValueError) as exc:
        _raise_classified_contract_error("invalid_repository_quick_scenario", exc)

    response = {
        "source_identity": payload.source_identity,
        "source_vde_identity": f"vde:{source_vde.get('vde_id', source_vde.get('id'))}",
        "source_fuelcons_status": source_fuelcons_status,
        "vehicle": _quick_vehicle_response(vehicle_result).model_dump(mode="python"),
        "efficiency": to_serializable(efficiency_result),
    }
    return RepositoryQuickScenarioResponse.model_validate(_require_finite_json(response))


def _fuel_request(
    payload: PowertrainEstimateRequest, *, model_options: dict[str, Any] | None = None
) -> FuelEstimateRequest:
    return FuelEstimateRequest(
        vde_id=payload.vde_id,
        energy_basis=payload.energy_basis,
        cycle=payload.cycle,
        vehicle_features=payload.vehicle_features.model_dump(mode="python", exclude_none=True),
        powertrain_features=payload.powertrain_features.model_dump(mode="python", exclude_none=True),
        method=payload.method,
        model_options=dict(model_options or {}),
        manual_inputs=(
            {} if payload.manual_inputs is None else payload.manual_inputs.model_dump(mode="python", exclude_none=True)
        ),
    )


def _sanitize_ml_assumptions(value: Any) -> Any:
    if isinstance(value, dict):
        forbidden = {"artifact_path", "artifact_candidates", "manifest_path", "notebook_path"}
        return {key: _sanitize_ml_assumptions(item) for key, item in value.items() if key not in forbidden}
    if isinstance(value, (list, tuple)):
        return [_sanitize_ml_assumptions(item) for item in value]
    if isinstance(value, Real) and not isinstance(value, bool):
        numeric = float(value)
        return numeric if math.isfinite(numeric) else None
    return value


def _unavailable_ml_response(payload: PowertrainEstimateRequest, warning: str) -> PowertrainEstimateResponse:
    return PowertrainEstimateResponse.model_validate(
        {
            "method": "ml_prediction",
            "energy_basis_used": payload.energy_basis,
            "fuel_l_100km": None,
            "energy_Wh_km": None,
            "gco2_km": None,
            "confidence": "unavailable",
            "warnings": [warning],
            "assumptions": {"integration_status": "unavailable"},
            "phase_outputs": {},
            "capability_status": "unavailable",
        }
    )


def estimate_powertrain_http(
    payload: PowertrainEstimateRequest, dependencies: ApiDependencies | None = None
) -> PowertrainEstimateResponse:
    model_options: dict[str, Any] = {}
    if payload.method == "ml_prediction":
        configured = dependencies or ApiDependencies()
        if configured.repository is None:
            return _unavailable_ml_response(payload, "trusted_ml_api_execution_unavailable")
        if configured.trusted_ml_root is None:
            return _unavailable_ml_response(payload, "trusted_ml_artifact_unavailable")
        try:
            peer_filters = {
                "legislation": payload.vehicle_features.legislation,
                "electrification": payload.vehicle_features.electrification,
                "category": payload.vehicle_features.category,
                "exclude_vde_id": payload.vde_id,
            }
            peers = EngineeringDataRepository(configured.repository).peer_candidates(peer_filters)
        except (RepositoryUnavailableError, RepositoryContractError):
            return _unavailable_ml_response(payload, "trusted_ml_peer_repository_unavailable")
        model_options = {
            "trusted_ml_root": configured.trusted_ml_root,
            "peer_candidates": peers,
        }
    try:
        result = run_fuel_estimation(_fuel_request(payload, model_options=model_options))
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
    response["assumptions"] = _sanitize_ml_assumptions(response["assumptions"])
    response["capability_status"] = (
        "executed"
        if payload.method != "ml_prediction"
        or (
            response["assumptions"].get("integration_status") == "available"
            and any(response[key] is not None for key in ("fuel_l_100km", "energy_Wh_km", "gco2_km"))
        )
        else "unavailable"
    )
    return PowertrainEstimateResponse.model_validate(_require_finite_json(response))


def calculate_system_scenario_http(payload: SystemScenarioCalculateRequest) -> SystemScenarioCalculateResponse:
    try:
        vehicle_result = vehicle_demand_result_from_dict(
            {
                "total_summary": payload.vehicle_demand.total_summary.model_dump(mode="python"),
                "net_summary": (
                    None
                    if payload.vehicle_demand.net_summary is None
                    else payload.vehicle_demand.net_summary.model_dump(mode="python")
                ),
                "metadata": payload.vehicle_demand.metadata,
            }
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
                provenance=ProvenanceKind.ASSUMED,
            )
            effective = resolve_effective_domain_state(source)
            if item.proposal_id is None:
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


__all__ = [
    "calculate_quick_scenario_http",
    "calculate_repository_quick_scenario_http",
    "calculate_system_scenario_http",
    "estimate_powertrain_http",
]
