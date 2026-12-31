from __future__ import annotations

import math
from typing import Any

from src.vde_core.cycles import default_cycle_for_legislation, list_cycle_names, load_cycle_csv
from src.vde_core.roadload import (
    BaselineInput,
    ComponentChange,
    ComponentChanges,
    OperatingModifiers,
    ResolutionOptions,
    RoadLoadRequest,
    run_roadload_scenario,
)
from src.vde_core.vehicle_demand import (
    LoadCaseAnalysisMode,
    LoadCaseEnvironment,
    LoadCaseMass,
    LoadCaseMassMode,
    LoadCaseRoute,
    LoadCaseTrailer,
    RoadloadBasis,
    RoadloadLoadCaseRequest,
    build_vehicle_demand_profile,
    calculate_roadload_load_case,
    to_serializable,
    vehicle_demand_request_from_dict,
)
from src.vde_core.vehicle_demand.load_case import FixedSpeedSpec, SpeedSweepSpec

from .engineering_schemas import (
    LoadCaseCalculateRequest,
    LoadCaseCalculateResponse,
    RoadloadCalculateRequest,
    RoadloadCalculateResponse,
    VehicleDemandProfileEnvelope,
    VehicleDemandProfileRequest,
    RepositoryLoadCaseRequest,
    RepositoryLoadCaseResponse,
)
from .errors import ApiInputError


def _require_finite_json(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        raise RuntimeError("Canonical engineering result contained a nonfinite number.")
    if isinstance(value, dict):
        return {key: _require_finite_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_require_finite_json(item) for item in value]
    return value


def _known_domain_error(code: str, exc: ValueError | TypeError) -> ApiInputError:
    return ApiInputError(code, "The request violates the canonical engineering contract.")


def _originated_in_core(exc: BaseException) -> bool:
    """Return whether a built-in contract error was raised by canonical Core."""
    traceback = exc.__traceback__
    while traceback is not None:
        module_name = str(traceback.tb_frame.f_globals.get("__name__", ""))
        if module_name == "src.vde_core" or module_name.startswith("src.vde_core."):
            return True
        traceback = traceback.tb_next
    return False


def _raise_classified_contract_error(code: str, exc: ValueError | TypeError) -> None:
    if not _originated_in_core(exc):
        raise exc
    raise _known_domain_error(code, exc) from exc


def build_vehicle_demand_profile_http(
    payload: VehicleDemandProfileRequest,
) -> VehicleDemandProfileEnvelope:
    if payload.cycle_name not in set(list_cycle_names()):
        raise ApiInputError("unsupported_cycle", "The requested cycle is not in the canonical cycle catalog.")
    request = vehicle_demand_request_from_dict(payload.model_dump(mode="python"))
    cycle_frame = load_cycle_csv(payload.cycle_name)
    try:
        profile = build_vehicle_demand_profile(request, cycle_frame, RoadloadBasis(payload.roadload_basis))
    except (TypeError, ValueError) as exc:
        _raise_classified_contract_error("invalid_engineering_request", exc)
    if profile is None:
        raise ApiInputError(
            "roadload_boundary_unavailable",
            "The requested roadload boundary is unavailable for this Vehicle Demand request.",
        )
    serialized = _require_finite_json(to_serializable(profile))
    return VehicleDemandProfileEnvelope.model_validate({"profile": serialized})


def _component_change(value: Any) -> ComponentChange | None:
    if value is None:
        return None
    data = value.model_dump(mode="python")
    return ComponentChange(**data, meta={})


def calculate_roadload_http(payload: RoadloadCalculateRequest) -> RoadloadCalculateResponse:
    baseline = BaselineInput(**payload.baseline.model_dump(mode="python"))
    operating = OperatingModifiers(**payload.operating.model_dump(mode="python"))
    components = ComponentChanges(
        **{
            name: _component_change(getattr(payload.components, name))
            for name in ("tire", "aero", "transmission", "axle", "brakes", "hubs", "parasitic")
        }
    )
    options = ResolutionOptions(**payload.options.model_dump(mode="python"))
    request = RoadLoadRequest(
        baseline=baseline,
        operating=operating,
        components=components,
        options=options,
        extra={},
    )
    try:
        result = run_roadload_scenario(request)
    except (TypeError, ValueError) as exc:
        _raise_classified_contract_error("invalid_roadload_request", exc)
    return RoadloadCalculateResponse.model_validate(_require_finite_json(result.to_dict()))


def _load_case_request(payload: LoadCaseCalculateRequest | RepositoryLoadCaseRequest) -> RoadloadLoadCaseRequest:
    fixed_speed = FixedSpeedSpec(**payload.fixed_speed.model_dump()) if payload.fixed_speed else None
    speed_sweep = SpeedSweepSpec(**payload.speed_sweep.model_dump()) if payload.speed_sweep else None
    return RoadloadLoadCaseRequest(
        baseline_vde_id=(
            payload.baseline.id if isinstance(payload, LoadCaseCalculateRequest) else payload.baseline_vde_id
        ),
        analysis_mode=LoadCaseAnalysisMode(payload.analysis_mode),
        environment=LoadCaseEnvironment(**payload.environment.model_dump()),
        mass=LoadCaseMass(
            **{
                **payload.mass.model_dump(exclude={"mode"}),
                "mode": LoadCaseMassMode(payload.mass.mode),
            }
        ),
        trailer=LoadCaseTrailer(**payload.trailer.model_dump()),
        route=LoadCaseRoute(**payload.route.model_dump()),
        fixed_speed=fixed_speed,
        speed_sweep=speed_sweep,
        contract_version=payload.contract_version,
    )


def calculate_repository_load_case_http(payload: RepositoryLoadCaseRequest, dependencies) -> RepositoryLoadCaseResponse:
    from .data_repository import EngineeringDataRepository
    from .errors import ApiNotFoundError, ApiUnavailableError
    from .repository import RepositoryContractError, RepositoryUnavailableError

    if dependencies.repository is None:
        raise ApiUnavailableError("repository_unavailable", "The server data repository is unavailable.")
    repository = EngineeringDataRepository(dependencies.repository)
    try:
        baseline = repository.get_record("vde", payload.baseline_vde_id)
        if baseline is None:
            raise ApiNotFoundError("record_not_found", "The requested VDE was not found.")
        baseline = {**baseline, "id": payload.baseline_vde_id}
        # Consume all linked rows, including conflicting prior context. Never
        # choose a substitute FuelCons or silently drop a later page.
        context = []
        while True:
            page = repository.list_records(
                "fuelcons", filters={"vde_id": payload.baseline_vde_id}, offset=len(context), limit=100
            )
            context.extend(page.records)
            if len(context) >= page.total:
                break
            if not page.records:
                raise RepositoryContractError("Incomplete linked FuelCons context.")
        result = calculate_roadload_load_case(
            baseline,
            _load_case_request(payload),
            rolling_prior_context=tuple(context),
            tire_lookup=lambda tire_id: ({} if tire_id is None else repository.get_record("tire", tire_id) or {}),
        )
    except (RepositoryContractError, RepositoryUnavailableError) as exc:
        raise ApiUnavailableError("repository_unavailable", "The server cannot supply the Load Case context.") from exc
    except (TypeError, ValueError) as exc:
        _raise_classified_contract_error("invalid_load_case_request", exc)
    return RepositoryLoadCaseResponse.model_validate(
        _require_finite_json(
            {
                "source_identity": f"vde:{payload.baseline_vde_id}",
                "result": to_serializable(result),
            }
        )
    )


def calculate_load_case_http(payload: LoadCaseCalculateRequest) -> LoadCaseCalculateResponse:
    baseline = payload.baseline.model_dump(mode="python")
    request = _load_case_request(payload)
    cycle_frame = None
    if request.analysis_mode is LoadCaseAnalysisMode.DRIVE_CYCLE:
        cycle_name = default_cycle_for_legislation(payload.baseline.legislation)
        if cycle_name is None or cycle_name not in set(list_cycle_names()):
            raise ApiInputError(
                "canonical_cycle_unavailable",
                "No approved canonical drive cycle is available for the supplied legislation.",
            )
        cycle_frame = load_cycle_csv(cycle_name)
    try:
        result = calculate_roadload_load_case(baseline, request, cycle_frame=cycle_frame, tire_lookup=lambda _id: {})
    except (TypeError, ValueError) as exc:
        _raise_classified_contract_error("invalid_load_case_request", exc)

    serialized = to_serializable(result)
    response = {
        "contract_version": result.request.contract_version,
        "analysis_mode": result.request.analysis_mode.value,
        "baseline_request": serialized["baseline_request"],
        "scenario_request": serialized["scenario_request"],
        "mass_state": serialized["mass_state"],
        "trailer_state": serialized["trailer_state"],
        "rolling_state": serialized["rolling_state"],
        "baseline_result": serialized["baseline_result"],
        "scenario_result": serialized["scenario_result"],
        "baseline_total_profile": serialized["baseline_total_profile"],
        "scenario_total_profile": serialized["scenario_total_profile"],
        "comparisons": serialized["comparisons"],
        "steady_state_points": serialized["steady_state_points"],
        "force_curve_points": serialized["force_curve_points"],
        "baseline_calculation_mass_kg": result.baseline_calculation_mass_kg,
        "baseline_mass_basis": result.baseline_mass_basis,
        "baseline_mass_source_field": result.baseline_mass_source_field,
        "scenario_calculation_mass_kg": result.scenario_calculation_mass_kg,
        "scenario_mass_basis": result.scenario_mass_basis,
        "scenario_system_mass_kg": result.scenario_system_mass_kg,
        "rolling_rrc_value": result.rolling_rrc_value,
        "rolling_rrc_source": result.rolling_rrc_source,
        "rolling_rrc_rule_key": result.rolling_rrc_rule_key,
        "rolling_correction_status": result.rolling_correction_status,
        "rolling_delta_abc": serialized["rolling_delta_abc"],
        "grade_force_N": result.grade_force_N,
        "condition_delta_C_N_per_kph2": result.condition_delta_C_N_per_kph2,
        "tire_delta_roadload": serialized["tire_delta_roadload"],
        "baseline_air_density_kg_m3": result.baseline_air_density_kg_m3,
        "scenario_air_density_kg_m3": result.scenario_air_density_kg_m3,
        "provenance": dict(result.provenance),
        "explanatory_notes": list(result.explanatory_notes),
        "warnings": list(result.warnings),
    }
    return LoadCaseCalculateResponse.model_validate(_require_finite_json(response))


__all__ = [
    "build_vehicle_demand_profile_http",
    "calculate_load_case_http",
    "calculate_roadload_http",
]
