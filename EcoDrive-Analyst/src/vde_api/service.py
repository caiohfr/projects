from __future__ import annotations

from src.vde_core.cycles import list_cycle_names, load_cycle_csv
from src.vde_core.vehicle_demand import calculate_vehicle_demand, to_serializable, vehicle_demand_request_from_dict

from .errors import ApiInputError
from .schemas import VehicleDemandCalculateRequest, VehicleDemandCalculateResponse


def calculate_vehicle_demand_http(
    payload: VehicleDemandCalculateRequest,
) -> VehicleDemandCalculateResponse:
    cycle_names = set(list_cycle_names())
    if payload.cycle_name not in cycle_names:
        raise ApiInputError("unsupported_cycle", "The requested cycle is not in the canonical cycle catalog.")

    try:
        request = vehicle_demand_request_from_dict(payload.model_dump(mode="python"))
    except ValueError as exc:
        raise ApiInputError(
            "invalid_engineering_request",
            "The request violates the canonical engineering contract.",
        ) from exc

    # Resource lookup happens after catalog validation, but remains an
    # operational concern.  A missing/corrupt packaged cycle must therefore
    # reach the sanitized 500 handler rather than be mislabeled as client
    # input and leaking a local path.
    cycle_frame = load_cycle_csv(payload.cycle_name)
    try:
        result = calculate_vehicle_demand(request, cycle_frame)
    except ValueError as exc:
        raise ApiInputError(
            "invalid_engineering_request",
            "The request violates the canonical engineering contract.",
        ) from exc

    serialized = to_serializable(result)
    for summary_name in ("total_summary", "net_summary"):
        summary = serialized.get(summary_name)
        if summary is not None:
            summary["availability"] = sorted(summary["availability"])
    return VehicleDemandCalculateResponse.model_validate(serialized)


__all__ = ["calculate_vehicle_demand_http"]
