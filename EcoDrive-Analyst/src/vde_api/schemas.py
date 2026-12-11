from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr

from src.vde_core.vehicle_demand.contracts import VEHICLE_DEMAND_CONTRACT_VERSION


FiniteFloat = Annotated[float, Field(strict=True, allow_inf_nan=False)]
PositiveFiniteFloat = Annotated[float, Field(strict=True, allow_inf_nan=False, gt=0)]
ProvenanceValue = Literal[
    "SOURCE",
    "RESOLVED",
    "REGULATORY_REFERENCE",
    "CANONICAL_ASSUMPTION",
    "CALCULATED",
    "ASSUMED",
    "UNAVAILABLE",
]


class StrictApiModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AmbientStateSchema(StrictApiModel):
    temperature_C: FiniteFloat | None = None
    pressure_kPa: FiniteFloat | None = None
    air_density_kg_m3: FiniteFloat | None = None
    temperature_basis: ProvenanceValue | None = None
    pressure_basis: ProvenanceValue | None = None
    density_basis: ProvenanceValue | None = None


class RoadloadCoefficientsSchema(StrictApiModel):
    A_N: FiniteFloat
    B_N_per_kph: FiniteFloat
    C_N_per_kph2: FiniteFloat


class VehicleDemandCalculateRequest(StrictApiModel):
    contract_version: Literal[VEHICLE_DEMAND_CONTRACT_VERSION]
    source_kind: StrictStr
    vde_id: StrictInt | None = None
    fuelcons_id: StrictInt | None = None
    label: StrictStr
    cycle_name: StrictStr
    cycle_source: StrictStr | None = None
    cycle_version: StrictStr | None = None
    test_mass_kg: PositiveFiniteFloat
    roadload_total: RoadloadCoefficientsSchema
    roadload_net: RoadloadCoefficientsSchema | None = None
    rrc_n_per_kn: FiniteFloat | None = None
    cda_m2: FiniteFloat | None = None
    ambient: AmbientStateSchema = Field(default_factory=AmbientStateSchema)
    provenance: dict[StrictStr, StrictStr] = Field(default_factory=dict)
    model_version: StrictStr | None = None


class VehicleDemandSummarySchema(StrictApiModel):
    roadload_basis: Literal["TOTAL", "NET"]
    distance_km: FiniteFloat | None = None
    roadload_energy_MJ: FiniteFloat | None = None
    known_rolling_energy_MJ: FiniteFloat | None = None
    known_aero_energy_MJ: FiniteFloat | None = None
    residual_roadload_energy_MJ: FiniteFloat | None = None
    positive_inertial_work_MJ: FiniteFloat | None = None
    positive_tractive_energy_MJ: FiniteFloat | None = None
    braking_energy_required_MJ: FiniteFloat | None = None
    vde_mj_per_km: FiniteFloat | None = None
    availability: list[StrictStr] = Field(default_factory=list)
    warnings: list[StrictStr] = Field(default_factory=list)
    provenance: dict[StrictStr, StrictStr] = Field(default_factory=dict)
    cycle_name: StrictStr | None = None
    cycle_source: StrictStr | None = None
    model_version: StrictStr | None = None


class VehicleDemandCalculateResponse(StrictApiModel):
    total_summary: VehicleDemandSummarySchema
    net_summary: VehicleDemandSummarySchema | None
    metadata: dict[str, Any]


class HealthResponse(StrictApiModel):
    status: Literal["ok"]


class MetadataResponse(StrictApiModel):
    api_version: StrictStr
    application_version: StrictStr
    vehicle_demand_contract_version: StrictStr
    vehicle_demand_engine_version: StrictStr


class CycleCatalogResponse(StrictApiModel):
    cycles: list[StrictStr]


class ErrorDetail(StrictApiModel):
    field: StrictStr | None = None
    issue: StrictStr


class ErrorBody(StrictApiModel):
    code: StrictStr
    message: StrictStr
    details: list[ErrorDetail] = Field(default_factory=list)


class ErrorResponse(StrictApiModel):
    error: ErrorBody


__all__ = [
    "CycleCatalogResponse",
    "ErrorResponse",
    "HealthResponse",
    "MetadataResponse",
    "VehicleDemandCalculateRequest",
    "VehicleDemandCalculateResponse",
]
