from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import Field, StrictBool, StrictInt, StrictStr, model_validator

from src.vde_core.vehicle_demand.load_case import LOAD_CASE_CONTRACT_VERSION, MAX_SWEEP_POINTS, RoadloadLoadCaseResult

from .schemas import (
    FiniteFloat,
    PositiveFiniteFloat,
    StrictApiModel,
    VehicleDemandCalculateRequest,
)


NonNegativeFiniteFloat = Annotated[float, Field(strict=True, allow_inf_nan=False, ge=0)]


class VehicleDemandProfileRequest(VehicleDemandCalculateRequest):
    roadload_basis: Literal["TOTAL", "NET"] = "TOTAL"


class VehicleDemandProfileResponse(StrictApiModel):
    roadload_basis: Literal["TOTAL", "NET"]
    time_s: list[FiniteFloat]
    speed_mps: list[FiniteFloat]
    accel_mps2: list[FiniteFloat]
    authoritative_roadload_force_N: list[FiniteFloat]
    inertial_force_N: list[FiniteFloat]
    tractive_force_N: list[FiniteFloat]
    authoritative_roadload_power_W: list[FiniteFloat]
    inertial_power_W: list[FiniteFloat]
    tractive_power_W: list[FiniteFloat]
    energy_mode: list[Literal["IDLE", "TRACTION", "COASTING", "BRAKING"]]
    known_rolling_force_N: list[FiniteFloat | None] | None = None
    known_aero_force_N: list[FiniteFloat | None] | None = None
    residual_roadload_force_N: list[FiniteFloat | None] | None = None


class VehicleDemandProfileEnvelope(StrictApiModel):
    profile: VehicleDemandProfileResponse


class RoadloadBaselineSchema(StrictApiModel):
    baseline_id: StrictInt | None = None
    A: FiniteFloat
    B: FiniteFloat
    C: FiniteFloat
    mass_kg: PositiveFiniteFloat
    legislation: StrictStr | None = None
    category: StrictStr | None = None
    source: StrictStr = "request"


class RoadloadOperatingSchema(StrictApiModel):
    delta_mass_kg: FiniteFloat = 0.0
    trailer: StrictBool = False
    target_legislation: StrictStr | None = None


class RoadloadComponentChangeSchema(StrictApiModel):
    mode: Literal["delta_abc", "delta_cda", "improve"] = "delta_abc"
    A: FiniteFloat = 0.0
    B: FiniteFloat = 0.0
    C: FiniteFloat = 0.0
    delta_cda_m2: FiniteFloat = 0.0
    improve_pct: FiniteFloat = 0.0


class RoadloadComponentChangesSchema(StrictApiModel):
    tire: RoadloadComponentChangeSchema | None = None
    aero: RoadloadComponentChangeSchema | None = None
    transmission: RoadloadComponentChangeSchema | None = None
    axle: RoadloadComponentChangeSchema | None = None
    brakes: RoadloadComponentChangeSchema | None = None
    hubs: RoadloadComponentChangeSchema | None = None
    parasitic: RoadloadComponentChangeSchema | None = None


class RoadloadResolutionOptionsSchema(StrictApiModel):
    allow_estimation: StrictBool = False
    use_defaults: StrictBool = True
    inherit_from_baseline: StrictBool = True


class RoadloadCalculateRequest(StrictApiModel):
    baseline: RoadloadBaselineSchema
    operating: RoadloadOperatingSchema = Field(default_factory=RoadloadOperatingSchema)
    components: RoadloadComponentChangesSchema = Field(default_factory=RoadloadComponentChangesSchema)
    options: RoadloadResolutionOptionsSchema = Field(default_factory=RoadloadResolutionOptionsSchema)


class RoadloadComponentResultSchema(StrictApiModel):
    name: StrictStr
    A: FiniteFloat
    B: FiniteFloat
    C: FiniteFloat
    source: StrictStr
    meta: dict[str, Any] = Field(default_factory=dict)


class RoadloadCalculateResponse(StrictApiModel):
    A: FiniteFloat
    B: FiniteFloat
    C: FiniteFloat
    mass_kg: PositiveFiniteFloat
    component_table: list[RoadloadComponentResultSchema]
    warnings: list[StrictStr]
    meta: dict[str, Any]


class LoadCaseBaselineContext(StrictApiModel):
    id: StrictInt | None = None
    source_record_id: StrictStr | None = None
    record_origin: StrictStr | None = None
    make: StrictStr | None = None
    model: StrictStr | None = None
    year: StrictInt | None = None
    legislation: StrictStr
    category: StrictStr | None = None
    electrification: StrictStr | None = None
    transmission_type: StrictStr | None = None
    gears: StrictInt | None = None
    mass_kg: PositiveFiniteFloat | None = None
    test_mass_kg: PositiveFiniteFloat | None = None
    test_mass_basis: StrictStr | None = None
    inertia_class: PositiveFiniteFloat | None = None
    twc_kg: PositiveFiniteFloat | None = None
    etw_kg: PositiveFiniteFloat | None = None
    gvwr_kg: PositiveFiniteFloat | None = None
    gcwr_kg: PositiveFiniteFloat | None = None
    coast_A_N: FiniteFloat
    coast_B_N_per_kph: FiniteFloat
    coast_C_N_per_kph2: FiniteFloat
    trans_A_coef_N: FiniteFloat | None = None
    trans_B_coef_Npkph: FiniteFloat | None = None
    trans_C_coef_Npkph2: FiniteFloat | None = None
    rrc_N_per_kN: FiniteFloat | None = None
    crr1_frac_at_120kph: FiniteFloat | None = None
    cda_m2: FiniteFloat | None = None
    roadload_temperature_c: FiniteFloat | None = None
    roadload_ambient_pressure_kpa: PositiveFiniteFloat | None = None
    roadload_air_density_kg_m3: PositiveFiniteFloat | None = None
    air_density_kg_m3: PositiveFiniteFloat | None = None
    front_pressure_psi: PositiveFiniteFloat | None = None
    rear_pressure_psi: PositiveFiniteFloat | None = None


class LoadCaseEnvironmentSchema(StrictApiModel):
    temperature_C: FiniteFloat | None = None
    pressure_kPa: PositiveFiniteFloat | None = None
    air_density_kg_m3: PositiveFiniteFloat | None = None
    tire_pressure_delta_kPa: FiniteFloat | None = None


class LoadCaseMassSchema(StrictApiModel):
    mode: Literal["INHERIT", "PAYLOAD_DELTA", "TARGET_PAYLOAD", "CUSTOM", "GVWR", "GCWR"] = "INHERIT"
    payload_delta_kg: FiniteFloat | None = None
    target_payload_kg: NonNegativeFiniteFloat | None = None
    custom_vehicle_mass_kg: PositiveFiniteFloat | None = None
    gvwr_kg: PositiveFiniteFloat | None = None
    gcwr_kg: PositiveFiniteFloat | None = None
    use_estimated_rrc_prior: StrictBool = True

    @model_validator(mode="after")
    def validate_mode_value(self) -> "LoadCaseMassSchema":
        required = {
            "PAYLOAD_DELTA": "payload_delta_kg",
            "TARGET_PAYLOAD": "target_payload_kg",
            "CUSTOM": "custom_vehicle_mass_kg",
            "GVWR": "gvwr_kg",
            "GCWR": "gcwr_kg",
        }
        field_name = required.get(self.mode)
        if field_name and getattr(self, field_name) is None:
            raise ValueError(f"{field_name} is required for mass mode {self.mode}.")
        return self


class LoadCaseTrailerSchema(StrictApiModel):
    enabled: StrictBool = False
    mass_kg: PositiveFiniteFloat | None = None
    A_N: FiniteFloat | None = None
    B_N_per_kph: FiniteFloat | None = None
    C_N_per_kph2: FiniteFloat | None = None

    @model_validator(mode="after")
    def validate_enabled(self) -> "LoadCaseTrailerSchema":
        if self.enabled and self.mass_kg is None:
            raise ValueError("mass_kg is required when trailer is enabled.")
        return self


class LoadCaseRouteSchema(StrictApiModel):
    grade_pct: FiniteFloat = 0.0


class FixedSpeedSchema(StrictApiModel):
    speed_kph: PositiveFiniteFloat


class SpeedSweepSchema(StrictApiModel):
    start_kph: NonNegativeFiniteFloat
    end_kph: PositiveFiniteFloat
    increment_kph: PositiveFiniteFloat
    max_points: Annotated[StrictInt, Field(ge=1, le=MAX_SWEEP_POINTS)] = MAX_SWEEP_POINTS


class LoadCaseOptions(StrictApiModel):
    contract_version: Literal[LOAD_CASE_CONTRACT_VERSION]
    analysis_mode: Literal["DRIVE_CYCLE", "FIXED_SPEED", "SPEED_SWEEP"] = "DRIVE_CYCLE"
    environment: LoadCaseEnvironmentSchema = Field(default_factory=LoadCaseEnvironmentSchema)
    mass: LoadCaseMassSchema = Field(default_factory=LoadCaseMassSchema)
    trailer: LoadCaseTrailerSchema = Field(default_factory=LoadCaseTrailerSchema)
    route: LoadCaseRouteSchema = Field(default_factory=LoadCaseRouteSchema)
    fixed_speed: FixedSpeedSchema | None = None
    speed_sweep: SpeedSweepSchema | None = None

    @model_validator(mode="after")
    def validate_mode_combination(self) -> "LoadCaseOptions":
        if self.analysis_mode == "FIXED_SPEED":
            if self.fixed_speed is None or self.speed_sweep is not None:
                raise ValueError("FIXED_SPEED requires fixed_speed and forbids speed_sweep.")
        elif self.analysis_mode == "SPEED_SWEEP":
            if self.speed_sweep is None or self.fixed_speed is not None:
                raise ValueError("SPEED_SWEEP requires speed_sweep and forbids fixed_speed.")
        elif self.fixed_speed is not None or self.speed_sweep is not None:
            raise ValueError("DRIVE_CYCLE forbids fixed_speed and speed_sweep.")
        if self.mass.mode == "GCWR" and not self.trailer.enabled:
            raise ValueError("GCWR mass mode requires an enabled trailer.")
        return self


class LoadCaseCalculateRequest(LoadCaseOptions):
    baseline: LoadCaseBaselineContext


class RepositoryLoadCaseRequest(LoadCaseOptions):
    baseline_vde_id: Annotated[StrictInt, Field(gt=0)]


class RepositoryLoadCaseResponse(StrictApiModel):
    source_identity: StrictStr
    result: RoadloadLoadCaseResult


class LoadCaseCalculateResponse(StrictApiModel):
    contract_version: Literal[LOAD_CASE_CONTRACT_VERSION]
    analysis_mode: Literal["DRIVE_CYCLE", "FIXED_SPEED", "SPEED_SWEEP"]
    baseline_request: dict[str, Any]
    scenario_request: dict[str, Any]
    mass_state: dict[str, Any]
    trailer_state: dict[str, Any]
    rolling_state: dict[str, Any]
    baseline_result: dict[str, Any] | None
    scenario_result: dict[str, Any] | None
    baseline_total_profile: dict[str, Any] | None
    scenario_total_profile: dict[str, Any] | None
    comparisons: list[dict[str, Any]]
    steady_state_points: list[dict[str, Any]]
    force_curve_points: list[dict[str, Any]]
    baseline_calculation_mass_kg: PositiveFiniteFloat
    baseline_mass_basis: StrictStr
    baseline_mass_source_field: StrictStr
    scenario_calculation_mass_kg: PositiveFiniteFloat
    scenario_mass_basis: StrictStr
    scenario_system_mass_kg: PositiveFiniteFloat
    rolling_rrc_value: FiniteFloat | None
    rolling_rrc_source: StrictStr
    rolling_rrc_rule_key: StrictStr | None
    rolling_correction_status: StrictStr
    rolling_delta_abc: dict[str, Any] | None
    grade_force_N: FiniteFloat
    condition_delta_C_N_per_kph2: FiniteFloat
    tire_delta_roadload: dict[str, Any] | None
    baseline_air_density_kg_m3: FiniteFloat | None
    scenario_air_density_kg_m3: FiniteFloat | None
    provenance: dict[str, StrictStr]
    explanatory_notes: list[StrictStr]
    warnings: list[StrictStr]


__all__ = [
    "LoadCaseCalculateRequest",
    "LoadCaseCalculateResponse",
    "RoadloadCalculateRequest",
    "RoadloadCalculateResponse",
    "VehicleDemandProfileEnvelope",
    "VehicleDemandProfileRequest",
]
