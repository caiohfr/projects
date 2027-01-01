from __future__ import annotations

import re
from typing import Annotated, Any, Literal, Union

from pydantic import Field, StrictBool, StrictInt, StrictStr, model_validator

from src.vde_core.system_scenario.contracts import SYSTEM_SCENARIO_CONTRACT_VERSION

from .schemas import FiniteFloat, StrictApiModel, VehicleDemandSummarySchema


PositiveFiniteFloat = Annotated[float, Field(strict=True, allow_inf_nan=False, gt=0)]
NonNegativeFiniteFloat = Annotated[float, Field(strict=True, allow_inf_nan=False, ge=0)]


class ScalarChangeSchema(StrictApiModel):
    mode: Literal["ABSOLUTE", "DELTA", "PERCENT"]
    value: FiniteFloat


class QuickMassChangeSchema(StrictApiModel):
    curb_change: ScalarChangeSchema | None = None
    twc_shift_steps: FiniteFloat | None = None
    twc_shift_side: StrictStr | None = None
    twc_curb_position: StrictStr | None = None
    wltp_line_type: StrictStr | None = None

    @model_validator(mode="after")
    def validate_shape(self) -> "QuickMassChangeSchema":
        if (self.curb_change is None) == (self.twc_shift_steps is None):
            raise ValueError("Exactly one of curb_change or twc_shift_steps is required.")
        return self


class QuickTirePressureDeltaSchema(StrictApiModel):
    front_delta_psi: FiniteFloat
    rear_delta_psi: FiniteFloat | None = None
    reference_pressure_psi: PositiveFiniteFloat | None = None
    reference_pressure_provenance: Literal["SOURCE", "USER_PROVIDED"] | None = None


class QuickCurrentTireChangeSchema(StrictApiModel):
    source: Literal["CURRENT"] = "CURRENT"
    transform_mode: Literal["NONE", "TARGET_RRC", "RRC_DELTA", "IMPROVEMENT_PCT", "PRESSURE_DELTA"]
    target_rrc_n_per_kn: PositiveFiniteFloat | None = None
    rrc_delta_n_per_kn: FiniteFloat | None = None
    improvement_pct: FiniteFloat | None = None
    pressure_delta: QuickTirePressureDeltaSchema | None = None

    @model_validator(mode="after")
    def validate_transform(self) -> "QuickCurrentTireChangeSchema":
        required = {
            "TARGET_RRC": self.target_rrc_n_per_kn,
            "RRC_DELTA": self.rrc_delta_n_per_kn,
            "IMPROVEMENT_PCT": self.improvement_pct,
            "PRESSURE_DELTA": self.pressure_delta,
        }
        if self.transform_mode in required and required[self.transform_mode] is None:
            raise ValueError(f"{self.transform_mode} requires its matching value.")
        supplied = sum(value is not None for value in required.values())
        if self.transform_mode == "NONE" and supplied:
            raise ValueError("NONE does not accept a tire transformation value.")
        if self.transform_mode != "NONE" and supplied != 1:
            raise ValueError("Exactly one tire transformation value is permitted.")
        return self


class QuickVehicleOverridesSchema(StrictApiModel):
    mass_change: QuickMassChangeSchema | None = None
    cda_change: ScalarChangeSchema | None = None
    aero_reference_cda_m2: PositiveFiniteFloat | None = None
    aero_reference_cda_provenance: Literal["SOURCE", "USER_PROVIDED"] | None = None
    tire_change: QuickCurrentTireChangeSchema | None = None


class RepositoryQuickTireChangeSchema(StrictApiModel):
    source: Literal["CURRENT", "TIRE_DB"] = "CURRENT"
    tire_db_id: Annotated[StrictInt, Field(gt=0)] | None = None
    transform_mode: Literal["NONE", "TARGET_RRC", "RRC_DELTA", "IMPROVEMENT_PCT", "PRESSURE_DELTA"]
    target_rrc_n_per_kn: PositiveFiniteFloat | None = None
    rrc_delta_n_per_kn: FiniteFloat | None = None
    improvement_pct: FiniteFloat | None = None
    pressure_delta: QuickTirePressureDeltaSchema | None = None

    @model_validator(mode="after")
    def validate_transform(self) -> "RepositoryQuickTireChangeSchema":
        if self.source == "TIRE_DB" and self.tire_db_id is None:
            raise ValueError("TIRE_DB requires tire_db_id.")
        if self.source == "CURRENT" and self.tire_db_id is not None:
            raise ValueError("tire_db_id is valid only for TIRE_DB.")
        if self.source == "TIRE_DB" and self.transform_mode in {"TARGET_RRC", "RRC_DELTA"}:
            raise ValueError(f"{self.transform_mode} is not supported with TIRE_DB.")
        required = {
            "TARGET_RRC": self.target_rrc_n_per_kn,
            "RRC_DELTA": self.rrc_delta_n_per_kn,
            "IMPROVEMENT_PCT": self.improvement_pct,
            "PRESSURE_DELTA": self.pressure_delta,
        }
        if self.transform_mode in required and required[self.transform_mode] is None:
            raise ValueError(f"{self.transform_mode} requires its matching value.")
        supplied = sum(value is not None for value in required.values())
        if self.transform_mode == "NONE" and supplied:
            raise ValueError("NONE does not accept a tire transformation value.")
        if self.transform_mode != "NONE" and supplied != 1:
            raise ValueError("Exactly one tire transformation value is permitted.")
        return self


class RepositoryQuickVehicleOverridesSchema(StrictApiModel):
    mass_change: QuickMassChangeSchema | None = None
    cda_change: ScalarChangeSchema | None = None
    aero_reference_cda_m2: PositiveFiniteFloat | None = None
    aero_reference_cda_provenance: Literal["SOURCE", "USER_PROVIDED"] | None = None
    tire_change: RepositoryQuickTireChangeSchema | None = None


class QuickVdeContextSchema(StrictApiModel):
    id: Annotated[StrictInt, Field(gt=0)] | None = None
    legislation: StrictStr
    category: StrictStr | None = None
    wltp_category: StrictStr | None = None
    electrification: StrictStr | None = None
    transmission_type: StrictStr | None = None
    mass_kg: PositiveFiniteFloat
    test_mass_kg: PositiveFiniteFloat | None = None
    test_mass_basis: StrictStr | None = None
    inertia_class: PositiveFiniteFloat | None = None
    payload_kg: NonNegativeFiniteFloat | None = None
    options_kg: NonNegativeFiniteFloat | None = None
    coast_A_N: FiniteFloat
    coast_B_N_per_kph: FiniteFloat
    coast_C_N_per_kph2: FiniteFloat
    trans_A_coef_N: FiniteFloat | None = None
    trans_B_coef_Npkph: FiniteFloat | None = None
    trans_C_coef_Npkph2: FiniteFloat | None = None
    rrc_N_per_kN: PositiveFiniteFloat | None = None
    cda_m2: PositiveFiniteFloat | None = None
    front_pressure_psi: PositiveFiniteFloat | None = None
    rear_pressure_psi: PositiveFiniteFloat | None = None


class QuickScenarioCalculateRequest(StrictApiModel):
    source_identity: StrictStr
    slot: Annotated[StrictInt, Field(ge=1, le=3)] = 1
    label: StrictStr | None = None
    source_vde: QuickVdeContextSchema
    overrides: QuickVehicleOverridesSchema

    @model_validator(mode="after")
    def validate_identity(self) -> "QuickScenarioCalculateRequest":
        match = re.fullmatch(r"vde:([1-9][0-9]*)", self.source_identity)
        if match is None:
            raise ValueError("source_identity must use the explicit vde:<id> namespace.")
        identity_id = int(match.group(1))
        if self.source_vde.id is not None and self.source_vde.id != identity_id:
            raise ValueError("source_vde.id must match the ID encoded in source_identity.")
        return self


class QuickScenarioReadinessSchema(StrictApiModel):
    mass: StrictStr
    aero: StrictStr
    tire: StrictStr
    all_ready: StrictBool


class QuickScenarioCalculateResponse(StrictApiModel):
    quick_scenario_identity: StrictStr
    readiness: QuickScenarioReadinessSchema
    issues: list[StrictStr]
    resolved: dict[str, Any]
    abc_total: dict[str, Any] | None
    abc_net: dict[str, Any] | None
    vde_total_mj_per_km: FiniteFloat | None
    vde_net_mj_per_km: FiniteFloat | None
    vehicle_demand_request: dict[str, Any] | None
    vehicle_demand_result: dict[str, Any] | None


class PowertrainContextAssumptionSchema(StrictApiModel):
    electrification: Literal["ICE", "MHEV", "HEV", "PHEV", "BEV"]
    fuel_type: Literal["Gasoline", "Diesel", "E10", "E22", "E100", "Other", "Electricity"]
    reason: StrictStr = Field(min_length=1)

    @model_validator(mode="after")
    def validate_assumption(self) -> "PowertrainContextAssumptionSchema":
        from src.vde_core.quick_scenario.powertrain_context import PowertrainContextAssumption

        PowertrainContextAssumption(**self.model_dump())
        return self


class RepositoryQuickEfficiencyInputsSchema(StrictApiModel):
    powertrain_context_assumption: PowertrainContextAssumptionSchema | None = None
    benchmark_source_identity: StrictStr | None = None
    request_ml_recommendation: StrictBool = False
    technology_deltas: list["TechnologyDeltaSchema"] = Field(default_factory=list, max_length=3)

    @model_validator(mode="after")
    def validate_benchmark_identity(self) -> "RepositoryQuickEfficiencyInputsSchema":
        if (
            self.benchmark_source_identity is not None
            and re.fullmatch(r"fc:([1-9][0-9]*)", self.benchmark_source_identity) is None
        ):
            raise ValueError("benchmark_source_identity must use the explicit fc:<id> namespace.")
        return self


class RepositoryQuickScenarioRequest(StrictApiModel):
    source_identity: StrictStr
    slot: Annotated[StrictInt, Field(ge=1, le=3)] = 1
    label: StrictStr | None = None
    overrides: RepositoryQuickVehicleOverridesSchema = Field(default_factory=RepositoryQuickVehicleOverridesSchema)
    efficiency_inputs: RepositoryQuickEfficiencyInputsSchema = Field(
        default_factory=RepositoryQuickEfficiencyInputsSchema
    )
    final_pse_percent: FiniteFloat | None = None
    pse_provenance: (
        Literal[
            "INHERITED_CURRENT",
            "USER_PROVIDED",
            "BENCHMARK_ACCEPTED",
            "ML_RECOMMENDATION_ACCEPTED",
            "TECH_DELTA_ACCEPTED",
        ]
        | None
    ) = None
    energy_basis: Literal["TOTAL", "NET"] = "TOTAL"

    @model_validator(mode="after")
    def validate_contract(self) -> "RepositoryQuickScenarioRequest":
        if re.fullmatch(r"(?:vde|fc):([1-9][0-9]*)", self.source_identity) is None:
            raise ValueError("source_identity must use the explicit vde:<id> or fc:<id> namespace.")
        if (self.final_pse_percent is None) != (self.pse_provenance is None):
            raise ValueError("final_pse_percent and pse_provenance must both be supplied or both omitted.")
        return self


class RepositoryQuickScenarioResponse(StrictApiModel):
    source_identity: StrictStr
    source_vde_identity: StrictStr
    source_fuelcons_status: Literal["available", "not_applicable"]
    vehicle: QuickScenarioCalculateResponse
    efficiency: dict[str, Any]


class PowertrainVehicleFeaturesSchema(StrictApiModel):
    electrification: Literal["ICE", "MHEV", "HEV", "PHEV", "BEV"] = "ICE"
    vde_total_mj_per_km: NonNegativeFiniteFloat | None = None
    vde_net_mj_per_km: NonNegativeFiniteFloat | None = None
    phase_outputs: dict[StrictStr, FiniteFloat] = Field(default_factory=dict)
    category: StrictStr | None = None
    legislation: StrictStr | None = None
    mass_kg: PositiveFiniteFloat | None = None
    engine_max_power_kw: PositiveFiniteFloat | None = None
    engine_size_l: PositiveFiniteFloat | None = None
    year: StrictInt | None = None
    fuel_type: StrictStr | None = None
    transmission_type: StrictStr | None = None
    drive_type: StrictStr | None = None
    make: StrictStr | None = None
    model: StrictStr | None = None
    coast_A_N: FiniteFloat | None = None
    coast_B_N_per_kph: FiniteFloat | None = None
    coast_C_N_per_kph2: FiniteFloat | None = None


class PowertrainFeaturesSchema(StrictApiModel):
    fuel_type: StrictStr | None = None
    eta_pt_est: PositiveFiniteFloat | None = None
    bev_eff_drive: PositiveFiniteFloat | None = None
    LHV_MJ_per_L: PositiveFiniteFloat | None = None
    gCO2_per_L: NonNegativeFiniteFloat | None = None
    utility_factor: Annotated[float, Field(strict=True, allow_inf_nan=False, ge=0, le=1)] | None = None
    grid_gco2_per_kwh: NonNegativeFiniteFloat | None = None


class ManualImportedInputsSchema(StrictApiModel):
    source: StrictStr
    fuel_l_100km: NonNegativeFiniteFloat | None = None
    energy_Wh_km: NonNegativeFiniteFloat | None = None
    gco2_km: NonNegativeFiniteFloat | None = None
    vde_mj_per_km: NonNegativeFiniteFloat | None = None
    phase_vde_mj_per_km: NonNegativeFiniteFloat | None = None


class PowertrainEstimateRequest(StrictApiModel):
    vde_id: StrictInt | None = None
    energy_basis: Literal["VDE_TOTAL", "VDE_NET", "CYCLE_PHASE_VDE", "IMPORTED_MEASURED_ENERGY", "MANUAL_VALUE"] = (
        "VDE_TOTAL"
    )
    cycle: StrictStr | None = None
    vehicle_features: PowertrainVehicleFeaturesSchema
    powertrain_features: PowertrainFeaturesSchema = Field(default_factory=PowertrainFeaturesSchema)
    method: Literal["manual_imported", "physics_simple", "ml_prediction"] = "physics_simple"
    manual_inputs: ManualImportedInputsSchema | None = None

    @model_validator(mode="after")
    def validate_method(self) -> "PowertrainEstimateRequest":
        manual_energy_bases = {"CYCLE_PHASE_VDE", "IMPORTED_MEASURED_ENERGY", "MANUAL_VALUE"}
        if self.method == "physics_simple":
            if self.energy_basis in manual_energy_bases and self.manual_inputs is None:
                raise ValueError(f"physics_simple with {self.energy_basis} requires manual_inputs.")
            if self.energy_basis not in manual_energy_bases and self.manual_inputs is not None:
                raise ValueError(f"physics_simple with {self.energy_basis} does not accept manual_inputs.")
            if self.manual_inputs is not None:
                if self.energy_basis == "CYCLE_PHASE_VDE" and self.manual_inputs.phase_vde_mj_per_km is None:
                    raise ValueError("CYCLE_PHASE_VDE requires manual_inputs.phase_vde_mj_per_km.")
                if self.energy_basis in {"IMPORTED_MEASURED_ENERGY", "MANUAL_VALUE"}:
                    if self.manual_inputs.vde_mj_per_km is None:
                        raise ValueError(f"{self.energy_basis} requires manual_inputs.vde_mj_per_km.")
        elif self.method == "manual_imported":
            if self.energy_basis not in {"IMPORTED_MEASURED_ENERGY", "MANUAL_VALUE"}:
                raise ValueError("manual_imported supports only IMPORTED_MEASURED_ENERGY or MANUAL_VALUE.")
            if self.manual_inputs is None:
                raise ValueError("manual_imported requires manual_inputs with explicit source provenance.")
        elif self.manual_inputs is not None:
            raise ValueError("ml_prediction does not accept manual_inputs.")
        return self


class PowertrainEstimateResponse(StrictApiModel):
    method: StrictStr
    energy_basis_used: StrictStr
    fuel_l_100km: FiniteFloat | None
    energy_Wh_km: FiniteFloat | None
    gco2_km: FiniteFloat | None
    confidence: StrictStr | None
    warnings: list[StrictStr]
    assumptions: dict[str, Any]
    phase_outputs: dict[str, Any]
    capability_status: Literal["executed", "unavailable"]


class TechnologyDeltaSchema(StrictApiModel):
    name: StrictStr
    effect_basis: StrictStr
    effect_value: FiniteFloat
    affected_subsystem: StrictStr = "whole powertrain"
    source_type: StrictStr = "manual"
    maturity_level: StrictStr = "engineering_assumption"
    confidence: StrictStr = "unknown"
    notes: StrictStr = ""
    enabled: StrictBool = True


class ArchitectureConfigurationSchema(StrictApiModel):
    architecture_class: Literal["ICE", "MHEV", "HEV", "PHEV", "BEV"] | None = None
    topology_notes: StrictStr | None = None


class EngineConfigurationSchema(StrictApiModel):
    fuel_type: StrictStr | None = None
    engine_family_id: StrictStr | None = None
    displacement_l: PositiveFiniteFloat | None = None
    rated_power_kw: PositiveFiniteFloat | None = None
    rated_torque_nm: PositiveFiniteFloat | None = None
    technology_descriptors: list[StrictStr] = Field(default_factory=list)


class TransmissionConfigurationSchema(StrictApiModel):
    transmission_type: StrictStr | None = None
    transmission_model_id: StrictStr | None = None
    gear_count: Annotated[StrictInt, Field(gt=0)] | None = None
    final_drive_ratio: PositiveFiniteFloat | None = None


class ElectricDriveConfigurationSchema(StrictApiModel):
    motor_role: StrictStr | None = None
    motor_count: Annotated[StrictInt, Field(gt=0)] | None = None
    motor_position: StrictStr | None = None
    rated_power_kw: PositiveFiniteFloat | None = None
    peak_power_kw: PositiveFiniteFloat | None = None
    rated_torque_nm: PositiveFiniteFloat | None = None
    peak_torque_nm: PositiveFiniteFloat | None = None
    nominal_voltage_v: PositiveFiniteFloat | None = None
    motor_identifier: StrictStr | None = None
    inverter_identifier: StrictStr | None = None


class EnergyStorageConfigurationSchema(StrictApiModel):
    gross_capacity_kwh: PositiveFiniteFloat | None = None
    usable_capacity_kwh: PositiveFiniteFloat | None = None
    nominal_voltage_v: PositiveFiniteFloat | None = None
    charge_power_limit_kw: PositiveFiniteFloat | None = None
    discharge_power_limit_kw: PositiveFiniteFloat | None = None
    regen_power_limit_kw: PositiveFiniteFloat | None = None
    soc_window_low_pct: Annotated[float, Field(strict=True, allow_inf_nan=False, ge=0, le=100)] | None = None
    soc_window_high_pct: Annotated[float, Field(strict=True, allow_inf_nan=False, ge=0, le=100)] | None = None


class ControlsConfigurationSchema(StrictApiModel):
    hybrid_operating_strategy: StrictStr | None = None
    utility_factor_pct: Annotated[float, Field(strict=True, allow_inf_nan=False, ge=0, le=100)] | None = None
    regen_metadata: StrictStr | None = None
    start_stop_enabled: StrictBool | None = None
    calibration_notes: StrictStr | None = None


class AuxThermalConfigurationSchema(StrictApiModel):
    ambient_temp_c: FiniteFloat | None = None
    ac_on: StrictBool | None = None
    notes: StrictStr | None = None


class SystemDomainBase(StrictApiModel):
    proposal_id: StrictStr | None = None
    requested_changes: dict[StrictStr, Any] = Field(default_factory=dict)
    l0_effective_assumption: dict[StrictStr, FiniteFloat] = Field(default_factory=dict)
    technology_deltas: list[TechnologyDeltaSchema] = Field(default_factory=list, max_length=3)

    @model_validator(mode="after")
    def validate_proposal_shape(self) -> "SystemDomainBase":
        has_proposal_content = bool(self.requested_changes or self.l0_effective_assumption or self.technology_deltas)
        if has_proposal_content and not str(self.proposal_id or "").strip():
            raise ValueError("proposal_id is required when a domain contains proposal changes or effects.")
        return self


class ArchitectureDomainSchema(SystemDomainBase):
    domain: Literal["ARCHITECTURE"]
    configuration: ArchitectureConfigurationSchema


class EngineDomainSchema(SystemDomainBase):
    domain: Literal["ENGINE_FUEL_CONVERTER"]
    configuration: EngineConfigurationSchema = Field(default_factory=EngineConfigurationSchema)


class TransmissionDomainSchema(SystemDomainBase):
    domain: Literal["TRANSMISSION_DRIVELINE"]
    configuration: TransmissionConfigurationSchema = Field(default_factory=TransmissionConfigurationSchema)


class ElectricDriveDomainSchema(SystemDomainBase):
    domain: Literal["ELECTRIC_DRIVE"]
    configuration: ElectricDriveConfigurationSchema = Field(default_factory=ElectricDriveConfigurationSchema)


class EnergyStorageDomainSchema(SystemDomainBase):
    domain: Literal["ENERGY_STORAGE"]
    configuration: EnergyStorageConfigurationSchema = Field(default_factory=EnergyStorageConfigurationSchema)


class ControlsDomainSchema(SystemDomainBase):
    domain: Literal["ENERGY_MANAGEMENT_CONTROLS"]
    configuration: ControlsConfigurationSchema = Field(default_factory=ControlsConfigurationSchema)


class AuxThermalDomainSchema(SystemDomainBase):
    domain: Literal["AUX_THERMAL"]
    configuration: AuxThermalConfigurationSchema = Field(default_factory=AuxThermalConfigurationSchema)


SystemDomainSchema = Annotated[
    Union[
        ArchitectureDomainSchema,
        EngineDomainSchema,
        TransmissionDomainSchema,
        ElectricDriveDomainSchema,
        EnergyStorageDomainSchema,
        ControlsDomainSchema,
        AuxThermalDomainSchema,
    ],
    Field(discriminator="domain"),
]


class SystemVehicleDemandSchema(StrictApiModel):
    source_identity: StrictStr
    total_summary: VehicleDemandSummarySchema
    net_summary: VehicleDemandSummarySchema | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_bases(self) -> "SystemVehicleDemandSchema":
        if self.total_summary.roadload_basis != "TOTAL":
            raise ValueError("total_summary must use TOTAL roadload basis.")
        if self.net_summary is not None and self.net_summary.roadload_basis != "NET":
            raise ValueError("net_summary must use NET roadload basis.")
        return self


class SystemScenarioCalculateRequest(StrictApiModel):
    contract_version: Literal[SYSTEM_SCENARIO_CONTRACT_VERSION]
    scenario_id: StrictStr
    role: Literal["CURRENT", "PROPOSAL"] = "CURRENT"
    proposal_index: Annotated[StrictInt, Field(ge=1, le=3)] | None = None
    label: StrictStr | None = None
    vehicle_demand: SystemVehicleDemandSchema
    domains: list[SystemDomainSchema] = Field(min_length=1, max_length=7)
    powertrain: PowertrainEstimateRequest

    @model_validator(mode="after")
    def validate_identity_and_method(self) -> "SystemScenarioCalculateRequest":
        if (self.role == "CURRENT") != (self.proposal_index is None):
            raise ValueError("CURRENT forbids proposal_index; PROPOSAL requires it.")
        if self.powertrain.method != "physics_simple":
            raise ValueError("System Scenario L0 accepts only canonical physics_simple powertrain execution.")
        if self.powertrain.energy_basis not in {"VDE_TOTAL", "VDE_NET"}:
            raise ValueError("System Scenario L0 supports only VDE_TOTAL or VDE_NET energy basis.")
        names = [domain.domain for domain in self.domains]
        if len(names) != len(set(names)):
            raise ValueError("Each System Scenario domain may appear at most once.")
        return self


class SystemScenarioCalculateResponse(StrictApiModel):
    contract_version: StrictStr
    identity: dict[str, Any]
    resolved_scenario: dict[str, Any]
    readiness: StrictStr
    architecture_class: StrictStr | None
    solver_identity: StrictStr | None
    model_identity: StrictStr | None
    selected_vehicle_demand_identity: StrictStr | None
    fidelity_manifest: dict[str, Any] | None
    effective_assumptions: dict[str, Any]
    fuel_estimate_result: dict[str, Any] | None
    technology_delta_result: dict[str, Any] | None
    provenance: dict[str, Any]
    warnings: list[StrictStr]


__all__ = [
    "PowertrainEstimateRequest",
    "PowertrainEstimateResponse",
    "QuickScenarioCalculateRequest",
    "QuickScenarioCalculateResponse",
    "RepositoryQuickScenarioRequest",
    "RepositoryQuickScenarioResponse",
    "SystemScenarioCalculateRequest",
    "SystemScenarioCalculateResponse",
]
