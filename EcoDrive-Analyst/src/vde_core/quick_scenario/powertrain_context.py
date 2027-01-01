"""Quick Scenario context only; no engineering equations or repository access."""

from dataclasses import dataclass
from typing import Any, Mapping

from src.vde_core.fuel_energy import LHV_MJ_PER_L

ARCHITECTURES = {"ICE", "MHEV", "HEV", "PHEV", "BEV"}


@dataclass(frozen=True)
class PowertrainContextAssumption:
    electrification: str
    fuel_type: str
    reason: str

    def __post_init__(self) -> None:
        if self.electrification not in ARCHITECTURES:
            raise ValueError("Unsupported assumed electrification.")
        if self.fuel_type not in ({"Electricity"} if self.electrification == "BEV" else LHV_MJ_PER_L):
            raise ValueError("Assumed fuel must match the assumed powertrain architecture.")
        if not self.reason.strip():
            raise ValueError("An explicit powertrain assumption requires a reason.")


@dataclass(frozen=True)
class QuickPowertrainContext:
    status: str
    electrification: str | None = None
    fuel_type: str | None = None
    provenance: str = "unavailable"
    warnings: tuple[str, ...] = ()

    @property
    def is_available(self) -> bool:
        return self.status == "available"


def resolve_quick_powertrain_context(
    source_fuelcons_row: Mapping[str, Any] | None,
    source_vde_row: Mapping[str, Any] | None = None,
    assumption: PowertrainContextAssumption | None = None,
) -> QuickPowertrainContext:
    from src.vde_core.pwt_fuel_energy_service import resolve_reference_fuel_type

    # Preserve the established FuelCons contract, including its legacy defaults.
    if source_fuelcons_row is not None:
        row = dict(source_fuelcons_row)
        return QuickPowertrainContext(
            "available",
            str(row.get("electrification") or "ICE").upper(),
            resolve_reference_fuel_type(row) or "Gasoline",
            "fuelcons_legacy",
        )

    row = dict(source_vde_row or {})
    explicit = str(row.get("electrification") or "").strip().upper()
    engine = str(row.get("engine_type") or "").strip().upper()
    fuel_names = {name.upper(): name for name in LHV_MJ_PER_L}
    engine_fuel = fuel_names.get(engine) if engine != "OTHER" else None
    raw_fuel = row.get("fuel_type") or resolve_reference_fuel_type(row) or engine_fuel
    fuel = fuel_names.get(str(raw_fuel or "").strip().upper())
    architecture = (
        explicit
        if explicit in ARCHITECTURES
        else (engine if engine in ARCHITECTURES else ("ICE" if engine_fuel else None))
    )
    ambiguous = bool(explicit and explicit not in ARCHITECTURES)
    conflict = bool(raw_fuel and fuel is None and architecture != "BEV")
    conflict |= bool(engine_fuel and fuel and engine_fuel != fuel)
    if explicit in ARCHITECTURES and engine in ARCHITECTURES:
        conflict |= explicit != engine and ("BEV" in (explicit, engine) or engine != "ICE")
    if architecture == "BEV" and raw_fuel and str(raw_fuel).strip().upper() not in {"ELECTRICITY", "ELECTRIC"}:
        conflict = True

    if assumption is not None:
        # Assumptions fill missing/ambiguous metadata; they cannot relabel an
        # explicitly identified architecture or fuel as something else.
        if (architecture and architecture != assumption.electrification) or (fuel and fuel != assumption.fuel_type):
            conflict = True
        if not conflict:
            return QuickPowertrainContext(
                "available",
                assumption.electrification,
                assumption.fuel_type,
                "explicit_assumption",
                (f"Powertrain context assumed: {assumption.reason}",),
            )
    if not conflict and not ambiguous and architecture and (fuel or architecture == "BEV"):
        return QuickPowertrainContext(
            "available", architecture, "Electricity" if architecture == "BEV" else fuel, "vde_metadata"
        )
    return QuickPowertrainContext(
        "unavailable",
        warnings=(
            "VDE-only powertrain context is missing, ambiguous or conflicting; provide consistent metadata or an explicit powertrain context assumption.",
        ),
    )
