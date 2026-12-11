from __future__ import annotations

import argparse
from importlib import metadata, util
import json
import math
from pathlib import Path
import site
import sys
from typing import Any


EXPECTED_CYCLES = {"FTP75", "FTP75_HWFET", "FTP_75_3BAGs", "HWFET", "WLTP_Class3ab"}


def _assert_close(actual: float | None, expected: float) -> None:
    if actual is None or not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12):
        raise AssertionError(f"Expected {expected!r}; found {actual!r}.")


def _installed_origin() -> str:
    import src.vde_core as core

    origin = Path(core.__file__).resolve()
    site_roots = [Path(path).resolve() for path in site.getsitepackages()]
    if not any(origin.is_relative_to(root) for root in site_roots):
        raise AssertionError(f"src.vde_core did not load from site-packages: {origin}")
    return "site-packages/src/vde_core"


def validate_base() -> dict[str, Any]:
    from src.vde_core.cycles import list_cycle_names, load_cycle_csv
    from src.vde_core.qa_mock_data import build_vde_seed_rows
    from src.vde_core.vehicle_demand import calculate_vehicle_demand
    from src.vde_core.vehicle_demand.adapters import build_vehicle_demand_request, resolve_vehicle_demand_cycle

    origin = _installed_origin()
    cycles = set(list_cycle_names())
    if cycles != EXPECTED_CYCLES:
        raise AssertionError(f"Unexpected cycle resources: {sorted(cycles)}")
    if len(load_cycle_csv("FTP75_HWFET")) != 2139:
        raise AssertionError("FTP75_HWFET packaged resource length changed.")
    row = next(row for row in build_vde_seed_rows() if row["source_record_id"] == "VDE-QA-001")
    request = build_vehicle_demand_request(row)
    cycle = resolve_vehicle_demand_cycle(request)
    result = calculate_vehicle_demand(request, cycle)
    total = result.total_summary
    net = result.net_summary
    if net is None:
        raise AssertionError("Canonical VDE-QA-001 NET result is unavailable.")
    _assert_close(total.distance_km, 28.497)
    _assert_close(total.vde_mj_per_km, 0.29647580978462595)
    _assert_close(net.vde_mj_per_km, 0.2865426973814091)
    _assert_close(total.positive_tractive_energy_MJ, 8.448671151432485)
    absent_optional = [name for name in ("streamlit", "plotly", "joblib", "sklearn", "xgboost") if util.find_spec(name)]
    if absent_optional:
        raise AssertionError(f"Base environment unexpectedly contains optional dependencies: {absent_optional}")
    return {
        "status": "PASS",
        "mode": "base",
        "distribution_version": metadata.version("ecodrive-analyst"),
        "module_origin": origin,
        "cycle_resources": sorted(cycles),
        "vehicle_demand_reference": {
            "distance_km": total.distance_km,
            "total_vde_mj_per_km": total.vde_mj_per_km,
            "net_vde_mj_per_km": net.vde_mj_per_km,
            "positive_tractive_energy_mj": total.positive_tractive_energy_MJ,
        },
        "optional_ui_ml_dependencies": "ABSENT",
    }


def validate_ml(artifact_root: Path) -> dict[str, Any]:
    from src.vde_core.ml_artifact_integrity import load_verified_ml_artifact

    origin = _installed_origin()
    loaded, verification = load_verified_ml_artifact(root=artifact_root)
    feature_row = {
        "category": "Compact",
        "make": "Synthetic",
        "year": 2024,
        "engine_size_l": 2.0,
        "transmission_type": "Automatic",
        "drive_type": "FWD",
        "electrification": "ICE",
        "gear_count": 8,
        "final_drive_ratio": 3.5,
        "coast_A_N": 120.0,
        "coast_B_N_per_kph": 0.8,
        "coast_C_N_per_kph2": 0.025,
        "vde_net_mj_per_km": 0.5,
        "vde_urb_mj_per_km": 0.6,
        "vde_hw_mj_per_km": 0.4,
    }
    prediction = loaded["predictor"](
        {"powertrain_features": {"fuel_type": "Gasoline", "gCO2_per_L": 2310.0}}, feature_row, {}
    )
    expected = {
        "fuel_l_100km": 6.212344646453857,
        "fuel_l_per_100km_urb": 7.804624557495117,
        "fuel_l_per_100km_hw": 4.317347526550293,
        "gco2_km": 143.50516133308412,
    }
    for key, value in expected.items():
        _assert_close(prediction[key], value)
    return {
        "status": "PASS",
        "mode": "ml",
        "distribution_version": metadata.version("ecodrive-analyst"),
        "module_origin": origin,
        "artifact_location": "external-root/models/powertrain_scenario_ml.joblib",
        "artifact_verification": {
            "status": verification["status"],
            "sha256": verification["sha256"],
            "size_bytes": verification["size_bytes"],
        },
        "reference_inference": {key: prediction[key] for key in expected},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate an installed EcoDrive wheel outside its source tree.")
    parser.add_argument("--mode", choices=("base", "ml"), required=True)
    parser.add_argument("--artifact-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if Path.cwd().resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        raise SystemExit("Run this validation from a working directory outside the source repository.")
    if args.mode == "ml" and args.artifact_root is None:
        raise SystemExit("--artifact-root is required for ML mode.")
    result = validate_base() if args.mode == "base" else validate_ml(args.artifact_root)
    result["python"] = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
