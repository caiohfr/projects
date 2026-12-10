from __future__ import annotations

from importlib import resources
from pathlib import Path

import numpy as np
import pandas as pd


_SOURCE_CYCLE_DIR = Path(__file__).resolve().parents[2] / "data" / "cycles"
_PACKAGED_CYCLE_DIR = ("resources", "cycles")


def default_cycle_for_legislation(leg: str) -> str:
    leg = (leg or "").upper()
    mapping = {
        "EPA": "FTP75_HWFET",
        "WLTP": "WLTP_Class3ab",
    }
    return mapping.get(leg)


def use_standard_cycle(leg):
    fname = default_cycle_for_legislation(leg)
    if not fname:
        return None
    try:
        return load_cycle_csv(fname)
    except Exception:
        return None


def cycle_summary(df_cycle: pd.DataFrame):
    if df_cycle is None or df_cycle.empty:
        return "No cycle loaded.", ""

    t = df_cycle.iloc[:, 0].astype(float)
    v = df_cycle.iloc[:, 1].astype(float)
    dur = t.iloc[-1] - t.iloc[0]
    dist = np.trapezoid(v, t)
    dist_km = dist / 1000.0
    vavg = v.mean() * 3.6
    return f"Duration: {dur:.0f} s • Distance: {dist_km:.2f} km • v̄: {vavg:.1f} km/h", f"{dist_km:.3f}"


def load_cycle_csv(name_no_ext: str) -> pd.DataFrame:
    cycle_name = str(name_no_ext or "").strip()
    if (
        not cycle_name
        or Path(cycle_name).name != cycle_name
        or any(separator in cycle_name for separator in ("/", "\\"))
    ):
        raise ValueError("Cycle name must be a plain file stem without path separators.")

    file_name = f"{cycle_name}.csv"
    source_path = _SOURCE_CYCLE_DIR / file_name
    if source_path.is_file():
        cycle_source = source_path
        df = pd.read_csv(source_path)
    else:
        packaged_path = resources.files("src.vde_core").joinpath(*_PACKAGED_CYCLE_DIR, file_name)
        if not packaged_path.is_file():
            raise FileNotFoundError(f"Cycle CSV not found in source tree or installed package: {file_name}")
        cycle_source = packaged_path
        with packaged_path.open("rb") as stream:
            df = pd.read_csv(stream)
    if not {"t", "v"} <= set(df.columns):
        raise ValueError(f"{cycle_source} must have columns: t, v (v in m/s)")

    df = df.copy()
    df["t"] = df["t"].astype(float)
    df["v"] = df["v"].astype(float)
    if "phase" in df.columns:
        df["phase"] = df["phase"].astype(str)
    return df


def list_cycle_names() -> list[str]:
    """Return source-tree cycles when present, otherwise packaged cycles."""

    if _SOURCE_CYCLE_DIR.is_dir():
        return sorted(path.stem for path in _SOURCE_CYCLE_DIR.glob("*.csv"))
    packaged_dir = resources.files("src.vde_core").joinpath(*_PACKAGED_CYCLE_DIR)
    return sorted(item.name[:-4] for item in packaged_dir.iterdir() if item.is_file() and item.name.endswith(".csv"))


__all__ = [
    "cycle_summary",
    "default_cycle_for_legislation",
    "list_cycle_names",
    "load_cycle_csv",
    "use_standard_cycle",
]
