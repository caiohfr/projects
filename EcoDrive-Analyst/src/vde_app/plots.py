import pandas as pd
import plotly.express as px
import streamlit as st
from typing import Dict, Any, List
from src.vde_core.pwt_fuel_energy_service import fetch_scatter_join_rows, fetch_vde_rows_by_ids
from src.vde_app.units import UNIT_SYSTEM_METRIC, UNIT_SYSTEM_US, normalize_unit_system


KPH_PER_MPH = 1.609344
N_PER_LBF = 4.4482216152605
KW_PER_HP = 0.745699872


def _normalize_roadload_unit_system(unit_system: str | None) -> str:
    value = str(unit_system or "").strip()
    if value.upper() == "US":
        return UNIT_SYSTEM_US
    if value.upper() == "SI":
        return UNIT_SYSTEM_METRIC
    return normalize_unit_system(value or None)


def compute_roadload_curve(
    A_N: float,
    B_N_per_kph: float,
    C_N_per_kph2: float,
    *,
    unit_system: str = "US",
) -> pd.DataFrame:
    system = _normalize_roadload_unit_system(unit_system)
    if system == UNIT_SYSTEM_US:
        speed_display = list(range(0, 101, 5))
        speed_unit = "mph"
        force_unit = "lbf"
        speed_mph = pd.Series(speed_display, dtype=float)
        speed_kph = speed_mph * KPH_PER_MPH
    else:
        speed_display = list(range(0, 161, 10))
        speed_unit = "km/h"
        force_unit = "N"
        speed_kph = pd.Series(speed_display, dtype=float)
        speed_mph = speed_kph / KPH_PER_MPH

    force_N = float(A_N) + (float(B_N_per_kph) * speed_kph) + (float(C_N_per_kph2) * (speed_kph**2))
    force_lbf = force_N / N_PER_LBF
    power_kW = (force_N * (speed_kph / 3.6)) / 1000.0
    power_hp = power_kW / KW_PER_HP

    curve_df = pd.DataFrame(
        {
            "speed_kph": speed_kph.astype(float),
            "speed_mph": speed_mph.astype(float),
            "force_N": force_N.astype(float),
            "force_lbf": force_lbf.astype(float),
            "power_kW": power_kW.astype(float),
            "power_hp": power_hp.astype(float),
        }
    )
    if system == UNIT_SYSTEM_US:
        curve_df["speed_display"] = curve_df["speed_mph"]
        curve_df["force_display"] = curve_df["force_lbf"]
    else:
        curve_df["speed_display"] = curve_df["speed_kph"]
        curve_df["force_display"] = curve_df["force_N"]
    curve_df["speed_unit"] = speed_unit
    curve_df["force_unit"] = force_unit
    return curve_df


def roadload_curve_chart(curve_df: pd.DataFrame):
    if curve_df is None or curve_df.empty:
        return None
    speed_unit = str(curve_df["speed_unit"].iloc[0])
    force_unit = str(curve_df["force_unit"].iloc[0])
    fig = px.line(
        curve_df,
        x="speed_display",
        y="force_display",
        markers=True,
        labels={
            "speed_display": f"Vehicle Speed [{speed_unit}]",
            "force_display": f"Road Load Force [{force_unit}]",
        },
        title="Road Load Plot",
    )
    fig.update_layout(margin=dict(l=0, r=0, t=35, b=0), height=300)
    return fig


def roadload_curve_comparison_chart(
    curves: list[dict[str, float | str]],
    *,
    unit_system: str = "Metric",
):
    frames: list[pd.DataFrame] = []
    for curve in curves:
        label = str(curve.get("label") or "").strip()
        if not label:
            continue
        curve_df = compute_roadload_curve(
            float(curve.get("A_N") or 0.0),
            float(curve.get("B_N_per_kph") or 0.0),
            float(curve.get("C_N_per_kph2") or 0.0),
            unit_system=unit_system,
        ).copy()
        curve_df["series"] = label
        frames.append(curve_df)

    if not frames:
        return None

    chart_df = pd.concat(frames, ignore_index=True)
    speed_unit = str(chart_df["speed_unit"].iloc[0])
    force_unit = str(chart_df["force_unit"].iloc[0])
    fig = px.line(
        chart_df,
        x="speed_display",
        y="force_display",
        color="series",
        markers=True,
        labels={
            "speed_display": f"Vehicle Speed [{speed_unit}]",
            "force_display": f"Road Load Force [{force_unit}]",
            "series": "Curve",
        },
        title="Road Load Plot",
    )
    fig.update_layout(margin=dict(l=0, r=0, t=35, b=0), height=320)
    return fig


def cycle_chart(df: pd.DataFrame, *, unit_system: str = "Metric"):
    """df deve ter colunas: t (s) e v (m/s)"""
    if not {"t", "v"} <= set(df.columns):
        return None
    dfx = df.copy().dropna(subset=["t", "v"])
    dfx["v_kmh"] = 3.6 * dfx["v"]  # csv ciclos estão em km/h
    fig = px.line(
        dfx,
        x="t",
        y="v_kmh",
        labels={"t": "Time [s]", "v_kmh": "Speed [km/h]"},  # <-- labels (minúsculo)
        title="Drive cycle speed profile",
    )
    fig.update_layout(margin=dict(l=0, r=0, t=35, b=0), height=280)
    return fig


def build_scatter_data() -> pd.DataFrame:
    rows = fetch_scatter_join_rows()
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    if "transmission_type" in df.columns:
        df.rename(columns={"transmission_type": "trans_topology"}, inplace=True)
    if "category" in df.columns:
        df.rename(columns={"category": "vehicle_class"}, inplace=True)

    def _bin_power_kw(p):
        # 5 faixas: ≤120, 121–150, 151–200, 201–250, >250
        if p is None or pd.isna(p):
            return None
        p = float(p)
        if p <= 150 * 0.7457:
            return "≤150 HP"
        if p <= 300 * 0.7457:
            return "151–300 HP"
        if p <= 500 * 0.7457:
            return "301–500 HP"
        if p <= 700 * 0.7457:
            return "501–700 HP"
        return ">700 HP"

    def _bin_engine_size_l(s):
        # fallback caso não haja potência
        if s is None or pd.isna(s):
            return None
        s = float(s)
        if s <= 1.0:
            return "≤1.0L"
        if s <= 1.6:
            return "1.1–1.6L"
        if s <= 2.5:
            return "1.7–2.5L"
        if s <= 3.3:
            return "2.6–3.3L"
        return ">3.3L"

    def _map_color_group(r):
        # BEV: mantém por vehicle_class/drive_type (como antes)
        if pd.notna(r.get("energy_Wh_per_km")) and pd.isna(r.get("fuel_l_per_100km")):
            return r.get("vehicle_class") or r.get("drive_type") or "BEV"

        # ICE/MxHEV: usa potência se houver, senão engine size, senão trans_topology
        g = _bin_power_kw(r.get("engine_max_power_kw"))
        if g:
            return g
        g = _bin_engine_size_l(r.get("engine_size_l"))
        if g:
            return g
        return "Unknown"

    df["color_group"] = df.apply(_map_color_group, axis=1)
    df["is_bev"] = df["energy_Wh_per_km"].notna() & df["fuel_l_per_100km"].isna()
    df = df[df["vde_net_mj_per_km"].notna()]
    return df


def show_summary_plots(df: pd.DataFrame):
    st.subheader("Summary — Energy/Consumption vs VDE_NET")
    if df.empty:
        st.info("Sem dados para plot.")
        return
    try:
        import plotly.express as px

        is_bev = df["is_bev"].fillna(False).astype(bool)
        df_bev = df[is_bev & df["energy_Wh_per_km"].notna()]
        df_ice = df[(~is_bev) & df["fuel_l_per_100km"].notna()]
        if not df_bev.empty:
            st.markdown("**BEV: Energy [Wh/km] vs VDE_NET [MJ/km]**")
            fig1 = px.scatter(
                df_bev,
                x="vde_net_mj_per_km",
                y="energy_Wh_per_km",
                color="color_group",
                hover_data=["make", "model", "year", "vehicle_class"],
            )
            fig1.update_layout(margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig1, use_container_width=True)
        else:
            st.info("Sem dados BEV válidos.")

        if not df_ice.empty:
            st.markdown("**ICE/MxHEV: Fuel [L/100km] vs VDE_NET [MJ/km]**")
            fig2 = px.scatter(
                df_ice,
                x="vde_net_mj_per_km",
                y="fuel_l_per_100km",
                color="color_group",
                hover_data=["make", "model", "year", "engine_size_l", "trans_topology"],
            )
            fig2.update_layout(margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("Sem dados ICE/Híbridos válidos.")

    except Exception as e:
        st.warning(f"Plotly indisponível ({e}).")


def build_scatter_from_fuel(df_fuel: pd.DataFrame) -> pd.DataFrame:
    """Monta o DF do scatter a partir do df_fuel que já está filtrado, juntando colunas do VDE quando necessário."""
    if df_fuel is None or df_fuel.empty:
        return pd.DataFrame()
    # Se sua fetch_fuelcons_all já devolve make/model/year/category/vde_net_mj_per_km, ótimo.
    # Caso contrário, faça um join simples:
    need_cols = {
        "vde_net_mj_per_km",
        "engine_size_l",
        "transmission_type",
        "drive_type",
        "category",
        "make",
        "model",
        "year",
    }
    if not need_cols.issubset(df_fuel.columns):
        dv = fetch_vde_rows_by_ids(df_fuel["vde_id"].tolist())
        df = df_fuel.merge(dv, left_on="vde_id", right_on="id", how="left", suffixes=("", "_v"))
    else:
        df = df_fuel.copy()

    # mapeia coloração
    if "transmission_type" in df.columns:
        df.rename(columns={"transmission_type": "trans_topology"}, inplace=True)
    if "category" in df.columns:
        df.rename(columns={"category": "vehicle_class"}, inplace=True)

    def _map_color_group(r):
        # BEV: usa vehicle_class/drive_type
        if pd.notna(r.get("energy_Wh_per_km")) and pd.isna(r.get("fuel_l_per_100km")):
            return r.get("vehicle_class") or r.get("drive_type") or "BEV"
        # ICE/Híbridos: bins por potência hp se houver, senão engine size
        pkw = r.get("engine_max_power_kw")
        if pd.notna(pkw):
            hp = float(pkw) * 1.34102209
            if hp <= 150:
                return "≤150 HP"
            if hp <= 300:
                return "151–300 HP"
            if hp <= 500:
                return "301–500 HP"
            if hp <= 700:
                return "501–700 HP"
            return ">700 HP"
        size = r.get("engine_size_l")
        if pd.notna(size):
            s = float(size)
            if s <= 1.0:
                return "≤1.0L"
            if s <= 1.7:
                return "1.1–1.7L"
            if s <= 2.5:
                return "1.8–2.5L"
            if s <= 3.4:
                return "2.6–3.4L"
            return ">3.5L"
        return r.get("trans_topology") or "Unknown"

    df["color_group"] = df.apply(_map_color_group, axis=1)
    df["is_bev"] = df["energy_Wh_per_km"].notna() & df["fuel_l_per_100km"].isna()
    df = df[df["vde_net_mj_per_km"].notna()]
    # >>> ADD: flag do VDE atual + color group destacado
    cur_id = st.session_state.get("current_vde_id", None)
    if cur_id is not None and "vde_id" in df.columns:
        df["is_current"] = df["vde_id"].astype("Int64") == int(cur_id)
        # sobrescreve o grupo de cor para destacar no plot
        df.loc[df["is_current"].fillna(False).astype(bool), "color_group"] = "★ Current VDE"
    else:
        df["is_current"] = False
    # <<< ADD
    return df


def _add_eta_lines_bev(fig, eta_list: List[float]):
    """Wh/km = VDE_NET [MJ/km] * 277.78 / η_drive"""
    import numpy as np

    xs = np.linspace(0.2, 1.2, 40)
    for eta in eta_list:
        ys = xs * 277.7778 / max(eta, 1e-9)
        fig.add_scatter(x=xs, y=ys, mode="lines", name=f"η_drive={eta:.2f}", line=dict(width=1, dash="dot"))


def _add_eta_lines_ice(fig, eta_list: List[float], lhv_mj_per_l: float = 34.2):
    """L/100km = VDE_NET [MJ/km] / (η_pt * LHV) * 100"""
    import numpy as np

    xs = np.linspace(0.2, 1.2, 40)
    for eta in eta_list:
        ys = xs / max(eta, 1e-9) / max(lhv_mj_per_l, 1e-9) * 100.0
        fig.add_scatter(x=xs, y=ys, mode="lines", name=f"η_pt={eta:.2f}", line=dict(width=1, dash="dot"))


def _add_regression_lines(fig, model: Dict[str, Any], electrification: str, y_kind: str):
    """Desenha linha única ou duas linhas (urb/hw)."""
    import numpy as np

    xs = np.linspace(0.2, 1.2, 50)  # faixa típica de VDE_NET; ajuste se quiser

    def _line(a, b):
        return a + b * xs

    if "a" in model and "b" in model:
        ys = _line(model["a"], model["b"])
        fig.add_scatter(x=xs, y=ys, mode="lines", name="Regression", line=dict(dash="dash"))
        return

    if model.get("_is_split"):
        urb, hw, comb = model.get("urb", {}), model.get("hw", {}), model.get("combined", {})
        if urb.get("a") is not None:
            fig.add_scatter(x=xs, y=_line(urb["a"], urb["b"]), mode="lines", name="Reg. Urban", line=dict(dash="dot"))
        if hw.get("a") is not None:
            fig.add_scatter(x=xs, y=_line(hw["a"], hw["b"]), mode="lines", name="Reg. Highway", line=dict(dash="dot"))
        if comb.get("a") is not None:
            fig.add_scatter(
                x=xs, y=_line(comb["a"], comb["b"]), mode="lines", name="Reg. Combined", line=dict(dash="solid")
            )


def plot_scatter_with_overlays(
    df: pd.DataFrame,
    electrification: str,
    model: Dict[str, Any] | None,
    eta_lines: List[float] | None,
    chart_key: str | None = None,
):
    """Mostra scatter filtrado + reta(s) de regressão + linhas iso-eficiência."""
    if df.empty:
        st.info("No data for the selected filters.")
        return
    import plotly.express as px

    # separa BEV vs ICE/MxHEV
    is_bev = df.get("is_bev", False)
    if hasattr(is_bev, "fillna"):
        is_bev = is_bev.fillna(False).astype(bool)
    else:
        is_bev = pd.Series(False, index=df.index)
    df_bev = df[is_bev & df["energy_Wh_per_km"].notna()]
    df_ice = df[(~is_bev) & df["fuel_l_per_100km"].notna()]
    # >>> ADD: se o contexto/regressão for BEV, mostra só BEV; senão, só combustão
    if str(electrification or "").upper() == "BEV":
        df_ice = df_ice.iloc[0:0]  # esvazia combustão
    else:
        df_bev = df_bev.iloc[0:0]  # esvazia BEV
    # <<< ADD
    figs = []

    if not df_bev.empty:
        fig = px.scatter(
            df_bev,
            x="vde_net_mj_per_km",
            y="energy_Wh_per_km",
            color="color_group",
            hover_data=["make", "model", "year", "vehicle_class"],
        )
        # >>> ADD: trace destacado para o VDE atual (se existir)
        current_mask = df_bev.get("is_current", False)
        if hasattr(current_mask, "fillna"):
            current_mask = current_mask.fillna(False).astype(bool)
        else:
            current_mask = pd.Series(False, index=df_bev.index)
        cur = df_bev[current_mask]
        if not cur.empty:
            fig.add_scatter(
                x=cur["vde_net_mj_per_km"],
                y=cur["energy_Wh_per_km"],
                mode="markers",
                name="★ Current VDE",
                marker=dict(size=12, symbol="star", line=dict(width=1)),
            )
        # <<< ADD
        # linhas de regressão (split: urb/hw → duas linhas)
        if model:
            _add_regression_lines(fig, model, electrification, y_kind="bev")
        # iso-η (driveline)
        if eta_lines:
            _add_eta_lines_bev(fig, eta_lines)
        fig.update_layout(margin=dict(l=10, r=10, t=30, b=10), title="BEV: Energy [Wh/km] vs VDE_NET [MJ/km]")
        figs.append(fig)

    if not df_ice.empty:
        fig = px.scatter(
            df_ice,
            x="vde_net_mj_per_km",
            y="fuel_l_per_100km",
            color="color_group",
            hover_data=["make", "model", "year", "engine_size_l", "trans_topology"],
        )
        # >>> ADD: trace destacado para o VDE atual (se existir)
        current_mask = df_ice.get("is_current", False)
        if hasattr(current_mask, "fillna"):
            current_mask = current_mask.fillna(False).astype(bool)
        else:
            current_mask = pd.Series(False, index=df_ice.index)
        cur = df_ice[current_mask]
        if not cur.empty:
            fig.add_scatter(
                x=cur["vde_net_mj_per_km"],
                y=cur["fuel_l_per_100km"],
                mode="markers",
                name="★ Current VDE",
                marker=dict(size=12, symbol="star", line=dict(width=1)),
            )
        # <<< ADD
        if model:
            _add_regression_lines(fig, model, electrification, y_kind="ice")
        if eta_lines:
            _add_eta_lines_ice(fig, eta_lines)  # usa LHV default/override se quiser
        fig.update_layout(margin=dict(l=10, r=10, t=30, b=10), title="ICE/MxHEV: Fuel [L/100km] vs VDE_NET [MJ/km]")
        figs.append(fig)

    for idx, fig in enumerate(figs):
        plot_key = f"{chart_key}_{idx}" if chart_key else None
        st.plotly_chart(fig, use_container_width=True, key=plot_key)
