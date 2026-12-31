"""Read-only API workspace, retaining existing Lab and Quick input controls."""

from __future__ import annotations

import streamlit as st

from .api_client import EcoDriveApiClient, EcoDriveApiError
from .execution import ApiClientConfig
from .api_viewmodels import is_synthetic_record, record_for_controls


def render_api_home():
    st.title("EcoDrive Analyst")
    st.info("API mode · read-only server repository · temporary calculations")
    st.markdown("Use **Roadload & Load Case Lab**, **Quick Scenarios**, or **Data browser** in the sidebar.")
    st.warning(
        "VDE editing, database writes, the full Comparison Report, Powertrain Scenario, and legacy tools require local mode. "
        "Restart with ECODRIVE_EXECUTION_MODE=local to use them."
    )
    with EcoDriveApiClient() as client:
        try:
            st.caption(f"Server: {client.config.base_url} · {client.health().status}")
        except EcoDriveApiError as exc:
            st.error(str(exc))


def render_api_data():
    st.title("Data browser")
    entity = st.selectbox("Catalog", ["vde", "fuelcons", "tire", "component"])
    try:
        with EcoDriveApiClient() as client:
            records = client.list_records(entity)
            if any(is_synthetic_record(row) for row in records):
                st.warning("Synthetic QA data · not measured vehicle data")
            st.dataframe(records, hide_index=True, width="stretch")
            if not records:
                st.info("No records in this server catalog.")
                return
            # Always use server identities, including textual component IDs.
            by_identity = {row["canonical_identity"]: row for row in records}
            identity = st.selectbox("Record identity", list(by_identity))
            record_id = identity.split(":", 1)[1]
            st.json(client.get_record(entity, record_id))
    except EcoDriveApiError as exc:
        st.error(str(exc))


def quick_payload(scenario, *, energy_basis="TOTAL"):
    from src.vde_core.vehicle_demand.serialization import to_serializable

    return {
        "source_identity": scenario.source_identity,
        "slot": scenario.slot,
        "label": scenario.label,
        "overrides": to_serializable(scenario.vehicle_overrides),
        "efficiency_inputs": to_serializable(scenario.efficiency_inputs),
        "final_pse_percent": scenario.final_pse_percent,
        "pse_provenance": to_serializable(scenario.pse_provenance),
        "energy_basis": energy_basis,
    }


def _render_quick(client):
    from src.vde_core.quick_scenario import QuickScenario
    from src.vde_core.quick_scenario.contracts import DomainReadiness, QuickVehicleReadiness
    from src.vde_core.quick_scenario.resolution import QuickVehicleResolution
    from .components.comparison_quick_scenario_tab import _render_slot_editor

    st.title("Quick Scenarios")
    st.caption("Temporary Mass / Tire / Aero / Efficiency variants · explicit server source identities")
    vdes = [record_for_controls(row) for row in client.list_records("vde")]
    fuelcons = [record_for_controls(row) for row in client.list_records("fuelcons")]
    tires = [record_for_controls(row) for row in client.list_records("tire", filters={"record_status": "ACTIVE"})]
    sources = {row["canonical_identity"]: row for row in [*vdes, *fuelcons]}
    if not sources:
        st.info("No persisted server source is available.")
        return
    if any(is_synthetic_record(row) for row in vdes):
        st.warning("Synthetic QA data · not measured vehicle data")
    identity = st.selectbox("Build Quick Scenarios from", list(sources), key="api_quick_source")
    source = sources[identity]
    vde_id = source.get("vde_id") if identity.startswith("fc:") else source["id"]
    basis = st.selectbox("Energy basis", ["TOTAL", "NET"], key="api_quick_basis")
    scope = (client.config.base_url, identity)
    states = st.session_state.setdefault("api_quick_by_source", {})
    state = states.setdefault(
        scope, {"slots": {1: QuickScenario(source_identity=identity, slot=1)}, "results": {}, "basis": basis}
    )
    if state["basis"] != basis:
        state["results"].clear()
        state["basis"] = basis
    slots, results = state["slots"], state["results"]
    st.session_state["api_quick_results"] = results
    if st.button("+ Add Quick Scenario", disabled=len(slots) >= 3):
        slot = next(index for index in range(1, 4) if index not in slots)
        slots[slot] = QuickScenario(source_identity=identity, slot=slot)
        st.rerun()
    for slot in list(sorted(slots)):
        previous, response = results.get(slot, (None, None))
        vehicle = None
        efficiency = None
        if response is not None:
            readiness = response.vehicle.readiness
            vehicle = QuickVehicleResolution(
                quick_scenario_identity=response.vehicle.quick_scenario_identity,
                readiness=QuickVehicleReadiness(
                    mass=DomainReadiness(readiness.mass),
                    aero=DomainReadiness(readiness.aero),
                    tire=DomainReadiness(readiness.tire),
                ),
                issues=tuple(response.vehicle.issues),
            )
            efficiency = response.efficiency
        slots[slot], remove = _render_slot_editor(
            identity,
            vde_id,
            slot,
            slots[slot],
            previous,
            vehicle,
            efficiency,
            tire_rows=tires,
            benchmark_candidates=[row for row in fuelcons if row.get("vde_id") != vde_id],
        )
        if remove:
            del slots[slot]
            results.pop(slot, None)
            st.rerun()
    if st.button("Calculate Quick Scenarios", type="primary"):
        # Clear first: a failed request never leaves a prior success looking current.
        results.clear()
        computed = {
            slot: (scenario, client.quick_scenario(quick_payload(scenario, energy_basis=basis)))
            for slot, scenario in slots.items()
        }
        results.update(computed)
        st.rerun()
    for slot, (previous, response) in results.items():
        st.subheader(f"Slot {slot} · server result")
        if slots.get(slot) != previous:
            st.info("Inputs changed. Recalculate to update this result.")
        st.dataframe([response.vehicle.resolved], hide_index=True, width="stretch")
        for warning in (*response.vehicle.issues, *response.efficiency.issues):
            st.warning(warning)
        for advisory in (
            response.efficiency.current_pse,
            response.efficiency.benchmark_pse,
            response.efficiency.ml_recommendation,
            response.efficiency.tech_delta_suggestion,
        ):
            if advisory is not None:
                for warning in advisory.warnings:
                    st.warning(warning)
        st.json(response.model_dump(mode="json"), expanded=False)


def render_api_quick():
    try:
        with EcoDriveApiClient() as client:
            _render_quick(client)
    except EcoDriveApiError as exc:
        st.session_state.get("api_quick_results", {}).clear()
        st.error(str(exc))


def run_api_workspace():
    st.sidebar.caption(f"API mode · {ApiClientConfig.from_environment().base_url}")
    page = st.navigation(
        [
            st.Page(render_api_home, title="Home", default=True),
            st.Page("pages/Roadload_Load_Case_Lab.py", title="Roadload & Load Case Lab"),
            st.Page(render_api_quick, title="Quick Scenarios"),
            st.Page(render_api_data, title="Data browser"),
        ]
    )
    page.run()
