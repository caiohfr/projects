# Sprint 18B — Engineering Endpoints

## Boundary and ownership

Sprint 18B extends the local FastAPI application with calculation-only Vehicle
Demand profile, Roadload and Load Case endpoints. The dependency direction
remains `vde_api -> vde_core`; HTTP code validates and translates contracts but
does not own an engineering formula, database connection or persistence path.

Existing Sprint 18A routes and response contracts remain unchanged.

| Method and route | Canonical owner |
| --- | --- |
| `POST /api/v1/vehicle-demand/profile` | `build_vehicle_demand_profile()` |
| `POST /api/v1/roadload/calculate` | `run_roadload_scenario()` |
| `POST /api/v1/load-cases/calculate` | `calculate_roadload_load_case()` |

All request models forbid unknown fields, reject nonfinite numbers and preserve
signed roadload coefficients. Responses are validated before serialization and
cannot contain JSON `NaN` or `Infinity`.

## Vehicle Demand profile

The profile request extends the validated Sprint 18A Vehicle Demand request
with an explicit `roadload_basis` of `TOTAL` or `NET`. It loads only a named
cycle from the canonical catalog. The response preserves ordering, units and
every existing `VehicleDemandProfile` field.

`NET` is independent. If NET coefficients are absent, the endpoint returns
HTTP 422 with `roadload_boundary_unavailable`; it never substitutes TOTAL.

Example addition to the Sprint 18A request:

```json
{
  "roadload_basis": "TOTAL"
}
```

## Roadload calculation

The Roadload request mirrors the implemented `RoadLoadRequest` surface:
explicit baseline ABC/mass, operating modifiers, the seven existing component
slots, and resolution options. Component changes support only `delta_abc`,
`delta_cda` and `improve`. Arbitrary `extra` or component `meta` dictionaries
are not executable HTTP inputs.

```json
{
  "baseline": {
    "A": 100.0,
    "B": 1.0,
    "C": 0.01,
    "mass_kg": 1600.0,
    "legislation": "WLTP",
    "category": "QA"
  },
  "components": {
    "aero": {"mode": "delta_cda", "delta_cda_m2": -0.1}
  }
}
```

The response is the canonical `EquivalentABC.to_dict()` representation:
equivalent ABC/mass, component table, warnings and metadata. No baseline record
lookup is performed.

The current canonical engine applies every named component change to the
aggregate `roadload_total` component. Consequently, `improve_pct` is a
percentage change to aggregate roadload ABC; it must not be interpreted as an
isolated improvement to the named physical component. The component name is an
input slot, not evidence that Core has decomposed the baseline ABC.

The Roadload operating `trailer` flag only emits the existing warning that
trailer physics are not implemented by this engine. It does not invoke the
mass, ABC and system-load trailer model available in Load Case Lab and in the
Load Case endpoint.

## Load Case calculation

The endpoint accepts a typed baseline context rather than an unrestricted VDE
row. The context contains only fields used by the existing canonical adapters,
mass/ambient resolution and static rolling prior. It supports:

- `DRIVE_CYCLE`, using the approved standard cycle for the supplied legislation;
- `FIXED_SPEED`;
- `SPEED_SWEEP`, with the canonical `MAX_SWEEP_POINTS = 500` ceiling;
- existing mass, payload, GVWR/GCWR, grade, trailer, ambient and rolling
  correction behavior.

```json
{
  "contract_version": "0.5",
  "baseline": {
    "id": 900001,
    "legislation": "EPA",
    "test_mass_kg": 1644.0,
    "test_mass_basis": "EPA_INERTIA_CLASS",
    "inertia_class": 1644.0,
    "coast_A_N": 118.0,
    "coast_B_N_per_kph": 0.02,
    "coast_C_N_per_kph2": 0.009
  },
  "analysis_mode": "FIXED_SPEED",
  "fixed_speed": {"speed_kph": 90.0},
  "route": {"grade_pct": 0.0}
}
```

The result exposes resolved baseline/scenario requests, mass and trailer state,
rolling provenance, force contributions, force curves, steady-state points,
cycle profiles and summaries when applicable. Grade remains an external force
and is not written into authoritative persisted ABC.

## Explicit limitation

Linked Tire DB component resolution is not exposed in 18B because the canonical
tire owner resolves component identifiers through persistence. Accepting those
identifiers would violate the stateless/no-database boundary. A tire-pressure
override without sufficient database-independent physical context therefore
returns canonical `UNAVAILABLE` provenance and a warning. No generic pressure
correction is invented. A future Core contract may expose a complete resolved
tire snapshot without database access.

## Error classification

Known transport or domain-contract failures return stable HTTP 422 envelopes.
Messages do not echo arbitrary exception text. A cycle resource that disappears
after catalog validation, an unexpected exception, or an invalid response is a
sanitized HTTP 500. Local paths and tracebacks are never returned.
