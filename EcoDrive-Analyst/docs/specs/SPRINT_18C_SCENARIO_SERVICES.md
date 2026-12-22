# Sprint 18C — Scenario Services API

## Boundary

Sprint 18C exposes three stateless POST services while retaining the existing
Core as the sole calculation owner:

- `/api/v1/quick-scenarios/calculate`
- `/api/v1/powertrain/estimate`
- `/api/v1/system-scenarios/calculate`

Requests are strict Pydantic contracts (`extra="forbid"`). The API performs
typed translation and finite-JSON validation only. It does not save records,
open a database, modify a model, or implement an engineering equation.

## Capability matrix

| Capability | API status | Canonical owner | Boundary decision |
| --- | --- | --- | --- |
| Quick mass | Supported | `quick_scenario.resolver` and canonical mass resolver | Explicit VDE context; absolute/delta/percent curb or EPA TWC shift. |
| Quick aero | Supported | Quick resolver plus `roadload.cdA_to_C` | Explicit source/reference CdA; no inferred default. |
| Quick current tire | Supported | Quick/tire proposal resolvers | CURRENT tire only: inherit, target RRC, RRC delta, improvement, pressure delta. |
| Tire DB lookup | Deferred | Repository-backed Tire DB resolver | Would violate the Sprint 18C no-database request boundary. |
| Combined Quick efficiency | Deferred | Quick efficiency resolver | Current orchestration fetches FuelCons/benchmark repository data. Powertrain is exposed separately. |
| Powertrain physics | Supported | `run_fuel_estimation(... physics_simple)` | Explicit Vehicle Demand and powertrain features. |
| Manual/imported result | Supported | `run_fuel_estimation(... manual_imported)` | Source provenance is mandatory. |
| Existing regression runner | Rejected | Runtime-injected callable | There is no trusted server-owned implementation suitable for HTTP. |
| ML prediction | Structured unavailable | Canonical ML inference owner | Client paths/callables are forbidden; the current canonical path also performs repository-backed peer analysis. |
| System Scenario L0 | Supported | System contracts, resolver and `EnergyBalanceL0Adapter` | One typed definition with an already-resolved TOTAL/NET Vehicle Demand result. |
| System configuration-only changes | Supported | Fidelity Manifest | Remain visible and do not invent energy impact. |
| Explicit L0 assumptions and Technology Delta | Supported | System resolver and canonical Technology Delta stack | Applied once, in canonical domain order, with contribution provenance. |

## Contract notes

Quick Scenario accepts the exact positive-integer identity form `vde:<id>` and
an explicit source VDE context. When `source_vde.id` is present, it must equal
the identity value; omitting the baseline ID remains valid for stateless
requests. `fc:` identity is not accepted because resolving its VDE parent would
require repository access. Tire source is fixed to `CURRENT`; therefore a
Tire DB identifier cannot cross the HTTP boundary. Readiness `all_ready` is a
JSON boolean.

Powertrain accepts only `manual_imported`, `physics_simple`, or
`ml_prediction`. The supported energy contract is:

| Method | Supported basis | Required input |
| --- | --- | --- |
| `physics_simple` | `VDE_TOTAL`, `VDE_NET` | Corresponding Vehicle Demand value. Manual inputs are forbidden. |
| `physics_simple` | `CYCLE_PHASE_VDE` | `manual_inputs.phase_vde_mj_per_km` and source provenance. |
| `physics_simple` | `IMPORTED_MEASURED_ENERGY`, `MANUAL_VALUE` | `manual_inputs.vde_mj_per_km` and source provenance. |
| `manual_imported` | `IMPORTED_MEASURED_ENERGY`, `MANUAL_VALUE` | Source provenance and at least one explicit imported output: fuel consumption, electric energy consumption, or CO2. |

Other method/basis combinations are rejected with sanitized HTTP 422.
`model_options`, artifact paths, predictors and regression callables are
absent from the public schema and rejected as extra input. ML returns HTTP 200
with `capability_status="unavailable"` and an explicit warning. The canonical
ML workflow currently depends on repository-backed peer analysis in addition
to trusted artifact configuration, so Sprint 18D owns repository injection,
trusted execution, artifact configuration and optional peer-analysis policy.

System Scenario accepts one bounded L0 definition. Vehicle Demand is supplied
as the frozen Core result shape rather than recalculated. Seven remaining
domain configurations use discriminated, typed contracts. A domain proposal
must have an explicit `proposal_id` before configuration changes, direct L0
assumptions, or Technology Deltas are accepted. The endpoint permits only
`physics_simple` and `VDE_TOTAL`/`VDE_NET`, which are the energy bases actually
resolved by `EnergyBalanceL0Adapter`. Supplied domain configurations carry the
existing `ASSUMED` provenance; they are not mislabeled as verified
`SOURCE_OBSERVED` facts. Vehicle Demand input is deserialized through the
canonical `vehicle_demand_result_from_dict()` path.

## Error and security behavior

- Schema errors and known Core contract violations return the existing
  sanitized HTTP 422 envelope.
- Unexpected runtime errors retain the existing sanitized HTTP 500 envelope.
- Non-finite JSON is rejected before response serialization.
- No request field accepts a filesystem path, Python callable, database
  selector, persistence instruction, or arbitrary model option.
- OpenAPI publishes all request/response contracts.

## Minimal request examples

Quick mass change (the source context also carries its explicit ABC and
regulatory mass fields):

```json
{
  "source_identity": "vde:1",
  "slot": 1,
  "source_vde": {
    "legislation": "EPA",
    "mass_kg": 1500.0,
    "test_mass_kg": 1644.0,
    "inertia_class": 1644.0,
    "coast_A_N": 118.0,
    "coast_B_N_per_kph": 0.02,
    "coast_C_N_per_kph2": 0.009
  },
  "overrides": {
    "mass_change": {"curb_change": {"mode": "DELTA", "value": 10.0}}
  }
}
```

Deterministic Powertrain estimate:

```json
{
  "energy_basis": "VDE_TOTAL",
  "vehicle_features": {
    "electrification": "ICE",
    "vde_total_mj_per_km": 0.4
  },
  "powertrain_features": {
    "fuel_type": "Gasoline",
    "eta_pt_est": 0.3
  },
  "method": "physics_simple"
}
```

The System Scenario request combines the same `powertrain` shape with a
`vehicle_demand` TOTAL/NET result and discriminated `domains`. See the OpenAPI
schema for every optional domain configuration field; the automated example in
`tests/test_api_18c.py` is executable and demonstrates an explicit Engine L0
assumption with provenance.

## Deferred work

Repository-backed Tire DB lookup, FuelCons benchmark selection, trusted ML API
execution, Quick efficiency orchestration, persistence, authentication,
Docker, database endpoints and higher-fidelity System Scenario models remain
outside Sprint 18C. Sprint 18D owns the trusted ML execution handoff described
above; Sprint 18C does not bypass model-integrity protections.
