# Sprint 18A — API Foundation

## Scope and dependency direction

The first EcoDrive HTTP boundary is a local FastAPI application under
`src.vde_api`. Its dependency direction is strictly:

`HTTP / Pydantic → vde_api → vde_core`

The Core does not import FastAPI or transport schemas. The API does not
import Streamlit, application session state, database selection or database
services. This slice is stateless and calculation-only.

API version `v1`, application version `0.7.2`, Vehicle Demand contract
version `0.1` and engine version `0.1` are independent identifiers.

## Routes

| Method and route | Contract |
| --- | --- |
| `GET /health` | Process availability only; it does not claim database or ML readiness. |
| `GET /api/v1/meta` | API, application, Vehicle Demand contract and engine versions. |
| `GET /api/v1/cycles` | Names from the canonical packaged/source cycle catalog. |
| `POST /api/v1/vehicle-demand/calculate` | Validated, explicitly resolved request to the canonical Vehicle Demand engine. |

FastAPI exposes the standard `/docs`, `/redoc` and `/openapi.json` routes.
Local development binds to `127.0.0.1:8000`; public exposure is out of scope.

## Engineering contract

The request mirrors the existing `VehicleDemandRequest` and is reconstructed
with `vehicle_demand_request_from_dict`. The API loads only a plain cycle name
present in `list_cycle_names`, then calls `calculate_vehicle_demand`. The
response is the existing `VehicleDemandResult` converted by `to_serializable`
and validated against a typed response schema. No formula is implemented in
the transport layer.

Transport validation rejects malformed JSON, extra fields, incompatible
types, nonfinite numbers, nonpositive test mass, unknown cycles and unsupported
contract versions. Signed A/B/C values remain valid because the canonical
engineering contract does not require every roadload coefficient to be
positive.

TOTAL is required. NET is independent and optional: an absent NET request
returns JSON `null`, never a TOTAL fallback. Resolved zero remains `0.0`; an
unavailable value remains `null`. Provenance, ambient bases, warnings and
engine metadata are retained.

Errors use this stable envelope:

```json
{
  "error": {
    "code": "validation_error",
    "message": "Request validation failed.",
    "details": [{"field": "test_mass_kg", "issue": "float_type"}]
  }
}
```

Invalid engineering requests use HTTP 422. Unexpected failures use HTTP 500
with `internal_server_error`; stack traces, local paths and configuration are
not returned.

## Example request

```json
{
  "contract_version": "0.1",
  "source_kind": "VDE_ONLY",
  "vde_id": 900001,
  "fuelcons_id": null,
  "label": "QA Nominal EPA baseline 2026",
  "cycle_name": "FTP75_HWFET",
  "cycle_source": "STANDARD",
  "cycle_version": null,
  "test_mass_kg": 1644.0,
  "roadload_total": {"A_N": 118.0, "B_N_per_kph": 0.02, "C_N_per_kph2": 0.009},
  "roadload_net": {"A_N": 109.5, "B_N_per_kph": 0.016, "C_N_per_kph2": 0.0082},
  "rrc_n_per_kn": 8.0,
  "cda_m2": 0.62,
  "ambient": {
    "temperature_C": null,
    "pressure_kPa": null,
    "air_density_kg_m3": null,
    "temperature_basis": null,
    "pressure_basis": null,
    "density_basis": null
  },
  "provenance": {
    "roadload_total": "SOURCE",
    "roadload_net": "CALCULATED",
    "transmission": "AVAILABLE",
    "rrc": "SOURCE",
    "cda": "SOURCE",
    "mass_basis": "EPA_INERTIA_CLASS",
    "mass_source_field": "inertia_class"
  },
  "model_version": null
}
```

The example is derived from the approved `VDE-QA-001` synthetic fixture; minor
binary-float rendering may vary. The committed test derives its request from
that fixture and compares
the HTTP response with a direct Core invocation.

## Dependency profiles

The `api` extra pins FastAPI 0.167.0, Uvicorn 0.56.0 and reuses Pydantic
2.13.5. `api-py311-windows.txt` is the runtime lock. HTTPX 0.28.1 is retained
in `dev` for TestClient because the research graph already validates that
shared pin. `dev-full` includes `api`; `base` remains API/UI/ML independent.

## Deferred limitations

Authentication, authorization, public deployment, multiuser state, database
endpoints, per-second profile responses, rate limiting, Docker, Linux locks
and CI are not provided by Sprint 18A.
