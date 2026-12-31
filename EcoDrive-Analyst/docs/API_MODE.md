# Streamlit API mode

Local execution remains the default. API mode is explicit and never falls back
to local repositories or calculations if a request fails.

## Startup

Use CPython 3.11 and the dependency workflow in [DEVELOPMENT.md](DEVELOPMENT.md).
For a source checkout, install the appropriate extras:

```powershell
python -m pip install -e ".[app,api,ml]"
```

For a wheel, install its server extras in the server environment and application
extras in the client environment. The installed wheel supports the HTTP client
and server; Streamlit's launcher/pages remain the established source-tree
workflow. FastAPI is not required merely to import/use the application client.
The Windows application lock includes HTTPX and Pydantic.

Start a server on loopback, pointing to an existing **server-owned** repository:

```powershell
ecodrive-api --repository "C:\server-data\synthetic-qa.db" --trusted-ml-root "C:\trusted-ecodrive" --host 127.0.0.1 --port 8000
```

Equivalent, including from an installed wheel:

```powershell
python -m src.vde_api.server --repository "C:\server-data\synthetic-qa.db" --trusted-ml-root "C:\trusted-ecodrive"
```

The trusted root contains `models/powertrain_scenario_ml.joblib` and its approved
integrity manifest. Verification and runtime compatibility checks remain
mandatory. Omit `--trusted-ml-root` to make ML explicitly unavailable. A missing
repository produces structured 503 responses on repository workflows; the
server never creates or seeds it. `/health` reports process liveness, not
repository/model readiness. `/docs` describes typed routes.

In another shell at the project root:

```powershell
$env:ECODRIVE_EXECUTION_MODE = "api"
$env:ECODRIVE_API_BASE_URL = "http://127.0.0.1:8000"
python -m streamlit run app.py --server.address 127.0.0.1
```

For local mode, restart with `$env:ECODRIVE_EXECUTION_MODE = "local"`, or remove
that environment variable. Existing local commands and database selection are
unchanged. Mode selection is process-scoped; API navigation never offers a local
database selector or silently activates an unsupported page.

## Configuration

| Environment variable | Default | Meaning |
| --- | --- | --- |
| `ECODRIVE_EXECUTION_MODE` | `local` | Explicit `local` or `api`; invalid values fail visibly |
| `ECODRIVE_API_BASE_URL` | `http://127.0.0.1:8000` | HTTP(S) origin/prefix, without credentials/query/fragment |
| `ECODRIVE_API_TIMEOUT_SECONDS` | `60` | Positive finite HTTP read/write/pool timeout |
| `ECODRIVE_API_CONNECT_TIMEOUT_SECONDS` | `5` | Positive finite connection timeout |
| `ECODRIVE_API_PAGE_SIZE` | `100` | Catalog page size, 1–100 |

Programmatic `ApiClientConfig` also allows a maximum number of pages (default
10,000). The client consumes every page and rejects incomplete pages, duplicate
identities and inconsistent totals/offsets. Catalogs are not transactional
snapshots; refresh if the repository changes while paging. There are no implicit
retries, redirects, ambient proxy configuration, or local fallbacks.

## Capability matrix

| Workflow | API mode | Local mode / limits |
| --- | --- | --- |
| Load Case Lab | Existing controls, all three analysis modes, six mass modes, towing, route, ambient/pressure, charts, units, warnings and provenance | Existing workflow retained |
| Linked rolling prior | Server reads all FuelCons linked to explicit VDE ID; conflicts preserved | Existing canonical prior resolver |
| VDE / FuelCons / Tire / Component catalogs and detail | Read-only API data browser; centralized filtered list/detail client with pagination | Existing read/edit workflows retained locally |
| Quick Scenarios | Standalone workflow; up to three variants per explicit source, existing Mass/Tire/Aero/Efficiency editors, TOTAL/NET, benchmark donor, accepted PSE provenance, trusted ML advisories | Full local Comparison integration retained |
| Powertrain estimation | Typed `EcoDriveApiClient.estimate_powertrain` for existing endpoint methods | Full Powertrain Scenario page remains local |
| Stateless roadload/load case | Typed client methods for existing contracts | Existing direct services retained |
| Comparison Report | Full report/discovery/materialization is **not migrated** | Available in local mode |
| VDE Setup, Powertrain Scenario, writes/admin, methodology/legacy pages | Not exposed in API navigation | Available in local mode |

Quick VDE-only efficiency retains the canonical ICE/Gasoline context when there
is no explicit FuelCons source. Peer filters use that same context; a VDE label
does not invent observed FuelCons provenance. A missing/untrusted/incompatible
ML artifact yields an unavailable advisory, while an explicitly supplied valid
Final PSE can still run the deterministic server calculation. Recommendations
never overwrite Final PSE. Zero is preserved as INVALID readiness.

The API Quick surface displays resolved values and the complete result/provenance
JSON, rather than claiming to provide Comparison Report's multi-scenario charts.
Technology Delta presets reuse the source-tree static catalog; no remote preset
management is introduced. No authentication, CRUD, database migration, public
deployment, or model retraining is included.

## Manual Streamlit smoke checklist

Use an explicitly seeded synthetic repository; never use private production
vehicle data for QA. Record browser, date, server configuration and observations.

- [ ] Start in local mode. Confirm Sprint 15 Home/navigation and local database
      selection, VDE Setup, Comparison Report and Powertrain Scenario remain usable.
- [ ] Start API mode. Confirm its Home identifies mode/limitations and has no local
      repository selector. Read each of the four catalogs and inspect identities.
- [ ] In the Lab, run Drive Cycle, Fixed Speed and Speed Sweep. Check plots,
      operating-point markers, baseline/scenario values, units and provenance.
- [ ] Exercise each mass mode, zero payload delta, towing with/without trailer ABC,
      grade, density/temperature/pressure and metric/US pressure widgets.
- [ ] Select a baseline with missing RRC requiring linked FuelCons context. Verify
      the estimated prior; test conflicting context and confirm it is unavailable.
- [ ] Run VDE- and FuelCons-sourced Quick Scenarios. Change Mass/Tire/Aero, add/remove
      slots, switch source and TOTAL/NET, then check recalculation/readiness states.
- [ ] Accept benchmark, ML and Technology Delta PSE suggestions. Confirm accepted
      provenance remains visible; manually edit PSE and verify USER_PROVIDED.
- [ ] Remove trusted ML configuration. Confirm unavailable advisory and warning,
      with no automatic substitution for Final PSE.
- [ ] Stop the API, submit a calculation, then restart it. Confirm visible error,
      cleared stale result, no local calculation, and successful explicit retry.
- [ ] Test a missing repository, timeout and invalid response; confirm structured
      errors. Set page size 1 and verify complete catalogs without duplicates.
- [ ] Restart local mode and confirm retained workflows still work.

The closure report distinguishes automated AppTest results from this checklist.
