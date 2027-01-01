# Sprint 18E â€” Client integration

## Scope and architecture

Keep source-tree Streamlit and local execution as the default. Opt in with
`ECODRIVE_EXECUTION_MODE=api`. The API workspace exposes the existing Load Case
Lab, a standalone Quick Scenario surface using existing editors, and a read-only
data browser. Local navigation and engineering services remain available in
`local` mode. Unsupported API workflows are named on the API Home page.

`src/vde_app/api_client.py` owns HTTP transport, finite JSON parsing, validated
wire contracts, pagination, timeouts, and structured `EcoDriveApiError` failures.
It imports schemas, never server services or repositories. Shared wire schemas
require Pydantic in the application extra; FastAPI and Uvicorn remain server
dependencies. HTTPX is an explicit application runtime dependency.
The API package preserves `app`/`create_app` as lazy exports so importing wire
schemas from the application client does not import FastAPI or build an ASGI app.

`load_case_gateway.py` chooses the execution boundary before accessing any
repository. In API mode, it sends the canonical request unchanged, identified by
`baseline_vde_id`, and receives a validated canonical result. It never rebuilds
profiles, forces, mass, roadload, or energy. Existing Lab widgets, units, charts,
and provenance rendering consume this result.

The additive `/api/v1/repository/load-cases/calculate` endpoint accepts Load Case
options and a positive VDE ID, with no client-supplied baseline, SQL, path, or
rolling prior context. The server reads the VDE and **all** linked FuelCons rows
through its explicit repository, then calls `calculate_roadload_load_case` once.
Conflicting linked context stays conflicting. Existing stateless endpoints keep
their contracts. No new equation or database schema is introduced.

Quick Scenarios retain explicit `vde:<id>` and `fc:<id>` identities. Existing
Mass/Tire/Aero/Efficiency editors accept injected server catalogs; an explicit
empty catalog never invokes a local lookup. Canonical request serialization
preserves zero, benchmark donors, technology assumptions and accepted PSE
provenance. The server owns resolution and trusted ML. The client decodes the
efficiency result to its existing contract so advisory acceptance stays usable.

No request is retried as a local operation. Failure clears the affected result;
switching execution context invalidates the Lab cache. Quick results are scoped
by API URL, source identity and energy basis, and edits require recalculation.

## 18E.0 preflight record, before frontend integration

The following tests were written and run against the unmodified preflight code:

| Test in `tests/test_client_preflight_18e.py` | Reproduced behavior | Correction |
| --- | --- | --- |
| `test_legacy_code_only_tire_lookup_and_injected_lookup_isolation` | Legacy code-only lookup was never called through Quick's injected ID adapter | Local default delegates to canonical ID/code lookup; explicit repository callbacks remain authoritative, including misses |
| `test_vde_only_peer_filter_uses_resolved_powertrain_context` | VDE labeled BEV filtered BEV peers while canonical VDE-only efficiency resolved ICE | Initial integration aligned peers to the legacy default; **superseded by the acceptance hotfix** below, which resolves explicit VDE metadata for all consumers |
| `test_proposed_mass_is_sent_to_ml_peer_analysis` | Proposed 1600 kg curb mass was sent as original 1500 kg | Send resolved curb mass, retaining the original only when unresolved |

All three failed before their fixes and passed afterward. Curb mass is a peer
similarity feature; calculation/inertia mass still comes exclusively from
Vehicle Demand. No claim is made that the trained model acquired a new feature.

Contract gaps identified before UI integration:

1. Stateless Load Case omitted linked rolling-prior context and full canonical
   result fields needed by the existing charts. Closed with the additive
   repository endpoint and full typed result, leaving the old endpoint intact.
2. Quick HTTP responses exposed efficiency as a dictionary. The client validates
   it against `QuickEfficiencyResolution` before rendering/acceptance.
3. The repository Quick contract rejected explicit Final PSE zero before the
   canonical readiness resolver could report INVALID. The accepted numeric
   domain is widened to finite values; zero is retained and never calculated as
   an efficiency divisor.
4. Full Comparison Report discovery/materialization and the Powertrain Scenario
   editing workflow have no complete endpoint coverage. They stay local.
5. Technology Delta presets are static source-tree reference inputs, not a
   remote editable catalog. Their resulting assumptions are sent explicitly.
6. Server startup previously exposed an unconfigured factory. The new installed
   `ecodrive-api`/`python -m src.vde_api.server` entry point requires an explicit
   server repository and optionally a trusted root containing `models/`.

During full regression, an additional hidden dependency was reproduced:
Load Case tire-pressure/mass previews could reach the legacy global tire
repository. `test_repository_load_case_tire_pressure_and_mass_never_use_global_lookup`
failed with a blocked global lookup before the correction. Optional lookup
injection now flows through Load Case orchestration into the existing Tire
Roadload owner. The API supplies its explicit repository; local omission retains
the existing lookup. Only dependency plumbing changed in these canonical
modules; physical expressions remain unchanged.

## Acceptance

Numerical parity, repository isolation, retained local regression, real-process
HTTP, installed-wheel execution, failure handling, dependency verification and
manual smoke evidence must be reported independently. AppTest is automated
evidence, not visual/manual acceptance. See the closure report for actual runs.

## Sprint 18E acceptance hotfix

The initial preflight alignment preserved an incorrect VDE-only ICE/Gasoline
default. Five parameterized `test_vde_only_explicit_context` regressions failed
against that implementation (ICE/Diesel, BEV, HEV, PHEV and unknown, no FuelCons).
The acceptance hotfix supersedes that behavior without changing equations.

`quick_scenario/powertrain_context.py` owns the context-only resolution and typed
assumption/result contracts. Repository Quick resolves it once and supplies the
same object to the efficiency resolver and peer filters. Direct execution uses
the same owner, with the already-resolved VDE row when no explicit row is passed;
Current PSE still uses its original source row/lookup contract. No context owner
opens a repository. Available metadata and explicit assumptions remain separately
identified; ambiguous/conflicting context blocks deterministic fuel estimation,
ML inference and peer selection. FuelCons behavior is retained.

The additive `efficiency_inputs.powertrain_context_assumption` field requires
architecture, matching fuel and a nonblank reason. It round-trips through existing
Quick serialization and the HTTP contract; it cannot contradict identified
metadata. No new UI controls, physics, model, schema, CRUD or migration are added.
See [the hotfix closure](../sprints/SPRINT_18E_ACCEPTANCE_HOTFIX.md) for fresh evidence
and the remaining manual/browser gap.
