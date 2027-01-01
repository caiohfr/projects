# Sprint 18E â€” Client integration closure report

## Acceptance hotfix addendum

The initial VDE-only context/peer alignment below preserved the legacy
ICE/Gasoline default. It is superseded by the [Sprint 18E acceptance hotfix
closure](SPRINT_18E_ACCEPTANCE_HOTFIX.md): explicit VDE metadata now controls
architecture/fuel consistently, and ambiguous context is unavailable unless a
consistent explicit assumption is supplied. The original integration run counts
below are historical; fresh hotfix results are recorded in that addendum.
Browser access was checked again and remains unavailable, so the manual checklist
is still pending and the sprint is not declared fully accepted.

## Delivery status

Implementation is on `sprint-18e-client-integration`, based on main
`498ea1d8` (Sprint 18D acceptance hotfix). Automated acceptance passed: numerical
parity, repository isolation, regression, real HTTP and installed-wheel execution
are verified. Visual/manual
acceptance is pending because the browser host and native Computer Use pipe
were unavailable in this session. This report does not claim a manual smoke pass.

The pre-existing local database modification is excluded from delivery.
Generated databases, logs, builds, environments and unrelated workspace files
are also excluded. No schema migration, model retraining, canonical equation
change, write API, authentication or public deployment was introduced.

## Implemented boundary

- Central HTTPX application client with explicit base URL/timeouts, strict
  response envelopes, finite JSON handling, structured failures and complete
  pagination. `app` now explicitly depends on HTTPX/Pydantic; its lock was
  regenerated and checked. Lazy API exports avoid importing FastAPI in clients.
- Local/direct execution stays the default. Opt-in API navigation includes Home,
  the existing Load Case Lab, reused Quick Scenario editors, and a read-only data
  browser. Unsupported workflows are identified on Home and in the capability
  matrix; they remain available locally.
- Installed `ecodrive-api` / module server entry point with explicit read-only
  repository and optional trusted model root. No HTTP payload selects paths,
  SQL, tables or model artifacts.
- Additive repository Load Case endpoint supplies full canonical results and
  all linked FuelCons prior context. Tire preview lookups are explicitly injected
  into the existing Core owner. Stateless requests use an explicit empty lookup;
  local callers retain their original lookup default.
- VDE/FuelCons/Tire/Component list/detail clients, explicit Quick source and
  benchmark identities, accepted PSE provenance, trusted ML advisory state, and
  typed powertrain estimation. Identifier-only viewmodels bridge `id`/canonical
  identifiers to existing controls without computing physical values.

Architecture/preflight decisions are in
[the Sprint 18E spec](../specs/SPRINT_18E_CLIENT_INTEGRATION.md). Startup,
configuration, limitations and manual checklist are in [API mode](../API_MODE.md).

## Traceability

| Requirement | Evidence | Coverage classification |
| --- | --- | --- |
| Legacy code-only lookup with repository isolation | `test_legacy_code_only_tire_lookup_and_injected_lookup_isolation` | Direct regression; failed before correction |
| VDE-only powertrain/peer consistency | `test_vde_only_peer_filter_uses_resolved_powertrain_context` | Direct regression; failed before correction |
| Proposed curb mass in peer request | `test_proposed_mass_is_sent_to_ml_peer_analysis` | Direct regression; failed before correction |
| Lab numerical parity | `test_repository_load_case_full_numerical_parity` | Direct; three analysis modes Ã— seven mass cases; exact full result equality, including profiles/provenance and set semantics |
| Linked prior and conflicting context | `test_repository_load_case_prior_requires_linked_context_and_preserves_conflict` | Direct |
| Server tire repository isolation | `test_repository_load_case_tire_pressure_and_mass_never_use_global_lookup` | Direct regression; blocked global lookup failed before injection |
| Four read-only catalogs/details and pagination | `test_client_read_only_catalog_pagination_and_details`; `test_real_process_client_isolation_data_quick_load_case_and_powertrain` | Direct; page size 1, textual component identities |
| Local default / explicit mode | `test_local_default_and_invalid_mode`; `app.py:main` | Direct configuration test plus navigation inspection |
| Invalid request/response and pagination | `test_invalid_request_never_reaches_transport`; `test_invalid_responses_are_structured`; `test_invalid_quick_response_readiness_is_structured`; `test_inconsistent_pagination_is_rejected` | Direct |
| Unavailable/slow server | `test_transport_failure_never_falls_back`; `test_real_socket_timeout_is_structured` | Direct mock transport and real socket timeout |
| Missing repository | `test_missing_repository_is_structured_and_never_falls_back`; `test_real_process_missing_repository_is_structured` | Direct in-process and actual server process; no database created |
| Missing trusted ML and deterministic PSE authority | `test_quick_client_preserves_readiness_benchmark_accepted_provenance_and_ml_unavailable`; `test_real_process_client_isolation_data_quick_load_case_and_powertrain` | Direct; unavailable advisory does not substitute PSE |
| Reused Quick controls / accepted benchmark / canonical tire ID | `test_streamlit_api_quick_reuses_controls_acceptance_and_readiness` | Automated AppTest over real HTTP; no browser/manual claim |
| API Lab controls/charts and failed-request result invalidation | `test_streamlit_api_lab_reuses_all_modes_with_no_local_execution` | Automated AppTest over real HTTP, SQLite/calculators blocked in frontend |
| Installed wheel, canonical cycles, trusted ML | `test_installed_wheel_client_and_real_server_outside_checkout` | Direct; wheel installed into separate target; client/server run outside checkout; client blocks FastAPI/Uvicorn imports and SQLite |
| Retained local functionality / golden scenarios | Complete `tests/` regression plus `test_roadload_load_case_lab_ui.py` | Existing regression coverage, separate from manual UX acceptance |
| Canonical equations unchanged | Diff of `vehicle_demand/load_case.py`, `tire_roadload_service.py` and preflight Quick request assembly | Code inspection: dependency plumbing / request context only |

The installed-wheel test uses the prepared pinned dependency environment with a
separate installation target; it is not a fresh dependency-resolution or clean
virtual-environment installation claim. The trained artifact's SHA-256 remains
`6826516f4fb256b9765958d52974df0660a6c585c5e56ae9b5f7a443ed2aee2d`.

## Validation runs

| Run / gate | Actual result |
| --- | --- |
| Complete `tests/`, through `scripts/dev.py test` in an isolated checkout | **2,312 passed, 10 skipped, 190 subtests passed**, no failures; 910.92 seconds |
| Optional frozen artifact tests, read-only against the existing local packages | **7 passed**, 33.56 seconds |
| Final client + preflight suite | **57 passed**, 15.23 seconds |
| Retained local Lab AppTest suite | **6 passed**, 12.09 seconds |
| Real-process / installed-wheel suite | All six `test_api_runtime_18e.py` cases passed in the complete regression |
| Ruff lint / format | PASS; 236 application/Core/API/research/developer files checked by the format gate |
| `pip check` / application lock and imports | PASS; 48 locked distributions, no pin mismatches or import errors, including `src.vde_app.api_client` |
| Wheel + sdist build / artifact inspection | PASS; build exit code 0, expected client/server/entry point/cycles/trusted model present; databases and unrelated artifacts excluded |

The complete regression used the same 26 changed executable/configuration/test
inputs in a detached validation checkout. Text-normalized contents were checked
against the delivery checkout. This keeps legacy tests that select a default
database away from the pre-existing local database modification. The existing
local database and trained model hashes were unchanged during this isolated
validation window.

Seven skips in that clean checkout were optional, untracked Sprint 12 / Rolling
Minor database and workbook packages. Their two test modules were then run
read-only against the existing packages: all seven passed. The remaining three
skips are Windows platform limits: native POSIX venv smoke and two symlink tests
where symlink creation is unavailable. Exact names/reasons are in the JSON
evidence. Three non-failing, existing invalid-escape deprecation warnings came
from `pages/home_page.py` lines 49, 58 and 72.

Machine-readable evidence is in
[`SPRINT_18E_QUALITY_GATE.json`](evidence/SPRINT_18E_QUALITY_GATE.json), including
input hashes, skip reasons and artifact checksums. The complete-regression count
and focused counts overlap; they are not added as unique tests. Dependency
verification used `python -m scripts.verify_dependency_profile` so imports select
the current source checkout; installed-wheel imports were verified separately.

## Remaining acceptance and limits

Full Comparison Report discovery/materialization/charts, the Powertrain Scenario
editing page, writes/admin and legacy surfaces remain local. Powertrain HTTP
estimation is integrated at client-contract level, not presented as full page
migration. API Quick provides its existing editors and complete server result,
not Comparison Report's complete chart/report workflow.

Legacy code-only tire lookup remains a local capability; repository-backed Quick
tire selection uses explicit server tire identities and never searches a global
database. Technology Delta presets remain source-tree static reference inputs.
Catalog paging detects inconsistent totals/offsets but is not a database snapshot.
`/health` is liveness, not a repository/model readiness guarantee.

The manual checklist has **not** been checked off. Both the browser host and
native app automation reported unavailable, so no rendered UI was observed.
Automated AppTest coverage is recorded separately above. A human browser pass is
still required for visual/Sprint 15 UX acceptance.
