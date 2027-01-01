# Sprint 18E acceptance hotfix â€” VDE-only powertrain context

## Status and scope

Branch `sprint-18e-acceptance-hotfix`, based on main `3272ece7` (merged PR #37).
The requested context correction is implemented. Numerical parity and repository
isolation pass automated acceptance. Manual Streamlit acceptance remains pending:
on 2026-12-31 Computer Use returned no apps or browsers, with native pipe unavailable
(os error 2) and browser access host unavailable. The checklist in
[API mode](../API_MODE.md) remains unchecked; AppTest is not a browser/manual pass.
The sprint is not declared fully accepted.

No canonical physics, trained artifact, database schema, frontend framework,
local default, unrelated feature or write endpoint changed. The pre-existing
local database modification is excluded from the commit. Synthetic QA fixtures
are the only hotfix test data.

## Reproduced defect and correction

Before the fix, all five `test_vde_only_explicit_context` cases failed:
ICE/Diesel was estimated as Gasoline, BEV/HEV/PHEV were classified as ICE, and
unknown metadata produced deterministic fuel consumption. No FuelCons row was
supplied. The initial Sprint 18E preflight aligned peer filters to this incorrect
legacy default; this hotfix supersedes that decision.

`resolve_quick_powertrain_context` in
`src/vde_core/quick_scenario/powertrain_context.py` now owns context resolution.
It respects VDE electrification, engine architecture/fuel metadata and identified
fuel. BEV resolves to Electricity; combustion architectures require identified
fuel. Missing, unsupported, ambiguous or conflicting metadata produces unavailable
context. Explicit assumptions require architecture, matching fuel and a nonblank
reason, retain `explicit_assumption` provenance and cannot contradict identified
metadata. A FuelCons record is never synthesized or selected as a substitute.

Repository Quick resolves context once, uses it for peer filters, and passes it
to the Core efficiency resolver for deterministic and ML request construction.
Unavailable context skips peers and inference; positive Final PSE then yields
MISSING readiness and no fuel estimate. References/accepted PSE remain intact.
Direct resolution uses the same owner and may consume the already-resolved VDE
metadata without a repository lookup. Original source-row semantics for Current
PSE and legacy FuelCons context behavior are retained.

The optional assumption is additive in `EfficiencyQuickInputs`, its serializer
and the repository HTTP schema. Existing positional contract fields retain their
order. Results expose `efficiency.powertrain_context`, including status,
architecture, fuel, provenance and warnings. The existing API workspace renders
issues and full provenance JSON; this hotfix adds no assumption editor. Core/API
callers can explicitly supply one as documented in [API mode](../API_MODE.md).

PHEV retains the canonical estimator's existing utility-factor and BEV drive
efficiency defaults/warnings. Correct architecture context does not claim a new
energy-split calculation or new trained-model coverage. Unsupported metadata is
reported unavailable rather than assigned new engineering meaning.

## Requirement evidence

All test names below are in `tests/test_acceptance_context_18e.py` unless noted.

| Requirement | Evidence | Classification |
| --- | --- | --- |
| ICE, BEV, HEV, PHEV, unknown; no FuelCons | `test_vde_only_explicit_context` | Direct regression; all five failed before correction |
| Local/API exact numerical and complete efficiency-contract parity; peer/request consistency | `test_vde_only_api_parity_shared_ml_context_and_isolation` | Direct, five contexts; all FuelCons records deleted from synthetic repository; estimator and peer calls observed |
| Actual HTTP process parity and frontend repository/calculation isolation | `test_vde_only_real_http_parity_and_client_isolation` | Direct, five contexts; client SQLite and Core calculators blocked; server global DB path points to nonexistent forbidden file |
| Engine metadata, absent FuelCons | `test_vde_engine_metadata` | Direct: BEV, Diesel, HEV and PHEV engine metadata |
| Unknown/missing fuel requires explicit assumption | `test_ambiguous_context_requires_explicit_assumption`; `test_explicit_assumption_api_roundtrip_parity` | Direct; assumption reason/provenance preserved across API and local execution |
| Contradictory metadata cannot relabel BEV as ICE | `test_conflicting_metadata_stays_unavailable` | Direct |
| Local omitted-row path uses resolved metadata | `test_local_omitted_vde_uses_resolved_vehicle_metadata` | Direct |
| Actual injected predictor feature context agrees with deterministic request; unknown skips inference | `test_acceptance_context_ml_18e.py::test_vde_only_predictor_features_match_deterministic_context` | Direct, five contexts; both global peer-loader aliases blocked |
| Positional contract compatibility | `test_acceptance_context_ml_18e.py::test_additive_context_fields_preserve_positional_contracts` | Direct |
| Ambiguous Other engine / conflicting fuel labels unavailable | `test_acceptance_context_ml_18e.py::test_ambiguous_engine_and_conflicting_fuel_metadata_are_unavailable` | Direct defensive hardening; not claimed as a pre-fix reproduced defect |
| Existing FC behavior, references, accepted PSE, Load Case parity | Existing Quick efficiency, client and preflight suites | Regression; VDE-only accepted-benchmark fixture now supplies its explicit QA fuel assumption |
| Installed wheel, real API, timeout/missing repository, existing Streamlit controls | `test_api_runtime_18e.py` | Existing direct runtime and automated AppTest coverage, freshly rerun; no manual claim |
| Frozen equations/model/schema and unrelated features | Scoped diff from main; protected-file hash check | Code inspection; no diff in Vehicle Demand, `fuel_estimation.py` or models; no schema migration |

## Fresh validation

- Full regression through `scripts/dev.py test` in the isolated checkout:
  **2,341 passed, 10 skipped, 190 subtests passed**, no failures, 810.08 seconds.
- Final focused gate (both acceptance modules, Quick efficiency, API client and
  preflight suites): **136 passed**, 84.00 seconds.
- Final real-process, installed-wheel and optional frozen-artifact gate:
  **13 passed**, 132.83 seconds (six runtime/wheel/AppTest cases and seven optional frozen-artifact cases).
- Ruff lint and format: pass (16 files in the scoped format check). `git diff
  --check`: pass. Protected local database and trained artifact hashes: unchanged.

The complete regression used the initial 29-case acceptance module. Subsequent
changes appended new context fields to preserve existing positional order and
hardened ambiguous Other/conflicting engine fuel metadata. The final 136-case
gate verifies these final files and eight supplemental cases; the runtime gate
also builds and executes the final wheel. The full run is not misrepresented as
including the supplemental module added afterward.

Seven full-suite skips are optional, untracked historical Sprint 12 / Rolling
Minor artifact packages absent in the isolated checkout. The final runtime gate
also executes their two test modules read-only against the existing packages.
The other three skips are Windows POSIX/symlink limitations. Exact test names,
reasons, durations and final source/test hashes are in the
[machine-readable hotfix evidence](evidence/SPRINT_18E_ACCEPTANCE_HOTFIX.json).

Original integration counts remain historical in
[the Sprint 18E report](SPRINT_18E_EXECUTION_REPORT.md). Startup instructions,
capability matrix, context assumptions and pending manual checklist are in
[API mode](../API_MODE.md). No full Comparison Report or Powertrain Scenario
migration is claimed.
