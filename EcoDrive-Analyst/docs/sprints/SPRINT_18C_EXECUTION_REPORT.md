# Sprint 18C — Quick Scenario & Powertrain Services

Date: 2026-12-16

Branch: `sprint-18c-scenario-services`

Approved baseline: `49481d21d749530f8c56ad85a96bbfbde1cc5d5e`

Executable implementation commit: `487428d80d37e32ef8df8c21e1080accb5adb0d9`

Sprint 18C.1 correction commit: `021e89a8fa09b7f0ff203a7efcd4b764bfae4009`

## Outcome

**[EXECUTED]** The three Sprint 18C endpoints were implemented as strict,
stateless translations over the canonical Quick Scenario, Fuel Estimation and
System Scenario owners. No physical formula, database schema, dependency pin,
model artifact or persistence path changed.

**[STATIC]** The API exposes no database selector, save operation, client model
path, callable, regression runner or raw `model_options`. Repository-dependent
Quick Tire DB and combined efficiency paths are deliberately deferred.

**[EXECUTED - 18C.1]** The pre-merge acceptance patch aligned the transport
energy-basis matrix with the canonical Fuel Estimation contract, hardened
Quick Scenario identity consistency, converted `all_ready` to a JSON boolean,
made missing System proposal IDs sanitized HTTP 422 contract errors, reused
canonical Vehicle Demand deserialization and labeled client-supplied domain
configurations with existing `ASSUMED` provenance. No new formula or fallback
was introduced.

## Implemented behavior

- Quick Scenario resolves explicit VDE context for mass, aero and CURRENT
  tire transformations, returns readiness/provenance, canonical ABC/VDE and
  the frozen Vehicle Demand result, and never exposes the internal synthetic
  row.
- Powertrain executes canonical `physics_simple` and `manual_imported` modes.
  Trusted ML is represented honestly as structured unavailable because the
  current canonical path performs repository-backed peer analysis; arbitrary
  client artifacts are rejected.
- System Scenario wraps an already-resolved TOTAL/NET Vehicle Demand result,
  constructs typed domain states/proposals and delegates once to the canonical
  `run_system_scenario`/Energy Balance L0 path.
- Configuration-only changes retain `CONFIGURATION_ONLY` fidelity and do not
  fabricate a quantitative effect. Explicit direct assumptions and Technology
  Deltas retain canonical contribution provenance and ordering.

The complete capability/defer matrix is in
`docs/specs/SPRINT_18C_SCENARIO_SERVICES.md`.

## Verification

| Verification | Result |
| --- | --- |
| Sprint 18C.1 acceptance tests | `34 passed` |
| Combined Sprint 18C and 18C.1 tests | `48 passed` |
| Existing 18A/18B/18B.1 plus 18C/18C.1 API tests | `97 passed` |
| Related Quick/Powertrain/System Core tests | `324 passed` |
| Complete integrated regression | `2205 passed`, `10 skipped`, `190 subtests passed` |
| Mandatory quality gate | `8/8 PASS` |
| Mandatory ML reference inference | PASS, `MANDATORY_TEST_EXECUTED=YES` |
| Ruff lint and format | PASS |
| Distribution build and inspection | PASS |
| Independently installed-wheel three-endpoint smoke | HTTP `200,200,200` |

The complete 18C.1 regression used a disposable synthetic QA SQLite database
and finished in 738.05 seconds (gate stage: 741.348 seconds including command
overhead). No unexplained failure occurred.

The independent 18C.1 wheel smoke loaded `src.vde_api.main` from an isolated
temporary installation outside the source checkout. Quick Scenario with an
optional source ID, Powertrain `physics_simple` with `MANUAL_VALUE`, and System
Scenario `VDE_TOTAL` returned HTTP `200,200,200`. Quick `all_ready` was a JSON
boolean and every response passed finite JSON serialization.

## Distribution and integrity

The 18C.1 review build contained 227 wheel members and 258 sdist members,
including the scenario API modules and all established packaged resources.
The wheel was 1,098,343 bytes; the sdist was 990,860 bytes. Build hashes are
recorded in the machine-readable evidence but are not release identities
because local build metadata can make them non-reproducible across runs.

Protected hashes remained exactly unchanged:

- `data/db/eco_drive.db`:
  `cc27cdf22ae189e39f9f45609ccd23c650e822bb20655c552ff2bd89d97f4262`
- `models/powertrain_scenario_ml.joblib`:
  `6826516f4fb256b9765958d52974df0660a6c585c5e56ae9b5f7a443ed2aee2d`

Sanitized machine evidence is stored at
`docs/sprints/evidence/SPRINT_18C_QUALITY_GATE.json`. Raw gate output,
temporary environments and binary build artifacts are intentionally not
committed.

## Limitations and handoff

ML remains explicitly unavailable through this stateless API. The actual
canonical inference workflow includes repository-backed peer analysis;
Sprint 18D owns trusted ML execution, repository injection, artifact
configuration and the optional peer-analysis policy. Tire DB lookup and
combined Quick efficiency remain repository-bound. No database endpoints,
Quick Scenario persistence, Docker, authentication, Sprint 17 portability
work or new engineering model was started.
