# Sprint 18A — API Foundation Execution Report

Date: 2026-12-11

Branch: `sprint-18a-api-foundation`

Approved baseline: `62bf710fdedf37a50882391dafc9aaf4b4c8b1fe`

Executable evidence commit: `7bd8cec525484747262283c154a24390a992b9c3`

## Outcome

**[EXECUTED]** The first EcoDrive FastAPI vertical slice passed its Windows
64-bit / CPython 3.11 acceptance criteria. HTTP validation calls the existing
Vehicle Demand Core and returns typed JSON without Streamlit state or database
writes. Source-tree and installed-wheel HTTP smokes reproduced the canonical
VDE-QA-001 TOTAL and NET results.

**[STATIC]** No engineering formula, Core contract, persistence schema,
protected database or ML artifact was changed. The dependency direction is
`vde_api → vde_core`; the Core has no API-framework dependency.

**[PRIOR EVIDENCE]** Sprint 16F supplied the approved packaging and quality-gate
baseline. This report does not convert its Windows results into Linux,
container, public-deployment or multiuser claims.

## API and engineering behavior

**[EXECUTED]** Twenty-two focused API/package tests passed. They cover startup,
health, metadata, cycle catalog, malformed and incompatible input, unknown
cycle, nonfinite values, positive mass, extra fields, unsupported contract
version, optional NET, TOTAL/NET separation, zero versus unavailable, signed
roadload coefficients, sanitized errors, absence of Streamlit/database imports,
no SQLite access, JSON validity and API/Core numerical equivalence.

The VDE-QA-001 HTTP result matched direct Core execution:

- distance: `28.497 km`;
- TOTAL: `0.29647580978462595 MJ/km`;
- NET: `0.2865426973814091 MJ/km`;
- positive tractive energy: `8.448671151432485 MJ`.

**[EXECUTED]** A real Uvicorn process bound only to `127.0.0.1` returned 200
for `/health`, `/openapi.json` and `/api/v1/vehicle-demand/calculate`. The
installed-wheel smoke was launched outside the checkout; module origin was
the isolated environment's `site-packages`, and it reproduced the same TOTAL
and NET values.

## Dependency and distribution evidence

**[EXECUTED]** The clean full profile contained 130 locked distributions plus
the editable project. `pip check`, exact-pin verification and all required
imports passed with zero mismatch and zero import error. The clean API profile
verified 22 locked distributions, installed the wheel with `--no-deps`, and
passed the same checks. FastAPI 0.167.0, Uvicorn 0.56.0 and the existing
Pydantic 2.13.5 are isolated in the `api` extra. HTTPX remains at the existing
compatible 0.28.1 development/test pin.

**[EXECUTED]** The unchanged base lock contains no FastAPI, Pydantic, Uvicorn,
Streamlit or XGBoost pin. A clean base wheel probe confirmed that canonical
Core calculation remains available without those optional packages.

The reviewed artifacts contain `src/vde_api` and all five cycle resources:

| Artifact | Size (bytes) | Members | SHA-256 |
| --- | ---: | ---: | --- |
| `ecodrive_analyst-0.7.2-py3-none-any.whl` | 1,083,566 | 222 | `e49d310de4250a215e87f1f46280c19c8a9d2f3d4cf19f65470a32b05fd0c239` |
| `ecodrive-analyst-0.7.2.tar.gz` | 977,476 | 253 | `79fee15b660f452c7b97ef804f45ef2fa47ad1a79e7295ddfcdeeb3df2d16fff` |

## Regression and quality gate

**[EXECUTED]** The independent established regression passed:

- `2127 passed`;
- `10 skipped` (documented baseline skips);
- `190 subtests passed`;
- zero failures;
- 672.79 seconds.

The integrated gate then passed all eight mandatory stages. Its second full
regression produced the same counts in 591.08 seconds. Mandatory canonical ML
inference executed and emitted `MANDATORY_TEST_EXECUTED=YES`; it was not a
skip. Ruff checked 221 maintained-runtime files. Build and distribution
inspection passed.

Reviewable sanitized evidence is stored in
`docs/sprints/evidence/SPRINT_18A_QUALITY_GATE.json`. The raw local gate output
was not committed because it contains developer-local paths.

## Integrity

**[EXECUTED]** Protected hashes after all tests and builds match the accepted
baseline:

- database: `cc27cdf22ae189e39f9f45609ccd23c650e822bb20655c552ff2bd89d97f4262`;
- model: `6826516f4fb256b9765958d52974df0660a6c585c5e56ae9b5f7a443ed2aee2d`.

All regression database activity used disposable synthetic QA databases.

## Deferred limitations

No authentication, authorization, public exposure, database endpoint,
multiuser state, per-second profile response, Docker, Linux lock, CI/CD,
manual browser acceptance or public-deployment readiness is claimed. Sprint 17
remains deferred, and the Sprint 15 visual acceptance item remains pending.
