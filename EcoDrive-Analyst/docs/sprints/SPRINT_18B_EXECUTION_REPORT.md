# Sprint 18B — Engineering Endpoints Execution Report

Date: 2026-12-15

Branch: `sprint-18b-engineering-endpoints`

Approved baseline: `481ae2d5a50c40a618e5854dc74021d75b1d66f6`

Executable evidence commit: `e7fc6214ea050e0423c3c94608ca6405bcc6158b`

## Outcome

**[EXECUTED]** Three stateless engineering endpoints were added on top of the
merged Sprint 18A API. Focused HTTP tests prove direct equivalence with the
canonical Vehicle Demand, Roadload and Load Case Core owners.

**[STATIC]** No physical formula, Core contract, database schema, dependency pin
or persistence behavior was changed. The API imports neither Streamlit nor the
database module.

**[PRIOR EVIDENCE]** Sprint 18A established the Windows 64-bit / CPython 3.11,
EcoDrive 0.7.2 distribution baseline. Sprint 17 remains deferred.

## Executed evidence to date

- New and existing API/package tests: `41 passed` in 4.42 seconds.
- New Sprint 18B API tests alone: `19 passed` in 2.29 seconds.
- Roadload and Load Case focused regressions: `82 passed`, `13 subtests passed`
  in 1.60 seconds.
- Ruff lint and format for the API and new tests: PASS.
- Pre-execution protected database SHA-256:
  `cc27cdf22ae189e39f9f45609ccd23c650e822bb20655c552ff2bd89d97f4262`.
- Pre-execution protected model SHA-256:
  `6826516f4fb256b9765958d52974df0660a6c585c5e56ae9b5f7a443ed2aee2d`.

**[EXECUTED]** The independent complete regression passed with `2146 passed`,
`10 skipped`, `190 subtests passed` and zero failures in 494.69 seconds. Three
pre-existing invalid-escape deprecation warnings came from `pages/home_page.py`.

**[EXECUTED]** The integrated quality gate passed all eight mandatory stages:
supported runtime, dependency integrity, Ruff lint, Ruff format, full
regression, mandatory canonical ML inference, distribution build and artifact
inspection. Its independent regression repeated `2146 passed`, `10 skipped`
and `190 subtests passed`. The ML stage emitted
`MANDATORY_TEST_EXECUTED=YES`.

**[EXECUTED]** A real Uvicorn source process returned HTTP 200 for health,
OpenAPI and all three new endpoints. The TOTAL profile contained 2139 aligned
points. A separate Uvicorn process launched outside the checkout from the
installed wheel loaded `src.vde_api.main` from `site-packages`; NET profile,
Roadload and five-point Speed Sweep calls all returned HTTP 200.

The persistent reviewed artifacts were:

| Artifact | Size (bytes) | Members | SHA-256 |
| --- | ---: | ---: | --- |
| `ecodrive_analyst-0.7.2-py3-none-any.whl` | 1,088,730 | 224 | `9f29ff4661963cb44302962327e89c3616b14530e6541b5853b2e25f9137b298` |
| `ecodrive-analyst-0.7.2.tar.gz` | 981,852 | 255 | `7d823209568ee80f8189559615e3ac5dcce149d06ff668cac10355deead39a6b` |

Both contain the seven `src.vde_api` modules and all five canonical cycle
resources. No dependency pin changed.

## Contract coverage

**[EXECUTED]** Tests cover TOTAL/NET profile equivalence, unavailable NET,
alignment and signed series; unmodified/component Roadload results and warnings;
all Load Case modes, sweep limit, dynamic mass effect, constant-speed behavior,
grade, trailer, ambient, rolling and unavailable tire provenance; JSON validity,
sanitized errors, no SQLite access, independent requests and OpenAPI generation.

**[STATIC]** The baseline context deliberately excludes Tire DB identifiers.
Database-dependent tire resolution is deferred and documented in the 18B spec;
the existing Core reports `UNAVAILABLE` rather than receiving invented inputs.

## Integrity and evidence

**[EXECUTED]** Post-verification hashes matched the accepted values exactly:

- database: `cc27cdf22ae189e39f9f45609ccd23c650e822bb20655c552ff2bd89d97f4262`;
- model: `6826516f4fb256b9765958d52974df0660a6c585c5e56ae9b5f7a443ed2aee2d`.

The sanitized machine-readable record is
`docs/sprints/evidence/SPRINT_18B_QUALITY_GATE.json`. Raw local output and
temporary build artifacts are not committed because they contain local paths
or are reproducible binaries.
