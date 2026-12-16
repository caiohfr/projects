# Sprint 18B — Engineering Endpoints Execution Report

Date: 2026-12-15

Branch: `sprint-18b-engineering-endpoints`

Approved baseline: `481ae2d5a50c40a618e5854dc74021d75b1d66f6`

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
- Roadload and Load Case focused regressions: `82 passed`, `13 subtests passed`
  in 1.60 seconds.
- Ruff lint and format for the API and new tests: PASS.
- Pre-execution protected database SHA-256:
  `cc27cdf22ae189e39f9f45609ccd23c650e822bb20655c552ff2bd89d97f4262`.
- Pre-execution protected model SHA-256:
  `6826516f4fb256b9765958d52974df0660a6c585c5e56ae9b5f7a443ed2aee2d`.

The complete regression, eight-stage quality gate, distribution inspection,
source Uvicorn smoke and installed-wheel smoke are pending the reviewable
implementation commit. Their actual results will replace this paragraph; no
prior count will be presented as fresh execution.

## Contract coverage

**[EXECUTED]** Tests cover TOTAL/NET profile equivalence, unavailable NET,
alignment and signed series; unmodified/component Roadload results and warnings;
all Load Case modes, sweep limit, dynamic mass effect, constant-speed behavior,
grade, trailer, ambient, rolling and unavailable tire provenance; JSON validity,
sanitized errors, no SQLite access, independent requests and OpenAPI generation.

**[STATIC]** The baseline context deliberately excludes Tire DB identifiers.
Database-dependent tire resolution is deferred and documented in the 18B spec;
the existing Core reports `UNAVAILABLE` rather than receiving invented inputs.

