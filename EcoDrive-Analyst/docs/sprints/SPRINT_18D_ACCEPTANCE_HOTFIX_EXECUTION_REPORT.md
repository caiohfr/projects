# Sprint 18D Acceptance Hotfix — Execution Report

Date: 2026-12-24

Branch: `sprint-18d-acceptance-hotfix`

Approved baseline: `fd648cd9936c0874755c165986b965c7b6b8996e`

Implementation commit: `8f15cdc98cacafb1645c5faac919ef71bda6bc0b`

## Outcome

**[EXECUTED]** The focused acceptance hotfix normalizes component-domain
filters to the canonical Sprint 12 storage values, preserves all four canonical
ML peer filters, removes nested global database fallback from repository-backed
tire and benchmark PSE resolution, and injects trusted ML configuration and
repository peers into Quick Scenario recommendations.

**[STATIC]** Legacy/Streamlit callers retain their established default lookup
behavior. Repository-backed HTTP paths pass explicit lookup functions and
explicit missing values through the existing Core adapters. No physical
equation, database schema, dependency pin, model behavior, or persistence path
was changed.

## Reproduced findings and corrections

| Finding | Baseline reproduction | Correction and proof |
| --- | --- | --- |
| Component domains | Lowercase API filters did not match canonical uppercase `component_domain` values. | API values are translated only for the canonical column; legacy `domain` fixtures remain compatible. Tests use the Sprint 12 `component_db` shape and uppercase records. |
| ML peer contract | Repository filtering could silently omit an unavailable requested filter. | Legislation, electrification, category, and excluded VDE ID are all applied or the repository reports an explicit contract error. Injected/API confidence and peer-analysis outputs match the existing Core path. |
| Nested tire lookup | An explicitly missing repository Tire DB record could enter the global lookup. | The canonical resolver accepts an injected lookup; repository Quick Scenario supplies it and never falls back globally. |
| Benchmark PSE | An explicitly missing repository benchmark could enter the global VDE lookup. | Omitted legacy input is distinguished from explicit repository absence; explicit absence stays unavailable. |
| Quick Scenario ML | Trusted assets and repository peers were not propagated into nested ML recommendation resolution. | Server-owned trusted root and filtered peers are injected. Missing assets or repository capability return structured unavailability warnings. |

## Executed verification

| Verification | Result |
| --- | --- |
| Focused acceptance tests | `7 passed` |
| Related API/Core regression selection | `169 passed` in 55.89 s |
| Complete integrated regression | `2249 passed`, `10 skipped`, `190 subtests passed` in 524.47 s |
| Mandatory quality gate | `8/8 PASS` |
| Mandatory ML reference | PASS; `MANDATORY_TEST_EXECUTED=YES` |
| Dependency integrity (`pip check` included) | PASS |
| Ruff lint and format | PASS |
| Distribution build and inspection | PASS |
| Independently installed-wheel data endpoint | HTTP 200; one bounded record returned |
| Independently installed-wheel repository Quick Scenario | HTTP 200; `vde:900001`; `all_ready=true` |
| Independently installed-wheel trusted ML | HTTP 200; capability `executed`; integration `available` |

The installed-wheel smoke ran outside the source checkout with only the wheel
installation on `PYTHONPATH`. It loaded `src/vde_api/main.py` from that isolated
installation and executed model version `notebook_export_20260630T030228Z`.
Responses were serialized with finite JSON values.

Focused coverage also proves two concurrent API instances retain distinct
repositories, canonical QA fixtures are read only, explicit PSE acceptance and
Technology Deltas remain supported, missing records do not trigger global
lookups, and trusted ML unavailability is structured rather than fabricated.

## Distribution and integrity

| Artifact | Members | Size | SHA-256 |
| --- | ---: | ---: | --- |
| `ecodrive_analyst-0.7.2-py3-none-any.whl` | 234 | 6,959,847 bytes | `010303f877b15289e58a03b67852f4fef8e5b1d9306b851cc6a2a44d2e2c02e4` |
| `ecodrive-analyst-0.7.2.tar.gz` | 266 | 6,699,210 bytes | `b9d275cdf4900785aa79acf34aedff38d75cbc2a64e4c91edcaf89cc1eea4972` |

Protected hashes before and after verification are identical:

- `data/db/eco_drive.db`:
  `cc27cdf22ae189e39f9f45609ccd23c650e822bb20655c552ff2bd89d97f4262`
- `models/powertrain_scenario_ml.joblib`:
  `6826516f4fb256b9765958d52974df0660a6c585c5e56ae9b5f7a443ed2aee2d`

Sanitized machine-readable evidence is stored in
`docs/sprints/evidence/SPRINT_18D_ACCEPTANCE_HOTFIX_QUALITY_GATE.json`. Local
paths, command lines, interpreter paths, temporary databases, and build
directories are excluded from version control.

## Preserved constraints and limitations

- Physical equations, the verified model artifact, protected databases,
  database schemas, dependency pins, and Streamlit behavior are unchanged.
- Repository and trusted-model configuration remain server responsibilities.
- Explicit absence is not replaced by global or mock data.
- Authentication, persistence, migrations, and new engineering behavior remain
  outside this focused acceptance hotfix.
