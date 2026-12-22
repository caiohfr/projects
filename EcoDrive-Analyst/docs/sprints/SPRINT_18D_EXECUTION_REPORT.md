# Sprint 18D — Data Access Layer and Trusted ML Integration

Date: 2026-12-22

Branch: `sprint-18d-data-access-ml`

Approved baseline: `41715c3f5e2916ced4f76365adb7ceb7fdc603ed`

Executable implementation commit: `e92f9bc1e47a067b81b7012506e439aa33d3c273`

## Outcome

**[EXECUTED]** Sprint 18D delivered an injected read-only SQLite boundary,
VDE/FuelCons/Tire/Component data endpoints, repository-backed Quick Scenario,
and trusted ML inference using the committed canonical artifact. Existing
stateless endpoints and Streamlit defaults remain compatible.

**[STATIC]** The API contracts expose no client-controlled database path,
table name, raw SQL, model path, artifact, or callable. Repository statements
are internally selected and parameterized. No write, initialization, migration,
seed, or mock-substitution path is reachable from the new HTTP reads.

No physical equation, database schema, dependency pin, protected database,
or model artifact was changed.

## Logical delivery

| Stage | Commit | Result |
| --- | --- | --- |
| 18D.1 repository infrastructure | `22e2c24f` | Explicit DI, SQLite read-only/query-only access, concurrent isolation tests. |
| 18D.2 data endpoints | `cbee4521` | Typed list/detail resources, filters, pagination, deterministic ordering, sanitized errors. |
| 18D.3 repository scenarios | `5454a4a0` | Canonical `vde:`/`fc:` resolution, Tire DB, PSE and combined efficiency without duplicated formulas. |
| 18D.4 trusted ML | `e92f9bc1` | Verified server-owned model assets, explicit peers, installed-wheel inference and path sanitation. |

The Sprint 18C specification was also corrected to describe the actual
`manual_imported` contract: explicit imported outputs plus source provenance,
not a Vehicle Demand input that the canonical method does not consume.

## Verification performed

| Verification | Executed result |
| --- | --- |
| Combined focused Sprint 18D tests | `37 passed` in 10.60 s |
| Related repository scenario tests | `183 passed` |
| Related ML/API tests | `89 passed` |
| Complete integrated regression | `2242 passed`, `10 skipped`, `190 subtests passed` in 455.60 s |
| Mandatory quality gate | `8/8 PASS` |
| Mandatory ML reference | PASS; `MANDATORY_TEST_EXECUTED=YES` |
| Dependency integrity (`pip check` included) | PASS |
| Ruff lint and format | PASS |
| Distribution build and inspection | PASS |
| Independently installed-wheel ML request | HTTP 200, canonical inference executed |

Focused coverage includes two concurrently configured repositories, read-only
enforcement, invalid identities, missing records, unavailable resources,
repository Quick parity, source immutability, real artifact inference, response
path sanitation, and finite JSON serialization.

The independently installed wheel was loaded outside the source checkout. Its
ML request returned `6.753773212432861 L/100 km` and
`156.0121612071991 gCO2/km`, with capability executed and model version
`notebook_export_20260630T030228Z`.

The first local distribution inspection exposed that the established inspector
also rejected the harmless sdist directory entry `models`. The allowlist was
narrowed to the exact trusted package directory and four expected entries;
the final quality-gate run then passed all eight gates. There were no
unexplained failures in the final run.

## Distribution and integrity

| Artifact | Members | Size | SHA-256 |
| --- | ---: | ---: | --- |
| `ecodrive_analyst-0.7.2-py3-none-any.whl` | 234 | 6,959,004 bytes | `2e730efbe3f1f0e68f0d475169dd96c14f4692c9340489b2a7c2935ea2c8ce3f` |
| `ecodrive-analyst-0.7.2.tar.gz` | 266 | 6,698,485 bytes | `c3f202c52739179997683c49250b083b5a58c6a79e83c88dbf53909b3914c708` |

Protected hashes remained unchanged:

- `data/db/eco_drive.db`:
  `cc27cdf22ae189e39f9f45609ccd23c650e822bb20655c552ff2bd89d97f4262`
- `models/powertrain_scenario_ml.joblib`:
  `6826516f4fb256b9765958d52974df0660a6c585c5e56ae9b5f7a443ed2aee2d`

Sanitized machine-readable evidence is stored in
`docs/sprints/evidence/SPRINT_18D_QUALITY_GATE.json`. Raw command lines, local
paths, interpreter paths, temporary installations, build products, and egg
metadata are intentionally excluded from version control.

## Limitations

- API repository configuration remains a server deployment responsibility.
- The data boundary is deliberately read-only; persistence remains out of scope.
- ML inference requires both verified model resources and explicitly injected
  repository peer data; absence is reported instead of bypassed.
- Authentication, Docker, schema redesign, and broader API domains remain out
  of scope.
