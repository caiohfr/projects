# Sprint 18B.1 — Engineering API Portability & Contract Verification

Date: 2026-12-16

Branch: `sprint-18b1-api-contract-hardening`

Approved baseline: `1c48a31b900f1eb602b4b55bef1b335a74d76eae`

Executable correction commit: `d94daa8e6421d2fb754466141f8f9ba539df581f`

## Outcome

**[EXECUTED]** The narrow corrective package passed. The missing RRC prior
resource was reproduced from an installed wheel outside the source checkout,
packaged without changing its 256 CSV rows, and verified through real HTTP and
direct Core execution. No physical equation, prior-table value, database
schema, dependency pin or frozen Core contract changed.

## RRC prior portability

**[EXECUTED — BEFORE]** The baseline wheel loaded
`src.vde_core.rolling_rrc_prior` from `site-packages`, resolved the prior path
outside the installed package, found no CSV, and returned sanitized HTTP 500.
The internal cause was `FileNotFoundError` for
`data/standards/vde_defaults_by_category_trans_elec.csv`.

**[IMPLEMENTED]** The existing canonical CSV is now mirrored under
`src/vde_core/resources/standards/`, already covered by the Sprint 16 package
data strategy. `DEFAULT_RRC_PRIOR_PATH` resolves that packaged resource.
Source, wheel and sdist were parsed as CSV and each contained the same 256 rows.

**[EXECUTED — AFTER]** A dedicated API environment outside the checkout was
force-reinstalled from the corrected wheel and launched with Uvicorn. The
scenario used no vehicle-specific RRC or Tire DB identifiers, an explicit mass
change to 2,000 kg, and the discriminants `Midsize Cars / BEV / AUTOMATIC / 1
gear`. It returned HTTP 200 with:

- correction status `APPLIED`;
- source `RULE_ESTIMATED`;
- rule key `Midsize Cars|BEV|SS`;
- RRC `8.73 N/kN`;
- delta ABC `(30.47789140200001 N, 0.030477891402000024 N/kph, 0.0 N/kph²)`;
- exact HTTP/Core equality for the reported RRC and delta ABC.

Focused source-tree tests also proved `UNAVAILABLE` for an intentionally
incompatible/generic prior and `DISABLED` when the estimated prior is off.

## Boundary and semantic verification

**[EXECUTED]** Speed Sweep accepted exactly 500 points with a strictly positive
start, rejected 501 points through the canonical point limit, and rejected a
client `max_points` above 500 at schema validation. No off-by-one defect was
reproduced, so the frozen Core limit was not modified.

**[EXECUTED]** The Roadload test demonstrates current Core behavior: a named
`improve_pct` change scales aggregate `roadload_total`. Documentation no longer
describes that input as an isolated physical-component improvement. The
Roadload operating trailer flag was also verified to emit its warning without
applying the Load Case trailer physics.

**[EXECUTED]** GVWR and GCWR HTTP results matched direct canonical Core results,
including scenario mass, system mass, mass basis and steady-state points. The
tire-pressure unavailable path returned explicit `UNAVAILABLE` provenance and
a warning while a patched `sqlite3.connect` proved that no database connection
was attempted.

Static inspection found that an unexpected mocked `ValueError` at the Roadload
API boundary would be classified as a domain HTTP 422; the focused regression
demonstrates the corrected HTTP 500 behavior. A separate unexpected `TypeError`
at the Load Case boundary is retained as a sanitized-500 guard. The API now
maps a built-in exception to a domain 422 only when its traceback originates in
`src.vde_core`; unexpected boundary/runtime exceptions remain sanitized HTTP
500. The response envelope and known Core-domain 422 behavior are unchanged.

## Verification results

| Verification | Result |
| --- | --- |
| New 18B.1 plus existing 18B focused tests | `30 passed` |
| Existing 18A/18B plus 18B.1 API/package tests | `52 passed` |
| Existing 18A/18B tests within that run | `41 passed` |
| Integrated established regression | `2157 passed`, `10 skipped`, `190 subtests passed` |
| Mandatory quality gate | `8/8 PASS` |
| Mandatory ML inference | PASS, `MANDATORY_TEST_EXECUTED=YES` |
| Wheel/sdist inspection | PASS |
| Installed-wheel RRC scenario | HTTP 200, HTTP/Core equal |

The integrated gate executed at the correction commit. Its eight stages were
supported runtime, dependency integrity, Ruff lint, Ruff format, full
regression in a disposable QA database, mandatory canonical ML inference,
distribution build and distribution inspection. Three pre-existing invalid
escape deprecation warnings remained in `pages/home_page.py`; there were no
unexplained failures.

The persistent verification build contained 225 wheel members and 256 sdist
members. Both artifacts contained the RRC prior CSV. Their local reproducible
build hashes are recorded in the machine evidence; the gate independently
built and inspected a second temporary artifact pair.

## Integrity and limitations

Post-execution hashes matched the accepted protected values:

- database `data/db/eco_drive.db`:
  `cc27cdf22ae189e39f9f45609ccd23c650e822bb20655c552ff2bd89d97f4262`;
- model `models/powertrain_scenario_ml.joblib`:
  `6826516f4fb256b9765958d52974df0660a6c585c5e56ae9b5f7a443ed2aee2d`.

The API remains local and stateless. Linked Tire DB resolution, Quick Scenario,
Powertrain, database endpoints, Docker, authentication and Sprint 17
cross-platform work remain outside this corrective package. The Roadload
endpoint still does not implement trailer physics; callers requiring that model
must use Load Case.

Sanitized machine-readable evidence is stored at
`docs/sprints/evidence/SPRINT_18B1_QUALITY_GATE.json`. Raw gate output and build
artifacts remain uncommitted because they are reproducible and contain local
paths.
