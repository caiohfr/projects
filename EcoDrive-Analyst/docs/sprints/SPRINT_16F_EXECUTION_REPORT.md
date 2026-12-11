# Sprint 16F — Distribution Closure Execution Report

Date: 2026-12-10

Branch: `sprint-16f-distribution-closure`

Approved base: `046a19797c03da357e3b08390f2e2ddd878ccd28`

Final executable commit: `c1a9d6d9b842c41df8c6af1f517cb562549ff6cb`

## Result

**[EXECUTED]** Sprint 16F passed its Windows/CPython 3.11 closure criteria. All eight mandatory gates passed, the installed engineering core ran outside the checkout, the external trusted ML workflow passed, and the protected database and model hashes were unchanged.

**[STATIC]** No physical formula, tolerance, persistence schema, public namespace, dependency pin, or canonical model was changed. The only runtime correction packages the already canonical inertia-class CSV so `qa_mock_data` can construct deterministic requests from an installed wheel.

## F1 — Clean-checkout development validation

**[EXECUTED]** An isolated worktree was created from the approved `origin/main`. A fresh environment outside the repository installed the exact development lock: 125 locked distributions and 126 installed distributions including the editable project, with zero mismatches and zero import errors. `pip check` and `doctor --verify-pins` passed on CPython 3.11.9 / Windows 64-bit.

The final integrated quality gate ran at the executable commit and passed 8/8:

| Gate | Result | Duration (s) |
| --- | --- | ---: |
| Supported runtime | PASS | 0.195 |
| Dependency integrity | PASS | 24.229 |
| Ruff lint | PASS | 1.802 |
| Ruff format | PASS | 0.558 |
| Full regression | PASS | 519.710 |
| Mandatory canonical ML reference | PASS | 8.782 |
| Distribution build | PASS | 30.937 |
| Distribution inspection | PASS | 0.462 |

**[EXECUTED]** Collection after the gate found 2,115 tests. Relative to the accepted 16E baseline, the three new non-skipped packaging/tooling regressions yield 2,105 passed, 10 documented skips, and the existing 190 passing subtests. Exit code was zero; no mandatory test was skipped.

## F2 — Artifacts and reconstruction

**[EXECUTED]** The primary artifacts and the independently rebuilt wheel were produced from the final executable commit. Both wheels contain 217 archive members. Excluding only wheel `RECORD`, all 216 functional members have identical names and bytes.

| Artifact | Size (bytes) | SHA-256 |
| --- | ---: | --- |
| `ecodrive_analyst-0.7.2-py3-none-any.whl` | 1,079,478 | `accfdb09e83a030e5aead5803efb284050d306fb71c03547862c6a1bb44d89e3` |
| `ecodrive-analyst-0.7.2.tar.gz` | 974,399 | `b895a940c30e37e43e96987f0a19fc729ed8554cc712707c7da4532a22478f02` |
| wheel rebuilt from sdist | 1,079,478 | `618be9c842dd1342d704c6cf7622678d3a250dc7e6bb79820e1b37d5e217d248` |

The archive hashes differ because reproducible archive timestamps are not an established contract. The functional-content digest is `31ccb86b64f2fc0023947793eb71e21858bb42f050aa9390a1519fc496a49fa9`.

**[EXECUTED]** The inspector confirmed all five cycles and rejected forbidden database, serialized-model, notebook, credential, test, script, and unrelated data boundaries.

## F3 — Independent installation

**[EXECUTED]** Fresh base and ML environments were created outside the repository. Each installed its approved hash-locked profile and then the wheel with `--no-deps`. Both passed `pip check`, exact-pin verification, and site-packages origin checks. Neither `PYTHONPATH` nor `sys.path` was modified.

Base validation passed with Streamlit, Plotly, joblib, scikit-learn, and XGBoost absent. All five cycles loaded; `FTP75_HWFET` retained 2,139 rows. The deterministic reference remained:

- distance: `28.497 km`;
- TOTAL: `0.29647580978462595 MJ/km`;
- NET: `0.2865426973814091 MJ/km`;
- positive tractive energy: `8.448671151432485 MJ`.

The first installed probe reproduced a missing inertia-table resource. The narrow correction copied the existing canonical CSV into package resources and changed only its resolved path. Forty-one focused tests plus 32 subtests passed after correction.

ML validation loaded the unchanged model from an explicit external trusted root. Manifest verification passed and reference inference remained `6.212344646453857 L/100 km`, `7.804624557495117` urban, `4.317347526550293` highway, and `143.50516133308412 gCO2/km`.

## Integrity and evidence

**[EXECUTED]** Protected hashes before and after:

- database `data/db/eco_drive.db`: `cc27cdf22ae189e39f9f45609ccd23c650e822bb20655c552ff2bd89d97f4262`;
- model `models/powertrain_scenario_ml.joblib`: `6826516f4fb256b9765958d52974df0660a6c585c5e56ae9b5f7a443ed2aee2d`.

Public evidence contains no user-local absolute paths:

- `evidence/SPRINT_16F_FINAL_QUALITY_GATE.json`;
- `evidence/SPRINT_16F_DISTRIBUTION_MANIFEST.json`;
- `evidence/SPRINT_16F_INSTALLED_PACKAGE_VALIDATION.json`.

## Limitations

**[STATIC]** Full installed Streamlit operation was not required or claimed. The app remains source-tree operated. Databases and the ML artifact remain external. Linux, POSIX tooling, Docker, CI, automated artifact retention, deployment configuration, external resource orchestration, and multiuser database-state architecture remain Sprint 17 work. Sprint 15 visual acceptance remains pending.
