# Sprint 16E — Quality Gates Execution Report

Date: 2026-12-10

Branch: `sprint-16e-quality-gates`

Base: `4c1966ded6cd2e9fcebd44ce3a42c43e6bf4afa7` (Sprint 16D / PR #27)

Implementation tip before evidence documentation:
`790ebb73fa711ad18c7077a1cc938af84141d3d9`

## 1. Result

**[EXECUTED]** Sprint 16E is implemented on its dedicated branch. No merge was
performed.

**[STATIC]** No physical formula, persistence schema, canonical model artifact or
engineering feature was changed. The Sprint 15 visual gate remains `PENDING`.

## 2. Pre-change baseline

**[EXECUTED]** The exact base produced `2070 passed, 15 failed, 7 skipped, 190 subtests
passed` in 688.94 s. Ruff reported 180 findings:

| Rule | Count | Rule | Count |
| --- | ---: | --- | ---: |
| F401 | 87 | E702 | 27 |
| F841 | 21 | E701 | 16 |
| E712 | 8 | F601 | 8 |
| E402 | 4 | F811 | 2 |
| E731 | 2 | F821 | 2 |
| E401 | 1 | F402 | 1 |
| F541 | 1 |  |  |

Formatting baseline: 142 files required formatting and 73 were clean.
Every listed Ruff rule has a final count of zero.

## 3. Historical failures

**[EXECUTED]** All 15 node IDs recorded in Sprint 16D were reproduced before modification
and then passed together (`15 passed in 14.56 s`). No assertion was weakened
and no failure became a skip.

| Failure group | Root cause and resolution |
| --- | --- |
| Comparison DB selector (2) | QA selection depended on local DB state. Page context now propagates explicit QA/legacy-fixture intent without reseeding canonical data. |
| Database Management UI (2) | Tests reached missing local tables. DB selection now honors the isolated QA path and explicit fixture boundary. |
| Research micropatch (7) | Approved child-task/evidence files were absent. Byte-identical public-evidence fixtures were recovered with SHA-256 provenance. |
| Phase A research (2) | Tests depended on user-local evidence/DB. A lossless committed extraction materializes disposable SQLite from JSONL/CSV. Expected 12 clusters, 28 groups, 131 tasks, 1,138 internal and 201 public records remain unchanged. |
| VDE Setup tire lookup (2) | Repository reads did not consistently receive isolated DB context. Adapters now propagate the explicit DB path/fixture mode. |

Source and extracted fixture hashes are recorded in the two fixture READMEs.
Original SQLite evidence was opened read-only/immutable.

## 4. Runner and data safety

**[EXECUTED]** Runner tests cover CPython 3.11/64-bit enforcement, real venv membership,
POSIX symlink invocation preservation, child exit propagation, QA DB override,
redirected clean-target rejection and tracked-file protection. PowerShell now
forwards `--venv` positionally and preserves the child status.

Regression uses a temporary `synthetic-qa.db` with all QA markers set only for
the pytest child. No PROD/STAGING target is selected.

## 5. Ruff and formatting

**[STATIC]** Final approved scope: `app.py`, `pages`, `src/vde_core`, `src/vde_app`,
`capabilities/technical_research`, `scripts/dev.py`.

- Ruff: zero findings.
- Format check: 215 files clean.
- AST comparison: 231 files, zero changed ASTs, zero parse errors.
- Historical scripts other than `scripts/dev.py`: restored to the base and
  absent from the final diff.

Lint corrections were isolated before formatting and reviewed for import side
effects, compatibility exports, duplicate keys and boolean-mask behavior.

## 6. ML safety

**[EXECUTED]** Untrusted `.joblib`, `.pkl` and `.pickle` paths are rejected before
`joblib.load`/`pickle.load`; mocks prove both loaders remain uncalled. Callable
predictor injection remains available. The canonical artifact is unchanged:

- size: 17,461,719 bytes;
- SHA-256: `6826516F4FB256B9765958D52974DF0660A6C585C5E56AE9B5F7A443ED2AEE2D`;
- Sprint 16C reference inference: PASS.

## 7. Skip review

**[EXECUTED]** The final suite reports 10 justified skips; none hides a failure:

1. POSIX invocation symlink creation unavailable under managed Windows.
2. Native POSIX venv smoke intentionally skipped on Windows.
3. Clean-target symlink creation unavailable under managed Windows.
4–6. Three Group Estimated v0 tests require the optional final package.
7. One Group Estimated v0 test requires its optional workbook.
8–9. Two Sprint 12 closure tests require the optional release DB.
10. One Sprint 12 closure test requires its optional workbook.

The formerly conditional stable-template parser test passed because the
versioned template was present. The three new platform skips explain the
increase from the seven-test baseline.

## 8. Integrated quality gate

PowerShell command:

```powershell
.\dev.ps1 --venv <isolated-venv> quality-gate --summary <json-path>
```

The machine JSON records eight mandatory gates with command, duration, status
and exit code. A negative unit test injects exit 23 into `pip check`: the gate
returns 23, records FAIL and marks every later stage NOT_RUN.

**[EXECUTED]** Final corrected-scope execution: **PASS**, with all eight mandatory gates
reporting exit code 0 and no `NOT_RUN` stage.

| Gate | Result | Duration |
| --- | --- | ---: |
| Supported runtime | PASS | 0.238 s |
| Dependency integrity | PASS; 125 locked, 126 installed, zero mismatches | 22.336 s |
| Ruff lint | PASS; zero findings | 0.296 s |
| Ruff format | PASS; 215 files clean | 0.232 s |
| Full isolated regression | PASS; 2,095 passed, 10 skipped, 190 subtests | 446.002 s |
| Canonical ML reference | PASS; 1 passed | 9.950 s |
| Fresh distribution build | PASS | 29.619 s |
| Distribution inspection | PASS | 0.381 s |

Fresh artifacts inspected before their temporary directory was removed:

| Artifact | Size | Members | SHA-256 |
| --- | ---: | ---: | --- |
| `ecodrive-analyst-0.7.2.tar.gz` | 973,977 | 244 | `127C384E277E4A89A7BAE172DEA29D67FB4F4109689DC3171EA4FAEFF6C75117` |
| `ecodrive_analyst-0.7.2-py3-none-any.whl` | 1,077,776 | 215 | `79AA0D3142D4AD815D3CA4479B6B3DD46B90A5B811F18189C6418A0F81310D71` |

Both contained all five required cycle resources. The machine-readable summary
was written outside the repository as `.s16e-quality-summary-final.json`.

### Commands executed

```powershell
python -m pytest tests/test_dev_cli_16d.py tests/test_dev_cli_16e.py tests/test_quality_gate_16e.py -q
python -m pytest tests/test_ml_artifact_safety_16e.py tests/test_ml_artifact_integrity_16c.py tests/test_ml_prediction.py -q
python -m ruff check app.py pages src/vde_core src/vde_app capabilities/technical_research scripts/dev.py
python -m ruff format --check app.py pages src/vde_core src/vde_app capabilities/technical_research scripts/dev.py
.\dev.ps1 --venv <isolated-venv> quality-gate --summary <json-path>
```

Focused results were `23 passed, 3 skipped` for the runner/gate tests and
`11 passed` for ML integrity/safety/prediction. The integrated command ran the
full regression and every subsequent release gate shown above.

## 9. Protected integrity

| Protected file | SHA-256 before and after |
| --- | --- |
| Worktree `data/db/eco_drive.db` | `CC27CDF22AE189E39F9F45609CCD23C650E822BB20655C552FF2BD89D97F4262` |
| User main `data/db/eco_drive.db` | `243AA746E456E68F9944EE140D24AF2595AF4252D3FDCB418F500C31364D52AB` |
| Canonical ML model | `6826516F4FB256B9765958D52974DF0660A6C585C5E56AE9B5F7A443ED2AEE2D` |

## 10. Remaining limits

- Locks and canonical ML runtime are verified only on 64-bit
  Windows/CPython 3.11; native Linux validation remains required.
- Optional historical release packages/workbooks remain external.
- Sprint 15 visual acceptance remains pending.
