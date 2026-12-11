# Sprint 16E — Quality Gates and Technical Stabilization

## Status and boundary

Sprint 16E converts the Sprint 16D diagnostics into an enforceable,
CI-independent release-candidate gate. It resolves deterministic fixture
failures, the approved Ruff baseline, formatting debt, runner safety gaps and
the remaining unsafe ML deserialization path.

This sprint does not change engineering formulas, numerical tolerances,
persistence schemas, public namespaces or the canonical ML model. PROD and
STAGING databases are outside every automated test path. The Sprint 15 visual
release gate remains pending.

## Approved Ruff scope

The scope inherited from Sprint 16D is exactly `app.py`, `pages/`,
`src/vde_core/`, `src/vde_app/`, `capabilities/technical_research/` and
`scripts/dev.py`. Historical scripts other than `scripts/dev.py`, datasets,
notebooks, ETL, models, generated outputs and embedded research tests are not
reformatted. Intentional compatibility exports use narrow exceptions; no rule
family is disabled.

## Deterministic fixture contract

Tests may read only a disposable synthetic QA database or committed,
reviewable public-evidence fixtures. Runtime selection is explicit through
`ECO_DRIVE_DB_PATH`, `ECO_DRIVE_QA_DB_PATH` and `ECODRIVE_QA_MODE`. Legacy
fixture behavior is opt-in and must not be inferred from an empty local DB.

Recovered Sprint 12 fixtures retain source hashes and expected cardinality.
The Phase A fixture materializes temporary SQLite from committed JSONL/CSV; no
database is committed as a test fixture.

## ML trust boundary

The normal loader deserializes only the manifest-declared canonical artifact
after trusted-location, size, SHA-256, Python and package-version checks.
Arbitrary explicit paths return `untrusted_artifact_rejected` before any
pickle/joblib operation. Callable predictor injection remains available for
deterministic tests without deserializing a path.

The verified runtime is 64-bit Windows with CPython 3.11. Native Linux
compatibility remains an explicit future requirement.

## Quality-gate contract

Canonical interfaces:

```powershell
python scripts/dev.py --venv .venv quality-gate
.\dev.ps1 --venv .venv quality-gate
make PYTHON=.venv/Scripts/python.exe quality-gate
```

Mandatory gates:

1. supported runtime;
2. `pip check` and exact lock pins;
3. Ruff lint;
4. Ruff format check;
5. full `tests/` regression against disposable synthetic DB;
6. canonical ML integrity and reference inference;
7. wheel/sdist build in fresh temporary output;
8. distribution content inspection.

The JSON summary records every gate's command list, status, duration and exit
code. Status is `PASS`, `FAIL` or `NOT_RUN`. A mandatory failure preserves a
nonzero exit code; later gates are `NOT_RUN`, never PASS.

## Acceptance criteria

- all 15 historical failures pass without weakened assertions;
- zero Ruff findings and formatting discrepancies in the approved scope;
- formatting preserves AST semantics;
- untrusted ML paths are rejected before deserialization;
- canonical reference prediction is unchanged;
- integrated PowerShell gate reports overall PASS;
- protected database/model hashes remain unchanged;
- every skip is reviewed and documented.
