# EcoDrive developer workflow

EcoDrive's shared operational interface is `scripts/dev.py`. `dev.ps1` and
the root `Makefile` are thin adapters to the same implementation; GNU Make is
optional and is not required on Windows.

## Supported environment and setup

The committed dependency locks are verified for 64-bit Windows and CPython
3.11. Linux and other Python versions fail explicitly for setup/lock rather
than resolving an uncommitted dependency graph.

Create or reuse an explicitly named environment:

```powershell
python scripts/dev.py --venv .venv setup
.\dev.ps1 doctor --verify-pins
```

`setup` installs `requirements/locks/dev-full-py311-windows.txt` with
`--require-hashes`, then installs `.[app,api,ml,research,etl,dev]` editable with
`--no-deps --no-build-isolation`, so even the editable build reuses the locked
toolchain. It does not upgrade freely, regenerate locks, delete an existing
environment or replace it when its interpreter is missing.

Global `--venv PATH` and `--python PATH` options must precede the command when
calling `scripts/dev.py` directly. The PowerShell wrapper automatically uses
`.venv\Scripts\python.exe` when present and otherwise delegates to `python`.

## Daily commands

| Command | Purpose |
| --- | --- |
| `help` | Show the complete command interface. |
| `doctor [--verify-pins]` | Report interpreter, platform, project and configuration; run `pip check`; optionally compare every full-lock pin. |
| `run [--db PATH]` | Launch the existing source-tree Streamlit application. |
| `run-api` | Launch the local engineering API on `127.0.0.1:8000`. Arguments after `--` are forwarded to Uvicorn. |
| `test` | Run the established `python -m pytest tests` regression scope. |
| `test-fast` | Run only the deterministic Sprint 16 tooling/packaging subset printed by the command. |
| `lint` | Run Ruff lint checks without modification. |
| `format-check` | Run Ruff format checks without modification. |
| `build [--output DIR]` | Build wheel and sdist with `build --no-isolation`. |
| `verify-artifacts [--dist-dir DIR]` | Reuse the Sprint 16B artifact inspector. |
| `verify-ml` | Verify the committed canonical ML artifact and runtime; arbitrary artifact paths are not accepted. |
| `lock [--profile NAME]` | Explicitly regenerate selected Windows locks using the Sprint 16C constraints. |
| `verify` | Run fast tests, lint, format check, ML verification, build and artifact inspection, stopping at the first failure. |
| `quality-gate [--summary PATH]` | Run every mandatory release-candidate gate and write a PASS/FAIL/NOT_RUN JSON summary. |
| `clean TARGET...` | Remove only named root outputs: `build`, `dist`, `egg-info`, `pytest-cache`. |

Arguments after `--` on `run`, `run-api`, `test` and `test-fast` are forwarded to the
underlying Streamlit, Uvicorn or pytest process. Every subprocess receives an argument
list and its exit status is returned to the caller.

Equivalent optional Make targets use `PYTHON` when configuration is needed:

```text
make PYTHON=python help
make PYTHON=.venv/Scripts/python.exe test-fast
make PYTHON=.venv/Scripts/python.exe quality-gate
```

PowerShell equivalent: `.\dev.ps1 --venv .venv quality-gate`.

## Test and data isolation

`test`, `test-fast`, the test phase of `verify`, and `quality-gate` create a new synthetic QA
SQLite database in a temporary directory and set `ECO_DRIVE_DB_PATH` only for
the child process. The database is discarded afterward. They never silently
select PROD or STAGING, and existing fixture failures remain visible.

The established regression is exactly `tests/`. `test-fast` is not a release
gate and currently selects:

- `tests/test_dev_cli_16d.py`
- `tests/test_dev_cli_16e.py`
- `tests/test_dependency_management_16c.py`
- `tests/test_api_18a.py`
- `tests/test_api_packaging_18a.py`
- `tests/test_ml_artifact_integrity_16c.py`
- `tests/test_ml_artifact_safety_16e.py`
- `tests/test_packaging_16b.py`
- `tests/test_quality_gate_16e.py`

A successful fast subset does not imply that the established regression or
release gate is green. Only a `quality-gate` result with every mandatory gate
marked `PASS` is release-candidate evidence.

## Ruff baseline

Ruff 0.14.10 is pinned in the `dev` extra. The approved maintained-runtime
scope is `app.py`, `pages/`, `src/vde_core/`, `src/vde_app/`, `src/vde_api/`,
`capabilities/technical_research/` and `scripts/dev.py`. Generated outputs,
bulk data, ETL experiments, models, notebooks and the research package's
embedded test tree are excluded because the gate targets maintained runtime
code and does not authorize broad legacy cleanup. Sprint 16E resolves the
recorded lint and formatting baseline inside this scope. Nonzero exits are
never hidden.

## Build, artifacts, ML and locks

```powershell
.\dev.ps1 build
.\dev.ps1 verify-artifacts
.\dev.ps1 verify-ml
.\dev.ps1 lock --profile dev-full
```

Lock generation is always explicit. `setup` never invokes it. The artifact
inspector rejects databases, serialized models, notebooks and other forbidden
repository content. `verify-ml` accepts only the trusted path declared by the
versioned manifest and validates integrity before any deserialization.

The production-facing loader also rejects noncanonical explicit artifact paths
before `pickle.load` or `joblib.load`. Deterministic tests may still inject an
in-memory callable predictor. `quality-gate` verifies runtime, exact pins,
Ruff, the full isolated regression, canonical ML reference inference, a fresh
wheel/sdist build and artifact contents. On failure it preserves the nonzero
exit code, marks later gates `NOT_RUN` and still writes its JSON summary.

## Known limits

- Locks and clean setup are verified only on 64-bit Windows/CPython 3.11.
- GNU Make and POSIX virtual-environment interpreter discovery are supported
  interfaces, but no native Linux dependency installation is claimed.
- The source-tree Streamlit application remains the supported app workflow.
- The Sprint 15 visual release gate remains pending.

## Local engineering API

For server-owned repository/ML configuration and the opt-in Streamlit HTTP
client, follow [API mode](API_MODE.md). The `run-api` command below retains the
stateless development factory; use `ecodrive-api --repository ...` or
`python -m src.vde_api.server --repository ...` for the repository-backed client
workflows. Local/direct Streamlit remains the default.

Start the API only on the loopback interface:

```powershell
python scripts/dev.py --venv .venv run-api
```

Local routes are `http://127.0.0.1:8000/health`, `/docs`, `/redoc` and
`/openapi.json`. This command is a development interface, not a public or
multiuser deployment claim. The first endpoint is stateless, accepts an
explicitly resolved Vehicle Demand request and performs no database writes.
