# Sprint 16C — Dependency Management and Environment Reproducibility

## Status and scope

Sprint 16C defines the dependency and ML-artifact compatibility contract for
the Python packaging foundation introduced in Sprint 16B. It does not change
engineering formulas, persistence schemas, model predictions, public
namespaces, or the Streamlit packaging boundary.

The supported envelope verified by this sprint is:

- CPython 3.11 (`>=3.11,<3.12`);
- 64-bit Windows;
- standard `venv`, `pip`, and `pip-tools` workflows;
- source-tree application, research, and ETL workflows;
- installed-wheel engineering-core and ML workflows.

Linux, containers, standalone installers, public distribution, and a fully
self-contained installed Streamlit application remain outside this contract.

## Dependency groups

`pyproject.toml` is the direct-dependency authority for new installations.

| Profile | Purpose | Direct dependency boundary |
| --- | --- | --- |
| `base` | Engineering core | NumPy, pandas, SciPy |
| `app` | Streamlit application | Plotly, Streamlit, plus base |
| `ml` | Existing powertrain inference | joblib, scikit-learn, XGBoost, plus base |
| `research` | Technical-research source workflow | Beautiful Soup, certifi, DDGS, LangChain OpenAI, LangGraph, Pydantic, pypdf, requests, plus base |
| `etl` | ETL/experiment source workflow | matplotlib, openpyxl, scikit-learn, plus base |
| `dev` | Build, notebook, lock, and test tooling | build, ipykernel, pip, pip-tools, pytest, setuptools, wheel |

`pydantic`, `openpyxl`, `matplotlib`, and the development build toolchain are
direct declarations because repository code imports or executes them
directly. ETL is intentionally excluded from package discovery: installing
`[etl]` supplies dependencies for source-tree workflows but does not install
the `etl/` scripts in the wheel.

## Reproducible resolution

Six Windows/CPython 3.11 resolutions are committed under
`requirements/locks/`:

- `base-py311-windows.txt`;
- `app-py311-windows.txt`;
- `ml-py311-windows.txt`;
- `research-py311-windows.txt`;
- `etl-py311-windows.txt`;
- `dev-full-py311-windows.txt`.

Each file contains exact pins and hashes generated with `pip-tools==7.5.3`.
The full profile resolves all optional groups together; it is the compatibility
proof that independently named capabilities do not create conflicting pins.

Install a profile by resolving nothing at install time:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --require-hashes -r requirements\locks\app-py311-windows.txt
.\.venv\Scripts\python.exe -m pip install --no-deps -e ".[app]"
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe scripts\verify_dependency_profile.py --profile app --lock requirements\locks\app-py311-windows.txt
```

For the complete source-development environment, use the full lock and all
extras:

```powershell
.\.venv\Scripts\python.exe -m pip install --require-hashes -r requirements\locks\dev-full-py311-windows.txt
.\.venv\Scripts\python.exe -m pip install --no-deps -e ".[app,ml,research,etl,dev]"
.\.venv\Scripts\python.exe -m pip check
```

Exact generation commands and the review/update policy are maintained in
`requirements/README.md`. A direct pin change requires regeneration and
review of all six locks, clean-profile installation, `pip check`, imports,
smokes, and distribution rebuild.

## Legacy requirements compatibility

The existing `requirements.txt`, `requirements-ml.txt`, and
`requirements-research.txt` remain available during the transition. They are
constraints during lock generation, not a second authority for new profile
installs.

The only legacy-pin corrections in Sprint 16C are:

- `idna`: `3.10` to `3.20`;
- `typing_extensions`: `4.15.0` to `4.16.0`.

Those versions were already present in the verified development environment
and are the minimum compatible resolution for the declared research graph.
This is not a general dependency upgrade. `requirements.txt` is normalized
from UTF-16 LE to UTF-8 so standard dependency tooling can consume it.

`requirements/research-compatibility-py311-windows.txt` records the inspected
research dependency closure used to preserve the validated runtime. It does
not claim portability to another platform.

## ML artifact integrity and compatibility

The trusted artifact is fixed to:

```text
models/powertrain_scenario_ml.joblib
```

Its versioned metadata is:

```text
models/powertrain_scenario_ml.manifest.json
```

The supported canonical loader performs these checks before `joblib.load`:

1. resolve and require the canonical trusted path;
2. require the manifest and artifact to exist;
3. compare byte size and SHA-256;
4. compare Python major/minor;
5. compare every recorded runtime package version;
6. deserialize only after all checks pass.

The canonical artifact SHA-256 is
`6826516f4fb256b9765958d52974df0660a6c585c5e56ae9b5f7a443ed2aee2d`
and its size is 17,461,719 bytes. A matching hash proves integrity against the
trusted manifest; it does not make arbitrary pickle/joblib input safe.

The manifest records a successfully validated Windows/Python 3.11 runtime.
It explicitly marks the original training environment as unknown because the
serialized metadata does not contain that provenance.

Existing explicit noncanonical artifact overrides remain accepted for
backward compatibility, but they are marked
`ml_artifact_integrity_unverified_explicit_override`. Automatic discovery is
restricted to the canonical artifact. Missing, mismatched, or incompatible
canonical artifacts produce explicit verification failures; there is no
silent fallback or replacement prediction path.

## Regulatory cycle resources

`data/cycles/` remains the canonical repository source. The five packaged
copies in `src/vde_core/resources/cycles/` must remain byte-identical and are
verified by tests.

Source-tree lookup is anchored to the repository path derived from
`src/vde_core/cycles.py`, rather than to the process working directory. This
prevents an unrelated `data/cycles/<name>.csv` below the current directory
from shadowing the trusted source. Installed wheels fall back to the packaged
resources.

This correction is limited to regulatory cycles. Broad migration of app
assets, templates, databases, models, or ETL data is deferred.

## Verification contract

Every supported profile must satisfy all of the following in a newly created
environment:

- hash-locked installation completes;
- `pip check` reports no broken requirements;
- every lock pin equals the installed distribution version;
- representative imports pass;
- the appropriate functional smoke passes.

Additional release evidence includes:

- base smoke without Streamlit, Plotly, joblib, scikit-learn, or XGBoost;
- source-tree AppTest smoke, recorded separately from browser validation;
- offline research test with no external API call;
- ETL workbook and plot construction in memory only;
- verified ML load and deterministic reference inference;
- missing/hash-mismatch negative tests proving pre-deserialization rejection;
- wheel and sdist rebuild plus content inspection;
- packaging tests and `tests/` regression comparison to Sprint 16B by node ID;
- before/after SHA-256 checks for isolated QA and protected repository data.

## Known limitations and deferred work

- The locks are verified only on 64-bit Windows/CPython 3.11.
- Linux/container resolution and CI enforcement are deferred to Sprint 17.
- Research import/offline evidence does not validate charged external API
  workflows.
- ETL dependencies do not make ETL scripts part of the wheel.
- Full Streamlit resource migration and installed-app entry points are not
  included.
- Explicit noncanonical ML overrides are compatibility paths and are not
  promoted to trusted artifacts.
- The Sprint 15 visual release gate remains pending and is not closed here.
