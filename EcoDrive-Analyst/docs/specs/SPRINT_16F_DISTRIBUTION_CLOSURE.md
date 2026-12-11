# Sprint 16F — Distribution Validation and Closure

## Purpose and boundary

Sprint 16F closes the Windows packaging foundation delivered in Sprints 16A–16E. It validates a clean development setup, wheel and sdist reconstruction, installation of the engineering core outside the source tree, and the trusted external ML-artifact workflow.

This sprint does not add engineering features, change physical formulas or tolerances, migrate schemas, retrain ML, modernize dependencies, redesign namespaces, or implement Linux, containers, CI, deployment, or API architecture. Version remains `0.7.2`. The Sprint 15 visual acceptance gate remains pending.

## Supported release-candidate contract

- Runtime: 64-bit Windows and CPython 3.11.
- Development: install the exact `dev-full-py311-windows.txt` lock through `dev.ps1 setup` or `scripts/dev.py setup`.
- Installed core: install the exact base lock, then install the wheel with `--no-deps`.
- Optional profiles: `app`, `ml`, `research`, `etl`, and `dev` remain explicit extras with committed Windows locks.
- Imports: `src.vde_core` and `src.vde_app` are intentionally preserved for compatibility.
- Application: Streamlit remains a source-tree workflow; installed full-app portability is not claimed.

Typical source-development verification:

```powershell
.\dev.ps1 setup
.\dev.ps1 doctor --verify-pins
.\dev.ps1 quality-gate
```

Typical installed-core preparation:

```powershell
python -m venv .venv-base
.\.venv-base\Scripts\python.exe -m pip install --require-hashes -r requirements\locks\base-py311-windows.txt
.\.venv-base\Scripts\python.exe -m pip install --no-deps dist\ecodrive_analyst-0.7.2-py3-none-any.whl
.\.venv-base\Scripts\python.exe -m pip check
```

## Distribution boundary

The wheel contains the approved Python packages, five regulatory cycles, and the canonical inertia-class CSV required by deterministic QA request construction. The sdist contains the metadata and sources required to reconstruct the wheel.

The wheel must not contain databases, serialized models, notebooks, credentials, historical research fixtures, test packages, scripts, or unrelated datasets. The production database and trusted ML model are external controlled resources. ML loading requires the existing manifest-declared location, exact size and SHA-256, compatible runtime, and explicit external root.

## Acceptance criteria

The release candidate is acceptable only when:

1. exact dependency locks install with no mismatches and `pip check` passes;
2. all eight mandatory quality gates execute and pass;
3. wheel and sdist pass the distribution inspector;
4. a wheel reconstructed from the extracted sdist is functionally identical to the primary wheel;
5. base and ML installed-package probes run outside the repository without `PYTHONPATH` or `sys.path` injection;
6. numerical Vehicle Demand and ML references remain unchanged; and
7. protected database and model hashes remain unchanged.

Machine-readable acceptance evidence is stored under `docs/sprints/evidence/`.

## Known limitations and policy

This is an internal release candidate, not a PyPI or public release. Windows CPython 3.11 is the only verified distribution platform. Full installed Streamlit portability, Linux locks, POSIX runners, containers, CI artifact retention, deployment configuration, and multiuser database-state architecture are not claimed.

Artifacts may be shared only through approved internal channels with the manifest and tested commit. Proprietary code, databases, models, credentials, and local paths must not be published.
