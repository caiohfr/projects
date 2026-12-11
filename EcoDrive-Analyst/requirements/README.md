# Reproducible dependency profiles

The files under `locks/` are generated on CPython 3.11 for 64-bit Windows
from the direct dependency metadata in `pyproject.toml`. They are committed
resolution evidence for the supported Sprint 16C profiles; they are not a
claim of byte-identical resolution on Linux or another platform.

Generate the locks with the versioned development toolchain:

```powershell
python -m pip install "pip-tools==7.5.3"
python -m piptools compile --allow-unsafe --generate-hashes --strip-extras --constraint requirements.txt --constraint requirements-ml.txt --constraint requirements-research.txt --constraint requirements/research-compatibility-py311-windows.txt --output-file requirements/locks/base-py311-windows.txt pyproject.toml
python -m piptools compile --allow-unsafe --generate-hashes --strip-extras --constraint requirements.txt --constraint requirements-ml.txt --constraint requirements-research.txt --constraint requirements/research-compatibility-py311-windows.txt --extra app --output-file requirements/locks/app-py311-windows.txt pyproject.toml
python -m piptools compile --allow-unsafe --generate-hashes --strip-extras --constraint requirements.txt --constraint requirements-ml.txt --constraint requirements-research.txt --constraint requirements/research-compatibility-py311-windows.txt --extra api --output-file requirements/locks/api-py311-windows.txt pyproject.toml
python -m piptools compile --allow-unsafe --generate-hashes --strip-extras --constraint requirements.txt --constraint requirements-ml.txt --constraint requirements-research.txt --constraint requirements/research-compatibility-py311-windows.txt --extra ml --output-file requirements/locks/ml-py311-windows.txt pyproject.toml
python -m piptools compile --allow-unsafe --generate-hashes --strip-extras --constraint requirements.txt --constraint requirements-ml.txt --constraint requirements-research.txt --constraint requirements/research-compatibility-py311-windows.txt --extra research --output-file requirements/locks/research-py311-windows.txt pyproject.toml
python -m piptools compile --allow-unsafe --generate-hashes --strip-extras --constraint requirements.txt --constraint requirements-ml.txt --constraint requirements-research.txt --constraint requirements/research-compatibility-py311-windows.txt --extra etl --output-file requirements/locks/etl-py311-windows.txt pyproject.toml
python -m piptools compile --allow-unsafe --generate-hashes --strip-extras --constraint requirements.txt --constraint requirements-ml.txt --constraint requirements-research.txt --constraint requirements/research-compatibility-py311-windows.txt --extra app --extra api --extra ml --extra research --extra etl --extra dev --output-file requirements/locks/dev-full-py311-windows.txt pyproject.toml
```

Install a clean profile by installing its hash-locked dependencies first,
then the local project without dependency re-resolution:

```powershell
python -m pip install --require-hashes -r requirements/locks/app-py311-windows.txt
python -m pip install --no-deps -e ".[app]"
python -m pip check
python scripts/verify_dependency_profile.py --profile app --lock requirements/locks/app-py311-windows.txt
```

The three legacy files are passed as transition constraints so previously
verified direct and transitive pins are preserved wherever compatible. A
resolution failure must be reviewed; it must not be bypassed by silently
dropping a legacy constraint.

Sprint 16C changes two legacy transitive pins to the versions already present
in the working development environment: `typing_extensions` moves from
`4.15.0` to `4.16.0`, and `idna` from `3.10` to `3.20`. These are the minimum
compatibility corrections required by the validated research resolution; they
are not a general dependency refresh. The research compatibility constraint is
the recursively inspected dependency closure of the direct research packages,
not a freeze of every package installed in the developer environment.

The full supported source-development profile uses
`dev-full-py311-windows.txt` and `.[app,api,ml,research,etl,dev]`. The three
legacy top-level requirements files remain available during the transition;
`pyproject.toml` and the generated locks are authoritative for new profile
installs.

Update policy:

1. change a direct pin in `pyproject.toml` deliberately;
2. regenerate every affected lock with the commands above (and always the
   full compatibility lock when any optional group changes);
3. review the transitive diff;
4. install and verify every profile in a clean environment;
5. rebuild and inspect wheel and sdist before committing.

Sprint 16D adds `ruff==0.14.10` only to the `dev` extra. Because only the
`dev-full` profile includes that extra, its controlled lock update changes
only `dev-full-py311-windows.txt`; the other five lock inputs are unchanged.
The preferred interface for an intentional regeneration is:

```powershell
.\dev.ps1 lock --profile dev-full
```

`setup` never regenerates locks and never resolves an unlocked fallback.

Sprint 18A adds an independent `api` profile with FastAPI 0.167.0,
Uvicorn 0.56.0 and the existing Pydantic 2.13.5 pin. HTTPX remains a
development/test dependency at the already compatible 0.28.1 pin shared by
the research graph. The base profile remains free of API dependencies.
