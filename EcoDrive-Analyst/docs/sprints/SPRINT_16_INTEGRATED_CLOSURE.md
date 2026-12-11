# Sprint 16 — Integrated Closure

## Outcome

Sprint 16 established an auditable Python engineering and distribution foundation without changing EcoDrive's physical contracts. Version `0.7.2` is an internal Windows/CPython 3.11 release candidate.

| Sprint | Delivered status | Evidence classification |
| --- | --- | --- |
| 16A | Architecture, dependency, path, asset, cycle, and packaging audit | PRIOR EVIDENCE |
| 16B | `pyproject.toml`, package discovery, extras, package resources, wheel/sdist baseline | PRIOR EVIDENCE |
| 16C | Exact Windows locks, dependency profiles, trusted ML artifact contract | PRIOR EVIDENCE |
| 16D | Developer runner, doctor, isolated test DB, build and verification commands | PRIOR EVIDENCE |
| 16E | Deterministic fixtures, Ruff baseline, mandatory eight-stage quality gate, ML safety | PRIOR EVIDENCE |
| 16F | Clean setup, sdist reconstruction, independent installed-core/ML validation, closure | EXECUTED |

The final 16F gate passed 8/8 at `c1a9d6d9b842c41df8c6af1f517cb562549ff6cb`. The protected production database and canonical ML model were unchanged. The Sprint 15 visual release gate remains open and is not superseded by this engineering closure.

## Supported state

- Source development and Streamlit operation: Windows 64-bit, CPython 3.11, committed `dev-full` lock.
- Installed engineering core: base lock plus wheel installed with no dependency re-resolution.
- Installed ML: ML lock plus wheel and an external, manifest-verified trusted artifact root.
- Distribution: internal wheel and sdist only; no PyPI/public release.
- Compatibility: existing `src.vde_core` and `src.vde_app` imports retained.
- Resources in wheel: five regulatory cycles and the canonical inertia-class table.
- Resources outside wheel: databases, ML models, notebooks, historical fixtures, credentials, and unrelated datasets.

## Residual limitations

Windows is the sole validated platform. The Streamlit entry point and pages are not claimed as a portable installed application. Database selection still represents process/session state designed for the current single-user application; it is not a multiuser API-state contract. Database and model lifecycle management remains external and manual. Reproducible functional wheel content is established, but byte-identical archive reproduction is not.

## Sprint 17 handoff

Sprint 17 should implement platform and deployment automation without reopening physical or persistence contracts:

1. Resolve and commit reviewed Linux dependency locks; validate CPython version, architecture, wheels, and ML native compatibility.
2. Add a native POSIX task runner and Make targets with parity to `dev.ps1`/`scripts/dev.py`, including exit propagation and isolated QA DB behavior.
3. Build a minimal Docker image from Linux locks; run as non-root, keep database/model mounts external, and define health/readiness behavior.
4. Add GitHub Actions for lint, format, isolated regression, mandatory ML inference, build, inspection, installed-wheel probes, and sdist reconstruction. A skipped mandatory check must fail the workflow.
5. Define artifact retention for wheel, sdist, manifests, sanitized gate JSON, logs, checksums, and commit provenance.
6. Define deployment configuration and secret handling without embedding credentials, databases, or models in images or wheels.
7. Define authenticated retrieval, immutable versioning, verification, mounting, backup, and rollback for external databases and ML artifacts.
8. Design future API state so database selection is request/tenant scoped rather than shared process state; preserve protected PROD/STAGING rules and explicit QA fixture authorization.

Acceptance must distinguish Windows prior evidence from newly executed Linux/container evidence. No deployment portability claim should precede native Linux, container, and external-resource verification.
