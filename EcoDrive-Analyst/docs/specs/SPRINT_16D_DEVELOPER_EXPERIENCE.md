# Sprint 16D — Developer Experience and Operational Automation

## Status and boundary

Sprint 16D establishes one operational interface for the Python 3.11
packaging and dependency contracts delivered by Sprints 16B and 16C. It does
not change physical calculations, persistence, ML predictions, application
features, public namespaces or the source-tree application boundary.

The supported dependency setup remains 64-bit Windows/CPython 3.11. POSIX
virtual-environment layouts are discoverable by the runner, but Linux locks
and native Linux verification remain deferred.

## Interface contract

`scripts/dev.py` owns command construction, project-root resolution,
interpreter selection, failure propagation, database isolation, lock policy
and cleaning safety. Its required commands are `setup`, `doctor`, `run`,
`test`, `test-fast`, `lint`, `format-check`, `build`, `verify-artifacts`,
`verify-ml`, `lock`, `verify`, `clean` and `help`.

`dev.ps1` and `Makefile` delegate to that runner. Neither duplicates package,
test, build or verification logic. GNU Make remains optional.

## Safety decisions

- Automated tests create a disposable synthetic database and pass it through
  `ECO_DRIVE_DB_PATH`; PROD and STAGING are never inferred.
- Setup requires an explicit `--venv`, installs the full hash lock, and uses
  editable `--no-deps` installation.
- Unsupported lock platforms fail instead of resolving unlocked packages.
- Canonical ML verification does not expose an arbitrary artifact argument.
- `clean` exposes only four fixed root-level generated targets and accepts no
  arbitrary path.
- Mandatory verification stops at the first nonzero subprocess status and
  returns that status.

## Ruff baseline

Ruff 0.14.10 is a direct `dev` dependency and is added only to the affected
full-development lock. Configuration targets Python 3.11, uses a 120-character
line length, and initially enables `E4`, `E7`, `E9` and `F` rules. The command
scope covers maintained application/core/research runtime code plus the task
runner. Data, generated artifacts, ETL experiments, models and notebooks are
excluded; the research package's embedded tests are also outside the runtime
scope. Sprint 16D records findings without automatic fixes or broad source
formatting.

## Verification semantics

`test` means the established `tests/` regression. `test-fast` means only the
four paths printed by the command and must never be described as complete.
`verify` sequences fast tests, lint, format check, canonical ML verification,
build and artifact inspection, stopping on failure. Sprint 16E owns the future
release-gate policy and may refine enforcement after reviewing the recorded
Ruff baseline and known fixture failures.

The Sprint 15 visual release gate remains pending and is not reinterpreted by
this work.
