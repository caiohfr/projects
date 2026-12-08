# Sprint 16D — Developer Experience Execution Report

Date: 2026-12-08

Branch: `sprint-16d-developer-experience`

Base: `6d41f64a8812af3b63dd22dbe7281e4f6583ca7c` (Sprint 16C / PR #26)

Implementation commit: `8c2cfae6fb0f262da85a5750359bd267a9a4877c`

## 1. Result

**[EXECUTED]** Sprint 16D is implementation-complete on its dedicated branch.
The shared task runner, PowerShell adapter, optional Make adapter, locked setup,
diagnostics, isolated tests, Ruff checks, build, artifact inspection, canonical
ML verification, explicit lock generation, conservative cleaning and command
documentation are present and exercised.

**[EXECUTED]** The established `tests/` regression finished with 2,070 passed,
15 failed, 7 skipped and 190 subtests passed. The 17 additional passes versus
Sprint 16C are exactly the new task-runner tests. Every failure node ID is
unchanged, so there is no unexplained new regression.

**[EXECUTED]** Ruff is intentionally not green: lint reports 180 existing
findings and formatting reports 142 files that would change. The commands
return nonzero, and `verify` stops at lint after its fast tests pass. Sprint
16D does not hide, fix or reclassify those findings as runtime failures.

**[STATIC]** No physical formula, persistence schema, model prediction,
application capability or public namespace was changed. The Sprint 15 visual
release gate remains `PENDING`.

## 2. Delivered interface

**[STATIC]** `scripts/dev.py` resolves the project from its own location,
discovers both Windows and POSIX venv interpreter layouts, invokes subprocesses
with argument lists, prints each command and returns child failure codes.

| Command | Final behavior |
| --- | --- |
| `setup` | Requires `--venv`; installs the full hash lock, then editable `--no-deps --no-build-isolation`; checks dependencies and all pins. |
| `doctor` | Reports Python, interpreter, actual venv prefix, platform, project, lock and DB override; runs `pip check`; optional full-pin verification. |
| `run` | Starts the existing source-tree Streamlit app; accepts an explicit per-process DB override. |
| `test` | Runs the established `tests/` scope with a new disposable synthetic DB. |
| `test-fast` | Prints and runs only the four documented deterministic test files. |
| `lint` / `format-check` | Run non-mutating Ruff checks and preserve failure status. |
| `build` | Builds wheel and sdist with the locked toolchain and no isolated dependency resolution. |
| `verify-artifacts` | Delegates to `scripts/inspect_distribution_artifacts.py`. |
| `verify-ml` | Delegates to the canonical verifier without an arbitrary artifact-path option. |
| `lock` | Explicitly runs the Sprint 16C `pip-tools` policy for one or all Windows profiles. |
| `verify` | Runs fast tests, lint, format, ML, build and inspection in order, stopping on the first failure. |
| `clean` | Accepts only `build`, `dist`, `egg-info` and `pytest-cache`. |
| `help` | Displays the complete interface. |

**[STATIC]** `dev.ps1` forwards remaining arguments and exits with
`$LASTEXITCODE`. The Makefile contains only `.PHONY` delegates to the same
runner and accepts configurable `PYTHON`; it does not duplicate pip, pytest or
build policy.

## 3. Environment and dependency verification

**[EXECUTED]** The final clean/reused environment was
`projects/.s16d-dev`, using CPython 3.11.9 on Windows API build 26100.

The validated setup sequence was:

```powershell
python scripts/dev.py --python <CPython-3.11> --venv <isolated-venv> setup
```

Results:

- full-lock hash installation: PASS;
- editable install with `--no-deps --no-build-isolation`: PASS;
- `pip check`: `No broken requirements found.`;
- exact pins: 125 locked distributions, zero mismatches;
- installed distributions: 126, including the local editable project;
- representative imports across base, app, ML, research, ETL and dev: zero errors.

During pre-commit validation, the first editable invocation demonstrated that
`--no-deps` alone still allows PEP 517 build isolation. The runner was hardened
to add `--no-build-isolation`, a direct test was added, and the complete final
setup was rerun successfully using only the locked build toolchain.

**[EXECUTED]** `doctor --verify-pins` reported CPython 3.11.9, the selected
`.s16d-dev` interpreter and venv prefix, project 0.7.2, the expected root and
full lock, no DB override, clean `pip check`, zero pin mismatches and zero
import errors.

## 4. Ruff dependency and baseline

**[STATIC]** `ruff==0.14.10` is the only new direct dependency and belongs to
the `dev` extra. Only `dev-full-py311-windows.txt` includes that group, so the
other five profile inputs and locks are unaffected. The final full-lock SHA-256
is:

```text
1E37A6569DAC7CC2E3FFF953604D8E85EB5ABCE7FC87CA67464C6E73F45B28D6
```

**[EXECUTED]** Lock diff inspection found one added distribution and no changed
existing pin: `ruff==0.14.10`.

**[STATIC]** Ruff targets Python 3.11 with a 120-character line length and
enables `E4`, `E7`, `E9` and `F`. The command scope is `app.py`, `pages/`,
`src/vde_core/`, `src/vde_app/`, `capabilities/technical_research/` and
`scripts/dev.py`. Generated/bulk data, ETL experiments, models, notebooks and
the research package's embedded tests are excluded from this initial runtime
scope.

**[EXECUTED]** Baselines:

- lint: FAIL, 180 findings; 47 marked safely fixable and 38 additional hidden
  fixes available only as unsafe;
- format: FAIL, 142 files would be reformatted and 73 are already formatted;
- new `scripts/dev.py` and `tests/test_dev_cli_16d.py`: lint PASS and format
  clean after targeted formatting.

No historical runtime file, physical calculation, large legacy module or
notebook was automatically fixed or formatted.

## 5. Automation tests and operational smokes

### Focused task-runner tests

**[EXECUTED]** `tests/test_dev_cli_16d.py`: 17 passed in 0.48 s. Direct tests
cover root resolution, help/parsing, Windows/POSIX venv layouts, actual venv
detection, explicit setup selection, no-deps/no-build-isolation construction,
unsupported platform rejection, subprocess status propagation, isolated-test
environment construction, deterministic fast selection, stop-on-failure
verification, unsafe clean rejection, fixed clean allowlist, canonical-only ML
CLI, PowerShell status forwarding, thin Make delegation and reproducible
relative lock paths.

### Fast subset

**[EXECUTED]** Final `test-fast`: 29 passed in 26.54 s. Exact selection:

1. `tests/test_dev_cli_16d.py`
2. `tests/test_dependency_management_16c.py`
3. `tests/test_ml_artifact_integrity_16c.py`
4. `tests/test_packaging_16b.py`

The command printed that this is not the complete regression suite and used a
new synthetic temporary database.

### CWD, PowerShell, Make and application

**[EXECUTED]** Absolute invocation of `scripts/dev.py help` from the parent
workspace, outside the project directory, returned zero and displayed every
required command.

**[EXECUTED]** `dev.ps1` successfully forwarded `help`, `doctor` and
`--verify-pins`. A nested PowerShell negative invocation of `clean data`
returned the runner's argparse status 2, proving exit-code propagation.

**[EXECUTED]** GNU Make was not installed (`MAKE_UNAVAILABLE`), so no native
Make invocation is claimed. Thin-target behavior is directly covered by
`test_makefile_targets_delegate_to_central_runner`.

**[EXECUTED]** `run --db <disposable synthetic.db> -- --server.headless true
--server.port 8516` started Streamlit successfully and exposed
`http://localhost:8516`. The process was then stopped and its dedicated smoke
directory removed. This is a headless startup check, not interactive browser
or visual acceptance.

### Negative and sequence behavior

**[EXECUTED]** Unsupported non-Windows lock setup, an absent/invalid venv,
subprocess return code 23, arbitrary ML artifact arguments and unsafe clean
target `data` are rejected by direct tests. `verify` passed 29 fast tests,
then stopped and returned 1 at the known lint baseline; format, ML and build
were not falsely executed after the mandatory failure.

## 6. Build, artifact and ML results

**[EXECUTED]** `build --no-isolation` returned zero. The known Windows
detached-buffer logging noise from the legacy setuptools/wheel combination was
visible, but the artifacts were created and passed the existing inspector.

| Artifact | Size | Members | SHA-256 |
| --- | ---: | ---: | --- |
| `ecodrive-analyst-0.7.2.tar.gz` | 961,745 | 244 | `8FE58E586CA08B18246AC5EBC063AE0B4E5C79FBE1123DEF8AA261F7F13BD842` |
| `ecodrive_analyst-0.7.2-py3-none-any.whl` | 1,065,247 | 215 | `84CA8115A20D5184AA4E654D6CBE9B30A54010D59EDEDC08BC7C814EB46FF7CF` |

Both contain the five required cycle resources. The inspector found no
database, model artifact, notebook, forbidden data directory, test tree or ETL
runtime tree in the wheel. Generated build outputs were subsequently removed
through the new allowlisted `clean` command.

**[EXECUTED]** `verify-ml` accepted only the committed artifact and reported:

- status: `verified`;
- model version: `notebook_export_20260630T030228Z`;
- size: 17,461,719 bytes;
- SHA-256: `6826516F4FB256B9765958D52974DF0660A6C585C5E56AE9B5F7A443ED2AEE2D`;
- Python 3.11.9 and all six manifest package versions matched.

## 7. Established regression

**[EXECUTED]** Final command through the runner:

```powershell
python scripts/dev.py --venv <isolated-venv> test
```

This created a new synthetic QA database, set `ECO_DRIVE_DB_PATH` only for the
child pytest process, ran `python -m pytest tests -q --tb=short`, then removed
the temporary directory.

Result: **2,070 passed, 15 failed, 7 skipped, 190 subtests passed in 770.92 s
(0:12:50)**.

**[PRIOR EVIDENCE]** Sprint 16C: 2,053 passed, 15 failed, 7 skipped and 190
subtests passed. The 17-pass increase is exactly `test_dev_cli_16d.py`.

All failure node IDs are identical:

1. `test_comparison_report_page_smoke.py::ComparisonReportDbPathSelectorTests::test_switch_to_qa_button_does_not_reseed_or_mutate_canonical_qa`
2. `test_comparison_report_page_smoke.py::ComparisonReportDbPathSelectorTests::test_switch_to_qa_button_points_runtime_db_at_the_canonical_qa_instance`
3. `test_database_management_ui_7c.py::DatabaseManagementUi7CTests::test_page_renders_all_management_tabs_against_runtime_db`
4. `test_database_management_vde_net_total_visibility_7g.py::DatabaseManagementVdeNetTotalVisibilityTests::test_page_renders_normalized_vde_record_without_exception`
5. `test_research_agent_final_micropatch.py::test_golden_set_has_required_cases_and_claim_specific_queries`
6. `test_research_agent_final_micropatch.py::test_internal_first_resolves_full_scope_and_preserves_partial_scope`
7. `test_research_agent_final_micropatch.py::test_estimator_unlock_gate_defers_non_actionable_and_keeps_supported_routes`
8. `test_research_agent_final_micropatch.py::test_known_bad_results_are_rejected_before_fetch`
9. `test_research_agent_final_micropatch.py::test_source_tier_is_explainable_and_authority_first`
10. `test_research_agent_final_micropatch.py::test_golden_run_filters_before_fetch_and_cache_replay_is_network_free`
11. `test_research_agent_final_micropatch.py::test_internal_resolved_and_deferred_tasks_never_call_search`
12. `test_technical_research_phasea.py::test_real_p0_batch_is_scoped_split_and_traceable`
13. `test_technical_research_phasea.py::test_real_evidence_is_complete_read_only_and_conservative`
14. `test_vde_setup_v22_helpers.py::TestVdeSetupV22Helpers::test_request_inputs_tire_lookup_pending_widgets_apply_and_walk_from_inherit`
15. `test_vde_setup_v22_helpers.py::TestVdeSetupV22Helpers::test_request_inputs_tire_lookup_uses_ctx_db_path_for_live_repository_reads`

There is no new failure node ID.

## 8. Data and model safety

**[EXECUTED]** Before and after operational and regression verification:

| Protected file | SHA-256 |
| --- | --- |
| Worktree `data/db/eco_drive.db` | `CC27CDF22AE189E39F9F45609CCD23C650E822BB20655C552FF2BD89D97F4262` |
| User main-worktree `data/db/eco_drive.db` | `243AA746E456E68F9944EE140D24AF2595AF4252D3FDCB418F500C31364D52AB` |
| Canonical ML model | `6826516F4FB256B9765958D52974DF0660A6C585C5E56AE9B5F7A443ED2AEE2D` |

The regression temporary directory no longer existed after command exit. No
PROD or STAGING database was selected, and no protected database or model was
modified.

## 9. Files changed in the implementation commit

1. `Makefile`
2. `README.md`
3. `dev.ps1`
4. `docs/DEVELOPMENT.md`
5. `docs/specs/SPRINT_16D_DEVELOPER_EXPERIENCE.md`
6. `pyproject.toml`
7. `requirements/README.md`
8. `requirements/locks/dev-full-py311-windows.txt`
9. `scripts/dev.py`
10. `tests/test_dev_cli_16d.py`

This execution report is committed separately. Its commit SHA is reported in
the PR/handoff because a commit cannot contain its own final SHA.

## 10. Material commands

```powershell
git fetch origin --prune
git worktree add -b sprint-16d-developer-experience <isolated-worktree> origin/main
python scripts/dev.py --python <tool-python> lock --profile dev-full
python scripts/dev.py --python <CPython-3.11> --venv <isolated-venv> setup
python scripts/dev.py --venv <isolated-venv> doctor --verify-pins
python scripts/dev.py --venv <isolated-venv> test-fast
python scripts/dev.py --venv <isolated-venv> lint
python scripts/dev.py --venv <isolated-venv> format-check
python scripts/dev.py --venv <isolated-venv> verify-ml
python scripts/dev.py --venv <isolated-venv> build
python scripts/dev.py --venv <isolated-venv> verify-artifacts
python scripts/dev.py --venv <isolated-venv> verify
python scripts/dev.py --venv <isolated-venv> test
python scripts/dev.py clean build dist egg-info pytest-cache
git diff --check
```

## 11. Known limits and Sprint 16E handoff

- Native dependency setup is verified only on 64-bit Windows/CPython 3.11.
- POSIX venv discovery is directly tested, but no Linux lock or native Linux
  execution is claimed.
- GNU Make was unavailable; only the shared runner and PowerShell adapter were
  executed, with the thin Make contract directly tested.
- The 180 lint findings and 142 formatting candidates remain visible. Sprint
  16E must decide the enforceable quality-gate policy and migration sequence;
  it must not retroactively call this baseline green.
- The 15 established fixture/environment failures remain unresolved and must
  stay distinguishable from tooling failures.
- The source-tree Streamlit workflow and private distribution boundary remain
  unchanged.
- The Sprint 15 visual release gate remains pending.
