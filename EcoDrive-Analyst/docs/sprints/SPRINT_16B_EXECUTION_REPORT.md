# Sprint 16B — Python Packaging & Distribution Foundation — Execution Report

Date: 2026-12-01

Branch: `sprint-16b-python-packaging`

Base: `origin/main` at `9ef26d0d2e70a07b7a93ff856c73f40d69cf9c41`

Implementation commit: `243933803fc0944b820744ae6c062795f9482ada`

Status: **PASS WITH KNOWN BASELINE FAILURES**

## 1. Evidence convention and outcome

- **[EXECUTED]** identifies a command, build, installation, import, calculation,
  hash check, or test run completed in the isolated Sprint 16B worktree.
- **[STATIC]** identifies conclusions from source, metadata, archive, or Git
  inspection that were not themselves exercised as an application workflow.
- **[PRIOR EVIDENCE]** identifies results taken from a versioned earlier Sprint
  report and not repeated for this report.

Sprint 16B establishes a private Python packaging foundation without changing
the public `src.vde_core`, `src.vde_app`, or
`capabilities.technical_research` namespaces. A wheel and source distribution
were built and inspected, a clean wheel installation and an editable
installation were exercised from outside the checkout, and the complete
regression suite was run against an isolated synthetic database.

The full-suite result contains the same 15 known failures as the Sprint 16A
baseline and no unexplained new regression. The five new packaging tests pass,
which accounts for the increase from 2,041 to 2,046 passing tests. This report
does not describe the full suite as green.

No PROD or STAGING database was used or modified. No dependency was upgraded
in the repository, no physics formula was changed, and Sprint 15's release gate
remains pending.

## 2. Versioned changes

**[STATIC]** The implementation commit contains these 15 paths:

1. `.gitattributes`
2. `docs/specs/SPRINT_16B_PYTHON_PACKAGING.md`
3. `pyproject.toml`
4. `scripts/inspect_distribution_artifacts.py`
5. `src/vde_app/components/vde_request_domain_editors.py`
6. `src/vde_core/cycles.py`
7. `src/vde_core/loaders.py`
8. `src/vde_core/resources/cycles/FTP75.csv`
9. `src/vde_core/resources/cycles/FTP75_HWFET.csv`
10. `src/vde_core/resources/cycles/FTP_75_3BAGs.csv`
11. `src/vde_core/resources/cycles/HWFET.csv`
12. `src/vde_core/resources/cycles/WLTP_Class3ab.csv`
13. `src/vde_core/vde_request_compact_state.py`
14. `src/vde_core/vde_request_domain_editors.py`
15. `tests/test_packaging_16b.py`

This execution report is added in the closure commit after the implementation
commit so that the recorded implementation SHA remains stable.

## 3. Distribution design

**[STATIC]** The distribution is `ecodrive-analyst` version `0.7.2`, supports
CPython `>=3.11,<3.12`, and uses `setuptools.build_meta` with setuptools
`65.5.0`. Package discovery starts at the repository root because `src` is an
existing public package name rather than a conventional source-layout folder.

The dependency groups are:

| Group | Direct dependencies |
|---|---|
| base | `numpy==2.3.3`, `pandas==2.3.2`, `scipy==1.17.1` |
| `app` | `plotly==6.3.0`, `streamlit==1.49.1` |
| `ml` | `joblib==1.5.3`, `scikit-learn==1.9.0`, `xgboost==3.2.0` |
| `dev` | `ipykernel==6.29.2`, `pytest==9.1.1` |

**[EXECUTED]** Namespace-aware discovery returned 22 packages:

```text
capabilities
capabilities.technical_research
capabilities.technical_research.adapters
capabilities.technical_research.agent
capabilities.technical_research.contracts
capabilities.technical_research.core
capabilities.technical_research.knowledge
capabilities.technical_research.profiles
capabilities.technical_research.tools
src
src.vde_app
src.vde_app.components
src.vde_core
src.vde_core.estimation
src.vde_core.experimental
src.vde_core.quick_scenario
src.vde_core.repositories
src.vde_core.resources
src.vde_core.resources.cycles
src.vde_core.roadload
src.vde_core.system_scenario
src.vde_core.vehicle_demand
```

Tests, ETL, models, notebooks, operational scripts, documentation, databases,
serialized ML artifacts, credentials, and bulk assets are excluded from the
wheel. The five regulatory-cycle CSVs are explicit package data and remain
byte-identical to their source-tree counterparts.

The UI-independent request-domain editor implementation now belongs to core.
The former app module remains a compatibility re-export, so existing import
paths are preserved while the core no longer depends on the app layer. No
domain or physical calculation was reimplemented.

## 4. Build and artifact inspection

**[EXECUTED]** The final artifacts were built from implementation commit
`243933803fc0944b820744ae6c062795f9482ada` and inspected with the versioned
archive inspector.

| Artifact | Bytes | Members | SHA-256 |
|---|---:|---:|---|
| `ecodrive-analyst-0.7.2.tar.gz` | 959,134 | 243 | `55ac531694dee6131a05785c1b077b0e8cf02d1e581ef0679d64bd564b481a5d` |
| `ecodrive_analyst-0.7.2-py3-none-any.whl` | 1,062,493 | 214 | `454ead25e9138b4c9bfc91a61e518525f8c6287364d8d0e795c67ecf12dd7ab4` |

The inspector found all required namespaces and all five cycle resources in
both archives. It found none of the prohibited database, model, notebook,
credential, test, ETL, script, or bulk-data payloads. The build process emitted
Windows console logging noise from `wheel` after its output buffer was
detached, but exited with code 0 and reported both artifacts successfully
built. Archive inspection and SHA-256 calculation also exited successfully.

## 5. Installation and external-working-directory checks

**[EXECUTED]** A newly created base virtual environment installed the wheel.
`pip check` returned `No broken requirements found.` From an external working
directory, the import resolved to:

```text
...\.sprint16b_runtime\base-env\Lib\site-packages\src\vde_core\__init__.py
```

Streamlit, Plotly, joblib, scikit-learn, and XGBoost were absent from that base
environment, proving that the engineering-core smoke does not require app or
ML extras. The packaged FTP-75 cycle loaded 2,139 rows. The deterministic
Vehicle Demand reference produced 28.497 km and
`0.4283350285181459 MJ/km`.

**[EXECUTED]** A second newly created environment installed the project in
editable mode. `pip check` passed, the same external cycle and deterministic
calculation smoke passed, and the core import correctly resolved to the
worktree source path:

```text
...\EcoDrive-Analyst\src\vde_core\__init__.py
```

## 6. Regression evidence

### Focused packaging and request-state tests

**[EXECUTED]** Command:

```powershell
python -m pytest tests/test_packaging_16b.py tests/test_vde_request_compact_state.py tests/test_vde_request_v22b.py -q --tb=short
```

Result: **117 passed in 30.21s**.

### Application smoke selection

**[EXECUTED]** Eight existing page/UI test files covering home, VDE setup,
Roadload, Powertrain, Comparison, Database Management, Methodology, and legacy
navigation were run.

Result: **159 passed, 1 failed, 11 subtests passed**. The single failure was the
known database-fixture baseline:

```text
tests/test_database_management_ui_7c.py::DatabaseManagementUi7CTests::test_page_renders_all_management_tabs_against_runtime_db
```

The failure is caused by the baseline synthetic fixture not providing
`vde_db`; it is not a packaging regression.

### Complete suite

**[EXECUTED]** The full suite used only the isolated synthetic database
`.sprint16b_runtime/full-suite/eco_drive_qa.db`.

Result: **2,046 passed, 15 failed, 7 skipped, 190 subtests passed in 634.30s
(0:10:34)**.

**[PRIOR EVIDENCE]** The Sprint 16A baseline was **2,041 passed, 15 failed,
7 skipped, 190 subtests passed**. All 15 failing node IDs match that baseline;
the five additional passes are the Sprint 16B packaging tests.

Known unchanged failures:

1. two QA database selector cases in `test_comparison_report_page_smoke.py`;
2. one Database Management render case in `test_database_management_ui_7c.py`;
3. one NET/TOTAL visibility case in
   `test_database_management_vde_net_total_visibility_7g.py`;
4. seven research-agent final micropatch cases in
   `test_research_agent_final_micropatch.py`;
5. two Phase A research cases in `test_technical_research_phasea.py`;
6. two tire lookup/runtime database cases in
   `test_vde_setup_v22_helpers.py`.

There is no unexplained new failure and no reduction in prior passing,
skipped, or subtest counts.

## 7. Database and worktree safety

**[EXECUTED]** The isolated full-suite database SHA-256 was identical before
and after the run:

```text
F459C37D5E88857046D6DF75E9BF7F35F78297B2E067A69A956F20E4C7194D97
```

The user's existing main-worktree database was not used. Its observed SHA-256
remained:

```text
243AA746E456E68F9944EE140D24AF2595AF4252D3FDCB418F500C31364D52AB
```

The Sprint 16B worktree's tracked database was also not used as the test
target and remained at:

```text
CC27CDF22AE189E39F9F45609CCD23C650E822BB20655C552FF2BD89D97F4262
```

## 8. Commands executed

The material verification commands were:

```powershell
git fetch origin --prune
git worktree add -b sprint-16b-python-packaging <isolated-worktree> origin/main
python -m pip check
python -m pytest tests/test_packaging_16b.py tests/test_vde_request_compact_state.py tests/test_vde_request_v22b.py -q --tb=short
python -m build --outdir .sprint16b_runtime\final-dist
python scripts\inspect_distribution_artifacts.py .sprint16b_runtime\final-dist
python -m pip install <wheel>
python -m pip install -e .
python -m pytest <eight application smoke files> -q --tb=short
python -m pytest -q --tb=short
git diff --check
```

Virtual-environment creation, package-presence checks, external-directory
imports, deterministic cycle/calculation smokes, package discovery, archive
hashing, and database hashing were also executed. Temporary environments and
artifacts are excluded from version control and removed before handoff.

## 9. Known limitations and Sprint 16C handoff

The following are deliberately deferred to Sprint 16C:

1. define a reproducible constraints/lock strategy for transitive
   dependencies; the clean install preserved exact direct versions but allowed
   the index to choose newer compatible `python-dateutil`, `pytz`, and `tzdata`;
2. complete and validate research and ETL optional dependency groups;
3. define the ML artifact compatibility manifest and installed-artifact
   workflow;
4. make app templates, images, pages, and other repository-relative resources
   portable before claiming a self-contained installed Streamlit application;
5. decide entry points and any standalone installer strategy;
6. address the existing fixture/environment failures separately from
   packaging.

The research namespace is discoverable, but a base installation does not yet
claim to support research workflows. The supported 16B artifact surface is the
private engineering core, packaged regulatory cycles, and source-tree app
development with the appropriate extras.

## 10. Sprint 15 release gate

**[STATIC]** `docs/sprints/SPRINT_15_VISUAL_INTEGRATED_CLOSURE.md` remains
`PENDING`.

**[PRIOR EVIDENCE]** Real-browser G4 evidence and owner approval remain absent.
Completing packaging work does not close or bypass the Sprint 15 visual release
gate.

## 11. Final determination

Sprint 16B is complete within its stated packaging-foundation scope:

- build metadata and optional dependency groups exist;
- established public namespaces are preserved;
- the core-to-app dependency was removed with compatibility retained;
- runtime cycle resources work from installed artifacts;
- wheel and sdist pass content inspection;
- base and editable installs pass external-directory smoke checks;
- full regression evidence shows no unexplained new failure;
- production and staging persistence remained outside the test boundary.

The branch is suitable for review. It must not be merged automatically, and it
must not be represented as closing the outstanding Sprint 15 release gate.
