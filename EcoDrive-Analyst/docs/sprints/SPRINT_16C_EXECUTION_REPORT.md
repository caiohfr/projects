# Sprint 16C — Dependency Management Execution Report

Date: 2026-12-06

Branch: `sprint-16c-dependency-management`

Base: `7c03a2855cc31479b25c3b222f931dbc016090be` (Sprint 16B / PR #25)

Implementation commit: `68ed9f33470175b3e57b3c167ddbeeec4211f7cc`

## 1. Result

**[EXECUTED]** Sprint 16C is implementation-complete on its dedicated branch.
Six Windows/CPython 3.11 dependency profiles were installed and verified in
clean environments. Every profile passed hash-locked installation,
`pip check`, exact-pin comparison, and representative imports. Functional
base, application, research, ETL, and ML smokes were executed. Wheel and
sdist were rebuilt and inspected. The established `tests/` regression has no
new failure node ID compared with Sprint 16B.

**[STATIC]** No physical formula, database schema, model artifact, namespace,
or prediction contract was changed. The only runtime changes are pre-load ML
integrity/compatibility verification and removal of current-working-directory
shadowing from the regulatory-cycle resolver.

The Sprint 15 visual release gate remains **PENDING**. Sprint 16C does not
close or reinterpret it.

## 2. Delivered implementation

### Dependency contract

**[STATIC]** `pyproject.toml` now declares six capabilities:

| Group | Direct pins |
| --- | --- |
| base | `numpy==2.3.3`, `pandas==2.3.2`, `scipy==1.17.1` |
| app | `plotly==6.3.0`, `streamlit==1.49.1` |
| ml | `joblib==1.5.3`, `scikit-learn==1.9.0`, `xgboost==3.2.0` |
| research | `beautifulsoup4==4.15.0`, `certifi==2025.8.3`, `ddgs==9.13.0`, `langchain-openai==1.6.2`, `langgraph==1.2.11`, `pydantic==2.13.5`, `pypdf==6.19.0`, `requests==2.32.5` |
| etl | `matplotlib==3.11.2`, `openpyxl==3.1.5`, `scikit-learn==1.9.0` |
| dev | `build==1.6.1`, `ipykernel==6.29.2`, `pip==26.1.2`, `pip-tools==7.5.3`, `pytest==9.1.1`, `setuptools==65.5.0`, `wheel==0.48.0` |

The declared Python envelope remains `>=3.11,<3.12`. Package discovery still
excludes ETL, tests, models, notebooks, and scripts from the wheel.

### Resolution files

**[EXECUTED]** Locks were generated with `pip-tools==7.5.3`, exact pins,
`--allow-unsafe`, and hashes. The exact resolved inventory is versioned in
each file; the table below gives count and file integrity.

| Profile lock | Exact pins | SHA-256 |
| --- | ---: | --- |
| `base-py311-windows.txt` | 7 | `6C8491C6908E8D42A41C695113D66C1AD4545B959032E837E26C00876425DF3A` |
| `app-py311-windows.txt` | 40 | `63568F51352A99C39B4BB769E62C1C9D508CA20D6D0C3C11BDD332ACA8146FAF` |
| `ml-py311-windows.txt` | 12 | `9817A62473E3B94701B43DBC206C774BF04423FA7EB3ECE55EBA563F230E65EE` |
| `research-py311-windows.txt` | 58 | `5CAAA18113E16A5882DFDE219A8F9C1400F562E114A2DE903024532DEE73D21A` |
| `etl-py311-windows.txt` | 21 | `E462552770041CCB013464384B00061EE8E9FAE9912846D3E39F176228AC9877` |
| `dev-full-py311-windows.txt` | 124 | `A07A6E1BBC033B16F7ABE73B9821AA077207DF57B5ED184CB014316567D7B476` |

Important preserved transitive versions include
`python-dateutil==2.9.0.post0`, `pytz==2025.2`, `tzdata==2025.2`,
`requests==2.32.5`, `openai==3.16.1`, and `threadpoolctl==3.6.0`.

**[STATIC]** Legacy requirements remain present. `requirements.txt` was
normalized from UTF-16 LE to UTF-8. The only adjusted legacy pins are
`idna==3.20` and `typing_extensions==4.16.0`, matching the previously working
environment and the minimum compatible research graph. No general refresh
was performed.

### ML artifact

**[STATIC]** `models/powertrain_scenario_ml.manifest.json` records:

- artifact: `models/powertrain_scenario_ml.joblib`;
- format: joblib;
- size: 17,461,719 bytes;
- SHA-256: `6826516f4fb256b9765958d52974df0660a6c585c5e56ae9b5f7a443ed2aee2d`;
- model version: `notebook_export_20260630T030228Z`;
- predictor: `src.vde_core.ml_prediction.NotebookPowertrainPredictor`;
- validated runtime: Python 3.11.9 on 64-bit Windows, joblib 1.5.3,
  NumPy 2.3.3, pandas 2.3.2, scikit-learn 1.9.0, SciPy 1.17.1,
  XGBoost 3.2.0;
- original training environment: **unknown** because it is not present in
  the serialized metadata.

The canonical loader now checks trusted path, size, SHA-256, Python
major/minor, and exact package versions before `joblib.load`. Explicit legacy
noncanonical overrides remain supported but are reported as unverified. There
is no silent fallback.

### Cycle resources

**[STATIC]** `data/cycles/` remains canonical. Source-tree lookup is now
anchored to the repository rather than the current working directory. Tests
prove that a homonymous cycle below an unrelated CWD cannot shadow the five
trusted source/package copies.

## 3. Clean profile verification

**[EXECUTED]** All environments used CPython 3.11.9. Each row passed
`pip install --require-hashes`, wheel installation with `--no-deps`,
`pip check`, exact comparison against the selected lock, and profile imports.

| Profile | Locked distributions | Installed distributions | Result |
| --- | ---: | ---: | --- |
| base | 7 | 10 | PASS |
| app | 40 | 43 | PASS |
| ml | 12 | 15 | PASS |
| research | 58 | 61 | PASS |
| etl | 21 | 24 | PASS |
| dev-full | 124 | 125 | PASS |

The small installed-count excess is environment bootstrap tooling, not a lock
mismatch. Every locked distribution matched exactly and every import set had
zero error.

The first dev-full install used a deeply nested worktree environment and hit
a Windows path-length error while extracting a Jedi `.pyi`. The same 124-pin
lock was retried at the short isolated path `projects\.s16c\f` and passed.
This is recorded as a Windows path-layout limitation, not a dependency
conflict.

## 4. Functional smokes

### Base

**[EXECUTED]** From a directory outside the checkout, the installed wheel
loaded `FTP75_HWFET` with 2,139 rows and listed all five cycles. Streamlit,
Plotly, joblib, scikit-learn, and XGBoost were absent from the base
environment. Result: **PASS**.

### Application

**[EXECUTED]** Eight source-tree AppTest files covered Home, VDE setup,
Roadload, Powertrain, Comparison, Database Management, Methodology, and legacy
navigation.

Result: **197 passed, 3 failed, 16 subtests passed in 87.51s**. The three
failures are established fixture failures already present in the Sprint 16B
full-suite baseline: two Comparison QA-selector cases and one Database
Management render case. AppTest is automated structural evidence; no manual
browser or visual-approval claim is made.

### Research

**[EXECUTED]** Five evidence-policy tests and one local-retrieval test passed:
**6 tests in 0.104s**. The retrieval case completed from local evidence with
no web search, external API call, or charge. This does not claim validation of
live research workflows.

### ETL

**[EXECUTED]** The clean ETL profile imported matplotlib, openpyxl, and
scikit-learn 1.9.0; it created an in-memory workbook and an Agg plot and closed
the figure without writing a production dataset. Result: **PASS**.

### ML

**[EXECUTED]** The clean ML profile verified the committed SHA-256 before
loading and ran the existing representative ICE input. Output remained:

| Output | Value |
| --- | ---: |
| `fuel_l_100km` | `6.212344646453857` |
| `fuel_l_per_100km_urb` | `7.804624557495117` |
| `fuel_l_per_100km_hw` | `4.317347526550293` |
| `gco2_km` | `143.50516133308412` |

Missing-artifact, hash-mismatch, and untrusted-path tests prove rejection
before deserialization. Result: **PASS**.

## 5. Automated tests

### Focused Sprint 16C and packaging set

**[EXECUTED]** In the combined clean environment:

```powershell
python -m pytest tests/test_dependency_management_16c.py tests/test_ml_artifact_integrity_16c.py tests/test_packaging_16b.py tests/test_ml_prediction.py -q --tb=short
```

Result: **15 passed in 21.97s**.

A broader directed compatibility set was also executed before the clean
profile run: **76 passed in 40.66s**.

### Established regression

**[EXECUTED]** Command:

```powershell
$env:ECO_DRIVE_DB_PATH = <isolated synthetic QA database>
python -m pytest tests -q --tb=short
```

Result: **2,053 passed, 15 failed, 7 skipped, 190 subtests passed in 681.18s
(0:11:21)**.

**[PRIOR EVIDENCE]** Sprint 16B: **2,046 passed, 15 failed, 7 skipped,
190 subtests passed**. The seven additional passes are exactly the new Sprint
16C tests. All 15 failing node IDs remain identical:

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

There is no unexplained new regression.

An initial `python -m pytest` without the `tests` path was also attempted. It
collected an additional 444 ETL/research source-workflow tests that are not in
the 2,068-test Sprint 16B comparison set and require ignored local artifact
trees absent from the isolated worktree. Its result is not used as acceptance
evidence. The collection scope was corrected to the established `tests/`
suite; no tests were deselected or xfailed inside that scope.

## 6. Distribution artifacts

**[EXECUTED]** An isolated-backend build attempt stalled while preparing the
backend from the index and was interrupted. The final build used
`python -m build --no-isolation` in the already hash-verified dev-full
environment. The existing Windows detached-buffer logging noise appeared,
but the command exited zero and both artifacts passed the repository
inspector.

| Artifact | Size | Members | SHA-256 |
| --- | ---: | ---: | --- |
| `ecodrive-analyst-0.7.2.tar.gz` | 961,248 | 244 | `040AD7E99F8A839DBFEFE68D6C1E41D77AC4006A52CAA263E0A7B7743801280F` |
| `ecodrive_analyst-0.7.2-py3-none-any.whl` | 1,064,992 | 215 | `E384230C932E2BE7A6F0C3E31B009E6B302A1C2A1CAEAF119A0A76CEC9F41960` |

Both contain all five packaged cycle resources. Tests, ETL scripts, models,
notebooks, and repository databases remain outside the wheel boundary.

## 7. Data and model safety

**[EXECUTED]** The isolated full-suite database was newly seeded and retained
the same SHA-256 before and after regression:

```text
F459C37D5E88857046D6DF75E9BF7F35F78297B2E067A69A956F20E4C7194D97
```

The worktree tracked database remained:

```text
CC27CDF22AE189E39F9F45609CCD23C650E822BB20655C552FF2BD89D97F4262
```

The user's separate main-worktree database remained:

```text
243AA746E456E68F9944EE140D24AF2595AF4252D3FDCB418F500C31364D52AB
```

The model artifact remained byte-identical at the manifest SHA-256. No PROD
or STAGING database was selected as a write target, and the model was not
retrained, overwritten, or migrated.

## 8. Material commands

```powershell
python -m piptools compile --allow-unsafe --generate-hashes --strip-extras ...
python -m pip install --require-hashes -r requirements\locks\<profile>-py311-windows.txt
python -m pip install --no-deps <wheel>
python -m pip check
python scripts\verify_dependency_profile.py --profile <profile> --lock <lock>
python -m unittest capabilities.technical_research.tests.test_policies ...
python -m pytest tests/test_dependency_management_16c.py tests/test_ml_artifact_integrity_16c.py tests/test_packaging_16b.py tests/test_ml_prediction.py -q --tb=short
python -m pytest tests -q --tb=short
python -m build --no-isolation --outdir <temporary-output>
python scripts\inspect_distribution_artifacts.py <temporary-output>
git diff --check
```

The complete lock-generation commands and install policy are in
`requirements/README.md`.

## 9. Files changed

Implementation commit `68ed9f33` changes 19 files:

- `pyproject.toml` and the UTF-8-normalized legacy `requirements.txt`;
- `requirements/README.md`, six generated locks, and the research
  compatibility constraint;
- the ML manifest, verifier module, and canonical-loader integration;
- the dependency-profile verifier script;
- cycle lookup and its anti-shadow test;
- two Sprint 16C test modules;
- `docs/specs/SPRINT_16C_DEPENDENCY_MANAGEMENT.md`.

This report is committed separately. Its final commit SHA is reported in the
PR/handoff because a commit cannot contain its own final SHA.

## 10. Remaining limitations and handoff

- Windows 64-bit/CPython 3.11 is the only verified lock target.
- Linux/container resolution and CI enforcement remain Sprint 17 work.
- Live external research/API behavior was not invoked or claimed.
- Installed-wheel ETL and full installed Streamlit operation remain out of
  scope; those are source-tree workflows.
- Broad resource migration, entry points, installers, and public distribution
  remain deferred.
- The Sprint 15 visual release gate remains pending.
