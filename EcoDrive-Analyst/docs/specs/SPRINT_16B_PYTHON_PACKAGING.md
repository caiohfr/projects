# Sprint 16B — Python Packaging & Distribution Foundation

Date: 2026-12-01

Status: implemented for private engineering-core distribution

## Purpose

Sprint 16B makes the existing EcoDrive codebase installable with standard
Python packaging while preserving the public `src.vde_core`, `src.vde_app`
and `capabilities.technical_research` namespaces. It does not create a public
release, standalone installer, namespace migration, dependency modernization
or database migration.

The supported packaging envelope is CPython 3.11. The application remains a
source-tree Streamlit workflow; the installed-wheel acceptance surface is the
engineering core plus the packaged regulatory cycles.

## Distribution metadata

The distribution is named `ecodrive-analyst` and uses application version
`0.7.2`, the version already exposed by `app.py`. The build backend is
`setuptools.build_meta` with the previously audited setuptools `65.5.0`.

Dependency groups are intentionally narrow:

| Group | Dependencies |
|---|---|
| base | `numpy==2.3.3`, `pandas==2.3.2`, `scipy==1.17.1` |
| `app` | `plotly==6.3.0`, `streamlit==1.49.1` |
| `ml` | `joblib==1.5.3`, `scikit-learn==1.9.0`, `xgboost==3.2.0` |
| `dev` | `ipykernel==6.29.2`, `pytest==9.1.1` |

The existing requirements files remain unchanged. Research, ETL and complete
transitive constraints are deferred to Sprint 16C. In particular, including
the research namespace in package discovery does not yet claim that a base
installation supports research workflows.

## Package discovery

Discovery starts at the repository root because `src` is the established
public top-level package, not a conventional setuptools source directory.
Namespace discovery includes `src*` and `capabilities*`, excludes tests and
non-runtime trees, and explicitly preserves the namespace-only
`src.vde_core.estimation` package.

The wheel does not discover or install repository `tests`, ETL, models,
notebooks, operational scripts, documentation or bulk repository assets.

## Core and application boundary

The state/domain implementation formerly owned by
`src.vde_app.components.vde_request_domain_editors` is UI-independent: it has
no Streamlit dependency and only coordinates canonical core resolvers and
display-neutral request state. Its implementation now lives in
`src.vde_core.vde_request_domain_editors`.

The old application module is a compatibility export shim. Existing app and
test imports therefore remain valid, while
`src.vde_core.vde_request_compact_state` no longer imports from `src.vde_app`.
No formula or request behavior was rewritten.

## Runtime resources

The five existing cycle CSVs are copied byte-for-byte into
`src/vde_core/resources/cycles` and explicitly allowlisted as package data:

- `FTP75.csv`
- `FTP75_HWFET.csv`
- `FTP_75_3BAGs.csv`
- `HWFET.csv`
- `WLTP_Class3ab.csv`

`src.vde_core.cycles` preserves the existing source-tree behavior by first
checking `data/cycles`. When that directory is absent, as in an installed
wheel invoked from an external working directory, it reads the immutable
package copy through `importlib.resources`. Tests require the package copies
to remain byte-identical to the source-tree cycles.

No SQLite database, serialized ML model, image tree, notebook, bulk dataset,
credential or private configuration is package data. Database paths remain
external and the core import/cycle/calculation smoke does not create an
implicit database.

## Build and inspection contract

`scripts/inspect_distribution_artifacts.py` inspects one wheel and one source
distribution. It rejects SQLite files, serialized ML artifacts, notebooks,
model/notebook/data-image/data-db directories and credential-like files. It
also verifies required namespaces, metadata and all five cycle resources. For
the wheel it rejects runtime inclusion of tests, ETL, models, notebooks and
scripts.

The focused `tests/test_packaging_16b.py` coverage asserts:

1. namespace-aware discovery and `src.vde_core.estimation` inclusion;
2. exclusion of runtime test packages;
3. absence of the core-to-app import;
4. compatibility of the old app helper import path;
5. byte parity and external-working-directory loading for packaged cycles.

## Supported and deferred workflows

Supported in 16B:

- wheel and sdist builds;
- base wheel installation on Python 3.11;
- core imports without Streamlit, Plotly or ML dependencies;
- deterministic Vehicle Demand calculation outside the checkout;
- packaged regulatory-cycle loading outside the checkout;
- editable installation for development;
- existing source-tree application execution with the app dependencies.

Deferred to 16C:

- complete research and ETL extras;
- a reproducible constraints/lock strategy for transitive dependencies;
- ML artifact compatibility manifest and installed-artifact workflow;
- broader resource portability for templates, images and application pages;
- entry points or a standalone application installer.

Fixture redesign and the outstanding Sprint 15 visual release gate remain
outside this sprint.
