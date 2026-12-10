# Sprint 12 Phase A real-evidence fixture

This is a minimal, lossless extraction of the public regulatory evidence used
by the existing Phase A gate. It was recovered from the approved Sprint 12
source package in the user's established EcoDrive checkout. It is not a
synthetic replacement and does not change the gate's expected 12 clusters, 28
groups, 131 child tasks, 1,138 internal evidence records, 201 public evidence
records, or conservative resolution outcomes.

The extraction excludes unrelated STAGING tables and rows. Tests materialize a
disposable SQLite database from the two JSONL files; no committed or user-local
database is opened by the gate.

Approved source integrity:

- full inventory: `6b722217c48dfb4c979cbd7b74b6a3a57a3c2246f34299261d546a885f6cee2e`
- read-only source database: `8afac44888388452e9ebf85f8162b2bfa233dfcc74ac3c924339f235a0ea0330`
- public evidence catalog: `52c55ef2ac37656c02b05d4bd34974bcda6342a341e29aaa1fc6d7ec9aac3010`

Extracted fixture integrity:

- scoped inventory: `5220354470c69229c45672d9d9c9ac3843a7096a20bf602997cee3b84179084b`
- VDE rows: `80d8ece2a4787fb6afd3cc982e3e3f066f9d129c91cbdd5e02aa7305a6392d6b`
- run rows: `36e377097b4da6d84034b5bbfb252540057b28ecb6cbaf5e86ff83c848e4a036`

`extract_from_approved_source.py` documents the deterministic extraction and
uses SQLite read-only/immutable mode for the original database.
