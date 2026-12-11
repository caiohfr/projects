"""Extract the minimum real-evidence fixture used by the Sprint 12 Phase A gate.

This utility is not run by pytest.  It documents and reproduces the extraction
from the approved, read-only Sprint 12 package without copying the 262 MB
STAGING database or the 73 MB inventory into the repository.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sqlite3

from src.vde_core.technical_research_phasea import _group_id, prepare_phase_a


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("source_root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = args.source_root.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    package = source / "inputs/EcoDrive_Sprint12_Technical_Research_Agent_PhaseA_P0_v1.0/inputs"
    groups_source = package / "p0_research_groups.csv"
    clusters_source = package / "p0_technical_clusters.csv"
    inventory_source = source / "artifacts/canonical_component_population/research_gap_vde_inventory.csv"
    public_source = source / "data/validation/phasea_p0_public_evidence.json"
    database_source = source / "data/db/staging/eco_drive_canonical_candidate.db"

    for source_path in (groups_source, clusters_source, public_source):
        (output / source_path.name).write_bytes(source_path.read_bytes())

    with groups_source.open("r", encoding="utf-8-sig", newline="") as handle:
        group_ids = {row["research_group_id"] for row in csv.DictReader(handle)}
    with inventory_source.open("r", encoding="utf-8-sig", newline="") as source_handle:
        reader = csv.DictReader(source_handle)
        fieldnames = list(reader.fieldnames or [])
        selected = [row for row in reader if _group_id(row) in group_ids]
    with (output / "research_gap_vde_inventory.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(selected)

    preparation = prepare_phase_a(
        inventory_path=output / "research_gap_vde_inventory.csv",
        p0_groups_path=output / groups_source.name,
        p0_clusters_path=output / clusters_source.name,
    )
    vde_ids = sorted(
        {int(row["vde_id"]) for row in preparation.scoped_inventory if row["gap_family"] == "ROADLOAD_STATE_UNRESOLVED"}
    )
    placeholders = ",".join("?" for _ in vde_ids)
    uri = f"file:{database_source.as_posix()}?mode=ro&immutable=1"
    with sqlite3.connect(uri, uri=True) as connection:
        connection.row_factory = sqlite3.Row
        vde_rows = [
            dict(row)
            for row in connection.execute(
                f"SELECT id, make, model, year, drive_type, source_record_id, source_payload_json "
                f"FROM vde WHERE id IN ({placeholders}) ORDER BY id",
                vde_ids,
            )
        ]
        run_rows = [
            dict(row)
            for row in connection.execute(
                f"SELECT run_id, vde_id, source_record_id, conditions_json, record_status "
                f"FROM run WHERE vde_id IN ({placeholders}) ORDER BY vde_id, run_id",
                vde_ids,
            )
        ]
    _write_jsonl(output / "vde_rows.jsonl", vde_rows)
    _write_jsonl(output / "run_rows.jsonl", run_rows)
    print(json.dumps({"inventory_rows": len(selected), "vde_rows": len(vde_rows), "run_rows": len(run_rows)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
