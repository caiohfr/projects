from __future__ import annotations

from pathlib import Path
import sqlite3

import pytest

from src.vde_app.runtime_database import authorize_legacy_fixture_context, select_runtime_database
from src.vde_core import db as db_module


def _table_names(path: Path) -> set[str]:
    with sqlite3.connect(path) as connection:
        return {str(row[0]) for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}


def test_explicit_qa_fixture_selection_preserves_legacy_contract(tmp_path: Path) -> None:
    original = db_module.current_db_path()
    fixture = tmp_path / "synthetic-qa.db"
    context = authorize_legacy_fixture_context({}, fixture)
    try:
        selected, updated = select_runtime_database(context, fixture)
        db_module.ensure_db()
        assert Path(selected) == fixture
        assert updated["legacy_fixture"] is True
        assert "vde_db" in _table_names(fixture)
    finally:
        db_module.configure_db_path(original)


@pytest.mark.parametrize("database_name", ["prod-copy.db", "staging-copy.db", "other-canonical.db"])
def test_stale_qa_context_cannot_create_legacy_schema_in_canonical_database(
    tmp_path: Path,
    database_name: str,
) -> None:
    original = db_module.current_db_path()
    fixture = tmp_path / "synthetic-qa.db"
    canonical = tmp_path / database_name
    with sqlite3.connect(canonical) as connection:
        connection.execute("CREATE TABLE canonical_marker (id INTEGER PRIMARY KEY)")

    stale_context = authorize_legacy_fixture_context({}, fixture)
    try:
        select_runtime_database(stale_context, fixture)
        selected, updated = select_runtime_database(stale_context, canonical)
        db_module.ensure_db()

        assert Path(selected) == canonical
        assert updated["legacy_fixture"] is False
        assert "legacy_fixture_db_path" not in updated
        assert _table_names(canonical) == {"canonical_marker"}
    finally:
        db_module.configure_db_path(original)


def test_core_rejects_fixture_authorization_for_a_different_path(tmp_path: Path) -> None:
    original = db_module.current_db_path()
    fixture = tmp_path / "synthetic-qa.db"
    canonical = tmp_path / "protected-copy.db"
    try:
        with pytest.raises(RuntimeError, match="authorization"):
            db_module.configure_db_path(
                canonical,
                legacy_fixture=True,
                legacy_fixture_path=fixture,
            )
        assert not canonical.exists()
    finally:
        db_module.configure_db_path(original)


def test_reviewed_ui_surfaces_use_guarded_runtime_selection() -> None:
    root = Path(__file__).resolve().parents[1]
    for relative in ("pages/Comparison_Report.py", "pages/Database_Management.py", "pages/VDE_Setup.py"):
        source = (root / relative).read_text(encoding="utf-8")
        assert "select_runtime_database(" in source
        assert "configure_db_path(" not in source
