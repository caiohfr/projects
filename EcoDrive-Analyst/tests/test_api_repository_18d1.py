from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sqlite3

import pytest

from src.vde_api.main import create_app
from src.vde_api.repository import ApiDependencies, ReadOnlySqliteRepository, RepositoryContractError
from src.vde_core import db as db_module


def _database(path: Path, marker: str) -> Path:
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE sample (id INTEGER PRIMARY KEY, marker TEXT NOT NULL)")
        connection.execute("INSERT INTO sample (marker) VALUES (?)", (marker,))
    return path


def test_read_only_repository_is_dependency_injected_without_global_db_mutation(tmp_path: Path) -> None:
    original_path = db_module.current_db_path()
    original_fixture_mode = db_module.LEGACY_FIXTURE_MODE
    repository = ReadOnlySqliteRepository(_database(tmp_path / "api.db", "isolated"))

    app = create_app()
    configured = create_app(dependencies=ApiDependencies(repository=repository))

    assert app.state.api_dependencies.repository is None
    assert configured.state.api_dependencies.repository is repository
    assert repository.fetch_one("SELECT marker FROM sample WHERE id=?", (1,)) == {"marker": "isolated"}
    assert db_module.current_db_path() == original_path
    assert db_module.LEGACY_FIXTURE_MODE is original_fixture_mode


def test_concurrent_repositories_are_isolated_and_use_distinct_connections(tmp_path: Path) -> None:
    repositories = [
        ReadOnlySqliteRepository(_database(tmp_path / "left.db", "left")),
        ReadOnlySqliteRepository(_database(tmp_path / "right.db", "right")),
    ]

    def read(repository: ReadOnlySqliteRepository) -> str:
        row = repository.fetch_one("SELECT marker FROM sample WHERE id=?", (1,))
        assert row is not None
        return str(row["marker"])

    with ThreadPoolExecutor(max_workers=8) as executor:
        values = list(executor.map(read, repositories * 20))

    assert values.count("left") == values.count("right") == 20


@pytest.mark.parametrize(
    "statement",
    [
        "UPDATE sample SET marker='changed' WHERE id=1",
        "DELETE FROM sample",
        "CREATE TABLE forbidden (id INTEGER)",
        "SELECT 1; DROP TABLE sample",
    ],
)
def test_repository_rejects_non_read_sql_before_sqlite_execution(tmp_path: Path, statement: str) -> None:
    repository = ReadOnlySqliteRepository(_database(tmp_path / "readonly.db", "preserved"))

    with pytest.raises(RepositoryContractError, match="read-only"):
        repository.fetch_all(statement)

    assert repository.fetch_one("SELECT marker FROM sample WHERE id=?", (1,)) == {"marker": "preserved"}


def test_sqlite_connection_enforces_query_only_even_for_direct_connection_use(tmp_path: Path) -> None:
    repository = ReadOnlySqliteRepository(_database(tmp_path / "query-only.db", "preserved"))

    with repository.connection() as connection:
        assert connection.execute("PRAGMA query_only").fetchone()[0] == 1
        with pytest.raises(sqlite3.OperationalError):
            connection.execute("UPDATE sample SET marker='changed' WHERE id=1")

    assert repository.fetch_one("SELECT marker FROM sample WHERE id=?", (1,)) == {"marker": "preserved"}
