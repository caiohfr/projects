from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import re
import sqlite3
from typing import Any, Iterator, Protocol, Sequence


class RepositoryUnavailableError(RuntimeError):
    """The server-configured read-only repository cannot be used."""


class RepositoryContractError(ValueError):
    """A repository operation violates the fixed read-only contract."""


_READ_PREFIXES = ("SELECT", "WITH", "PRAGMA")
_WRITE_TOKENS = re.compile(
    r"\b(ALTER|ATTACH|CREATE|DELETE|DETACH|DROP|INSERT|REINDEX|REPLACE|UPDATE|VACUUM)\b",
    re.IGNORECASE,
)
_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _validate_read_sql(sql: str) -> str:
    statement = str(sql or "").strip()
    if not statement or not statement.upper().startswith(_READ_PREFIXES) or _WRITE_TOKENS.search(statement):
        raise RepositoryContractError("Only parameterized read-only SQL is permitted.")
    return statement


def quote_identifier(identifier: str) -> str:
    """Quote a server-owned identifier; never accepts client input."""

    value = str(identifier or "")
    if not _IDENTIFIER.fullmatch(value):
        raise RepositoryContractError("Invalid server-owned SQLite identifier.")
    return f'"{value}"'


class ReadOnlyRepository(Protocol):
    def fetch_all(self, sql: str, params: Sequence[Any] = ()) -> list[dict[str, Any]]: ...

    def fetch_one(self, sql: str, params: Sequence[Any] = ()) -> dict[str, Any] | None: ...

    def table_names(self) -> frozenset[str]: ...

    def table_columns(self, table: str) -> frozenset[str]: ...


@dataclass(frozen=True)
class ReadOnlySqliteRepository:
    """Explicit per-request SQLite reader with no global DB selection.

    Connections use SQLite URI read-only mode plus ``query_only``.  The
    configured path is server-owned and never accepted from an HTTP payload.
    No directory creation, schema initialization, migration or fixture-mode
    mutation occurs here.
    """

    database_path: Path
    timeout_seconds: float = 5.0

    def __init__(self, database_path: str | Path, timeout_seconds: float = 5.0):
        object.__setattr__(self, "database_path", Path(database_path).expanduser().resolve())
        object.__setattr__(self, "timeout_seconds", float(timeout_seconds))

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        if not self.database_path.is_file():
            raise RepositoryUnavailableError("The configured data repository is unavailable.")
        uri = f"{self.database_path.as_uri()}?mode=ro"
        try:
            connection = sqlite3.connect(uri, uri=True, timeout=self.timeout_seconds)
        except sqlite3.Error as exc:
            raise RepositoryUnavailableError("The configured data repository is unavailable.") from exc
        try:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA query_only = ON")
            connection.execute("PRAGMA foreign_keys = ON")
            yield connection
        except sqlite3.Error as exc:
            raise RepositoryUnavailableError("The configured data repository could not be read.") from exc
        finally:
            connection.close()

    def fetch_all(self, sql: str, params: Sequence[Any] = ()) -> list[dict[str, Any]]:
        statement = _validate_read_sql(sql)
        with self.connection() as connection:
            return [dict(row) for row in connection.execute(statement, tuple(params)).fetchall()]

    def fetch_one(self, sql: str, params: Sequence[Any] = ()) -> dict[str, Any] | None:
        statement = _validate_read_sql(sql)
        with self.connection() as connection:
            row = connection.execute(statement, tuple(params)).fetchone()
            return dict(row) if row is not None else None

    def table_names(self) -> frozenset[str]:
        rows = self.fetch_all("SELECT name FROM sqlite_master WHERE type IN ('table', 'view')")
        return frozenset(str(row["name"]) for row in rows)

    def table_columns(self, table: str) -> frozenset[str]:
        if table not in self.table_names():
            return frozenset()
        rows = self.fetch_all(f"PRAGMA table_info({quote_identifier(table)})")
        return frozenset(str(row["name"]) for row in rows)


@dataclass(frozen=True)
class ApiDependencies:
    repository: ReadOnlyRepository | None = None
    trusted_ml_root: Path | None = None

    def __init__(
        self,
        *,
        repository: ReadOnlyRepository | None = None,
        trusted_ml_root: str | Path | None = None,
    ):
        object.__setattr__(self, "repository", repository)
        object.__setattr__(
            self,
            "trusted_ml_root",
            None if trusted_ml_root is None else Path(trusted_ml_root).expanduser().resolve(),
        )


__all__ = [
    "ApiDependencies",
    "ReadOnlyRepository",
    "ReadOnlySqliteRepository",
    "RepositoryContractError",
    "RepositoryUnavailableError",
    "quote_identifier",
]
