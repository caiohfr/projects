from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from src.vde_core.db import configure_db_path, current_db_path


LEGACY_FIXTURE_PATH_KEY = "legacy_fixture_db_path"


def authorize_legacy_fixture_context(context: Mapping[str, object] | None, fixture_path: str | Path) -> dict:
    """Bind legacy behavior to one explicitly selected fixture database."""
    updated = dict(context or {})
    selected = str(fixture_path)
    updated["db_path"] = selected
    updated["legacy_fixture"] = True
    updated[LEGACY_FIXTURE_PATH_KEY] = selected
    return updated


def select_runtime_database(
    context: Mapping[str, object] | None,
    selected_path: str | Path | None,
) -> tuple[str, dict]:
    """Apply a runtime selection and discard stale fixture authorization."""
    updated = dict(context or {})
    selected = str(selected_path or current_db_path())
    authorized_path = str(updated.get(LEGACY_FIXTURE_PATH_KEY) or "").strip() or None
    requested = bool(updated.get("legacy_fixture"))

    legacy_fixture = False
    if requested and authorized_path is not None:
        try:
            resolved = configure_db_path(
                selected,
                legacy_fixture=True,
                legacy_fixture_path=authorized_path,
            )
            legacy_fixture = True
        except RuntimeError:
            resolved = configure_db_path(selected)
    else:
        resolved = configure_db_path(selected)

    updated["db_path"] = str(resolved)
    updated["legacy_fixture"] = legacy_fixture
    if not legacy_fixture:
        updated.pop(LEGACY_FIXTURE_PATH_KEY, None)
    return str(resolved), updated


__all__ = [
    "LEGACY_FIXTURE_PATH_KEY",
    "authorize_legacy_fixture_context",
    "select_runtime_database",
]
