from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Mapping

from .repository import ReadOnlyRepository, RepositoryContractError, quote_identifier


EntityName = Literal["vde", "fuelcons", "tire", "component"]

_TABLE_CANDIDATES: Mapping[EntityName, tuple[str, ...]] = {
    "vde": ("vde", "vde_db"),
    "fuelcons": ("fuelcons", "fuelcons_db"),
    "tire": ("tire_db", "tire_roadload_db"),
    "component": ("component_db",),
}
_ID_CANDIDATES: Mapping[EntityName, tuple[str, ...]] = {
    "vde": ("vde_id", "id"),
    "fuelcons": ("fuelcons_id", "id"),
    "tire": ("tire_id", "id"),
    "component": ("component_id", "component_code", "id"),
}
_FILTER_COLUMNS: Mapping[EntityName, frozenset[str]] = {
    "vde": frozenset({"legislation", "category", "make", "record_status"}),
    "fuelcons": frozenset({"vde_id", "electrification", "fuel_type", "record_status"}),
    "tire": frozenset({"manufacturer", "model", "size_code", "standard_family", "record_status"}),
    "component": frozenset({"domain", "component_domain", "record_status"}),
}
_CANONICAL_COMPONENT_DOMAIN = {
    "transmission": "TRANSMISSION",
    "brake": "BRAKE",
    "axle_hubs": "AXLE_HUBS",
    "parasitic": "PARASITIC",
}


@dataclass(frozen=True)
class RecordPage:
    records: list[dict[str, Any]]
    total: int
    offset: int
    limit: int


class EngineeringDataRepository:
    """Typed, read-only queries over supported canonical/legacy table names."""

    def __init__(self, reader: ReadOnlyRepository):
        self._reader = reader

    def _shape(self, entity: EntityName) -> tuple[str, str, frozenset[str]]:
        names = self._reader.table_names()
        table = next((candidate for candidate in _TABLE_CANDIDATES[entity] if candidate in names), None)
        if table is None:
            raise RepositoryContractError(f"The configured repository has no supported {entity} table.")
        columns = self._reader.table_columns(table)
        identifier = next((candidate for candidate in _ID_CANDIDATES[entity] if candidate in columns), None)
        if identifier is None:
            raise RepositoryContractError(f"The configured {entity} table has no canonical identity column.")
        return table, identifier, columns

    @staticmethod
    def _decorate(entity: EntityName, row: dict[str, Any], identifier: str) -> dict[str, Any]:
        record = dict(row)
        value = record.get(identifier)
        prefix = "fc" if entity == "fuelcons" else entity
        record.setdefault("canonical_identity", f"{prefix}:{value}")
        if entity == "tire" and "record_status" not in record:
            record["record_status"] = "ACTIVE" if record.get("is_active", 1) else "ARCHIVED"
        return record

    def list_records(
        self,
        entity: EntityName,
        *,
        filters: Mapping[str, Any],
        offset: int,
        limit: int,
    ) -> RecordPage:
        table, identifier, columns = self._shape(entity)
        where: list[str] = []
        params: list[Any] = []
        for requested, value in filters.items():
            if value is None:
                continue
            if requested not in _FILTER_COLUMNS[entity]:
                raise RepositoryContractError(f"Unsupported {entity} filter: {requested}.")
            column = requested
            if entity == "component" and requested == "domain" and "domain" not in columns:
                column = "component_domain"
                normalized_domain = _CANONICAL_COMPONENT_DOMAIN.get(str(value).strip().lower())
                if normalized_domain is None:
                    raise RepositoryContractError(f"Unsupported canonical component domain: {value}.")
                value = normalized_domain
            if entity == "tire" and requested == "record_status" and "record_status" not in columns:
                if "is_active" not in columns:
                    raise RepositoryContractError("Tire record status is unavailable in the configured repository.")
                column = "is_active"
                value = 1 if str(value).upper() == "ACTIVE" else 0
            if column not in columns:
                raise RepositoryContractError(f"Filter {requested} is unavailable in the configured repository.")
            where.append(f"{quote_identifier(column)} = ?")
            params.append(value)
        predicate = "" if not where else " WHERE " + " AND ".join(where)
        quoted_table = quote_identifier(table)
        count = self._reader.fetch_one(f"SELECT COUNT(*) AS total FROM {quoted_table}{predicate}", params)
        rows = self._reader.fetch_all(
            f"SELECT * FROM {quoted_table}{predicate} ORDER BY {quote_identifier(identifier)} ASC LIMIT ? OFFSET ?",
            (*params, int(limit), int(offset)),
        )
        return RecordPage(
            records=[self._decorate(entity, row, identifier) for row in rows],
            total=int((count or {}).get("total", 0)),
            offset=int(offset),
            limit=int(limit),
        )

    def get_record(self, entity: EntityName, record_id: str | int) -> dict[str, Any] | None:
        table, identifier, _columns = self._shape(entity)
        row = self._reader.fetch_one(
            f"SELECT * FROM {quote_identifier(table)} "
            f"WHERE CAST({quote_identifier(identifier)} AS TEXT) = ? "
            f"ORDER BY {quote_identifier(identifier)} ASC LIMIT 1",
            (str(record_id),),
        )
        return None if row is None else self._decorate(entity, row, identifier)

    def peer_candidates(self, filters: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
        """Repository-explicit equivalent of the canonical nearest-peer join."""

        fuel_table, _fuel_id, fuel_columns = self._shape("fuelcons")
        vde_table, vde_id, vde_columns = self._shape("vde")
        required_fuel = {"vde_id", "electrification"}
        if not required_fuel.issubset(fuel_columns):
            raise RepositoryContractError("FuelCons peer relationship fields are unavailable.")
        selected = (
            "f.*, "
            + ", ".join(
                f"v.{quote_identifier(name)} AS {quote_identifier(name)}"
                for name in (
                    "make",
                    "model",
                    "year",
                    "category",
                    "legislation",
                    "mass_kg",
                    "engine_size_l",
                    "transmission_type",
                    "drive_type",
                    "coast_A_N",
                    "coast_B_N_per_kph",
                    "coast_C_N_per_kph2",
                    "vde_total_mj_per_km",
                    "vde_net_mj_per_km",
                )
                if name in vde_columns
            )
        ).rstrip(", ")
        sql = (
            f"SELECT {selected} FROM {quote_identifier(fuel_table)} AS f "
            f"JOIN {quote_identifier(vde_table)} AS v ON v.{quote_identifier(vde_id)} = f.vde_id WHERE 1=1"
        )
        params: list[Any] = []
        active = dict(filters or {})
        for field, owner in (
            ("legislation", "v"),
            ("electrification", "f"),
            ("category", "v"),
            ("make", "v"),
        ):
            value = active.get(field)
            available = vde_columns if owner == "v" else fuel_columns
            if value is not None and field not in available:
                raise RepositoryContractError(f"Peer filter {field} is unavailable in the configured repository.")
            if value is not None:
                sql += f" AND {owner}.{quote_identifier(field)} = ?"
                params.append(value)
        if active.get("exclude_vde_id") is not None:
            sql += " AND f.vde_id <> ?"
            params.append(int(active["exclude_vde_id"]))
        sql += " ORDER BY f.created_at DESC" if "created_at" in fuel_columns else " ORDER BY f.vde_id ASC"
        return self._reader.fetch_all(sql, params)


__all__ = ["EngineeringDataRepository", "EntityName", "RecordPage"]
