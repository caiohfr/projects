from __future__ import annotations

import json
from typing import Any, Mapping

from .data_repository import EngineeringDataRepository, EntityName
from .data_schemas import RecordDetailResponse, RecordListResponse
from .errors import ApiInputError, ApiNotFoundError, ApiUnavailableError
from .repository import ReadOnlyRepository, RepositoryContractError, RepositoryUnavailableError


def _repository(reader: ReadOnlyRepository | None) -> EngineeringDataRepository:
    if reader is None:
        raise ApiUnavailableError("repository_unavailable", "The server data repository is unavailable.")
    return EngineeringDataRepository(reader)


def _finite(value: Any) -> Any:
    json.dumps(value, allow_nan=False, default=str)
    return value


def list_records_http(
    reader: ReadOnlyRepository | None,
    entity: EntityName,
    *,
    filters: Mapping[str, Any],
    offset: int,
    limit: int,
) -> RecordListResponse:
    try:
        page = _repository(reader).list_records(entity, filters=filters, offset=offset, limit=limit)
    except RepositoryContractError as exc:
        raise ApiInputError("repository_contract_error", str(exc)) from exc
    except RepositoryUnavailableError as exc:
        raise ApiUnavailableError("repository_unavailable", "The server data repository is unavailable.") from exc
    payload = {
        "entity": entity,
        "records": page.records,
        "page": {"offset": page.offset, "limit": page.limit, "total": page.total},
    }
    return RecordListResponse.model_validate(_finite(payload))


def get_record_http(
    reader: ReadOnlyRepository | None,
    entity: EntityName,
    record_id: str | int,
) -> RecordDetailResponse:
    try:
        record = _repository(reader).get_record(entity, record_id)
    except RepositoryContractError as exc:
        raise ApiInputError("repository_contract_error", str(exc)) from exc
    except RepositoryUnavailableError as exc:
        raise ApiUnavailableError("repository_unavailable", "The server data repository is unavailable.") from exc
    if record is None:
        raise ApiNotFoundError("record_not_found", f"The requested {entity} record was not found.")
    identity = str(record["canonical_identity"])
    return RecordDetailResponse.model_validate(_finite({"entity": entity, "identity": identity, "record": record}))


__all__ = ["get_record_http", "list_records_http"]
