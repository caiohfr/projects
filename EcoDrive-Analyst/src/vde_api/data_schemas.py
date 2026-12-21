from __future__ import annotations

from typing import Any, Literal

from pydantic import Field, StrictInt, StrictStr

from .schemas import StrictApiModel


class PageMetadata(StrictApiModel):
    offset: StrictInt
    limit: StrictInt
    total: StrictInt


class RecordListResponse(StrictApiModel):
    entity: Literal["vde", "fuelcons", "tire", "component"]
    records: list[dict[str, Any]]
    page: PageMetadata


class RecordDetailResponse(StrictApiModel):
    entity: Literal["vde", "fuelcons", "tire", "component"]
    identity: StrictStr
    record: dict[str, Any]


class RecordStatusFilter(StrictApiModel):
    value: Literal["ACTIVE", "ARCHIVED"] = Field()


__all__ = ["PageMetadata", "RecordDetailResponse", "RecordListResponse", "RecordStatusFilter"]
