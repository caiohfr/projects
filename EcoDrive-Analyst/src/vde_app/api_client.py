"""HTTP-only application boundary. No repository or engineering-service calls.

Wire contracts are shared with the API, without importing its ASGI application.
The app extra supplies HTTPX and Pydantic; FastAPI is server-only.
"""

from __future__ import annotations

import json
import math
from urllib.parse import quote

import httpx
from pydantic import ValidationError, field_validator

from src.vde_api.data_schemas import RecordDetailResponse, RecordListResponse
from src.vde_api.engineering_schemas import (
    LoadCaseCalculateRequest,
    LoadCaseCalculateResponse,
    RepositoryLoadCaseRequest,
    RepositoryLoadCaseResponse,
    RoadloadCalculateRequest,
    RoadloadCalculateResponse,
)
from src.vde_api.scenario_schemas import (
    PowertrainEstimateRequest,
    PowertrainEstimateResponse,
    RepositoryQuickScenarioRequest,
    RepositoryQuickScenarioResponse,
)
from src.vde_api.schemas import ErrorResponse, HealthResponse
from src.vde_core.quick_scenario.efficiency_resolution import QuickEfficiencyResolution
from src.vde_core.quick_scenario.contracts import DomainReadiness, QuickVehicleReadiness
from .execution import ApiClientConfig

_ENTITIES = {"vde": "vdes", "fuelcons": "fuelcons", "tire": "tires", "component": "components"}


class ClientQuickResponse(RepositoryQuickScenarioResponse):
    efficiency: QuickEfficiencyResolution

    @field_validator("vehicle")
    @classmethod
    def validate_readiness(cls, vehicle):
        readiness = vehicle.readiness
        canonical = QuickVehicleReadiness(
            mass=DomainReadiness(readiness.mass),
            aero=DomainReadiness(readiness.aero),
            tire=DomainReadiness(readiness.tire),
        )
        if readiness.all_ready != canonical.all_ready:
            raise ValueError("Inconsistent Quick Scenario readiness.")
        return vehicle


class EcoDriveApiError(RuntimeError):
    def __init__(self, code, message, *, status_code=None, details=()):
        super().__init__(message)
        self.code = code
        self.status_code = status_code
        self.details = tuple(details)

    def __str__(self):
        return f"{self.code}: {super().__str__()}"


def _reject_constant(value):
    raise ValueError(f"Nonfinite JSON value: {value}")


def _finite_float(value):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("Nonfinite JSON number")
    return result


class EcoDriveApiClient:
    def __init__(self, config: ApiClientConfig | None = None, *, transport=None):
        self.config = config or ApiClientConfig.from_environment()
        self._http = httpx.Client(
            base_url=self.config.base_url.rstrip("/") + "/",
            timeout=httpx.Timeout(self.config.timeout_seconds, connect=self.config.connect_timeout_seconds),
            transport=transport,
            follow_redirects=False,
            trust_env=False,
        )

    def close(self):
        self._http.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _request(self, method, path, response_type, *, payload=None, params=None):
        try:
            response = self._http.request(method, path, json=payload, params=params)
        except httpx.TimeoutException as exc:
            raise EcoDriveApiError("timeout", "The API request timed out. No local calculation was run.") from exc
        except httpx.RequestError as exc:
            raise EcoDriveApiError("server_unavailable", "Cannot reach the API. No local calculation was run.") from exc
        try:
            body = json.loads(response.text, parse_constant=_reject_constant, parse_float=_finite_float)
        except (ValueError, UnicodeError) as exc:
            raise EcoDriveApiError(
                "invalid_response", "The API returned invalid JSON.", status_code=response.status_code
            ) from exc
        if not response.is_success:
            try:
                error = ErrorResponse.model_validate(body).error
            except ValidationError as exc:
                raise EcoDriveApiError(
                    "http_error", "The API request failed.", status_code=response.status_code
                ) from exc
            raise EcoDriveApiError(
                error.code,
                error.message,
                status_code=response.status_code,
                details=[item.model_dump() for item in error.details],
            )
        try:
            return response_type.model_validate(body)
        except (ValidationError, ValueError, TypeError) as exc:
            raise EcoDriveApiError(
                "invalid_response", "The API response violates its contract.", status_code=response.status_code
            ) from exc

    def _post(self, path, payload, request_type, response_type):
        try:
            request = request_type.model_validate(payload)
        except ValidationError as exc:
            raise EcoDriveApiError(
                "invalid_request",
                "Inputs violate the API contract.",
                details=[
                    {"field": ".".join(map(str, error["loc"])), "issue": error["type"]}
                    for error in exc.errors(include_input=False)
                ],
            ) from exc
        return self._request("POST", path, response_type, payload=request.model_dump(mode="json"))

    def health(self):
        return self._request("GET", "health", HealthResponse)

    def list_records(self, entity, *, filters=None):
        if entity not in _ENTITIES:
            raise ValueError("Unsupported read-only entity.")
        records = []
        total = None
        for _ in range(self.config.max_pages):
            page = self._request(
                "GET",
                f"api/v1/data/{_ENTITIES[entity]}",
                RecordListResponse,
                params={**(filters or {}), "offset": len(records), "limit": self.config.page_size},
            )
            if (
                page.entity != entity
                or page.page.offset != len(records)
                or page.page.limit != self.config.page_size
                or page.page.total < 0
                or (total is not None and total != page.page.total)
            ):
                raise EcoDriveApiError(
                    "invalid_pagination", "The API catalog changed or returned inconsistent pagination. Refresh it."
                )
            total = page.page.total
            expected = min(self.config.page_size, max(0, total - len(records)))
            if len(page.records) != expected:
                raise EcoDriveApiError("invalid_pagination", "The API returned an incomplete catalog page.")
            records.extend(page.records)
            identities = [row.get("canonical_identity") for row in records]
            prefix = "fc" if entity == "fuelcons" else entity
            if any(
                not isinstance(identity, str) or not identity.startswith(prefix + ":") for identity in identities
            ) or len(set(identities)) != len(identities):
                raise EcoDriveApiError("invalid_response", "The API catalog contains missing or duplicate identities.")
            if len(records) == total:
                return records
        raise EcoDriveApiError("pagination_limit", "The API catalog exceeded the configured page limit.")

    def get_record(self, entity, record_id):
        if entity not in _ENTITIES:
            raise ValueError("Unsupported read-only entity.")
        result = self._request(
            "GET", f"api/v1/data/{_ENTITIES[entity]}/{quote(str(record_id), safe='')}", RecordDetailResponse
        )
        prefix = "fc" if entity == "fuelcons" else entity
        if (
            result.entity != entity
            or result.identity != f"{prefix}:{record_id}"
            or result.record.get("canonical_identity") != result.identity
        ):
            raise EcoDriveApiError("invalid_response", "The API returned another entity.")
        return result.record

    def repository_load_case(self, payload):
        return self._post(
            "api/v1/repository/load-cases/calculate", payload, RepositoryLoadCaseRequest, RepositoryLoadCaseResponse
        )

    def load_case(self, payload):
        return self._post("api/v1/load-cases/calculate", payload, LoadCaseCalculateRequest, LoadCaseCalculateResponse)

    def roadload(self, payload):
        return self._post("api/v1/roadload/calculate", payload, RoadloadCalculateRequest, RoadloadCalculateResponse)

    def quick_scenario(self, payload):
        response = self._post(
            "api/v1/repository/quick-scenarios/calculate", payload, RepositoryQuickScenarioRequest, ClientQuickResponse
        )
        source_identity = (
            payload.source_identity
            if isinstance(payload, RepositoryQuickScenarioRequest)
            else payload["source_identity"]
        )
        if response.source_identity != source_identity:
            raise EcoDriveApiError("invalid_response", "The API returned another source scenario.")
        return response

    def estimate_powertrain(self, payload):
        return self._post("api/v1/powertrain/estimate", payload, PowertrainEstimateRequest, PowertrainEstimateResponse)
