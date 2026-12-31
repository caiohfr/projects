from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from typing import Literal

from fastapi import FastAPI, Query, Request

from src.vde_core.cycles import list_cycle_names
from src.vde_core.vehicle_demand.contracts import VEHICLE_DEMAND_CONTRACT_VERSION
from src.vde_core.vehicle_demand.engine import VEHICLE_DEMAND_ENGINE_VERSION

from .errors import ApiInputError, install_error_handlers
from .engineering_schemas import (
    LoadCaseCalculateRequest,
    LoadCaseCalculateResponse,
    RoadloadCalculateRequest,
    RoadloadCalculateResponse,
    VehicleDemandProfileEnvelope,
    VehicleDemandProfileRequest,
    RepositoryLoadCaseRequest,
    RepositoryLoadCaseResponse,
)
from .engineering_service import (
    build_vehicle_demand_profile_http,
    calculate_load_case_http,
    calculate_roadload_http,
    calculate_repository_load_case_http,
)
from .data_schemas import RecordDetailResponse, RecordListResponse
from .data_service import get_record_http, list_records_http
from .schemas import (
    CycleCatalogResponse,
    ErrorResponse,
    HealthResponse,
    MetadataResponse,
    VehicleDemandCalculateRequest,
    VehicleDemandCalculateResponse,
)
from .scenario_schemas import (
    PowertrainEstimateRequest,
    PowertrainEstimateResponse,
    QuickScenarioCalculateRequest,
    QuickScenarioCalculateResponse,
    RepositoryQuickScenarioRequest,
    RepositoryQuickScenarioResponse,
    SystemScenarioCalculateRequest,
    SystemScenarioCalculateResponse,
)
from .scenario_service import (
    calculate_quick_scenario_http,
    calculate_repository_quick_scenario_http,
    calculate_system_scenario_http,
    estimate_powertrain_http,
)
from .repository import ApiDependencies
from .service import calculate_vehicle_demand_http


API_VERSION = "v1"


def _application_version() -> str:
    try:
        return version("ecodrive-analyst")
    except PackageNotFoundError:
        return "unknown"


def create_app(*, dependencies: ApiDependencies | None = None) -> FastAPI:
    application = FastAPI(
        title="EcoDrive Engineering API",
        version=API_VERSION,
        description="Validated HTTP boundary for canonical EcoDrive engineering services.",
    )
    application.state.api_dependencies = dependencies or ApiDependencies()
    install_error_handlers(application)

    @application.get("/health", response_model=HealthResponse, tags=["service"])
    def health() -> HealthResponse:
        return HealthResponse(status="ok")

    @application.get("/api/v1/meta", response_model=MetadataResponse, tags=["metadata"])
    def metadata() -> MetadataResponse:
        return MetadataResponse(
            api_version=API_VERSION,
            application_version=_application_version(),
            vehicle_demand_contract_version=VEHICLE_DEMAND_CONTRACT_VERSION,
            vehicle_demand_engine_version=VEHICLE_DEMAND_ENGINE_VERSION,
        )

    @application.get("/api/v1/cycles", response_model=CycleCatalogResponse, tags=["engineering"])
    def cycles() -> CycleCatalogResponse:
        return CycleCatalogResponse(cycles=list_cycle_names())

    def repository_reader(request: Request):
        forbidden = {"database_path", "db_path", "table", "table_name", "sql", "raw_sql"}
        if forbidden.intersection(key.lower() for key in request.query_params):
            raise ApiInputError(
                "client_repository_control_forbidden",
                "Database paths, table names and SQL are server-controlled.",
            )
        return request.app.state.api_dependencies.repository

    @application.get(
        "/api/v1/data/vdes",
        response_model=RecordListResponse,
        responses={422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
        tags=["data"],
    )
    def list_vdes(
        request: Request,
        legislation: str | None = None,
        category: str | None = None,
        make: str | None = None,
        record_status: Literal["ACTIVE", "ARCHIVED"] | None = None,
        offset: int = Query(0, ge=0),
        limit: int = Query(50, ge=1, le=100),
    ) -> RecordListResponse:
        return list_records_http(
            repository_reader(request),
            "vde",
            filters={
                "legislation": legislation,
                "category": category,
                "make": make,
                "record_status": record_status,
            },
            offset=offset,
            limit=limit,
        )

    @application.get(
        "/api/v1/data/vdes/{vde_id}",
        response_model=RecordDetailResponse,
        responses={404: {"model": ErrorResponse}, 422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
        tags=["data"],
    )
    def get_vde(request: Request, vde_id: int) -> RecordDetailResponse:
        return get_record_http(repository_reader(request), "vde", vde_id)

    @application.get(
        "/api/v1/data/fuelcons",
        response_model=RecordListResponse,
        responses={422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
        tags=["data"],
    )
    def list_fuelcons(
        request: Request,
        vde_id: int | None = None,
        electrification: str | None = None,
        fuel_type: str | None = None,
        record_status: Literal["ACTIVE", "ARCHIVED"] | None = None,
        offset: int = Query(0, ge=0),
        limit: int = Query(50, ge=1, le=100),
    ) -> RecordListResponse:
        return list_records_http(
            repository_reader(request),
            "fuelcons",
            filters={
                "vde_id": vde_id,
                "electrification": electrification,
                "fuel_type": fuel_type,
                "record_status": record_status,
            },
            offset=offset,
            limit=limit,
        )

    @application.get(
        "/api/v1/data/fuelcons/{fuelcons_id}",
        response_model=RecordDetailResponse,
        responses={404: {"model": ErrorResponse}, 422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
        tags=["data"],
    )
    def get_fuelcons(request: Request, fuelcons_id: int) -> RecordDetailResponse:
        return get_record_http(repository_reader(request), "fuelcons", fuelcons_id)

    @application.get(
        "/api/v1/data/tires",
        response_model=RecordListResponse,
        responses={422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
        tags=["data"],
    )
    def list_tires(
        request: Request,
        manufacturer: str | None = None,
        model: str | None = None,
        size_code: str | None = None,
        standard_family: str | None = None,
        record_status: Literal["ACTIVE", "ARCHIVED"] | None = None,
        offset: int = Query(0, ge=0),
        limit: int = Query(50, ge=1, le=100),
    ) -> RecordListResponse:
        return list_records_http(
            repository_reader(request),
            "tire",
            filters={
                "manufacturer": manufacturer,
                "model": model,
                "size_code": size_code,
                "standard_family": standard_family,
                "record_status": record_status,
            },
            offset=offset,
            limit=limit,
        )

    @application.get(
        "/api/v1/data/tires/{tire_id}",
        response_model=RecordDetailResponse,
        responses={404: {"model": ErrorResponse}, 422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
        tags=["data"],
    )
    def get_tire(request: Request, tire_id: int) -> RecordDetailResponse:
        return get_record_http(repository_reader(request), "tire", tire_id)

    @application.get(
        "/api/v1/data/components",
        response_model=RecordListResponse,
        responses={422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
        tags=["data"],
    )
    def list_components(
        request: Request,
        domain: Literal["transmission", "brake", "axle_hubs", "parasitic"] | None = None,
        record_status: Literal["ACTIVE", "ARCHIVED"] | None = None,
        offset: int = Query(0, ge=0),
        limit: int = Query(50, ge=1, le=100),
    ) -> RecordListResponse:
        return list_records_http(
            repository_reader(request),
            "component",
            filters={"domain": domain, "record_status": record_status},
            offset=offset,
            limit=limit,
        )

    @application.get(
        "/api/v1/data/components/{component_id}",
        response_model=RecordDetailResponse,
        responses={404: {"model": ErrorResponse}, 422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
        tags=["data"],
    )
    def get_component(request: Request, component_id: str) -> RecordDetailResponse:
        return get_record_http(repository_reader(request), "component", component_id)

    @application.post(
        "/api/v1/vehicle-demand/calculate",
        response_model=VehicleDemandCalculateResponse,
        responses={422: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
        tags=["engineering"],
    )
    def vehicle_demand(payload: VehicleDemandCalculateRequest) -> VehicleDemandCalculateResponse:
        return calculate_vehicle_demand_http(payload)

    @application.post(
        "/api/v1/vehicle-demand/profile",
        response_model=VehicleDemandProfileEnvelope,
        responses={422: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
        tags=["engineering"],
    )
    def vehicle_demand_profile(payload: VehicleDemandProfileRequest) -> VehicleDemandProfileEnvelope:
        return build_vehicle_demand_profile_http(payload)

    @application.post(
        "/api/v1/roadload/calculate",
        response_model=RoadloadCalculateResponse,
        responses={422: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
        tags=["engineering"],
    )
    def roadload(payload: RoadloadCalculateRequest) -> RoadloadCalculateResponse:
        return calculate_roadload_http(payload)

    @application.post(
        "/api/v1/load-cases/calculate",
        response_model=LoadCaseCalculateResponse,
        responses={422: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
        tags=["engineering"],
    )
    def load_case(payload: LoadCaseCalculateRequest) -> LoadCaseCalculateResponse:
        return calculate_load_case_http(payload)

    @application.post(
        "/api/v1/repository/load-cases/calculate",
        response_model=RepositoryLoadCaseResponse,
        responses={404: {"model": ErrorResponse}, 422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
        tags=["engineering"],
    )
    def repository_load_case(request: Request, payload: RepositoryLoadCaseRequest) -> RepositoryLoadCaseResponse:
        repository_reader(request)
        return calculate_repository_load_case_http(payload, request.app.state.api_dependencies)

    @application.post(
        "/api/v1/quick-scenarios/calculate",
        response_model=QuickScenarioCalculateResponse,
        responses={422: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
        tags=["scenario services"],
    )
    def quick_scenario(payload: QuickScenarioCalculateRequest) -> QuickScenarioCalculateResponse:
        return calculate_quick_scenario_http(payload)

    @application.post(
        "/api/v1/repository/quick-scenarios/calculate",
        response_model=RepositoryQuickScenarioResponse,
        responses={
            404: {"model": ErrorResponse},
            422: {"model": ErrorResponse},
            503: {"model": ErrorResponse},
            500: {"model": ErrorResponse},
        },
        tags=["scenario services"],
    )
    def repository_quick_scenario(
        request: Request, payload: RepositoryQuickScenarioRequest
    ) -> RepositoryQuickScenarioResponse:
        repository_reader(request)
        return calculate_repository_quick_scenario_http(payload, request.app.state.api_dependencies)

    @application.post(
        "/api/v1/powertrain/estimate",
        response_model=PowertrainEstimateResponse,
        responses={422: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
        tags=["scenario services"],
    )
    def powertrain(request: Request, payload: PowertrainEstimateRequest) -> PowertrainEstimateResponse:
        return estimate_powertrain_http(payload, request.app.state.api_dependencies)

    @application.post(
        "/api/v1/system-scenarios/calculate",
        response_model=SystemScenarioCalculateResponse,
        responses={422: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
        tags=["scenario services"],
    )
    def system_scenario(payload: SystemScenarioCalculateRequest) -> SystemScenarioCalculateResponse:
        return calculate_system_scenario_http(payload)

    return application


app = create_app()


__all__ = ["API_VERSION", "app", "create_app"]
