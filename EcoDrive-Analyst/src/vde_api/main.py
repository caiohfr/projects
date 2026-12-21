from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from fastapi import FastAPI

from src.vde_core.cycles import list_cycle_names
from src.vde_core.vehicle_demand.contracts import VEHICLE_DEMAND_CONTRACT_VERSION
from src.vde_core.vehicle_demand.engine import VEHICLE_DEMAND_ENGINE_VERSION

from .errors import install_error_handlers
from .engineering_schemas import (
    LoadCaseCalculateRequest,
    LoadCaseCalculateResponse,
    RoadloadCalculateRequest,
    RoadloadCalculateResponse,
    VehicleDemandProfileEnvelope,
    VehicleDemandProfileRequest,
)
from .engineering_service import (
    build_vehicle_demand_profile_http,
    calculate_load_case_http,
    calculate_roadload_http,
)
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
    SystemScenarioCalculateRequest,
    SystemScenarioCalculateResponse,
)
from .scenario_service import (
    calculate_quick_scenario_http,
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
        "/api/v1/quick-scenarios/calculate",
        response_model=QuickScenarioCalculateResponse,
        responses={422: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
        tags=["scenario services"],
    )
    def quick_scenario(payload: QuickScenarioCalculateRequest) -> QuickScenarioCalculateResponse:
        return calculate_quick_scenario_http(payload)

    @application.post(
        "/api/v1/powertrain/estimate",
        response_model=PowertrainEstimateResponse,
        responses={422: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
        tags=["scenario services"],
    )
    def powertrain(payload: PowertrainEstimateRequest) -> PowertrainEstimateResponse:
        return estimate_powertrain_http(payload)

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
