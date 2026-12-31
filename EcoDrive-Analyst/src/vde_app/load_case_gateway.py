"""Select execution once, before any repository access or calculation."""

from .execution import api_mode


def list_baselines():
    if api_mode():
        from .api_client import EcoDriveApiClient
        from .api_viewmodels import record_for_controls

        with EcoDriveApiClient() as client:
            return [record_for_controls(row) for row in client.list_records("vde")]
    from src.vde_core.repositories.vde_repository import fetch_vde_all_rows

    return fetch_vde_all_rows()


def get_baseline(vde_id):
    if api_mode():
        from .api_client import EcoDriveApiClient
        from .api_viewmodels import record_for_controls

        with EcoDriveApiClient() as client:
            return record_for_controls(client.get_record("vde", vde_id))
    from src.vde_core.repositories.vde_repository import fetch_vde_by_id

    return fetch_vde_by_id(vde_id)


def calculate(baseline, request):
    if api_mode():
        from .api_client import EcoDriveApiClient
        from src.vde_core.vehicle_demand.serialization import to_serializable

        with EcoDriveApiClient() as client:
            response = client.repository_load_case(to_serializable(request))
            if response.source_identity != f"vde:{request.baseline_vde_id}":
                from .api_client import EcoDriveApiError

                raise EcoDriveApiError("invalid_response", "The API returned another baseline.")
            return response.result
    from src.vde_core.repositories.fuelcons_repository import fetch_fuelcons_by_vde_id
    from src.vde_core.vehicle_demand.load_case import calculate_roadload_load_case

    return calculate_roadload_load_case(
        baseline, request, rolling_prior_context=tuple(fetch_fuelcons_by_vde_id(request.baseline_vde_id))
    )
