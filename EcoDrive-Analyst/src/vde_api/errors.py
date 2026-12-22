from __future__ import annotations

from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse


class ApiInputError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class ApiNotFoundError(LookupError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class ApiUnavailableError(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _field_location(location: tuple[Any, ...]) -> str | None:
    safe = [str(item) for item in location if item not in {"body", "query", "path"}]
    return ".".join(safe) or None


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
        details = [
            {"field": _field_location(tuple(error.get("loc", ()))), "issue": str(error.get("type", "invalid"))}
            for error in exc.errors()
        ]
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "validation_error",
                    "message": "Request validation failed.",
                    "details": details,
                }
            },
        )

    @app.exception_handler(ApiInputError)
    async def input_error_handler(_request: Request, exc: ApiInputError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={"error": {"code": exc.code, "message": str(exc), "details": []}},
        )

    @app.exception_handler(ApiNotFoundError)
    async def not_found_error_handler(_request: Request, exc: ApiNotFoundError) -> JSONResponse:
        return JSONResponse(
            status_code=404,
            content={"error": {"code": exc.code, "message": str(exc), "details": []}},
        )

    @app.exception_handler(ApiUnavailableError)
    async def unavailable_error_handler(_request: Request, exc: ApiUnavailableError) -> JSONResponse:
        return JSONResponse(
            status_code=503,
            content={"error": {"code": exc.code, "message": str(exc), "details": []}},
        )

    @app.exception_handler(Exception)
    async def unexpected_error_handler(_request: Request, _exc: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "code": "internal_server_error",
                    "message": "The request could not be completed.",
                    "details": [],
                }
            },
        )


__all__ = ["ApiInputError", "ApiNotFoundError", "ApiUnavailableError", "install_error_handlers"]
