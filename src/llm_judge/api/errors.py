"""API errors: one JSON envelope for every failure, without internals or stack traces."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from ..datasets import DatasetError
from ..exceptions import (
    ConfigurationError,
    LLMJudgeError,
    ProviderError,
    ResponseParsingError,
    ValidationError,
)
from ..experiments import ExperimentError, StoreUnavailableError

logger = logging.getLogger("llm_judge.api")


class ApiError(Exception):
    """An error that maps directly onto an HTTP response with the standard envelope."""

    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        *,
        headers: dict[str, str] | None = None,
        details: Any = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.headers = headers or {}
        self.details = details


def error_response(
    request: Request,
    status: int,
    code: str,
    message: str,
    *,
    headers: Mapping[str, str] | None = None,
    details: Any = None,
) -> JSONResponse:
    """The JSON envelope, with the id of the request it answers."""
    request_id = getattr(request.state, "request_id", None)
    body = {
        "error": {"code": code, "message": message, "request_id": request_id, "details": details}
    }
    response = JSONResponse(body, status_code=status, headers=headers)
    if request_id:
        response.headers["X-Request-ID"] = request_id
    return response


class _ReasonInLog(StoreUnavailableError):
    """A store that can't be used, told without the reason: the log has that."""


def store_unavailable(exc: ExperimentError) -> StoreUnavailableError:
    """What a client hears of a store that can't be opened or used.

    The reason names the server's file or database, and no request caused it. So it goes to
    the log, once.
    """
    if isinstance(exc, _ReasonInLog):
        return exc
    logger.error("The experiment store can't be used: %s", exc)
    return _ReasonInLog("The experiment store can't be used right now. The server's log says why.")


def unexpected_error(request: Request) -> JSONResponse:
    """Log the error that is being handled, and answer without a word about it."""
    logger.exception("Unhandled error")
    return error_response(request, 500, "internal_error", "An unexpected error occurred.")


def _map_library_error(exc: LLMJudgeError) -> tuple[int, str, dict[str, str] | None]:
    """The status, error code and headers for an error raised by the library."""
    if isinstance(exc, DatasetError):
        return 422, "invalid_dataset", None
    if isinstance(exc, ValidationError):
        return 422, "invalid_input", None
    if isinstance(exc, ConfigurationError):
        return 503, "provider_not_configured", None
    if isinstance(exc, ResponseParsingError):
        return 502, "judge_output_invalid", None
    if isinstance(exc, ProviderError):
        if exc.retryable:
            return 503, "provider_unavailable", {"Retry-After": "10"}
        return 502, "provider_error", None
    if isinstance(exc, StoreUnavailableError):
        return 503, "store_unavailable", {"Retry-After": "10"}
    if isinstance(exc, ExperimentError):
        return 400, "experiment_error", None
    return 400, "bad_request", None


def add_error_handlers(app: FastAPI) -> None:
    """Answer every exception that a route raises with the standard envelope."""

    @app.exception_handler(ApiError)
    async def _api_error(request: Request, exc: ApiError) -> JSONResponse:
        return error_response(
            request, exc.status, exc.code, exc.message, headers=exc.headers, details=exc.details
        )

    @app.exception_handler(LLMJudgeError)
    async def _library_error(request: Request, exc: LLMJudgeError) -> JSONResponse:
        status, code, headers = _map_library_error(exc)
        if isinstance(exc, StoreUnavailableError):
            exc = store_unavailable(exc)
        return error_response(request, status, code, str(exc), headers=headers)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        details = [
            {"loc": list(e.get("loc", [])), "msg": e.get("msg"), "type": e.get("type")}
            for e in exc.errors()
        ]
        return error_response(
            request, 422, "invalid_request", "Request validation failed.", details=details
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = {404: "not_found", 405: "method_not_allowed"}.get(exc.status_code, "http_error")
        return error_response(
            request, exc.status_code, code, str(exc.detail), headers=getattr(exc, "headers", None)
        )

    @app.exception_handler(Exception)
    async def _unexpected(request: Request, exc: Exception) -> JSONResponse:
        return unexpected_error(request)  # an error outside the request context of the app
