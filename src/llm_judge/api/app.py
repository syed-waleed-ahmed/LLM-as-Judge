"""FastAPI application factory for the LLM-as-Judge REST API.

Run it with ``llm-judge serve`` (``pip install "llm-as-judge-platform[api]"``), then open
``/docs`` for the interactive OpenAPI documentation.

Security model:

* ``JUDGE_API_KEYS`` (comma-separated) set: every ``/api/v1`` route needs
  ``X-API-Key: <key>`` or ``Authorization: Bearer <key>``. Unset: the API is
  open, which is only appropriate on localhost or behind your own gateway.
* Admin routes (deleting runs, listing all jobs) are disabled unless
  ``JUDGE_API_ADMIN_KEY`` is set, and they always require it.
* Per-client rate limiting, a request-size limit and a concurrency cap protect
  free-tier provider quotas; excess load gets 429 or 503 with ``Retry-After``.
* Errors share one JSON envelope with a request id; internals are never leaked.
"""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .. import __version__
from ..config import Settings, get_settings
from ..experiments import ExperimentStore
from ..judge import Judge
from ..logging_config import log_context, log_event
from . import routes
from .errors import add_error_handlers, error_response, unexpected_error
from .routes.jobs import resume_jobs
from .schemas import ErrorResponse
from .security import (
    BodySizeLimitMiddleware,
    client_identity,
    key_matches,
    presented_key,
    request_id_from,
)
from .state import AppState

access_log = logging.getLogger("llm_judge.api.access")


def create_app(
    settings: Settings | None = None,
    *,
    judge: Judge | None = None,
    store: ExperimentStore | None = None,
) -> FastAPI:
    """Build the API. ``judge`` and ``store`` can be injected (e.g. for tests)."""
    settings = settings or get_settings()
    state = AppState(settings, judge, store)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        resume_jobs(state)
        yield
        state.jobs.shutdown()

    app = FastAPI(
        title="LLM-as-Judge API",
        version=__version__,
        description=(
            "Evaluate and compare LLM outputs: pairwise, pointwise, reference-based and "
            "ranking evaluation, dataset jobs, and experiment tracking."
        ),
        lifespan=lifespan,
        responses={400: {"model": ErrorResponse}, 422: {"model": ErrorResponse}},
    )
    app.state.llm_judge = state

    _add_middleware(app, state)
    add_error_handlers(app)

    @app.get("/health", tags=["service"])
    def health() -> dict[str, str]:
        """Liveness probe (no authentication, no rate limit)."""
        return {"status": "ok", "version": __version__}

    app.include_router(routes.router)
    return app


def _add_middleware(app: FastAPI, state: AppState) -> None:
    """Size limit, request context and CORS. Each addition wraps the ones before it."""
    settings = state.settings
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=settings.api_max_body_bytes)

    # Outside the size limit, so that a rejected body is logged and carries the request id.
    @app.middleware("http")
    async def request_context(request: Request, call_next: Any) -> Response:
        request_id = request_id_from(request.headers.get("x-request-id"))
        request.state.request_id = request_id
        started = time.perf_counter()
        with log_context(request_id=request_id):  # also for what the route logs
            try:
                response: Response = _refuse(request, state) or await call_next(request)
            except Exception:
                # Answered here. The app's own handler runs outside this block: its traceback
                # had no request id, and its answer no request line below and no CORS header.
                response = unexpected_error(request)
        response.headers["X-Request-ID"] = request_id
        log_event(
            access_log,
            "request",
            request_id=request_id,
            method=request.method,
            path=request.url.path,
            status=response.status_code,
            duration_ms=round((time.perf_counter() - started) * 1000, 1),
        )
        return response

    # Added last, so it wraps everything above: a browser asks for permission without the API
    # key, and it can read a 401 or 429 only when that response allows its origin too.
    origins = [o.strip() for o in settings.api_cors_origins.split(",") if o.strip()]
    if origins:
        app.add_middleware(
            CORSMiddleware, allow_origins=origins, allow_methods=["*"], allow_headers=["*"]
        )


def _route_path(request: Request) -> str:
    """The path below the prefix the app is served at: a mount, or a proxy's root path.

    The path of a request holds that prefix, so a test on the full path would take every
    route of an app served at ``/judge`` for a public one.
    """
    path: str = request.scope["path"]
    root: str = request.scope.get("root_path", "")
    if root and path.startswith(root):
        rest = path[len(root) :]
        if not rest or rest.startswith("/"):
            return rest
    return path


def _refuse(request: Request, state: AppState) -> JSONResponse | None:
    """Authentication and rate limiting for /api/v1, applied before body parsing.

    The rate-limit identity is the authenticated key, or the client address;
    an unverified header is never trusted as an identity. Failed
    authentication attempts are rate-limited by address too.
    """
    if not _route_path(request).startswith("/api/v1"):
        return None
    host = request.client.host if request.client else None
    key = presented_key(request.headers, "x-api-key")
    authenticated = bool(state.api_keys) and key_matches(key, state.api_keys)
    client = client_identity(key if authenticated else None, host)
    request.state.client = client
    wait = state.limiter.check(client)
    if wait:
        return error_response(
            request,
            429,
            "rate_limited",
            "Rate limit exceeded; slow down.",
            headers={"Retry-After": str(max(1, round(wait)))},
        )
    if state.api_keys and not authenticated:
        return error_response(
            request,
            401,
            "unauthorized",
            "A valid API key is required.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return None


__all__ = ["create_app"]
