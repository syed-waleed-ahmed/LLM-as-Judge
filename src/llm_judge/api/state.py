"""What the routes of one app instance share, and the dependencies that provide it."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Annotated

from fastapi import Depends, Request

from ..config import Settings
from ..exceptions import LLMJudgeError
from ..experiments import ExperimentError, ExperimentStore, StoreUnavailableError
from ..jobs import JobManager
from ..judge import Judge
from .errors import ApiError
from .schemas import ProviderHealthOut
from .security import RateLimiter, key_matches, parse_keys, presented_key

logger = logging.getLogger(__name__)

_HEALTH_TTL_SECONDS = 30.0


class AppState:
    """Shared resources of one app instance. The judge and the store are built on first use."""

    def __init__(self, settings: Settings, judge: Judge | None, store: ExperimentStore | None):
        self.settings = settings
        self._judge = judge
        self._store = store
        self._lock = threading.Lock()
        self.api_keys = parse_keys(settings.api_keys)
        self.limiter = RateLimiter(settings.api_rate_limit_per_minute)
        self.slots = threading.BoundedSemaphore(settings.api_max_concurrent)
        #: Its folder is opened when the server starts, see ``resume_jobs`` in ``routes.jobs``.
        self.jobs = JobManager(max_running=1, max_queued=settings.api_max_queued_jobs)
        self._health: tuple[float, ProviderHealthOut] | None = None

    def judge(self, mitigate: bool | None = None) -> Judge:
        """The judge, with position-bias mitigation switched for one request if asked."""
        with self._lock:
            if self._judge is None:
                self._judge = Judge(settings=self.settings)  # may raise ConfigurationError
            base = self._judge
        if mitigate is None or mitigate == base.settings.mitigate_position_bias:
            return base
        return base.with_settings(mitigate_position_bias=mitigate)

    def store(self) -> ExperimentStore:
        """The experiment store, opened on first use.

        If it can't be opened, the log says why and the client hears only that it is
        unavailable: the reason names the server's file or database, and no request caused it.
        """
        with self._lock:
            if self._store is None:
                try:
                    self._store = ExperimentStore(self.settings.db_path)
                except ExperimentError as exc:
                    logger.error("The experiment store can't be opened: %s", exc)
                    raise StoreUnavailableError(
                        "The experiment store can't be opened. The server's log says why."
                    ) from None
            return self._store

    def provider_health(self) -> ProviderHealthOut:
        """The provider's own health check, repeated at most every 30 seconds."""
        now = time.monotonic()
        if self._health and now - self._health[0] < _HEALTH_TTL_SECONDS:
            return self._health[1]
        try:
            provider = self.judge().provider
            check = getattr(provider, "health", None)
            if check is None:
                health = ProviderHealthOut(ok=True, detail="no health check available")
            else:
                result = check()
                health = ProviderHealthOut(ok=result.ok, detail=result.detail)
        except LLMJudgeError as exc:
            health = ProviderHealthOut(ok=False, detail=str(exc))
        self._health = (now, health)
        return health

    @contextmanager
    def evaluation_slot(self) -> Iterator[None]:
        """Cap concurrent evaluations; shed load with 503 instead of queueing silently."""
        if not self.slots.acquire(blocking=False):
            raise ApiError(
                503,
                "server_busy",
                "Too many evaluations in progress; retry shortly.",
                headers={"Retry-After": "5"},
            )
        try:
            yield
        finally:
            self.slots.release()


def _app_state(request: Request) -> AppState:
    state: AppState = request.app.state.llm_judge
    return state


#: Route parameter: the shared state of the app.
State = Annotated[AppState, Depends(_app_state)]


def require_admin(request: Request, state: State) -> None:
    """Route dependency: refuse the request without the admin key."""
    admin_key = state.settings.api_admin_key
    if not admin_key:
        raise ApiError(403, "admin_disabled", "Admin endpoints are disabled on this server.")
    if not key_matches(presented_key(request.headers, "x-admin-key"), [admin_key]):
        raise ApiError(401, "unauthorized", "A valid admin key is required.")
