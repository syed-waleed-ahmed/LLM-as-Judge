"""Opt-in provider fallback.

When ``JUDGE_FALLBACK_PROVIDERS`` is set (for example ``"ollama"``), a call that
fails on the primary provider is retried on each fallback in order. A fallback
never happens silently:

* every evaluation that used a fallback gets a ``provider_fallback`` warning
  and a ``metadata["fallback"]`` record naming the provider that failed, the
  one that answered, and the error;
* the result's ``metadata["judge"]`` keeps naming the configured (primary)
  judge, so a fallback can't pass as the requested model.

Fallback events are collected per evaluation through a context variable, so
concurrent evaluations (batch rows, ranking matches) each see only their own.
The judge's own worker threads copy the context explicitly.

Two kinds of failure never trigger a fallback: a used-up call budget
(:class:`~llm_judge.providers.quota.QuotaExceededError`), which is a policy
limit rather than an outage, and replies that fail parsing, which the judge's
repair retry handles. The mock judge can't be a fallback, because its scores
are not LLM judgments and must never be mixed into live results.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from typing import Any

from ..exceptions import ConfigurationError, ProviderError
from ..models import EvaluationWarning
from .base import (
    JudgeReply,
    JudgeRequest,
    LLMProvider,
    ProviderHealth,
    RequestProvider,
    check_health,
    complete,
    endpoint,
    provider_name,
)
from .quota import QuotaExceededError

logger = logging.getLogger(__name__)

_EVENTS: ContextVar[list[FallbackEvent] | None] = ContextVar(
    "llm_judge_fallback_events", default=None
)


@dataclass(frozen=True)
class FallbackEvent:
    """One call that the primary provider failed and a fallback answered."""

    failed: str
    used: str
    error: str

    def as_dict(self) -> dict[str, str]:
        return asdict(self)


def label(provider: LLMProvider) -> str:
    """``"name · model"`` for messages and metadata."""
    return f"{provider_name(provider)} · {provider.model}"


@contextmanager
def track_fallbacks() -> Iterator[list[FallbackEvent]]:
    """Collect the fallback events of the evaluation running inside this block."""
    events: list[FallbackEvent] = []
    token = _EVENTS.set(events)
    try:
        yield events
    finally:
        _EVENTS.reset(token)


def fallback_judges(result: Mapping[str, Any] | None) -> list[str]:
    """The fallbacks (``"name · model"``) that answered for a stored result, one per call."""
    events = ((result or {}).get("metadata") or {}).get("fallback") or []
    return sorted(str(event["used"]) for event in events)


def fallback_warnings(events: Sequence[FallbackEvent]) -> list[EvaluationWarning]:
    """One ``provider_fallback`` warning per distinct (failed, used) pair."""
    warnings: list[EvaluationWarning] = []
    seen: dict[tuple[str, str], int] = {}
    for event in events:
        seen[(event.failed, event.used)] = seen.get((event.failed, event.used), 0) + 1
    for (failed, used), count in seen.items():
        first_error = next(e.error for e in events if (e.failed, e.used) == (failed, used))
        warnings.append(
            EvaluationWarning(
                code="provider_fallback",
                message=(
                    f"{count} judge call(s) failed on {failed} and were answered by the "
                    f"configured fallback {used} instead ({first_error}). Scores from "
                    "different judges may not be directly comparable."
                ),
            )
        )
    return warnings


def _next_try(failures: Sequence[ProviderError]) -> tuple[bool, float | None]:
    """Whether a chain that failed is worth another try, and the wait it asks for.

    It is if any of its providers is: a fallback that is down must not turn the rate limit
    of the primary into a failed row. The wait is the shortest one asked for, and none if a
    provider that can be tried again named no wait, since that one may answer at once.
    """
    waits = [failure.retry_after for failure in failures if failure.retryable]
    known = [wait for wait in waits if wait is not None]
    return bool(waits), min(known) if known and len(known) == len(waits) else None


class FallbackProvider(RequestProvider):
    """Try ``primary`` first, then each of ``fallbacks`` in order, on provider errors."""

    def __init__(self, primary: LLMProvider, fallbacks: Sequence[LLMProvider]) -> None:
        if not fallbacks:
            raise ConfigurationError("FallbackProvider needs at least one fallback provider.")
        self.primary = primary
        self.fallbacks = list(fallbacks)
        # Metadata always names the configured judge; fallbacks are reported separately.
        self.name = provider_name(primary)
        self.model = primary.model
        self.usage = getattr(primary, "usage", None)
        self.base_url = endpoint(primary)

    @property
    def chain(self) -> list[LLMProvider]:
        return [self.primary, *self.fallbacks]

    def complete_request(self, request: JudgeRequest) -> JudgeReply:
        errors: list[str] = []  # "label: error", for the combined message
        failures: list[ProviderError] = []
        first_error = ""
        chain = self.chain
        for index, provider in enumerate(chain):
            try:
                reply = complete(provider, request)
            except QuotaExceededError:
                raise  # a spent budget is a policy limit, not an outage
            except ProviderError as exc:
                errors.append(f"{label(provider)}: {exc}")
                failures.append(exc)
                first_error = first_error or str(exc)
                if index == len(chain) - 1:
                    retryable, retry_after = _next_try(failures)
                    raise ProviderError(
                        "Every configured provider failed. " + " | ".join(errors),
                        retryable=retryable,
                        retry_after=retry_after,
                    ) from exc
                logger.warning(
                    "Provider %s failed (%s); falling back to %s.",
                    label(provider),
                    exc,
                    label(chain[index + 1]),
                )
                continue
            events = _EVENTS.get()
            if events is not None and index > 0:
                events.append(FallbackEvent(label(chain[0]), label(provider), first_error))
            return reply
        raise AssertionError("unreachable")  # pragma: no cover

    def health(self) -> ProviderHealth:
        """The primary's health, with each fallback's status in the detail."""
        statuses = [(provider, check_health(provider)) for provider in self.chain]
        detail = "; ".join(
            f"{'primary' if i == 0 else 'fallback'} {label(p)}: "
            + ("unknown" if h is None else ("ok" if h.ok else f"unavailable ({h.detail})"))
            for i, (p, h) in enumerate(statuses)
        )
        return ProviderHealth(
            ok=any(h is not None and h.ok for _, h in statuses),
            provider=self.name,
            model=self.model,
            detail=detail,
        )


__all__ = [
    "FallbackEvent",
    "FallbackProvider",
    "fallback_warnings",
    "label",
    "track_fallbacks",
]
