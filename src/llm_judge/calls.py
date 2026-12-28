"""What one evaluation asked of its judges: every reply it got, and every fallback.

:func:`track_calls` collects them through a context variable, so that evaluations that run at
the same time each see only their own. Repair retries and both orders of a comparison count,
because each of them is a call. An evaluation made of others, such as a ranking, also gets the
calls of its parts. Work handed to other threads is only seen through :func:`in_context`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from typing import ParamSpec, TypeVar

from .config import Settings, parse_prices
from .models import EvaluationWarning, Usage
from .providers.base import JudgeReply
from .providers.fallback import FallbackEvent, fallback_warnings, track_fallbacks

_CALLS: ContextVar[CallLog | None] = ContextVar("llm_judge_calls", default=None)

_P = ParamSpec("_P")
_R = TypeVar("_R")


class CallLog:
    """The judge calls of one evaluation."""

    def __init__(self, fallbacks: list[FallbackEvent]) -> None:
        self.fallbacks = fallbacks
        self.replies: list[JudgeReply] = []

    def judges(self) -> list[str]:
        """The models that answered, in the order of their first answer."""
        return list(dict.fromkeys(reply.model for reply in self.replies))

    def warnings(self) -> list[EvaluationWarning]:
        return fallback_warnings(self.fallbacks)

    def usage(self, settings: Settings) -> Usage:
        """The number of calls, their tokens and, with ``JUDGE_PRICES``, their cost."""
        prices = parse_prices(settings.prices)
        return Usage.total(_usage(reply, prices) for reply in self.replies)

    def metadata(self, settings: Settings) -> dict[str, object]:
        """The entries that these calls add to the metadata of the result."""
        entries: dict[str, object] = {"usage": usage_entry(self.usage(settings))}
        fingerprints = sorted({reply.fingerprint for reply in self.replies if reply.fingerprint})
        if fingerprints:
            entries["fingerprints"] = fingerprints
        if self.fallbacks:
            entries["fallback"] = [event.as_dict() for event in self.fallbacks]
        return entries


def usage_entry(usage: Usage) -> dict[str, object]:
    """``usage`` as it is stored in a result: without the cost when there is none."""
    return usage.model_dump(exclude_none=True)


def _usage(reply: JudgeReply, prices: dict[str, tuple[float, float]]) -> Usage:
    tokens_in, tokens_out = reply.prompt_tokens, reply.completion_tokens
    if tokens_in is None or tokens_out is None:
        return Usage(calls=1, calls_without_tokens=1)
    price = prices.get(reply.model)
    cost = None
    if price is not None:
        cost = (tokens_in * price[0] + tokens_out * price[1]) / 1_000_000
    return Usage(calls=1, prompt_tokens=tokens_in, completion_tokens=tokens_out, cost=cost)


@contextmanager
def track_calls() -> Iterator[CallLog]:
    """Collect the judge calls of the evaluation running inside this block."""
    outer = _CALLS.get()
    with track_fallbacks() as fallbacks:
        calls = CallLog(fallbacks)
        token = _CALLS.set(calls)
        try:
            yield calls
        finally:
            _CALLS.reset(token)
            if outer is not None:  # also when this part failed: its calls were made
                outer.replies.extend(calls.replies)
                outer.fallbacks.extend(calls.fallbacks)


def in_context(work: Callable[_P, _R]) -> Callable[_P, _R]:
    """``work`` for another thread, with its judge calls logged where this one's are."""
    context = copy_context()

    def run(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        # A context can only be entered once at a time, so every call gets its own copy.
        return context.copy().run(work, *args, **kwargs)

    return run


def record_reply(reply: JudgeReply) -> None:
    """Add a reply to the evaluation that is running, if one is being tracked."""
    calls = _CALLS.get()
    if calls is not None:
        calls.replies.append(reply)
