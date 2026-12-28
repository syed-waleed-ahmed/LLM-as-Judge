"""What one evaluation asked of its judges: every reply it got, and every fallback.

:func:`track_calls` collects them through a context variable, so that evaluations that run at
the same time each see only their own. Repair retries and both orders of a comparison count,
because each of them is a call. The judge's own worker threads copy the context explicitly.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from .models import EvaluationWarning
from .providers.base import JudgeReply
from .providers.fallback import FallbackEvent, fallback_warnings, track_fallbacks

_CALLS: ContextVar[CallLog | None] = ContextVar("llm_judge_calls", default=None)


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

    def metadata(self) -> dict[str, object]:
        """The entries that these calls add to the metadata of the result."""
        if not self.fallbacks:
            return {}
        return {"fallback": [event.as_dict() for event in self.fallbacks]}


@contextmanager
def track_calls() -> Iterator[CallLog]:
    """Collect the judge calls of the evaluation running inside this block."""
    with track_fallbacks() as fallbacks:
        calls = CallLog(fallbacks)
        token = _CALLS.set(calls)
        try:
            yield calls
        finally:
            _CALLS.reset(token)


def record_reply(reply: JudgeReply) -> None:
    """Add a reply to the evaluation that is running, if one is being tracked."""
    calls = _CALLS.get()
    if calls is not None:
        calls.replies.append(reply)
