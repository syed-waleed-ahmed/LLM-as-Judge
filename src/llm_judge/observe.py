"""What a judge has been doing: one log line per evaluation, and running totals.

Every evaluation gets an id. It is in the metadata of the result and, with ``LOG_FORMAT=json``,
in every log line written while the evaluation ran, so a retry or a fallback can be traced to
its result. The lines of ``llm_judge.evaluations`` say who judged, how long it took, how many
tokens it used and how it ended. They never contain a task, an output or what the judge wrote.

An evaluation is one verdict or one graded output. A ranking is counted by its comparisons, and
an answer from the result cache isn't counted, because nothing was judged.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime

from pydantic import BaseModel, Field

from .calls import track_calls, usage_entry
from .config import Settings
from .logging_config import log_context, log_event
from .models import Usage
from .providers.base import LLMProvider, judge_identity

evaluation_log = logging.getLogger("llm_judge.evaluations")


class Activity(BaseModel):
    """What a judge has done since it was built."""

    since: str
    evaluations: int = 0
    #: Evaluations that failed, by the type of the error.
    failed: dict[str, int] = Field(default_factory=dict)
    #: Judge calls and tokens, also those of evaluations that failed in the end.
    usage: Usage = Field(default_factory=Usage)


class ActivityCounter:
    """The running totals behind :class:`Activity`, shared by the copies of a judge."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._since = datetime.now(UTC).isoformat(timespec="seconds")
        self._evaluations = 0
        self._failed: Counter[str] = Counter()
        self._usage = Usage()

    def add(self, usage: Usage, error: str | None = None) -> None:
        with self._lock:
            self._evaluations += 1
            if error:
                self._failed[error] += 1
            self._usage = Usage.total([self._usage, usage])

    def snapshot(self) -> Activity:
        with self._lock:
            return Activity(
                since=self._since,
                evaluations=self._evaluations,
                failed=dict(sorted(self._failed.items())),
                usage=self._usage,
            )


@contextmanager
def observed(
    mode: str, provider: LLMProvider, settings: Settings, counter: ActivityCounter
) -> Iterator[str]:
    """Count and log the evaluation running inside this block. Gives its id."""
    evaluation_id = uuid.uuid4().hex[:16]
    started = time.perf_counter()
    error = None
    with log_context(evaluation_id=evaluation_id), track_calls() as calls:
        try:
            yield evaluation_id
        except Exception as exc:
            error = type(exc).__name__  # its message may say more than a log should keep
            raise
        finally:
            usage = calls.usage(settings)
            counter.add(usage, error)
            log_event(
                evaluation_log,
                "evaluation",
                mode=mode,
                **judge_identity(provider),
                outcome=error or "ok",
                latency_seconds=round(time.perf_counter() - started, 3),
                **usage_entry(usage),
            )
