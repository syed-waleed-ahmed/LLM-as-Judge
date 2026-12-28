"""A lightweight in-process job queue for dataset evaluations.

Bounded (``max_queued`` waiting jobs, ``max_running`` at once), cancellable
(through the runner's ``stop_event``), and idempotent (an ``Idempotency-Key``
returns the original job, or a conflict if the payload differs). Jobs live in
memory: they don't survive a restart, but runs recorded to an experiment do.
The queue interface is small on purpose, so it can be swapped for an external
queue without changing the API.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import uuid
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel

from .datasets import DatasetKind, DatasetSummary, Record, RunReport, summarize
from .logging_config import log_context

logger = logging.getLogger(__name__)

#: Runs a job: (records, stop_event, progress_callback) -> RunReport
JobRunner = Callable[[list[Record], threading.Event, Callable[[int, int], None]], RunReport]
#: Called after a job finishes, e.g. to record it as an experiment run; returns a run id.
JobRecorder = Callable[[RunReport, "Job"], str | None]


JobStatus = Literal["queued", "running", "completed", "failed", "cancelled"]


class JobInfo(BaseModel):
    """What a job is doing, or how it ended."""

    id: str
    status: JobStatus
    kind: DatasetKind
    total: int
    done: int
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    error: str | None = None
    experiment: str | None = None
    run_id: str | None = None
    summary: DatasetSummary | None = None


class QueueFullError(Exception):
    """As many jobs are waiting as the queue holds."""


class IdempotencyConflictError(Exception):
    """An idempotency key came back with a different payload."""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def payload_hash(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()


@dataclass
class Job:
    """One queued, running or finished evaluation of a dataset."""

    id: str
    kind: DatasetKind
    total: int
    payload_hash: str
    experiment: str | None = None
    run_name: str | None = None
    idempotency_key: str | None = None
    status: JobStatus = "queued"
    done: int = 0
    created_at: str = field(default_factory=_now)
    started_at: str | None = None
    finished_at: str | None = None
    error: str | None = None
    run_id: str | None = None
    report: RunReport | None = None
    stop: threading.Event = field(default_factory=threading.Event)
    _ended: threading.Event = field(default_factory=threading.Event, repr=False, compare=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    @property
    def active(self) -> bool:
        """Whether the job still waits or runs."""
        return self.status in ("queued", "running")

    def wait(self, timeout: float | None = None) -> bool:
        """Wait until the job has ended. Returns False if ``timeout`` seconds pass first."""
        return self._ended.wait(timeout)

    def info(self) -> JobInfo:
        """The response form of the job, never halfway through a change of status."""
        with self._lock:
            info = JobInfo(
                id=self.id,
                status=self.status,
                kind=self.kind,
                total=self.total,
                done=self.done,
                created_at=self.created_at,
                started_at=self.started_at,
                finished_at=self.finished_at,
                error=self.error,
                experiment=self.experiment,
                run_id=self.run_id,
            )
            report = self.report
        if report is not None:
            info.summary = summarize(report)
        return info

    def start(self) -> bool:
        """Mark the job as running, unless it was cancelled while it waited."""
        with self._lock:
            if self.status != "queued":
                return False
            self.status, self.started_at = "running", _now()
            return True

    def finish(self, status: JobStatus, error: str | None = None) -> None:
        with self._lock:
            self.status, self.error, self.finished_at = status, error, _now()
        self._ended.set()

    def cancel(self) -> None:
        """Drop the job if it waits, or ask it to stop after the rows in flight if it runs."""
        with self._lock:
            self.stop.set()
            if self.status == "queued":
                self.status, self.finished_at = "cancelled", _now()
                self._ended.set()


class JobManager:
    """The queue: a small thread pool and the jobs it knows about, oldest evicted first."""

    def __init__(
        self, *, max_running: int = 1, max_queued: int = 10, max_retained: int = 100
    ) -> None:
        self.max_queued = max_queued
        self.max_retained = max_retained
        self._executor = ThreadPoolExecutor(
            max_workers=max_running, thread_name_prefix="llm-judge-job"
        )
        self._lock = threading.Lock()
        self._jobs: OrderedDict[str, Job] = OrderedDict()
        self._by_key: dict[str, str] = {}

    def submit(
        self,
        records: list[Record],
        kind: DatasetKind,
        run: JobRunner,
        *,
        payload: Any,
        idempotency_key: str | None = None,
        experiment: str | None = None,
        run_name: str | None = None,
        record: JobRecorder | None = None,
    ) -> tuple[Job, bool]:
        """Queue a job. Returns ``(job, created)``; ``created`` is False on idempotent replay."""
        digest = payload_hash(payload)
        with self._lock:
            if idempotency_key and idempotency_key in self._by_key:
                existing = self._jobs.get(self._by_key[idempotency_key])
                if existing is not None:
                    if existing.payload_hash != digest:
                        raise IdempotencyConflictError(idempotency_key)
                    return existing, False
            queued = sum(1 for j in self._jobs.values() if j.status == "queued")
            if queued >= self.max_queued:
                raise QueueFullError
            job = Job(
                id=uuid.uuid4().hex,
                kind=kind,
                total=len(records),
                payload_hash=digest,
                experiment=experiment,
                run_name=run_name,
                idempotency_key=idempotency_key,
            )
            self._jobs[job.id] = job
            if idempotency_key:
                self._by_key[idempotency_key] = job.id
            self._evict()
        self._executor.submit(self._execute, job, records, run, record)
        return job, True

    def _execute(
        self, job: Job, records: list[Record], run: JobRunner, record: JobRecorder | None
    ) -> None:
        if not job.start():
            return

        def progress(done: int, total: int) -> None:
            job.done = done

        try:
            with log_context(job_id=job.id):
                report = run(records, job.stop, progress)
            job.report = report
            if record is not None:
                job.run_id = record(report, job)
            if report.stop_reason:  # a spent quota also sets ``stop``; nobody cancelled
                job.finish("failed", report.stop_reason)
            elif job.stop.is_set() and not report.complete:
                job.finish("cancelled")
            else:
                job.finish("completed")
        except Exception as exc:  # a job failure must never take down the worker
            logger.exception("Job %s failed", job.id)
            job.finish("failed", str(exc))

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list(self) -> list[Job]:
        with self._lock:
            return list(reversed(self._jobs.values()))

    def cancel(self, job_id: str) -> Job | None:
        """Drop a waiting job, or ask a running one to stop after the rows in flight."""
        job = self.get(job_id)
        if job is not None:
            job.cancel()
        return job

    def _evict(self) -> None:
        finished = [
            j for j in self._jobs.values() if j.status in ("completed", "failed", "cancelled")
        ]
        while len(self._jobs) > self.max_retained and finished:
            job = finished.pop(0)
            self._jobs.pop(job.id, None)
            if job.idempotency_key:
                self._by_key.pop(job.idempotency_key, None)

    def shutdown(self, *, wait: bool = True) -> None:
        """Stop accepting work, cancel queued jobs and stop running ones gracefully.

        ``wait`` returns only after the rows in flight are done.
        """
        for job in self.list():
            job.cancel()
        self._executor.shutdown(wait=wait, cancel_futures=True)
