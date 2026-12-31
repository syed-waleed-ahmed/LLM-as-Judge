"""A lightweight in-process job queue for dataset evaluations.

Bounded (``max_queued`` waiting jobs, ``max_running`` at once), cancellable
(through the runner's ``stop_event``), and idempotent (an ``Idempotency-Key``
returns the original job, or a conflict if the payload differs). Jobs live in
memory, unless the queue has a :class:`~llm_judge.job_files.JobFolder`: then
:meth:`JobManager.restore` continues them after a restart. The queue interface is
small on purpose, so it can be swapped for an external queue without changing the API.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import uuid
from collections import OrderedDict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol

from pydantic import BaseModel

from .datasets import DatasetKind, DatasetSummary, Record, RunReport, summarize
from .exceptions import LLMJudgeError
from .logging_config import log_context

if TYPE_CHECKING:
    from .datasets.runner import EvaluationResult
    from .job_files import JobFolder, StoredJob

logger = logging.getLogger(__name__)

#: Runs a job: (records, stop_event, progress_callback) -> RunReport
JobRunner = Callable[[list[Record], threading.Event, Callable[[int, int], None]], RunReport]
#: Called after a job finishes, e.g. to record it as an experiment run; returns a run id.
JobRecorder = Callable[[RunReport, "Job"], str | None]


JobStatus = Literal["queued", "running", "completed", "failed", "cancelled"]


@dataclass(frozen=True)
class JobWork:
    """What a job has to do. ``record`` runs when the rows are judged."""

    records: list[Record]
    run: JobRunner
    record: JobRecorder | None = None


class JobRow(Protocol):
    """The result of one row of a job, as a ``RowOutcome`` has it."""

    @property
    def id(self) -> str: ...
    @property
    def ok(self) -> bool: ...
    @property
    def error(self) -> str | None: ...
    @property
    def result(self) -> EvaluationResult | None: ...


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


def _reason(exc: Exception) -> str:
    """What a job says about the error that ended it.

    The library's own errors are worded for the person who sent the job. Another error is for
    the log: its text may name a file or a folder of the machine that it happened on.
    """
    if isinstance(exc, LLMJudgeError):
        return str(exc)
    return "An unexpected error ended the job. The log has the details."


def new_job_id() -> str:
    return uuid.uuid4().hex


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
    #: As a hash, because it names the client.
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
    #: Somebody asked to cancel it, so a restarted server must not continue it.
    cancel_requested: bool = False
    #: A job that this server could not continue: its file still says that it goes on, so
    #: the next server tries again unless the job is cancelled first.
    waits_for_next_start: bool = False
    #: What is left of a job that ended before this process started, in place of a report.
    summary: DatasetSummary | None = None
    stored_rows: Callable[[], Sequence[JobRow]] | None = field(default=None, repr=False)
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
        info.summary = self.summary if report is None else summarize(report)
        return info

    def rows(self) -> Sequence[JobRow]:
        """The judged rows in the order of the request. Empty until the job has ended."""
        if self.report is not None:
            return self.report.outcomes
        return self.stored_rows() if self.stored_rows else []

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

    def mark_ended(self) -> None:
        """For a job that ended before this process started: nobody has to wait for it."""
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
        self,
        *,
        max_running: int = 1,
        max_queued: int = 10,
        max_retained: int = 100,
        folder: JobFolder | None = None,
    ) -> None:
        self.max_queued = max_queued
        self.max_retained = max_retained
        self.folder = folder
        self._closing = False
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
        job_id: str | None = None,
    ) -> tuple[Job, bool]:
        """Queue a job. Returns ``(job, created)``; ``created`` is False on idempotent replay.

        A queue with a folder keeps ``payload`` there until the job ends, so it has to be a
        dictionary from which :meth:`restore` can get the work back. ``job_id`` is for a ``run``
        that must know the job's :meth:`checkpoint` beforehand.
        """
        digest = payload_hash(payload)
        key = payload_hash(idempotency_key) if idempotency_key else None
        with self._lock:
            if key and key in self._by_key:
                existing = self._jobs.get(self._by_key[key])
                if existing is not None:
                    if existing.payload_hash != digest:
                        raise IdempotencyConflictError(idempotency_key)
                    return existing, False
            queued = sum(1 for j in self._jobs.values() if j.status == "queued")
            if queued >= self.max_queued:
                raise QueueFullError
            job = Job(
                id=job_id or new_job_id(),
                kind=kind,
                total=len(records),
                payload_hash=digest,
                experiment=experiment,
                run_name=run_name,
                idempotency_key=key,
            )
            if self.folder:  # first, so that a job that was accepted is never lost
                self.folder.add(job, payload)
            self._add(job)
        self._executor.submit(self._execute, job, records, run, record)
        return job, True

    def _add(self, job: Job) -> None:
        self._jobs[job.id] = job
        if job.idempotency_key:
            self._by_key[job.idempotency_key] = job.id
        self._evict()

    def checkpoint(self, job_id: str) -> Path | None:
        """Where the run of a job should keep its judged rows, if this queue has a folder."""
        return self.folder.checkpoint(job_id) if self.folder else None

    def restore(self, work: Callable[[str, dict[str, Any]], JobWork]) -> None:
        """Take over the jobs in the folder: show those that ended, continue the others.

        ``work`` gets the id and the payload of a job. If it raises an error, say because the
        judge is not configured, the job is shown as failed but its file stays as it is, so the
        next start tries again.
        """
        for stored in self.folder.load() if self.folder else []:
            job = self._restored(stored)
            with self._lock:
                self._add(job)
            if not job.active or stored.payload is None:
                continue
            try:
                todo = work(job.id, stored.payload)
            except Exception as exc:
                logger.exception("Job %s can't be continued", job.id)
                job.waits_for_next_start = True
                self._show_judged(job)
                job.finish(
                    "failed",
                    f"{_reason(exc)} The job is tried again when the server starts next, unless "
                    "it is cancelled before.",
                )
                continue
            logger.info("Continuing job %s after a restart.", job.id)
            self._executor.submit(self._execute, job, todo.records, todo.run, todo.record)

    def _restored(self, stored: StoredJob) -> Job:
        info = stored.info
        ended = info.status not in ("queued", "running")
        job = Job(
            id=info.id,
            kind=info.kind,
            total=info.total,
            payload_hash=stored.payload_hash,
            experiment=info.experiment,
            run_name=stored.run_name,
            idempotency_key=stored.idempotency_key,
            created_at=info.created_at,
        )
        if ended and self.folder:
            job.status, job.done, job.error = info.status, info.done, info.error
            job.started_at, job.finished_at = info.started_at, info.finished_at
            job.run_id, job.summary = info.run_id, info.summary
            job.stored_rows = partial(self.folder.results, stored)
            if not stored.row_ids:
                # A server that died while it cancelled the job noted the count before the
                # rows in flight were judged. The checkpoint has them all.
                self._show_judged(job)
            job.mark_ended()
        return job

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
            # A spent quota also sets ``stop``, although nobody cancelled.
            stopped = job.stop.is_set() and not report.complete and not report.stop_reason
            if stopped and self.folder and self._closing and not job.cancel_requested:
                job.finish("cancelled")  # here only: its file says that it goes on
                return
            job.report = report
            if record is not None:
                job.run_id = record(report, job)
            if report.stop_reason:
                job.finish("failed", report.stop_reason)
            else:
                job.finish("cancelled" if stopped else "completed")
        except Exception as exc:  # a job failure must never take down the worker
            logger.exception("Job %s failed", job.id)
            if job.report is None:
                self._show_judged(job, [record.id for record in records])
            job.finish("failed", _reason(exc))
        self._keep(job)

    def _show_judged(self, job: Job, order: Sequence[str] = ()) -> None:
        """Let a job without a report show and count the rows that its checkpoint holds.

        An earlier server judged them, or this one before the run failed.
        """
        if self.folder is None:
            return
        rows = partial(self.folder.judged, job.id, job.kind, order)
        try:
            job.done = len(rows())
        except Exception:  # a checkpoint that can't be read is no reason to lose the job
            logger.exception("The judged rows of job %s can't be read", job.id)
            return
        job.stored_rows = rows

    def _keep(self, job: Job) -> None:
        """Note in the folder how a job ended, or that it is about to be cancelled."""
        if self.folder is None:
            return
        try:
            with self._lock:  # if both happen at once, the end is written last
                self.folder.end(job)
        except OSError:
            logger.exception("The file of job %s can't be updated", job.id)

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list(self) -> list[Job]:
        with self._lock:
            return list(reversed(self._jobs.values()))

    def cancel(self, job_id: str) -> Job | None:
        """Drop a waiting job, or ask a running one to stop after the rows in flight."""
        job = self.get(job_id)
        if job is None:
            return None
        if job.active:
            job.cancel_requested = True
            job.cancel()
            self._keep(job)
        elif job.waits_for_next_start:
            # Its file must say so too. Else the next server would judge and record a job
            # whose client was told that it is gone.
            job.waits_for_next_start = False
            job.cancel_requested = True
            job.finish("cancelled")
            self._keep(job)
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
            if self.folder:
                self.folder.delete(job.id)

    def shutdown(self, *, wait: bool = True) -> None:
        """Stop accepting work, cancel queued jobs and stop running ones gracefully.

        ``wait`` returns only after the rows in flight are done. In a queue with a folder, the
        jobs that have not ended continue after the next start.
        """
        self._closing = True
        for job in self.list():
            job.cancel()
        self._executor.shutdown(wait=wait, cancel_futures=True)
        if self.folder and wait:
            self.folder.close()
