"""Jobs on disk, so that a restarted server knows them and judges the rows that are left.

A folder holds two files per job. ``<id>.json`` is the job: how it stands and, until it ends, the
request that started it with the texts to judge. ``<id>.jsonl`` is the checkpoint of its dataset
run, to which every judged row is appended. When a job ends, the texts are removed and its results
stay for as long as the queue remembers the job.

One server uses a folder at a time, because two would judge the same rows twice. A crash between
recording a run and noting that its job ended makes the next server record that run again.
"""

from __future__ import annotations

import logging
import os
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from .datasets import DatasetKind
from .datasets.runner import EvaluationResult, read_checkpoint
from .exceptions import ConfigurationError
from .file_lock import lock_file, unlock_file
from .jobs import Job, JobInfo

logger = logging.getLogger(__name__)

#: Files of older jobs are deleted when a server starts, whatever became of the job.
KEEP_DAYS = 30

#: The name of a file that a server wrote for a job: the id that the queue gave it.
_JOB_ID = re.compile(r"[0-9a-f]{32}")


class StoredJob(BaseModel):
    """The content of a job's file."""

    version: Literal[1] = 1
    #: Orders the jobs: a later one has a higher number. It starts as the time of the clock.
    created_ns: int
    info: JobInfo
    payload_hash: str
    #: The idempotency key as a hash, because it names the client.
    idempotency_key: str | None = None
    run_name: str | None = None
    #: The request, until the job ends.
    payload: dict[str, Any] | None = None
    #: The ids of the judged rows in the order of the request, once the job has ended.
    row_ids: list[str] = Field(default_factory=list)


def _created(stored: StoredJob) -> datetime | None:
    """When a stored job was created, or None for a date that can't be compared with now."""
    try:
        created = datetime.fromisoformat(stored.info.created_at)
    except ValueError:
        return None
    return created if created.tzinfo else None


@dataclass(frozen=True)
class StoredResult:
    """The result of one row of a job that ended before this server started."""

    id: str
    ok: bool
    error: str | None
    result: EvaluationResult | None


class JobFolder:
    """The files of the jobs of one server."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True, mode=0o700)
        #: The number of the newest job. The clock alone doesn't order two jobs: on Windows
        #: it can stand still for 16 ms.
        self._newest = 0
        self._lock = (self.path / "in-use.lock").open("ab")
        if not lock_file(self._lock):
            self._lock.close()
            raise ConfigurationError(
                f"Another server keeps its jobs in {self.path}. Give each its own "
                "JUDGE_API_JOBS_DIR."
            )

    def close(self) -> None:
        """Let another server use the folder."""
        if not self._lock.closed:
            unlock_file(self._lock)
            self._lock.close()

    def checkpoint(self, job_id: str) -> Path:
        """Where the run of a job keeps the rows it has judged."""
        return self.path / f"{job_id}.jsonl"

    def add(self, job: Job, payload: dict[str, Any]) -> None:
        """Keep a new job with the request that a restarted server needs to continue it."""
        self._newest = max(time.time_ns(), self._newest + 1)
        self._write(
            StoredJob(
                created_ns=self._newest,
                info=job.info(),
                payload_hash=job.payload_hash,
                idempotency_key=job.idempotency_key,
                run_name=job.run_name,
                payload=payload,
            )
        )

    def end(self, job: Job) -> None:
        """Keep how a job ended, or that it is about to be cancelled, and drop its texts."""
        stored = self._read(self._file(job.id))
        if stored is None:
            return
        info = job.info()
        if job.active:
            info = info.model_copy(update={"status": "cancelled"})
        self._write(
            stored.model_copy(
                update={"info": info, "payload": None, "row_ids": [row.id for row in job.rows()]}
            )
        )

    def delete(self, job_id: str) -> None:
        """Forget a job. A file that is being read (on Windows) goes when a server starts next."""
        for path in (self._file(job_id), self.checkpoint(job_id)):
            self._remove(path)

    @staticmethod
    def _remove(path: Path) -> None:
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("Can't delete %s yet (%s).", path, type(exc).__name__)

    def load(self) -> list[StoredJob]:
        """The jobs of earlier servers, oldest first. Files that can't be read are left alone."""
        oldest = datetime.now(UTC) - timedelta(days=KEEP_DAYS)
        jobs = []
        for path in self.path.glob("*.json"):
            stored = self._read(path)
            if stored is None or stored.info.id != path.stem:
                continue
            created = _created(stored)
            if created is None:
                logger.warning("Can't read the job in %s (its date).", path)
                continue
            if created < oldest:
                self.delete(path.stem)
                continue
            jobs.append(stored)
        # What a server left behind without its job: a checkpoint, or the copy of a job that it
        # was writing when it died, which still holds the texts to judge. Only files with the
        # name of a job go, because the folder may hold somebody's other files.
        for path in (*self.path.glob("*.jsonl"), *self.path.glob("*.tmp")):
            if not _JOB_ID.fullmatch(path.stem):
                continue
            if path.suffix == ".tmp":
                self._remove(path)
            elif not self._file(path.stem).exists():
                self.delete(path.stem)
        jobs.sort(key=lambda job: job.created_ns)
        if jobs:  # the jobs of this server come after them, even if the clock was set back
            self._newest = max(self._newest, jobs[-1].created_ns)
        return jobs

    def results(self, stored: StoredJob) -> list[StoredResult]:
        """The judged rows of a job that has ended."""
        # No ids: a server that died while it cancelled the job had no time to note the order.
        return self.judged(stored.info.id, stored.info.kind, stored.row_ids)

    def judged(
        self, job_id: str, kind: DatasetKind, order: Sequence[str] = ()
    ) -> list[StoredResult]:
        """The rows in a job's checkpoint: those of ``order``, or all in the order judged."""
        path = self.checkpoint(job_id)
        if not path.exists():
            return []
        entries = read_checkpoint(path, kind)
        return [
            StoredResult(row_id, entry.ok, entry.error, entry.evaluation(kind))
            for row_id in order or entries
            if (entry := entries.get(row_id))
        ]

    def _file(self, job_id: str) -> Path:
        return self.path / f"{job_id}.json"

    def _read(self, path: Path) -> StoredJob | None:
        try:
            return StoredJob.model_validate_json(path.read_bytes())
        except (OSError, ValidationError) as exc:
            logger.warning("Can't read the job in %s (%s).", path, type(exc).__name__)
            return None

    def _write(self, stored: StoredJob) -> None:
        """Replace the file in one step, so that a crash leaves the old one or the new one."""
        path = self._file(stored.info.id)
        new = path.with_suffix(".tmp")
        with new.open("w", encoding="utf-8") as fh:
            fh.write(stored.model_dump_json())
            fh.flush()
            os.fsync(fh.fileno())
        new.replace(path)
