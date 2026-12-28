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
import sqlite3
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from .datasets.runner import EvaluationResult, read_checkpoint
from .exceptions import ConfigurationError
from .jobs import Job, JobInfo

logger = logging.getLogger(__name__)

#: Files of older jobs are deleted when a server starts, whatever became of the job.
KEEP_DAYS = 30


class StoredJob(BaseModel):
    """The content of a job's file."""

    version: Literal[1] = 1
    #: Orders the jobs of one second.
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
        # A lock that the system releases even if the process is killed, on every platform.
        self._lock = sqlite3.connect(
            self.path / "in-use.lock", isolation_level=None, timeout=0, check_same_thread=False
        )
        try:
            self._lock.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as exc:
            self._lock.close()
            raise ConfigurationError(
                f"Another server keeps its jobs in {self.path}. Give each its own "
                "JUDGE_API_JOBS_DIR."
            ) from exc

    def close(self) -> None:
        """Let another server use the folder."""
        self._lock.close()

    def checkpoint(self, job_id: str) -> Path:
        """Where the run of a job keeps the rows it has judged."""
        return self.path / f"{job_id}.jsonl"

    def add(self, job: Job, payload: dict[str, Any]) -> None:
        """Keep a new job with the request that a restarted server needs to continue it."""
        self._write(
            StoredJob(
                created_ns=time.time_ns(),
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
            if datetime.fromisoformat(stored.info.created_at) < oldest:
                self.delete(path.stem)
                continue
            jobs.append(stored)
        for path in self.path.glob("*.jsonl"):
            if not self._file(path.stem).exists():
                self.delete(path.stem)
        return sorted(jobs, key=lambda job: job.created_ns)

    def results(self, stored: StoredJob) -> list[StoredResult]:
        """The judged rows of a job that has ended."""
        path = self.checkpoint(stored.info.id)
        if not path.exists():
            return []
        entries = read_checkpoint(path, stored.info.kind)
        # A server that died while it cancelled the job had no time to note the order.
        return [
            StoredResult(row_id, entry.ok, entry.error, entry.evaluation(stored.info.kind))
            for row_id in stored.row_ids or entries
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
