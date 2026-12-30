"""Experiment store: runs, per-row results and reproducibility metadata.

The default backend is SQLite, which ships with Python, so persistence needs no
server, account or extra dependency: one file (default ``.llm_judge/experiments.db``,
see ``JUDGE_DB_PATH``). Set ``JUDGE_DB_PATH`` to a PostgreSQL URL instead, for
example a free Supabase project's connection string, to share runs across machines
(``pip install "llm-as-judge-platform[postgres]"``). Both backends store the same data.

Privacy: raw task text, outputs and references are **not** stored unless
``JUDGE_STORE_INPUTS`` is on, only their content hashes (which match rows across
runs) plus the judge's results. Explanations in those results can still quote the
evaluated text, so treat the database like the dataset it came from.

A database of an older version is upgraded when it is opened. A SQLite file is
copied to ``<file>.v<version>.bak`` first.
"""

from __future__ import annotations

import hashlib
import json
import logging
import secrets
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from ..datasets import RunReport, record_fingerprint, summarize
from ..datasets.records import REQUIRED_FIELDS, PairwiseRecord, kind_of
from ..datasets.runner import RowOutcome, flat_row
from ..models import JudgeResult, PointwiseResult
from ..prompts import PROMPT_VERSION
from .backends import (
    MIGRATIONS,
    SCHEMA_VERSION,
    ExperimentError,
    PostgresBackend,
    SqliteBackend,
    check_sqlite_location,
    postgres_url,
    redact_url,
)
from .backends import is_postgres_url as is_postgres_url  # imported from here by older code

logger = logging.getLogger(__name__)

RunStatus = Literal["completed", "completed_with_errors", "interrupted"]
#: How a reviewed row was picked: at random, because something flagged it, or by hand. ``seen`` is
#: for a reviewer who knew the judge's answer, whatever row it was.
ReviewSource = Literal["random", "flagged", "chosen", "seen"]


class Experiment(BaseModel):
    """A named group of runs."""

    id: int
    name: str
    description: str = ""
    created_at: str
    runs: int = 0


class RunInfo(BaseModel):
    """A stored run: what was evaluated, how, and the headline results."""

    id: str
    experiment: str | None
    name: str
    created_at: str
    kind: str
    status: RunStatus
    dataset_source: str
    dataset_fingerprint: str | None
    judge_provider: str
    judge_model: str
    prompt_version: str
    criteria: list[str]
    total: int
    succeeded: int
    failed: int
    duration_seconds: float
    summary: dict[str, Any] = Field(default_factory=dict)
    config: dict[str, Any] = Field(default_factory=dict)
    notes: str = ""


class StoredRow(BaseModel):
    """One row of a stored run."""

    row_id: str
    ok: bool
    error: str | None
    task_hash: str
    content_fingerprint: str
    models: dict[str, str | None]
    overall_winner: str | None
    overall_score: float | None
    overall_score_a: float | None
    overall_score_b: float | None
    flat: dict[str, Any]
    result: dict[str, Any] | None
    #: The judged texts by field name, if the run was recorded with ``JUDGE_STORE_INPUTS``.
    inputs: dict[str, str] | None = None


class Review(BaseModel):
    """What a person says about one judged row, next to the judge's own verdict."""

    run_id: str
    row_id: str
    #: Who reviewed it, or empty. A reviewer has one review per row, the latest.
    reviewer: str = ""
    #: The better output of a pairwise row.
    verdict: Literal["A", "B", "tie"] | None = None
    #: The overall score of a graded row, on the 0-1 scale of ``overall_score``.
    score: float | None = Field(default=None, ge=0, le=1)
    comment: str = ""
    source: ReviewSource = "chosen"
    #: Why the row was flagged, such as ``close_call`` or a warning's code.
    reasons: list[str] = Field(default_factory=list)
    created_at: str = ""

    @model_validator(mode="after")
    def _one_answer(self) -> Review:
        if (self.verdict is None) == (self.score is None):
            raise ValueError("A review needs either a verdict or a score.")
        return self


class JudgeProfile(BaseModel):
    """A named set of judging choices."""

    name: str
    settings: dict[str, Any]
    created_at: str
    updated_at: str


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _new_run_id() -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    return f"{stamp}-{secrets.token_hex(3)}"


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


_ROW_COLUMNS = (
    "run_id, row_id, ok, error, task_hash, content_fingerprint, models, overall_winner, "
    "overall_score, overall_score_a, overall_score_b, flat, result, inputs"
)


def _row_values(run_id: str, outcome: RowOutcome, *, with_inputs: bool) -> tuple[object, ...]:
    """The values of ``_ROW_COLUMNS`` for one evaluated record."""
    record, result = outcome.record, outcome.result
    if isinstance(record, PairwiseRecord):
        models = {"A": record.model_a, "B": record.model_b}
    else:
        models = {"output": record.model}
    pairwise = result if isinstance(result, JudgeResult) else None
    graded = result if isinstance(result, PointwiseResult) else None
    return (
        run_id,
        outcome.id,
        int(outcome.ok),
        outcome.error,
        _hash(record.task_description),
        record_fingerprint(record),
        json.dumps(models),
        pairwise.overall_winner.value if pairwise else None,
        graded.overall_score if graded else None,
        pairwise.overall_score_a if pairwise else None,
        pairwise.overall_score_b if pairwise else None,
        json.dumps(flat_row(outcome), ensure_ascii=False, default=str),
        json.dumps(result.model_dump(mode="json"), ensure_ascii=False) if result else None,
        json.dumps(record.model_dump(include=set(REQUIRED_FIELDS[kind_of(record)])))
        if with_inputs
        else None,
    )


_JUDGE = "r.judge_provider || '/' || r.judge_model"
_SEARCHED = " || ' ' || ".join(
    ("r.id", "r.name", "COALESCE(e.name, '')", "r.dataset_source", _JUDGE, "r.notes")
)


def _literal(text: str) -> str:
    """``text`` for a LIKE pattern in which "%" and "_" match themselves."""
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _run_filter(
    experiment: str | None,
    kind: str | None,
    status: str | None,
    judge: str | None,
    search: str,
    since: datetime | None,
) -> tuple[str, list[str]]:
    """The WHERE clause (or nothing) for a list of runs, and its parameters."""
    wanted = {"e.name": experiment, "r.kind": kind, "r.status": status, _JUDGE: judge}
    clauses = [f"{column} = ?" for column, value in wanted.items() if value is not None]
    params = [value for value in wanted.values() if value is not None]
    for word in search.split():
        clauses.append(f"LOWER({_SEARCHED}) LIKE LOWER(?) ESCAPE '\\'")
        params.append(f"%{_literal(word)}%")
    if since is not None:
        # Stored times are UTC and have one format, so they sort as text.
        since = since if since.tzinfo else since.replace(tzinfo=UTC)
        try:
            since = since.astimezone(UTC)
        except OverflowError:  # the first or last day of the calendar: hours don't matter
            since = since.replace(tzinfo=UTC)
        clauses.append("r.created_at >= ?")
        params.append(since.isoformat(timespec="seconds"))
    return (f" WHERE {' AND '.join(clauses)}" if clauses else ""), params


class ExperimentStore:
    """A small, thread-safe repository of experiments and runs.

    ``location`` is a SQLite file path (the default, no server needed), ``:memory:``,
    or a PostgreSQL connection URL such as a Supabase connection string
    (``postgresql://user:password@host:port/db``). Both backends store the same
    data and behave the same way.
    """

    def __init__(self, path: str | Path = ".llm_judge/experiments.db") -> None:
        self._lock = threading.Lock()
        self._backend: SqliteBackend | PostgresBackend
        url = postgres_url(path)
        if url is not None:
            #: Where the data lives, safe to display (passwords are redacted).
            self.location = redact_url(url)
            self.backend = "postgresql"
            self._backend = PostgresBackend(url)
        else:
            check_sqlite_location(path)
            self.location = str(path)
            self.backend = "sqlite"
            self._backend = SqliteBackend(path)
        #: Kept for backwards compatibility; prefer ``location`` for display.
        self.path = Path(self.location)
        self._migrate()

    # -- lifecycle ---------------------------------------------------------------

    def close(self) -> None:
        with self._lock:
            self._backend.close()

    def __enter__(self) -> ExperimentStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @contextmanager
    def _tx(self) -> Iterator[SqliteBackend | PostgresBackend]:
        with self._lock, self._backend.transaction() as backend:
            yield backend

    def _migrate(self) -> None:
        """Create the tables, or bring those of an older version up to date step by step."""
        with self._tx() as db:
            db.create_schema()
            # Only for a new store: a statement that writes nothing still asks for the right
            # to write, and a file that can only be read would not open.
            if not db.execute("SELECT 1 AS n FROM meta WHERE key = 'schema_version'"):
                db.execute(
                    "INSERT INTO meta (key, value) VALUES ('schema_version', '1') "
                    "ON CONFLICT (key) DO NOTHING"
                )
            version = self._schema_version(db)
            has_data = any(
                db.execute(f"SELECT 1 AS n FROM {table} LIMIT 1")  # nosec B608 - fixed names
                for table in ("experiments", "runs")
            )
        if version > SCHEMA_VERSION:
            raise ExperimentError(
                f"{self.location} was created by a newer llm-judge (schema {version})."
            )
        if version == SCHEMA_VERSION:
            return
        if has_data:
            with self._lock:
                copy = self._backend.back_up(version)
            logger.info(
                "Upgrading the experiment store at %s from schema %s to %s%s.",
                self.location,
                version,
                SCHEMA_VERSION,
                f" (the old one is kept in {copy})" if copy else "",
            )
        with self._tx() as db:
            db.lock_schema()
            # Read again: another program may have upgraded it in the meantime.
            for step in range(self._schema_version(db) + 1, SCHEMA_VERSION + 1):
                for statement in MIGRATIONS[step]:
                    db.execute(statement.replace("{REAL}", db.real_type))
                db.execute("UPDATE meta SET value = ? WHERE key = 'schema_version'", (str(step),))

    @staticmethod
    def _schema_version(db: SqliteBackend | PostgresBackend) -> int:
        return int(db.execute("SELECT value FROM meta WHERE key = 'schema_version'")[0]["value"])

    # -- experiments ---------------------------------------------------------------

    def ensure_experiment(self, name: str, description: str = "") -> Experiment:
        """Return the experiment called ``name``, creating it if needed."""
        name = name.strip()
        if not name:
            raise ExperimentError("Experiment names must be non-empty.")
        with self._tx() as db:
            db.execute(
                "INSERT INTO experiments (name, description, created_at) VALUES (?, ?, ?) "
                "ON CONFLICT (name) DO NOTHING",
                (name, description, _now()),
            )
        experiment = self.get_experiment(name)
        assert experiment is not None
        return experiment

    _EXPERIMENT_SELECT = (
        "SELECT e.id, e.name, e.description, e.created_at, COUNT(r.id) AS runs "
        "FROM experiments e LEFT JOIN runs r ON r.experiment_id = e.id"
    )

    def get_experiment(self, name: str) -> Experiment | None:
        with self._tx() as db:
            rows = db.execute(
                f"{self._EXPERIMENT_SELECT} WHERE e.name = ? "
                "GROUP BY e.id, e.name, e.description, e.created_at",
                (name,),
            )
        return Experiment(**rows[0]) if rows else None

    def list_experiments(self) -> list[Experiment]:
        with self._tx() as db:
            rows = db.execute(
                f"{self._EXPERIMENT_SELECT} GROUP BY e.id, e.name, e.description, e.created_at "
                "ORDER BY e.created_at, e.id"
            )
        return [Experiment(**r) for r in rows]

    # -- runs --------------------------------------------------------------------------

    def record_run(
        self,
        report: RunReport,
        *,
        judge_provider: str,
        judge_model: str,
        config: dict[str, Any],
        experiment: str | None = None,
        name: str | None = None,
        dataset_source: str = "",
        dataset_fingerprint: str | None = None,
        notes: str = "",
        store_inputs: bool = False,
    ) -> RunInfo:
        """Persist a dataset run and its rows, with the judged texts if ``store_inputs``."""
        run_id = _new_run_id()
        experiment_id = self.ensure_experiment(experiment).id if experiment else None
        if report.complete and report.failed == 0:
            status: RunStatus = "completed"
        elif report.complete:
            status = "completed_with_errors"
        else:
            status = "interrupted"
        summary = summarize(report).model_dump(mode="json")
        rows = [
            _row_values(run_id, outcome, with_inputs=store_inputs) for outcome in report.outcomes
        ]

        with self._tx() as db:
            db.execute(
                "INSERT INTO runs (id, experiment_id, name, created_at, kind, status, "
                "dataset_source, dataset_fingerprint, judge_provider, judge_model, "
                "prompt_version, criteria, total, succeeded, failed, duration_seconds, "
                "summary, config, notes) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, "
                "?, ?, ?)",
                (
                    run_id,
                    experiment_id,
                    name or run_id,
                    _now(),
                    report.kind,
                    status,
                    dataset_source,
                    dataset_fingerprint,
                    judge_provider,
                    judge_model,
                    config.get("prompt_version", PROMPT_VERSION),
                    json.dumps(report.criteria),
                    report.total,
                    report.succeeded,
                    report.failed,
                    report.duration_seconds,
                    json.dumps(summary),
                    json.dumps(config, default=str),
                    notes,
                ),
            )
            if rows:
                db.executemany(
                    f"INSERT INTO run_rows ({_ROW_COLUMNS}) "  # nosec B608 - constant column list
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    rows,
                )
        info = self.get_run(run_id)
        assert info is not None
        return info

    @staticmethod
    def _run_from_row(row: dict[str, Any]) -> RunInfo:
        data = dict(row)
        for key in ("criteria", "summary", "config"):
            data[key] = json.loads(data[key])
        data.pop("experiment_id", None)
        data.pop("seq", None)
        return RunInfo(**data)

    _RUN_SELECT = (
        "SELECT r.*, e.name AS experiment FROM runs r LEFT JOIN experiments e "
        "ON e.id = r.experiment_id"
    )

    def get_run(self, run_id: str) -> RunInfo | None:
        """Look up a run by id, or by a unique id prefix. An empty id is the prefix of none."""
        if not run_id.strip():
            return None
        with self._tx() as db:
            rows = db.execute(
                f"{self._RUN_SELECT} WHERE r.id = ? OR r.id LIKE ? ESCAPE '\\' "
                "ORDER BY (r.id = ?) DESC, r.id",
                (run_id, f"{_literal(run_id)}%", run_id),
            )
        if not rows:
            return None
        if len(rows) > 1 and rows[0]["id"] != run_id:
            raise ExperimentError(f"Run id prefix '{run_id}' is ambiguous ({len(rows)} matches).")
        return self._run_from_row(rows[0])

    def require_run(self, run_id: str) -> RunInfo:
        run = self.get_run(run_id)
        if run is None:
            raise ExperimentError(f"No run with id '{run_id}'.")
        return run

    def list_runs(
        self,
        *,
        experiment: str | None = None,
        kind: str | None = None,
        status: str | None = None,
        judge: str | None = None,
        search: str = "",
        since: datetime | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[RunInfo]:
        """The most recent runs that match every filter, newest first.

        ``judge`` is ``provider/model``, as :meth:`list_judges` gives it. ``search`` finds runs
        whose id, name, experiment, dataset, judge and notes hold every word, in any case.
        """
        where, params = _run_filter(experiment, kind, status, judge, search, since)
        # Insertion order (rowid / seq), unlike created_at with its 1 s resolution.
        query = (
            f"{self._RUN_SELECT}{where} ORDER BY {self._backend.order_runs} DESC LIMIT ? OFFSET ?"
        )
        with self._tx() as db:
            rows = db.execute(query, [*params, limit, offset])
        return [self._run_from_row(r) for r in rows]

    def count_runs(
        self,
        *,
        experiment: str | None = None,
        kind: str | None = None,
        status: str | None = None,
        judge: str | None = None,
        search: str = "",
        since: datetime | None = None,
    ) -> int:
        """How many runs match the filters of :meth:`list_runs`."""
        where, params = _run_filter(experiment, kind, status, judge, search, since)
        query = "SELECT COUNT(*) AS n FROM runs r LEFT JOIN experiments e ON e.id = r.experiment_id"
        with self._tx() as db:
            return int(db.execute(f"{query}{where}", params)[0]["n"])

    def list_judges(self) -> list[str]:
        """Every judge that a stored run names, as ``provider/model``."""
        with self._tx() as db:
            rows = db.execute(f"SELECT DISTINCT {_JUDGE} AS judge FROM runs r")  # nosec B608
        return sorted(r["judge"] for r in rows)

    def statistics(self) -> dict[str, Any]:
        """Aggregate counts across the whole store."""
        with self._tx() as db:
            experiments = db.execute("SELECT COUNT(*) AS n FROM experiments")[0]["n"]
            runs = db.execute("SELECT COUNT(*) AS n FROM runs")[0]["n"]
            rows = db.execute("SELECT COUNT(*) AS n FROM run_rows")[0]["n"]
            by_kind = db.execute("SELECT kind, COUNT(*) AS n FROM runs GROUP BY kind")
            by_status = db.execute("SELECT status, COUNT(*) AS n FROM runs GROUP BY status")
        return {
            "experiments": int(experiments),
            "runs": int(runs),
            "rows_evaluated": int(rows),
            "runs_by_kind": {r["kind"]: int(r["n"]) for r in by_kind},
            "runs_by_status": {r["status"]: int(r["n"]) for r in by_status},
        }

    def count_rows(self, run_id: str) -> int:
        """How many rows a run stored."""
        run = self.require_run(run_id)
        with self._tx() as db:
            rows = db.execute("SELECT COUNT(*) AS n FROM run_rows WHERE run_id = ?", (run.id,))
        return int(rows[0]["n"])

    def get_rows(
        self, run_id: str, *, limit: int | None = None, offset: int = 0
    ) -> list[StoredRow]:
        """The rows of a run in the order they were judged: all of them, or one page."""
        run = self.require_run(run_id)
        order = self._backend.order_rows  # a fixed backend constant, never input
        query = f"SELECT * FROM run_rows WHERE run_id = ? ORDER BY {order}"  # nosec B608
        params: list[Any] = [run.id]
        if limit is not None:
            query += " LIMIT ? OFFSET ?"
            params += [limit, offset]
        with self._tx() as db:
            rows = db.execute(query, params)
        out = []
        for data in rows:
            data.pop("run_id")
            data.pop("seq", None)
            data["ok"] = bool(data["ok"])
            data["models"] = json.loads(data["models"])
            data["flat"] = json.loads(data["flat"])
            for key in ("result", "inputs"):
                data[key] = json.loads(data[key]) if data[key] else None
            out.append(StoredRow(**data))
        return out

    def delete_run(self, run_id: str) -> None:
        """Delete a run with its rows and their reviews."""
        run = self.require_run(run_id)
        with self._tx() as db:
            for table in ("reviews", "run_rows"):
                db.execute(f"DELETE FROM {table} WHERE run_id = ?", (run.id,))  # nosec B608
            db.execute("DELETE FROM runs WHERE id = ?", (run.id,))

    # -- reviews -----------------------------------------------------------------------

    def save_review(
        self,
        run_id: str,
        row_id: str,
        *,
        verdict: Literal["A", "B", "tie"] | None = None,
        score: float | None = None,
        comment: str = "",
        reviewer: str = "",
        source: ReviewSource = "chosen",
        reasons: Sequence[str] = (),
    ) -> Review:
        """Store a person's verdict (pairwise) or score (graded) for a row.

        A second review by the same ``reviewer`` replaces the first.
        """
        run = self.require_run(run_id)
        if (run.kind == "pairwise") != (verdict is not None):
            wanted = "a verdict (A, B or tie)" if run.kind == "pairwise" else "a score from 0 to 1"
            raise ExperimentError(f"A review of a {run.kind} row needs {wanted}.")
        try:
            review = Review(
                run_id=run.id,
                row_id=row_id,
                reviewer=reviewer.strip(),
                verdict=verdict,
                score=score,
                comment=comment.strip(),
                source=source,
                reasons=list(reasons),
                created_at=_now(),
            )
        except ValueError as exc:
            raise ExperimentError(f"Invalid review: {exc}") from exc
        with self._tx() as db:
            if not db.execute(
                "SELECT row_id FROM run_rows WHERE run_id = ? AND row_id = ?", (run.id, row_id)
            ):
                raise ExperimentError(f"Run '{run.id}' has no row '{row_id}'.")
            db.execute(
                "INSERT INTO reviews (run_id, row_id, reviewer, verdict, score, comment, source, "
                "reasons, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT (run_id, row_id, reviewer) DO UPDATE SET verdict = excluded.verdict, "
                "score = excluded.score, comment = excluded.comment, source = excluded.source, "
                "reasons = excluded.reasons, created_at = excluded.created_at",
                (
                    review.run_id,
                    review.row_id,
                    review.reviewer,
                    review.verdict,
                    review.score,
                    review.comment,
                    review.source,
                    json.dumps(review.reasons),
                    review.created_at,
                ),
            )
        return review

    def list_reviews(self, run_id: str | None = None) -> list[Review]:
        """Every review, or those of one run, oldest first."""
        query, params = "SELECT * FROM reviews", []
        if run_id is not None:
            query += " WHERE run_id = ?"
            params.append(self.require_run(run_id).id)
        with self._tx() as db:
            rows = db.execute(f"{query} ORDER BY created_at, run_id, row_id, reviewer", params)
        return [Review(**{**row, "reasons": json.loads(row["reasons"])}) for row in rows]

    def delete_review(self, run_id: str, row_id: str, *, reviewer: str = "") -> None:
        with self._tx() as db:
            db.execute(
                "DELETE FROM reviews WHERE run_id = ? AND row_id = ? AND reviewer = ?",
                (run_id, row_id, reviewer.strip()),
            )

    # -- judge profiles ------------------------------------------------------------------

    def save_profile(self, name: str, settings: Mapping[str, Any]) -> None:
        """Store judging choices under ``name``, replacing those it had."""
        name = name.strip()
        if not name:
            raise ExperimentError("Profile names must be non-empty.")
        with self._tx() as db:
            db.execute(
                "INSERT INTO judge_profiles (name, settings, created_at, updated_at) "
                "VALUES (?, ?, ?, ?) ON CONFLICT (name) DO UPDATE SET "
                "settings = excluded.settings, updated_at = excluded.updated_at",
                (name, json.dumps(dict(settings)), _now(), _now()),
            )

    def list_profiles(self) -> list[JudgeProfile]:
        """The stored profiles by name."""
        with self._tx() as db:
            rows = db.execute("SELECT * FROM judge_profiles ORDER BY name")
        return [JudgeProfile(**{**row, "settings": json.loads(row["settings"])}) for row in rows]

    def delete_profile(self, name: str) -> None:
        with self._tx() as db:
            db.execute("DELETE FROM judge_profiles WHERE name = ?", (name.strip(),))
