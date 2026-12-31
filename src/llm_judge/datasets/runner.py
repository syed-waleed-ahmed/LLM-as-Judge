"""Checkpointed, resumable, bounded-concurrency dataset evaluation.

Guarantees:

* **Bounded memory and concurrency.** At most ``2 * max_workers``
  evaluations are in flight; the rest wait their turn.
* **Durable progress.** Each finished row is appended to a JSONL checkpoint
  and flushed immediately, so a crash loses at most the rows in flight.
* **Graceful interruption.** Ctrl+C (or ``stop_event``) stops new
  submissions, lets in-flight rows finish, and keeps the checkpoint.
* **Safe resume.** Rows already in the checkpoint are skipped (failed rows are
  retried by default). Resume refuses to continue if a row's content changed
  since it was checkpointed, so results from two dataset versions are never
  silently mixed.
* **One run per checkpoint.** A second run that would write to it at the same
  time is refused, because it would judge the same rows again.
* **Failure isolation.** A failing row is recorded with its error; it never
  aborts the run.
* **Spent quotas stop the run.** When a call budget or the provider's daily quota
  is used up, the run stops with a ``stop_reason``. Refused rows are left for
  resume instead of being recorded as failures.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from collections.abc import Callable, Collection, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any

from pydantic import ValidationError

from ..calls import in_context
from ..criteria import DEFAULT_REFERENCE_CRITERIA
from ..csv_safety import write_csv
from ..file_lock import lock_file, unlock_file
from ..models import Criterion, JudgeResult, PointwiseResult
from ..prompts import PROMPT_VERSION
from ..providers.base import endpoint, judge_identity
from ..providers.quota import QuotaExceededError
from .io import DatasetError
from .records import (
    DatasetKind,
    PairwiseRecord,
    PointwiseRecord,
    Record,
    ReferenceRecord,
    record_fingerprint,
)
from .validation import ensure_single_kind

if TYPE_CHECKING:
    from ..judge import Judge

logger = logging.getLogger(__name__)

EvaluationResult = JudgeResult | PointwiseResult
CHECKPOINT_VERSION = 1


@dataclass
class RowOutcome:
    """The outcome of evaluating one record."""

    id: str
    kind: DatasetKind
    ok: bool
    record: Record
    result: EvaluationResult | None = None
    error: str | None = None
    #: True when the outcome was restored from a checkpoint instead of re-run.
    resumed: bool = False


@dataclass
class RunReport:
    """Everything a dataset run produced, in input order."""

    kind: DatasetKind
    outcomes: list[RowOutcome]
    total: int
    interrupted: bool = False
    duration_seconds: float = 0.0
    checkpoint: str | None = None
    criteria: list[str] = field(default_factory=list)
    #: Full criterion definitions (name, description, scale, weight) used for the run.
    criteria_details: list[dict[str, Any]] = field(default_factory=list)
    #: Why the run stopped early, when it did (e.g. an exhausted call budget).
    stop_reason: str | None = None
    #: Evaluator guidance given to the judge for every row, if any.
    instructions: str | None = None

    @property
    def succeeded(self) -> int:
        return sum(1 for o in self.outcomes if o.ok)

    @property
    def failed(self) -> int:
        return sum(1 for o in self.outcomes if not o.ok)

    @property
    def resumed(self) -> int:
        return sum(1 for o in self.outcomes if o.resumed)

    @property
    def complete(self) -> bool:
        """Every record has an outcome (successful or not)."""
        return len(self.outcomes) == self.total and not self.interrupted


@dataclass
class CheckpointEntry:
    """The stored outcome of one row."""

    fingerprint: str
    ok: bool
    result: dict[str, Any] | None
    error: str | None
    config: str | None = None

    def evaluation(self, kind: DatasetKind) -> EvaluationResult | None:
        """The stored result as an object again."""
        if self.result is None:
            return None
        model = JudgeResult if kind == "pairwise" else PointwiseResult
        return model.model_validate(self.result)


def _drop_torn_tail(path: Path) -> None:
    """End the file with a line break, so appended lines start on a fresh line.

    A crash can cut the last write anywhere. A line that is whole but for its line break is a
    judged row that the reader restores, so it stays. A line cut inside the row is removed.
    """
    if not path.exists() or path.stat().st_size == 0:
        return
    data = path.read_bytes()
    if data.endswith(b"\n"):
        return
    tail = data[data.rfind(b"\n") + 1 :]
    try:
        json.loads(tail)
    except (ValueError, RecursionError):  # not JSON, or not UTF-8: cut inside the row
        with path.open("rb+") as fh:
            fh.truncate(len(data) - len(tail))
        return
    with path.open("ab") as fh:
        fh.write(b"\n")


@contextmanager
def _exclusive(path: Path | None) -> Iterator[None]:
    """Keep other runs off a checkpoint. They would judge its rows a second time."""
    if path is None:
        yield
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as file:
        if not lock_file(file):
            raise DatasetError(
                f"Another run is judging these rows and writes to checkpoint {path}. Wait until "
                "it has ended."
            )
        try:
            yield
        finally:
            unlock_file(file)


def clear_checkpoint(path: Path) -> None:
    """Forget the rows in a checkpoint, unless a run is writing to it."""
    if path.exists():
        with _exclusive(path):
            os.truncate(path, 0)


def delete_checkpoint(path: Path) -> None:
    """Remove a checkpoint, unless a run is writing to it."""
    if not path.exists():
        return
    with _exclusive(path):
        if os.name != "nt":
            path.unlink(missing_ok=True)
    if os.name == "nt":  # an open file can't be removed there, this lock's included
        path.unlink(missing_ok=True)


class _CheckpointWriter:
    """Thread-safe append-only JSONL writer."""

    def __init__(self, path: Path, config: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        _drop_torn_tail(path)
        self._config = config
        self._fh: IO[str] = path.open("a", encoding="utf-8")
        self._lock = threading.Lock()

    def write(self, outcome: RowOutcome) -> None:
        line = json.dumps(
            {
                "v": CHECKPOINT_VERSION,
                "id": outcome.id,
                "kind": outcome.kind,
                "config": self._config,
                "fingerprint": record_fingerprint(outcome.record),
                "ok": outcome.ok,
                "error": outcome.error,
                "result": outcome.result.model_dump(mode="json") if outcome.result else None,
            },
            ensure_ascii=False,
        )
        with self._lock:
            self._fh.write(line + "\n")
            self._fh.flush()

    def close(self) -> None:
        self._fh.close()


def read_checkpoint(path: Path, kind: DatasetKind) -> dict[str, CheckpointEntry]:
    """Load a checkpoint. Later lines for the same id win (retries append)."""
    return parse_checkpoint(path.read_bytes(), kind, path)


def parse_checkpoint(data: bytes, kind: DatasetKind, path: Path) -> dict[str, CheckpointEntry]:
    """The entries in the content of a checkpoint. ``path`` is for its name in messages."""
    entries: dict[str, CheckpointEntry] = {}
    # Bytes, because a crash can cut the last line inside a character. Not splitlines() on
    # text: it also breaks at separators such as U+2028, which a judge's explanation may
    # contain and JSON does not escape.
    lines = data.rstrip(b"\n").split(b"\n")
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except (ValueError, RecursionError):  # not JSON, or not UTF-8
            if number == len(lines):  # a write cut short by a crash; that row reruns
                logger.warning("Ignoring incomplete last line of checkpoint %s", path)
                continue
            raise DatasetError(f"Checkpoint {path} is corrupt at line {number}.") from None
        if not _is_a_row(row):  # JSON, but nothing a run wrote: perhaps another file
            raise DatasetError(f"Checkpoint {path} is corrupt at line {number}.")
        if row.get("kind") != kind:
            raise DatasetError(f"Checkpoint {path} is for a {row.get('kind')} dataset, not {kind}.")
        entries[str(row["id"])] = CheckpointEntry(
            fingerprint=row["fingerprint"],
            ok=bool(row["ok"]),
            result=row.get("result"),
            error=row.get("error"),
            config=row.get("config"),
        )
    return entries


def _is_a_row(row: object) -> bool:
    """True for a line with what every run writes: a judged row has its result, as an object."""
    if not isinstance(row, dict) or not {"id", "fingerprint", "ok"} <= row.keys():
        return False
    result = row.get("result")
    return isinstance(result, dict) or (result is None and not row["ok"])


class DatasetRunner:
    """Evaluate a list of records of one kind with a shared :class:`Judge`."""

    def __init__(
        self,
        judge: Judge,
        criteria: Sequence[Criterion | str] | None = None,
        *,
        max_workers: int | None = None,
        checkpoint: str | Path | None = None,
        resume: bool = False,
        retry_failed: bool = True,
        progress: Callable[[int, int], None] | None = None,
        stop_event: threading.Event | None = None,
        instructions: str | None = None,
    ) -> None:
        self.judge = judge
        self.criteria = list(criteria) if criteria else None
        # Judge-like objects without validate_instructions work as long as none are given.
        self.instructions = (
            judge.validate_instructions(instructions, []) if instructions is not None else None
        )
        self.max_workers = max_workers or judge.settings.batch_max_workers
        self.checkpoint = Path(checkpoint) if checkpoint else None
        self.resume = resume
        self.retry_failed = retry_failed
        self.progress = progress
        self.stop_event = stop_event or threading.Event()
        self._stop_reason: str | None = None
        #: The run stopped itself: a spent budget, an ending program or Ctrl+C.
        self._stopped_itself = False
        self._resolved: list[Criterion] = []

    def _criteria_for(self, kind: DatasetKind) -> list[Criterion | str]:
        if self.criteria:
            return self.criteria
        return list(DEFAULT_REFERENCE_CRITERIA) if kind == "reference" else ["Helpfulness"]

    def _config_key(self, criteria: list[Criterion], *, with_server: bool = True) -> str:
        """Fingerprint of everything that changes how rows are judged.

        Checkpoints from before 2.7 don't say which server judged, so theirs lacks it.
        """
        settings = self.judge.settings
        payload: dict[str, Any] = {
            **judge_identity(self.judge.provider),
            "criteria": [c.model_dump() for c in criteria],
            "mitigate_position_bias": settings.mitigate_position_bias,
            "tie_margin": settings.tie_margin,
            "prompt_version": PROMPT_VERSION,
            "instructions": self.instructions,
        }
        if with_server and (server := endpoint(self.judge.provider)):
            payload["server"] = server  # two servers may call different models the same
        if settings.temperature:
            # Left out at the default of 0, so that existing checkpoints stay valid.
            payload["temperature"] = settings.temperature
        if settings.max_input_chars != type(settings).model_fields["max_input_chars"].default:
            payload["max_input_chars"] = settings.max_input_chars
        if settings.seed is not None:
            payload["seed"] = settings.seed
        if settings.reasoning_effort:
            payload["reasoning_effort"] = settings.reasoning_effort
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]

    def fingerprint(self, records: Sequence[Record]) -> str:
        """Names these rows judged in this way, for example to name a checkpoint after them.

        A checkpoint with this name can always be resumed: other rows, or another judge, get
        another name. People's labels don't count, because the judge never sees them.
        """
        criteria = self.judge.resolve_criteria(self._criteria_for(ensure_single_kind(records)))
        digest = hashlib.sha256(self._config_key(criteria).encode())
        for record in records:
            digest.update(json.dumps([record.id, record_fingerprint(record)]).encode())
        return digest.hexdigest()[:24]

    def _evaluate(self, record: Record, kind: DatasetKind) -> RowOutcome | None:
        """Judge one record, or return None when the run stopped before it."""
        if self.stop_event.is_set():  # it waited for a free worker meanwhile
            return None
        criteria = self._resolved
        guidance: dict[str, Any] = {"instructions": self.instructions} if self.instructions else {}
        try:
            result: EvaluationResult
            if isinstance(record, PairwiseRecord):
                result = self.judge.evaluate(
                    task_description=record.task_description,
                    output_a=record.output_a,
                    output_b=record.output_b,
                    criteria=criteria,
                    candidate_a_model=record.model_a,
                    candidate_b_model=record.model_b,
                    **guidance,
                )
            elif isinstance(record, ReferenceRecord):
                result = self.judge.evaluate_reference(
                    record.task_description,
                    record.output,
                    record.reference,
                    criteria,
                    candidate_model=record.model,
                    **guidance,
                )
            else:
                assert isinstance(record, PointwiseRecord)
                result = self.judge.evaluate_pointwise(
                    record.task_description,
                    record.output,
                    criteria,
                    candidate_model=record.model,
                    **guidance,
                )
        except QuotaExceededError as exc:
            # A spent budget will fail every remaining row too: stop instead.
            self._stop_reason = str(exc)
            self._stop_itself()
            return None
        except Exception as exc:  # isolate per-row failures so one bad row never aborts the run
            logger.error("Failed to evaluate record %s: %s", record.id, exc)
            return RowOutcome(record.id, kind, ok=False, record=record, error=str(exc))
        return RowOutcome(record.id, kind, ok=True, record=record, result=result)

    def _stop_itself(self) -> None:
        """Stop the run from inside. The next run of this runner starts afresh."""
        self._stopped_itself = True
        self.stop_event.set()

    def _read_own_checkpoint(
        self, kind: DatasetKind, configs: Collection[str]
    ) -> dict[str, CheckpointEntry]:
        """The rows of an earlier run, after checking that this run may continue it."""
        if not self.checkpoint:
            return {}
        entries = read_checkpoint(self.checkpoint, kind)
        if any(e.config is not None and e.config not in configs for e in entries.values()):
            raise DatasetError(
                f"Checkpoint {self.checkpoint} was written with a different judge "
                "configuration (provider, server, model, criteria, instructions, temperature, "
                "seed, reasoning effort, input limit or bias settings). "
                "Resume with the original settings, or delete the checkpoint to start over."
            )
        return entries

    def _restore_outcomes(
        self, records: Sequence[Record], kind: DatasetKind, configs: Collection[str]
    ) -> dict[str, RowOutcome]:
        """The checkpointed outcomes that don't have to be evaluated again."""
        entries = self._read_own_checkpoint(kind, configs)
        outcomes: dict[str, RowOutcome] = {}
        for record in records:
            entry = entries.get(record.id)
            if entry is None:
                continue
            if entry.fingerprint != record_fingerprint(record):
                raise DatasetError(
                    f"Record '{record.id}' changed since it was checkpointed. Delete the "
                    "checkpoint to re-run the new dataset version."
                )
            if not entry.ok and self.retry_failed:
                continue
            try:
                result = entry.evaluation(kind)
            except ValidationError as exc:
                raise DatasetError(
                    f"Checkpoint {self.checkpoint} holds a result for record '{record.id}' that "
                    "this version can't read. Delete the checkpoint to start over."
                ) from exc
            outcomes[record.id] = RowOutcome(
                record.id, kind, entry.ok, record, result=result, error=entry.error, resumed=True
            )
        return outcomes

    def run(self, records: Sequence[Record]) -> RunReport:
        """Evaluate ``records`` and return outcomes in input order."""
        kind = ensure_single_kind(records)
        ids = [r.id for r in records]
        if len(set(ids)) != len(ids):
            raise DatasetError("Record ids must be unique to run (and resume) a dataset.")

        self._resolved = self.judge.resolve_criteria(self._criteria_for(kind))
        config = self._config_key(self._resolved)
        older = self._config_key(self._resolved, with_server=False)
        if self.checkpoint and self.checkpoint.exists() and not self.resume:
            raise DatasetError(
                f"Checkpoint {self.checkpoint} already exists. Resume it (--resume) "
                "or delete it to start over."
            )
        if self._stopped_itself:  # the run before; a stop that the caller asked for stays
            self.stop_event.clear()
        self._stopped_itself, self._stop_reason = False, None
        total = len(records)
        with _exclusive(self.checkpoint):
            outcomes = self._restore_outcomes(records, kind, {config, older})
            pending = [r for r in records if r.id not in outcomes]
            started = time.perf_counter()
            self._report_progress(len(outcomes), total)
            self._execute(pending, kind, outcomes, total, config)

        return RunReport(
            kind=kind,
            outcomes=[outcomes[i] for i in ids if i in outcomes],
            total=total,
            # Told to stop while its last rows were judged, a run still has them all.
            interrupted=len(outcomes) < total,
            duration_seconds=round(time.perf_counter() - started, 3),
            checkpoint=str(self.checkpoint) if self.checkpoint else None,
            criteria=[c.name for c in self._resolved],
            criteria_details=[c.model_dump() for c in self._resolved],
            instructions=self.instructions,
            stop_reason=self._stop_reason,
        )

    def _report_progress(self, done: int, total: int) -> None:
        if self.progress:
            self.progress(done, total)

    def _execute(
        self,
        pending: list[Record],
        kind: DatasetKind,
        outcomes: dict[str, RowOutcome],
        total: int,
        config: str,
    ) -> None:
        """Run ``pending`` with a bounded window, until it is done or told to stop."""
        writer = _CheckpointWriter(self.checkpoint, config) if self.checkpoint else None
        window = self.max_workers * 2
        queue = iter(pending)
        inflight: dict[Future[RowOutcome | None], Record] = {}
        pool = ThreadPoolExecutor(max_workers=self.max_workers, thread_name_prefix="llm-judge-ds")

        def collect(done: set[Future[RowOutcome | None]]) -> None:
            for future in done:
                inflight.pop(future)
                outcome = future.result()
                if outcome is None:
                    continue
                outcomes[outcome.id] = outcome
                if writer:
                    writer.write(outcome)
                self._report_progress(len(outcomes), total)

        try:
            while True:
                while len(inflight) < window and not self.stop_event.is_set():
                    record = next(queue, None)
                    if record is None:
                        break
                    try:
                        inflight[pool.submit(in_context(self._evaluate), record, kind)] = record
                    except RuntimeError:  # the program is ending; keep what is judged
                        self._stop_itself()
                if not inflight:
                    break
                done, _ = wait(inflight, return_when=FIRST_COMPLETED)
                collect(done)
        except KeyboardInterrupt:
            self._stop_itself()
            logger.warning("Interrupted; finishing %d in-flight row(s)...", len(inflight))
            if inflight:
                done, _ = wait(inflight)
                collect(done)
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
            if writer:
                writer.close()


# --- result files -------------------------------------------------------------------------


#: The columns of a graded row, and of an export of several runs, that are no criteria.
_GRADED_COLUMNS = frozenset(
    "id model ok overall_score feedback warnings error token_f1 semantic_similarity exact_match "
    "missing_information unsupported_claims human_score result run run_id".split()
)


def criterion_column(name: str) -> str:
    """The column of a graded row that holds the scores of the criterion ``name``.

    Its name, unless the row has a column of that name: the scores of a criterion called
    "id" or "error" would be written over the row's id or its error.
    """
    return f"{name} (score)" if name.strip().lower() in _GRADED_COLUMNS else name


def flat_row(outcome: RowOutcome) -> dict[str, object]:
    """One CSV-friendly row per outcome. Pairwise columns match :mod:`llm_judge.batch`."""
    if isinstance(outcome.record, PairwiseRecord):
        return _flat_pairwise_row(outcome, outcome.record)
    return _flat_graded_row(outcome, outcome.record)


def _flat_pairwise_row(outcome: RowOutcome, record: PairwiseRecord) -> dict[str, object]:
    result = outcome.result if isinstance(outcome.result, JudgeResult) else None
    row: dict[str, object] = {
        "id": outcome.id,
        "model_a": record.model_a or "",
        "model_b": record.model_b or "",
        "ok": outcome.ok,
        "overall_winner": result.overall_winner.value if result else "",
        "overall_comment": result.overall_comment if result else "",
        "overall_score_a": result.overall_score_a if result else "",
        "overall_score_b": result.overall_score_b if result else "",
        "warnings": ";".join(w.code for w in result.warnings) if result else "",
        "error": outcome.error or "",
    }
    for score in result.criteria if result else []:
        row[f"{score.criterion} (A)"] = score.output_a_score
        row[f"{score.criterion} (B)"] = score.output_b_score
    if record.human_winner:
        row["human_winner"] = record.human_winner
    return row


def _flat_graded_row(outcome: RowOutcome, record: PointwiseRecord) -> dict[str, object]:
    result = outcome.result if isinstance(outcome.result, PointwiseResult) else None
    row: dict[str, object] = {
        "id": outcome.id,
        "model": record.model or "",
        "ok": outcome.ok,
        "overall_score": result.overall_score if result else "",
        "feedback": result.feedback if result else "",
        "warnings": ";".join(w.code for w in result.warnings) if result else "",
        "error": outcome.error or "",
    }
    for score in result.criteria if result else []:
        row[criterion_column(score.criterion)] = score.score
    if isinstance(record, ReferenceRecord):
        metrics = result.reference_metrics if result else None
        similarity = metrics.semantic_similarity if metrics else None
        row["token_f1"] = metrics.token_f1 if metrics else ""
        row["semantic_similarity"] = "" if similarity is None else similarity
        row["exact_match"] = metrics.exact_match if metrics else ""
        row["missing_information"] = " | ".join(result.missing_information) if result else ""
        row["unsupported_claims"] = " | ".join(result.unsupported_claims) if result else ""
    if record.human_score:
        row["human_score"] = record.human_score
    return row


def json_row(outcome: RowOutcome) -> dict[str, object]:
    """Lossless JSON form: the flat summary plus the full validated result."""
    row = flat_row(outcome)
    row["result"] = outcome.result.model_dump(mode="json") if outcome.result else None
    return row


def write_outcomes(outcomes: Sequence[RowOutcome], path: str | Path) -> None:
    """Write outcomes to ``.csv``, ``.jsonl`` or ``.json`` based on the extension."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        write_csv(path, [flat_row(o) for o in outcomes])
    elif suffix in (".jsonl", ".ndjson"):
        with path.open("w", encoding="utf-8") as fh:
            for outcome in outcomes:
                fh.write(json.dumps(json_row(outcome), ensure_ascii=False) + "\n")
    elif suffix == ".json":
        path.write_text(
            json.dumps([json_row(o) for o in outcomes], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    else:
        raise DatasetError(f"Unsupported output format '{suffix}'. Use .csv, .jsonl or .json.")
