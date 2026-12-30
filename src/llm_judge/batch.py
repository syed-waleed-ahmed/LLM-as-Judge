"""Concurrent batch evaluation for large datasets.

Reads many task/output-A/output-B rows from CSV or JSONL, evaluates them in
parallel with a bounded thread pool, and writes the results back out. Failures
are captured per row, so a single bad row never aborts the whole run. That
matters when grading thousands of items.
"""

from __future__ import annotations

import csv
import json
import logging
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .calls import in_context
from .csv_safety import write_csv
from .judge import Judge
from .models import Criterion

logger = logging.getLogger(__name__)

_REQUIRED_FIELDS = ("task_description", "output_a", "output_b")


@dataclass
class BatchRecord:
    """One input row to be judged."""

    id: str
    task_description: str
    output_a: str
    output_b: str
    #: Optional names of the models that produced each output.
    model_a: str | None = None
    model_b: str | None = None


@dataclass
class BatchRowResult:
    """The outcome of judging a single :class:`BatchRecord`."""

    id: str
    ok: bool
    overall_winner: str | None = None
    overall_comment: str | None = None
    overall_score_a: float | None = None
    overall_score_b: float | None = None
    scores: dict[str, dict[str, float]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    error: str | None = None

    def to_flat_dict(self) -> dict[str, object]:
        """Flatten into a single CSV-friendly row."""
        row: dict[str, object] = {
            "id": self.id,
            "ok": self.ok,
            "overall_winner": self.overall_winner or "",
            "overall_comment": self.overall_comment or "",
            "overall_score_a": "" if self.overall_score_a is None else self.overall_score_a,
            "overall_score_b": "" if self.overall_score_b is None else self.overall_score_b,
            "warnings": ";".join(self.warnings),
            "error": self.error or "",
        }
        for criterion, pair in self.scores.items():
            row[f"{criterion} (A)"] = pair.get("A", "")
            row[f"{criterion} (B)"] = pair.get("B", "")
        return row


def read_records(path: str | Path) -> list[BatchRecord]:
    """Read :class:`BatchRecord`s from a ``.csv`` or ``.jsonl`` file.

    Optional ``model_a`` and ``model_b`` columns name the models that produced
    each output. A row without an ``id`` gets its 0-based row number.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        rows = _read_csv(path)
    elif suffix in (".jsonl", ".ndjson"):
        rows = _read_jsonl(path)
    else:
        raise ValueError(f"Unsupported input format '{suffix}'. Use .csv or .jsonl.")

    given = {_optional_str(row.get("id")) for row in rows}
    records: list[BatchRecord] = []
    for i, row in enumerate(rows):
        missing = [f for f in _REQUIRED_FIELDS if _optional_str(row.get(f)) is None]
        if missing:
            raise ValueError(f"Row {i} is missing required field(s): {missing}")
        row_id = _optional_str(row.get("id"))  # 0 is an id; only a blank one is none
        if row_id is None and str(i) in given:
            raise ValueError(
                f"Row {i} has no id, and its row number is the id of another row. "
                "Give every row an id."
            )
        records.append(
            BatchRecord(
                id=row_id or str(i),
                task_description=str(row["task_description"]),
                output_a=str(row["output_a"]),
                output_b=str(row["output_b"]),
                model_a=_optional_str(row.get("model_a")),
                model_b=_optional_str(row.get("model_b")),
            )
        )
    return records


def _optional_str(value: object) -> str | None:
    text = str(value).strip() if value is not None else ""
    return text or None


def _read_csv(path: Path) -> list[dict[str, object]]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return [dict(row) for row in csv.DictReader(fh)]


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8-sig") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class BatchEvaluator:
    """Evaluate many records concurrently against a shared :class:`Judge`.

    With position-bias mitigation and parallel bias runs both enabled, each
    worker issues two requests at once, so peak concurrency is
    ``2 * max_workers``. Size ``max_workers`` to your provider's rate limit.
    """

    def __init__(self, judge: Judge, max_workers: int | None = None) -> None:
        self.judge = judge
        self.max_workers = max_workers or judge.settings.batch_max_workers

    def run(
        self,
        records: Sequence[BatchRecord],
        criteria: Sequence[Criterion | str],
        *,
        progress: Callable[[int, int], None] | None = None,
    ) -> list[BatchRowResult]:
        """Judge every record, preserving input order in the returned list.

        ``progress`` (if given) is called as ``progress(done, total)`` after each
        record completes, for use with a progress bar.

        Ctrl+C, or an error raised by ``progress``, ends the run after the records
        that are being judged: those that still wait are not judged, and the error
        goes on to the caller. :class:`~llm_judge.datasets.DatasetRunner` keeps what
        was judged until then, in a checkpoint that a later run goes on from.
        """
        total = len(records)
        results: list[BatchRowResult | None] = [None] * total
        done = 0

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            future_to_index = {
                pool.submit(in_context(self._evaluate_one), record, criteria): idx
                for idx, record in enumerate(records)
            }
            try:
                for future in as_completed(future_to_index):
                    idx = future_to_index[future]
                    results[idx] = future.result()
                    done += 1
                    if progress:
                        progress(done, total)
            except BaseException:
                # Else the pool judges every record that waits before it lets the error out.
                for future in future_to_index:
                    future.cancel()
                raise

        return [r for r in results if r is not None]

    def _evaluate_one(
        self, record: BatchRecord, criteria: Sequence[Criterion | str]
    ) -> BatchRowResult:
        try:
            result = self.judge.evaluate(
                task_description=record.task_description,
                output_a=record.output_a,
                output_b=record.output_b,
                criteria=criteria,
                candidate_a_model=record.model_a,
                candidate_b_model=record.model_b,
            )
        except Exception as exc:  # isolate per-row failures so one bad row never aborts the batch
            logger.error("Failed to judge record %s: %s", record.id, exc)
            return BatchRowResult(id=record.id, ok=False, error=str(exc))

        scores = {
            c.criterion: {"A": c.output_a_score, "B": c.output_b_score} for c in result.criteria
        }
        return BatchRowResult(
            id=record.id,
            ok=True,
            overall_winner=result.overall_winner.value,
            overall_comment=result.overall_comment,
            overall_score_a=result.overall_score_a,
            overall_score_b=result.overall_score_b,
            scores=scores,
            warnings=[w.code for w in result.warnings],
        )


def write_results(results: Iterable[BatchRowResult], path: str | Path) -> None:
    """Write results to ``.csv`` or ``.jsonl`` based on the file extension."""
    path = Path(path)
    results = list(results)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()

    if suffix == ".csv":
        write_csv(path, [r.to_flat_dict() for r in results])
    elif suffix in (".jsonl", ".ndjson"):
        with path.open("w", encoding="utf-8") as fh:
            for r in results:
                fh.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")
    else:
        raise ValueError(f"Unsupported output format '{suffix}'. Use .csv or .jsonl.")
