"""How a recorded run went: which rows to look at, what failed, and how long the judge took.

A run's summary holds the scores. This reads the stored rows for the rest, so it works for
runs that an older version recorded, too.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence

from pydantic import BaseModel, Field

from ..calibration import ScoreLabelAgreement, agreement_with_scores
from ..human_agreement import LabelAgreement, agreement_with_labels
from ..providers.fallback import fallback_judges
from .flags import row_flags, run_tie_margin
from .store import RunInfo, StoredRow

#: What differs between two failures with the same cause: numbers, ids and quoted text. An
#: HTTP status is the cause itself.
_DETAILS = re.compile(r"'[^']*'|\"[^\"]*\"|(?<!HTTP )\b[\w-]*\d[\w.-]*")


class RunHealth(BaseModel):
    """What the rows of a run say about it, besides the scores."""

    #: Why each doubtful row deserves a look, by row id (see :func:`row_flags`).
    flags: dict[str, list[str]] = Field(default_factory=dict)
    #: Failed rows by cause, the most common first. One of its messages names each cause.
    failures: dict[str, int] = Field(default_factory=dict)
    #: Rows answered from the cache, without a judge call.
    cached_rows: int = 0
    #: Rows that a fallback judged, alone or together with the configured judge.
    fallback_rows: int = 0
    #: Seconds per verdict, retries and waiting included, over the rows not from the cache.
    #: ``latency_p95`` is the slowest row when there are fewer than 20.
    latency_median: float | None = None
    latency_p95: float | None = None
    #: How often the verdicts match the ``human_winner`` labels of a pairwise dataset.
    labels: LabelAgreement | None = None
    #: How close the grades are to the ``human_score`` labels of a graded dataset.
    scores: ScoreLabelAgreement | None = None


def run_health(run: RunInfo, rows: Sequence[StoredRow]) -> RunHealth:
    """Read the stored rows of ``run``."""
    tie_margin = run_tie_margin(run)
    flags = {row.row_id: row_flags(row, tie_margin=tie_margin) for row in rows}
    judged = [row.result for row in rows if row.ok and row.result]
    metadata = [result.get("metadata") or {} for result in judged]
    seconds = sorted(
        float(meta["latency_seconds"])
        for meta in metadata
        if not meta.get("cache_hit") and isinstance(meta.get("latency_seconds"), int | float)
    )
    return RunHealth(
        flags={row_id: codes for row_id, codes in flags.items() if codes},
        failures=_causes([row.error or "No reason was recorded." for row in rows if not row.ok]),
        cached_rows=sum(bool(meta.get("cache_hit")) for meta in metadata),
        fallback_rows=sum(bool(fallback_judges(result)) for result in judged),
        latency_median=_percentile(seconds, 0.5),
        latency_p95=_percentile(seconds, 0.95),
        labels=agreement_with_labels(rows),
        scores=agreement_with_scores(rows),
    )


def failure_cause(error: str) -> str:
    """What ``error`` shares with the other failures of its cause: the text without details.

    For adding up the ``failures`` of several runs. Each run names a cause by a message of its
    own, and two such messages differ in a waiting time or an id.
    """
    return _DETAILS.sub("#", error)


def _causes(errors: Sequence[str]) -> dict[str, int]:
    counts = Counter(failure_cause(error) for error in errors)
    examples = {failure_cause(error): error for error in reversed(errors)}
    return {examples[cause]: count for cause, count in counts.most_common()}


def _percentile(ordered: Sequence[float], share: float) -> float | None:
    """The smallest value that at least ``share`` of the values don't exceed."""
    return ordered[max(0, math.ceil(share * len(ordered)) - 1)] if ordered else None
