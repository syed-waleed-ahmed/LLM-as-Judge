"""Which rows a person should review, and what the reviews say about the judge.

There are two reasons to review a row, and they must not be mixed up:

* **To find the judge's mistakes**, look at the rows it was least sure of: :func:`doubtful_rows`.
* **To measure the judge**, look at rows picked by chance: :func:`random_order`. The doubtful
  rows are where it errs most, so an agreement computed from them would be far too low, and one
  computed from the others too high.

:func:`with_review_labels` keeps the two apart. Each run has one random order of its rows, so the
first rows of that order are a random sample however many of them were reviewed, and however the
reviewer came to a row. A doubtful row that was reviewed earlier counts once the sample has
reached it, not before.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass

from .flags import CLOSE_CALL, row_flags, run_tie_margin
from .store import Review, RunInfo, StoredRow

#: Reasons to doubt a verdict, the strongest first. Any other warning comes after them.
_PRIORITY = ("position_inconsistent", "panel_split", CLOSE_CALL)


def doubtful_rows(run: RunInfo, rows: Sequence[StoredRow]) -> list[tuple[StoredRow, list[str]]]:
    """The rows with a reason to doubt the verdict, and the reasons, the most doubtful first."""
    tie_margin = run_tie_margin(run)
    found = [(row, flags) for row in rows if (flags := row_flags(row, tie_margin=tie_margin))]

    def rank(item: tuple[StoredRow, list[str]]) -> tuple[int, int]:
        ranks = [_PRIORITY.index(f) if f in _PRIORITY else len(_PRIORITY) for f in item[1]]
        return min(ranks), -len(ranks)

    return sorted(found, key=rank)


def random_order(run: RunInfo, rows: Sequence[StoredRow]) -> list[StoredRow]:
    """The judged rows in a random order that is always the same for this run."""

    def place(row: StoredRow) -> bytes:
        return hashlib.sha256(f"{run.id}\0{row.row_id}".encode()).digest()

    return sorted((row for row in rows if row.ok), key=place)


@dataclass(frozen=True)
class ReviewedRows:
    """The rows of a run with people's reviews as their labels (see :func:`with_review_labels`)."""

    #: All rows. Those of the random sample carry the reviews in place of the dataset's labels.
    rows: list[StoredRow]
    #: How far the random sample goes, and how many of its rows have no review that counts.
    sample: int
    left_out: int
    #: Reviewed rows that are not in the sample, such as doubtful rows behind its end.
    outside: int = 0

    @property
    def reviewed(self) -> int:
        return self.sample - self.left_out


def with_review_labels(
    run: RunInfo, rows: Sequence[StoredRow], reviews: Sequence[Review]
) -> ReviewedRows:
    """Give the random sample of a run its reviews as human labels.

    The result is for :func:`~llm_judge.human_agreement.agreement_with_labels` and
    :func:`~llm_judge.calibration.measure_score_agreement`. Labels from the dataset are taken off,
    because they are other people's answers, and so are reviews by somebody who had seen the
    judge's answer.

    The sample ends before the first row that still has to be reviewed. Doubtful rows are often
    reviewed earlier, so ending it with the last row picked at random would leave out the ones
    behind that row, and the judge would look better than it is.
    """
    answers: dict[str, list[str]] = {}
    for review in reviews:
        if review.source == "seen":
            continue
        answer = review.verdict if review.score is None else f"{review.score:.6g}"
        answers.setdefault(review.row_id, []).append(str(answer))
    reviewed = {review.row_id for review in reviews}
    picked = {review.row_id for review in reviews if review.source == "random"}
    order = [row.row_id for row in random_order(run, rows)]
    end = max((i for i, row_id in enumerate(order, 1) if row_id in picked), default=0)
    if picked or reviewed.issuperset(order):
        while end < len(order) and order[end] in reviewed:
            end += 1
    sample = order[:end]
    labels = {row_id: "|".join(answers[row_id]) for row_id in sample if row_id in answers}
    column = "human_winner" if run.kind == "pairwise" else "human_score"
    return ReviewedRows(
        rows=[
            row.model_copy(update={"flat": {**row.flat, column: labels.get(row.row_id, "")}})
            for row in rows
        ],
        sample=len(sample),
        left_out=len(sample) - len(labels),
        outside=len(reviewed.difference(sample)),
    )
