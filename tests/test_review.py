"""Which rows a person reviews, and what the reviews may say about the judge."""

from __future__ import annotations

from statistics import fmean

from llm_judge.calibration import measure_score_agreement
from llm_judge.experiments import (
    Review,
    RunInfo,
    StoredRow,
    doubtful_rows,
    random_order,
    with_review_labels,
)
from llm_judge.human_agreement import agreement_with_labels


def _run(run_id: str = "r1", kind: str = "pairwise") -> RunInfo:
    return RunInfo(
        id=run_id,
        experiment=None,
        name="run",
        kind=kind,
        status="completed",
        dataset_source="",
        dataset_fingerprint=None,
        judge_provider="groq",
        judge_model="m",
        prompt_version="2.1",
        criteria=["Clarity"],
        config={},
        summary={},
        total=0,
        succeeded=0,
        failed=0,
        duration_seconds=0,
        notes="",
        created_at="2026-01-01T00:00:00+00:00",
    )


def _row(row_id: str, *codes: str, a: float = 0.9, b: float = 0.1, **fields) -> StoredRow:
    values = {
        "row_id": row_id,
        "ok": True,
        "error": None,
        "task_hash": "t",
        "content_fingerprint": row_id,
        "models": {},
        "overall_winner": "A",
        "overall_score": None,
        "overall_score_a": a,
        "overall_score_b": b,
        "flat": {"human_winner": "B"},
        "result": {
            "warnings": [{"code": code} for code in codes],
            "criteria": [],
            "metadata": {"judge": {"provider": "groq", "model": "m"}},
        },
    }
    return StoredRow(**{**values, **fields})


def _review(row_id: str, verdict: str = "A", source: str = "random", who: str = "") -> Review:
    return Review(run_id="r1", row_id=row_id, reviewer=who, verdict=verdict, source=source)


def test_the_most_doubtful_rows_come_first():
    rows = [
        _row("sure"),
        _row("verbose", "verbosity_bias"),
        _row("close", a=0.5, b=0.45),
        _row("split", "panel_split"),
        _row("flipped", "position_inconsistent"),
        _row("both", "position_inconsistent", "verbosity_bias"),
        _row("failed", ok=False, error="down", result=None),
    ]
    found = doubtful_rows(_run(), rows)
    assert [row.row_id for row, _ in found] == ["both", "flipped", "split", "close", "verbose"]
    assert found[0][1] == ["position_inconsistent", "verbosity_bias"]


def test_each_run_has_one_random_order_of_its_judged_rows():
    rows = [_row(str(i)) for i in range(50)] + [_row("failed", ok=False)]
    order = [row.row_id for row in random_order(_run(), rows)]
    assert order == [row.row_id for row in random_order(_run(), rows[::-1])]
    assert sorted(order, key=int) == [str(i) for i in range(50)] != order
    assert order != [row.row_id for row in random_order(_run("r2"), rows)]


def test_reviews_of_doubtful_rows_never_measure_the_judge():
    rows = [_row(str(i)) for i in range(20)]
    reviews = [_review(row.row_id, "B", "flagged") for row in random_order(_run(), rows)[:5]]
    found = with_review_labels(_run(), rows, reviews)
    assert (found.sample, found.reviewed) == (0, 0)
    assert agreement_with_labels(found.rows) is None  # nor do the dataset's own labels


def test_the_sample_counts_every_review_up_to_its_last_row():
    rows = [_row(str(i)) for i in range(20)]
    order = [row.row_id for row in random_order(_run(), rows)]
    reviews = [
        _review(order[0], "A"),
        _review(order[1], "B", "flagged"),  # inside the sample, however it was reached
        # order[2] was skipped
        _review(order[3], "A"),
        _review(order[3], "B", who="Sam"),
        _review(order[5], "B", "flagged"),  # beyond it, because order[4] is next
    ]
    found = with_review_labels(_run(), rows, reviews)
    assert (found.sample, found.left_out, found.reviewed, found.outside) == (4, 1, 3, 1)
    agreement = agreement_with_labels(found.rows)
    assert (agreement.rows, agreement.votes) == (3, 4)
    assert agreement.agreement.value == 0.5


def test_a_row_of_the_sample_is_never_counted_as_outside_it():
    """A row answered by somebody who had seen the judge's answer is left out, not outside."""
    rows = [_row(str(i)) for i in range(20)]
    order = [row.row_id for row in random_order(_run(), rows)]
    reviews = [
        _review(order[0], "A", "seen"),
        _review(order[1], "A"),
        _review(order[7], "B", "flagged"),
    ]
    found = with_review_labels(_run(), rows, reviews)
    assert (found.sample, found.left_out, found.outside) == (2, 1, 1)


def test_reviewing_the_doubtful_rows_first_does_not_skew_the_agreement():
    """The judge errs on every doubtful row and on no other: its true agreement is 70%."""
    estimates, naive = [], []
    for trial in range(300):
        run = _run(f"run{trial}")
        rows = [_row(str(i), *(["position_inconsistent"] if i < 30 else [])) for i in range(100)]
        doubtful = {row.row_id for row, _ in doubtful_rows(run, rows)}
        assert len(doubtful) == 30

        def answer(row_id: str, source: str, wrong: set[str] = doubtful) -> Review:
            return _review(row_id, "B" if row_id in wrong else "A", source)

        # Fifteen doubtful rows are reviewed first, then twenty rows of the sample.
        early = sorted(doubtful, key=int)[:15]
        reviews = [answer(row_id, "flagged") for row_id in early]
        todo = [r.row_id for r in random_order(run, rows) if r.row_id not in early]
        reviews += [answer(row_id, "random") for row_id in todo[:20]]
        found = with_review_labels(run, rows, reviews)
        estimates.append(agreement_with_labels(found.rows).agreement.value)
        naive.append(fmean(review.verdict == "A" for review in reviews))
    assert abs(fmean(estimates) - 0.7) < 0.02
    assert fmean(naive) < 0.55


def test_reviews_of_grades_correct_the_pass_rate_of_the_other_rows():
    run = _run(kind="pointwise")
    rows = [
        _row(str(i), overall_winner=None, overall_score=score, flat={})
        for i, score in enumerate([0.9, 0.1] * 60)
    ]
    reviews = [
        Review(run_id="r1", row_id=row.row_id, score=row.overall_score, source="random")
        for row in random_order(run, rows)[:60]
    ]
    found = with_review_labels(run, rows, reviews)
    report = measure_score_agreement(found.rows, pass_threshold=0.5)
    assert (report.items, report.unlabelled) == (60, 60)
    assert report.pass_rate.corrected_rate is not None


def test_doubtful_rows_behind_the_last_random_pick_count_too():
    """The random queue skips them, because they are reviewed already."""
    rows = [_row(str(i)) for i in range(6)]
    order = [row.row_id for row in random_order(_run(), rows)]
    early = [_review(order[3], "B", "flagged"), _review(order[5], "B", "flagged")]
    picked = [_review(row_id, "A") for row_id in (order[0], order[1], order[2])]
    found = with_review_labels(_run(), rows, early + picked)
    assert (found.sample, found.reviewed) == (4, 4)  # order[4] is next, so order[5] can wait
    assert agreement_with_labels(found.rows).agreement.value == 0.75
    whole = with_review_labels(_run(), rows, [*early, *picked, _review(order[4], "A")])
    assert (whole.sample, whole.reviewed) == (6, 6)


def test_every_row_reviewed_is_the_whole_run_however_they_were_picked():
    rows = [_row(str(i)) for i in range(4)]
    reviews = [_review(row.row_id, "A", "flagged") for row in rows]
    assert with_review_labels(_run(), rows, reviews).reviewed == 4
    assert with_review_labels(_run(), rows, reviews[1:]).reviewed == 0


def test_an_answer_given_after_seeing_the_judges_is_left_out():
    rows = [_row(str(i)) for i in range(3)]
    order = [row.row_id for row in random_order(_run(), rows)]
    reviews = [_review(order[0], "B"), _review(order[1], "A", "seen"), _review(order[2], "A")]
    found = with_review_labels(_run(), rows, reviews)
    assert (found.sample, found.left_out) == (3, 1)
    assert agreement_with_labels(found.rows).agreement.value == 0.5
