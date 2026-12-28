"""What a run's stored rows say about how it went (src/llm_judge/experiments/health.py)."""

from __future__ import annotations

import pytest

from llm_judge import Judge
from llm_judge.calibration import agreement_with_scores, measure_score_agreement
from llm_judge.config import Settings
from llm_judge.datasets import DatasetRunner, PairwiseRecord, PointwiseRecord
from llm_judge.experiments import ExperimentStore, StoredRow, record_dataset_run, run_health
from llm_judge.human_agreement import agreement_with_labels, measure_human_agreement

from .conftest import (
    FnProvider,
    make_entry,
    make_payload,
    make_pointwise_payload,
    pairwise_records,
)


@pytest.fixture
def store():
    with ExperimentStore(":memory:") as opened:
        yield opened


def _run(store, records, fn):
    judge = Judge(FnProvider(fn), settings=Settings(provider="mock"))
    report = DatasetRunner(judge, ["Clarity"]).run(records)
    return record_dataset_run(store, report, judge), report


def _row(row_id="r", *, error=None, **metadata) -> StoredRow:
    return StoredRow(
        row_id=row_id,
        ok=error is None,
        error=error,
        task_hash="t",
        content_fingerprint="f",
        models={},
        overall_winner=None if error else "A",
        overall_score=None,
        overall_score_a=None if error else 0.9,
        overall_score_b=None if error else 0.1,
        flat={},
        result=None if error else {"warnings": [], "metadata": metadata},
    )


def test_failures_are_counted_by_cause(store):
    run, _ = _run(store, pairwise_records(1), lambda _: make_payload(make_entry("Clarity", 8, 4)))
    errors = [
        "http://localhost:8799 returned HTTP 500: request req_7f3a failed",
        "Rate limit reached. Try again in 12.5 s.",
        "http://localhost:8799 returned HTTP 500: request req_81bc failed",
        "http://localhost:8799 returned HTTP 503: request req_90aa failed",
    ]
    health = run_health(run, [_row(str(i), error=error) for i, error in enumerate(errors)])
    # The same status is one cause, named by its first message. Another status is another cause.
    assert health.failures == {errors[0]: 2, errors[1]: 1, errors[3]: 1}
    assert list(health.failures)[0] == errors[0]


def test_times_leave_out_the_answers_from_the_cache(store):
    run, _ = _run(store, pairwise_records(1), lambda _: make_payload(make_entry("Clarity", 8, 4)))
    rows = [_row(str(i), latency_seconds=float(i)) for i in range(1, 41)]
    rows += [_row(f"c{i}", latency_seconds=0.0, cache_hit=True) for i in range(40)]
    health = run_health(run, rows)
    assert (health.latency_median, health.latency_p95, health.cached_rows) == (20.0, 38.0, 40)
    few = run_health(run, rows[:3])
    assert (few.latency_median, few.latency_p95) == (2.0, 3.0)  # the slowest of the three
    assert run_health(run, rows[40:]).latency_median is None


def test_doubtful_and_fallback_rows_are_found(store):
    # Half a point apart is close to the tie margin, eight points are not.
    scores = {"a0": (5, 4.5), "a1": (9, 1)}
    records = pairwise_records(2)

    def fn(messages):
        text = messages[-1]["content"]
        return make_payload(make_entry("Clarity", *scores["a0" if "a0" in text else "a1"]))

    run, _ = _run(store, records, fn)
    rows = store.get_rows(run.id)
    assert run_health(run, rows).flags == {"r0": ["close_call"]}
    assert run_health(run, rows).fallback_rows == 0
    event = {"failed": "groq · a", "used": "ollama · b", "error": "down"}
    assert run_health(run, [_row(fallback=[event])]).fallback_rows == 1


def test_a_recorded_run_agrees_with_its_labels_as_the_live_report_does(store):
    votes = ["A", "A|A|tie", "B", "B|A", "tie", None]
    records = [
        PairwiseRecord(
            id=f"r{i}",
            task_description="Explain DNS",
            output_a=f"a{i}",
            output_b="b",
            human_winner=v,
        )
        for i, v in enumerate(votes)
    ]
    run, report = _run(store, records, lambda _: make_payload(make_entry("Clarity", 9, 2)))
    live = measure_human_agreement(report.outcomes, resamples=10)
    stored = run_health(run, store.get_rows(run.id)).labels
    assert stored is not None
    assert (stored.rows, stored.votes) == (live.items, live.votes) == (5, 8)
    assert stored.agreement == live.agreement
    assert stored.majority_label == live.majority_label == "A"
    assert stored.majority_baseline == live.majority_baseline


def test_a_graded_run_is_as_close_to_people_as_the_live_report_says(store):
    records = [
        PointwiseRecord(id=f"r{i}", task_description="t", output=f"o{i}", human_score=score)
        for i, score in enumerate(["0", "0.2|0.4", "0.4", "0.9", "1", None])
    ]
    scores = iter([2, 1, 5, 7, 10, 3])
    run, report = _run(store, records, lambda _: make_pointwise_payload(("Clarity", next(scores))))
    live = measure_score_agreement(report.outcomes, resamples=10)
    stored = run_health(run, store.get_rows(run.id)).scores
    assert stored is not None
    assert (stored.rows, stored.votes) == (live.items, live.votes) == (5, 6)
    assert stored.rank_correlation == live.rank_correlation is not None
    assert (stored.mean_error, stored.baseline_error) == (live.mean_error, live.baseline_error)


def test_a_run_without_labels_has_no_agreement(store):
    run, _ = _run(store, pairwise_records(2), lambda _: make_payload(make_entry("Clarity", 9, 2)))
    assert agreement_with_labels(store.get_rows(run.id)) is None
    assert agreement_with_scores(store.get_rows(run.id)) is None
