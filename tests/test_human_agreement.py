"""Human labels on datasets, and how well the judge agrees with them (`llm-judge validate`)."""

from __future__ import annotations

import json
import random

import pytest

from llm_judge.config import Settings
from llm_judge.datasets import (
    DatasetRunner,
    PairwiseRecord,
    PointwiseRecord,
    RowOutcome,
    dataset_fingerprint,
    load_rows,
    record_fingerprint,
    write_outcomes,
)
from llm_judge.exceptions import ValidationError
from llm_judge.human_agreement import human_agreement_markdown, measure_human_agreement
from llm_judge.judge import Judge
from llm_judge.models import JudgeResult
from llm_judge.providers import MockProvider
from llm_judge.reliability import cohen_kappa

from .conftest import (
    FakeProvider,
    PositionBiasedProvider,
    SlotAwareProvider,
    make_entry,
    make_payload,
)

PAIR = {"task_description": "t", "output_a": "a", "output_b": "b"}


def _settings(**overrides) -> Settings:
    return Settings(_env_file=None, **overrides)


def _record(**overrides) -> PairwiseRecord:
    return PairwiseRecord(**{"id": "1", **PAIR, **overrides})


# --- human labels on records --------------------------------------------------------------


@pytest.mark.parametrize(
    "raw,votes",
    [
        ("A", ("A",)),
        (" b ", ("B",)),
        ("TIE", ("tie",)),
        ("model_a", ("A",)),
        ("model_b", ("B",)),
        ("A|b| tie |model_a", ("A", "B", "tie", "A")),
    ],
)
def test_human_winner_accepts_one_or_several_votes(raw, votes):
    records, report = load_rows([{**PAIR, "human_winner": raw}], settings=_settings())
    assert report.ok, report.issues
    assert report.unknown_columns == []
    assert records[0].human_votes == votes


def test_a_record_without_a_label_has_no_votes():
    assert _record().human_votes == ()


@pytest.mark.parametrize("raw", ["C", "A|", "A,B", "1", "|"])
def test_an_unreadable_label_is_reported_for_its_row(raw):
    rows = [{**PAIR, "human_winner": "A"}, {**PAIR, "human_winner": raw}]
    records, report = load_rows(rows, settings=_settings())
    assert [r.id for r in records] == ["0"]
    (issue,) = [i for i in report.issues if i.severity == "error"]
    assert (issue.row, issue.field) == (2, "human_winner")
    assert "A, B or tie" in issue.message
    assert "pydantic" not in issue.message


def test_labels_leave_existing_fingerprints_unchanged():
    # Checkpoints written before labels existed must still resume.
    unlabelled = _record(model_a="m")
    assert record_fingerprint(unlabelled) == "4c61a8a60a85f2a3"
    assert dataset_fingerprint([unlabelled]) == "2bf0e53182160aad"


def test_relabelling_keeps_the_row_fingerprint_but_changes_the_dataset_version():
    # The judge never sees a label, so its verdicts stay valid; the dataset did change.
    one, other = _record(human_winner="A"), _record(human_winner="B")
    assert record_fingerprint(one) == record_fingerprint(other) == record_fingerprint(_record())
    versions = {dataset_fingerprint([r]) for r in (one, other, _record())}
    assert len(versions) == 3


def _prefers(text: str):
    """A judge that scores ``text`` higher in whichever slot it sits."""

    def verdict(a: str, b: str) -> dict:
        return make_payload(make_entry("Helpfulness", 9 if a == text else 3, 9 if b == text else 3))

    return SlotAwareProvider(verdict)


def test_the_judge_never_sees_the_label():
    provider = _prefers("a")
    judge = Judge(provider=provider, settings=_settings())
    for label in (None, "B"):
        DatasetRunner(judge).run([_record(human_winner=label)])
    unlabelled, labelled = (json.dumps(m) for m in provider.messages)
    assert "human" not in labelled.lower()
    # The two prompts differ only in the random boundary token.
    assert len(unlabelled) == len(labelled)


def test_result_files_carry_the_label_only_when_there_is_one(tmp_path):
    judge = Judge(provider=_prefers("a"), settings=_settings())
    for label in (None, "A|tie"):
        out = tmp_path / f"{label is None}.csv"
        write_outcomes(DatasetRunner(judge).run([_record(human_winner=label)]).outcomes, out)
        header = out.read_text(encoding="utf-8").splitlines()[0].split(",")
        assert ("human_winner" in header) is (label is not None)
    assert "A|tie" in out.read_text(encoding="utf-8")


# --- agreement statistics -----------------------------------------------------------------

SCORES = {"A": (0.9, 0.3), "B": (0.3, 0.9), "tie": (0.6, 0.6)}


def _run(verdict: str) -> dict:
    a, b = SCORES[verdict]
    return {"overall_winner": verdict, "overall_score_a": a, "overall_score_b": b}


def _outcome(
    row_id: object,
    verdict: str,
    votes: str | None,
    *,
    orders: tuple[str, str] | None = None,
    output_a: str = "same size",
    output_b: str = "size same",
    scores: tuple[float, float] | None = None,
) -> RowOutcome:
    """A judged row: ``orders`` are the verdicts in the original and swapped order."""
    a, b = scores or SCORES[verdict]
    metadata = {"judge": {"provider": "fake", "model": "fake-model"}}
    if orders:
        metadata["runs"] = {"original": _run(orders[0]), "swapped": _run(orders[1])}
    result = JudgeResult(
        criteria=[make_entry("Helpfulness", 5, 5)],
        overall_winner=verdict,
        overall_score_a=a,
        overall_score_b=b,
        metadata=metadata,
    )
    record = PairwiseRecord(
        id=str(row_id),
        task_description="t",
        output_a=output_a,
        output_b=output_b,
        human_winner=votes,
    )
    return RowOutcome(str(row_id), "pairwise", ok=True, record=record, result=result)


def _outcomes(*rows: tuple[str, str | None]) -> list[RowOutcome]:
    return [_outcome(i, verdict, votes) for i, (verdict, votes) in enumerate(rows)]


def test_agreement_counts_every_human_vote():
    # Votes: A A | A B tie | tie B. The judge matches 2 + 0 + 1 = 3 of 7.
    report = measure_human_agreement(_outcomes(("A", "A|A"), ("B", "A|A|tie"), ("tie", "tie|B")))
    assert (report.items, report.votes) == (3, 7)
    assert report.agreement.value == pytest.approx(3 / 7, abs=1e-4)
    # Only votes where neither side said tie: A-A, A-A, B-A, B-A.
    assert report.votes_without_ties == 4
    assert report.agreement_without_ties.value == 0.5
    assert report.confusion == {
        "A": {"A": 2, "B": 2, "tie": 0},
        "B": {"A": 0, "B": 0, "tie": 1},
        "tie": {"A": 0, "B": 1, "tie": 1},
    }
    expected = cohen_kappa(list("AABBBtt"), list("AAAAttB"))
    assert report.cohen_kappa.value == pytest.approx(expected, abs=1e-4)


def test_majority_baseline_is_the_most_common_human_label():
    report = measure_human_agreement(_outcomes(("A", "A"), ("A", "A|A"), ("A", "B")))
    assert report.majority_label == "A"
    assert report.majority_baseline == 0.75


def test_a_small_perfect_score_still_gets_an_honest_interval():
    report = measure_human_agreement(_outcomes(*[("A", "A"), ("B", "B")] * 5))
    assert report.agreement.value == 1.0
    assert report.agreement.ci_high == 1.0
    assert 0.6 < report.agreement.ci_low < 0.8  # 10 of 10 is not proof of 100%
    assert any("30" in note for note in report.notes)


def test_extra_votes_on_the_same_items_do_not_fake_precision():
    rows = [("A", "A"), ("A", "B"), ("B", "B")] * 20
    once = measure_human_agreement(_outcomes(*rows)).agreement
    echoed = measure_human_agreement(
        _outcomes(*[(verdict, "|".join([vote] * 5)) for verdict, vote in rows])
    ).agreement
    assert echoed.value == once.value
    assert echoed.ci_low == pytest.approx(once.ci_low, abs=0.002)
    assert echoed.ci_high == pytest.approx(once.ci_high, abs=0.002)


def test_intervals_cover_the_true_rate():
    # Items differ in difficulty, so votes on one item are correlated.
    rng = random.Random(7)
    covered = 0
    for _ in range(200):
        rows = []
        for _ in range(40):
            p = rng.choice([0.5, 0.9])  # the true agreement rate is 0.7
            rows.append(("A", "|".join("A" if rng.random() < p else "B" for _ in range(3))))
        interval = measure_human_agreement(_outcomes(*rows), resamples=10).agreement
        covered += interval.ci_low <= 0.7 <= interval.ci_high
    assert 0.90 <= covered / 200 <= 0.99


def test_human_agreement_is_measured_on_the_same_items_as_the_judge():
    # Item 0: humans agree on 1 of 3 vote pairs, the judge matches 2 of 3 votes.
    # Item 1: humans agree on 1 of 1 pairs, the judge matches 0 of 2 votes.
    # Item 2 has one vote, so it says nothing about how far people agree.
    report = measure_human_agreement(_outcomes(("A", "A|A|B"), ("B", "A|A"), ("A", "A")))
    ceiling = report.human_ceiling
    assert ceiling.items == 2
    assert ceiling.human.value == pytest.approx((1 / 3 + 1) / 2, abs=1e-4)
    assert ceiling.judge.value == pytest.approx((2 / 3 + 0) / 2, abs=1e-4)
    assert ceiling.gap.value == pytest.approx(ceiling.judge.value - ceiling.human.value, abs=2e-4)


def test_human_agreement_needs_items_with_several_votes():
    report = measure_human_agreement(_outcomes(("A", "A"), ("B", "A")))
    assert report.human_ceiling is None


def test_a_judge_that_prefers_the_first_slot_is_exposed():
    settings = _settings(mitigate_position_bias=True)
    records = [_record(id=str(i), human_winner="A" if i % 2 else "B") for i in range(6)]
    run = DatasetRunner(Judge(provider=PositionBiasedProvider(), settings=settings)).run(records)
    report = measure_human_agreement(run.outcomes)
    assert report.position.flip_rate.value == 1.0
    assert report.position.reversal_rate.value == 1.0
    assert report.position.first_position_rate.value == 1.0
    assert report.position.single_order_agreement.value == 0.5
    assert report.confusion["A"]["tie"] == 3  # averaging both orders cancels it to a tie


def test_position_check_compares_both_orders_with_one():
    rows = [
        _outcome(0, "A", "A", orders=("A", "A")),
        _outcome(1, "A", "A", orders=("A", "tie")),  # changed, but not reversed
        _outcome(2, "B", "B", orders=("A", "B")),
        _outcome(3, "tie", "B", orders=("tie", "tie")),
    ]
    position = measure_human_agreement(rows).position
    assert position.items == 4
    assert position.flip_rate.value == 0.5
    assert position.reversal_rate.value == 0.25
    # First slot: A in the original order, B in the swapped one. Decisive verdicts:
    # A A A (first) and swapped A (second), B (first): 4 of 5.
    assert position.first_position_rate.value == 0.8
    # One order matches (2 + 1 + 1 + 0) / 8; the averaged verdict matches 3 of 4.
    assert position.single_order_agreement.value == 0.5
    assert position.both_orders_gain.value == 0.25


def test_one_order_only_says_position_was_not_checked():
    report = measure_human_agreement(_outcomes(("A", "A"), ("B", "A")))
    assert report.position is None
    assert any("one order" in note for note in report.notes)


def test_length_bias_is_judged_against_the_human_preference_for_length():
    long, short = "a much longer answer", "short"
    rows = [
        _outcome(0, "A", "A", output_a=long, output_b=short),
        _outcome(1, "A", "B", output_a=long, output_b=short),
        _outcome(2, "B", "B", output_a=short, output_b=long),
        _outcome(3, "B", "A", output_a=short, output_b=long),
        _outcome(4, "A", "A", output_a=short, output_b=short),  # equal length
        _outcome(5, "tie", "A", output_a=long, output_b=short),  # the judge didn't choose
        _outcome(6, "A", "tie", output_a=long, output_b=short),  # nor did the human
    ]
    length = measure_human_agreement(rows).length
    assert length.votes == 4
    assert length.judge_longer_rate.value == 1.0
    assert length.human_longer_rate.value == 0.5
    assert length.excess.value == 0.5


def test_tie_margins_are_rescored_from_the_stored_scores():
    rows = [
        _outcome(0, "A", "A", scores=(0.80, 0.70)),
        _outcome(1, "tie", "B", scores=(0.60, 0.63)),
        _outcome(2, "tie", "tie", scores=(0.50, 0.50)),
    ]
    report = measure_human_agreement(rows, tie_margin=0.06)
    points = {p.tie_margin: p for p in report.tie_margins}
    assert points[0.06].agreement == report.agreement.value == pytest.approx(2 / 3, abs=1e-4)
    assert points[0.06].current
    assert [p.tie_margin for p in report.tie_margins if p.current] == [0.06]
    assert points[0.0].agreement == 1.0
    assert points[0.2].judge_tie_rate == 1.0


def test_an_unusual_tie_margin_is_added_to_the_sweep():
    report = measure_human_agreement(_outcomes(("A", "A"), ("B", "B")), tie_margin=0.07)
    margins = [p.tie_margin for p in report.tie_margins]
    assert 0.07 in margins
    assert margins == sorted(margins)


def test_the_row_of_the_runs_own_margin_is_the_run():
    """A result keeps four decimals of a score, so 7/9 and 6/9 are 0.1111 apart there: a tie
    at that margin, although the run, which had every digit, found A ahead."""
    settings = _settings(tie_margin=0.1111)
    judge = Judge(FakeProvider(make_payload(make_entry("Helpfulness", 8, 7))), settings)
    run = DatasetRunner(judge, ["Helpfulness"]).run([_record(human_winner="A")])
    assert run.outcomes[0].result.overall_winner.value == "A"

    report = measure_human_agreement(run.outcomes, tie_margin=settings.tie_margin)
    [own] = [point for point in report.tie_margins if point.current]
    assert (own.agreement, own.judge_tie_rate) == (report.agreement.value, 0.0)
    assert "| 0.1111 (this run) | 100.0% |" in human_agreement_markdown(report)


def test_unlabelled_and_failed_rows_are_counted_not_scored():
    rows = _outcomes(("A", "A"), ("B", None), ("B", "B"))
    failed = _outcome(9, "A", "A")
    failed.ok, failed.result, failed.error = False, None, "boom"
    report = measure_human_agreement([*rows, failed])
    assert (report.items, report.unlabelled, report.failed) == (2, 1, 1)
    assert any("1 labelled row" in note and "failed" in note for note in report.notes)


def test_kappa_is_undefined_when_nobody_varies():
    report = measure_human_agreement(_outcomes(("A", "A"), ("A", "A")))
    assert report.agreement.value == 1.0
    assert report.cohen_kappa is None
    assert any("kappa" in note.lower() for note in report.notes)


def test_mock_verdicts_are_labelled_as_mock():
    run = DatasetRunner(Judge(provider=MockProvider(), settings=_settings())).run(
        [_record(human_winner="A")]
    )
    report = measure_human_agreement(run.outcomes)
    assert report.judge.startswith("mock/")
    assert any("not an LLM" in note for note in report.notes)


def test_the_report_is_reproducible():
    rows = _outcomes(*[("A", "A|B"), ("B", "B"), ("tie", "A")] * 5)
    assert measure_human_agreement(rows) == measure_human_agreement(rows)


def test_nothing_to_score_is_an_error():
    with pytest.raises(ValidationError, match="human_winner"):
        measure_human_agreement(_outcomes(("A", None)))
    graded = PointwiseRecord(id="1", task_description="t", output="o")
    with pytest.raises(ValidationError, match="pairwise"):
        measure_human_agreement([RowOutcome("1", "pointwise", ok=True, record=graded)])


def test_when_every_labelled_row_failed_the_error_says_so():
    failed = _outcome(1, "A", "A")
    failed.ok, failed.result, failed.error = False, None, "boom"
    with pytest.raises(ValidationError, match=r"All 1 labelled row\(s\) failed.*boom"):
        measure_human_agreement([failed])


def test_markdown_report_puts_each_number_next_to_its_yardstick():
    rows = [
        _outcome(0, "A", "A|A", orders=("A", "B"), output_a="one two three", output_b="one"),
        _outcome(1, "B", "A|B", orders=("B", "B"), output_a="one two three", output_b="one"),
    ]
    report = measure_human_agreement(rows, tie_margin=0.06)
    text = human_agreement_markdown(report)
    assert text.startswith("# Judge agreement with human labels\n")
    assert "fake/fake-model" in text
    assert "| Agreement with human votes | 75.0% |" in text
    assert 'always answering "A" scores 75.0%' in text
    assert "| Two people agree with each other | 50.0% |" in text
    assert "| Verdict changed when the order was swapped | 50.0% |" in text
    assert "| 0.06 (this run) | 75.0% |" in text
    assert "Only 2 labelled row(s)" in text
