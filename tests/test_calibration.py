"""Human scores on graded datasets, and how well the judge's grades agree with them."""

from __future__ import annotations

import json
import random
from statistics import fmean

import pytest

from llm_judge.calibration import (
    corrected_rate,
    measure_score_agreement,
    score_agreement_markdown,
    score_agreement_rows,
)
from llm_judge.config import Settings
from llm_judge.datasets import (
    DatasetError,
    DatasetRunner,
    PairwiseRecord,
    PointwiseRecord,
    RowOutcome,
    dataset_fingerprint,
    load_rows,
    record_fingerprint,
    write_outcomes,
)
from llm_judge.estimates import bootstrap, rank_correlation, rate, spearman
from llm_judge.exceptions import ValidationError
from llm_judge.experiments import ExperimentStore, record_dataset_run
from llm_judge.judge import Judge
from llm_judge.models import PointwiseResult, PointwiseScore

from .conftest import FnProvider, make_pointwise_payload, single_output

ROW = {"task_description": "t", "output": "o"}


def _settings(**overrides) -> Settings:
    return Settings(_env_file=None, **overrides)


def _load(*labels, scale=None, **extra):
    rows = [
        {**ROW, **extra, "id": str(i), "output": f"o{i}", "human_score": label}
        for i, label in enumerate(labels)
    ]
    return load_rows(rows, settings=_settings(), human_scale=scale)


def _outcome(i: int, score: float | None, label: str | None) -> RowOutcome:
    record = PointwiseRecord(id=str(i), task_description="t", output=f"o{i}", human_score=label)
    if score is None:
        return RowOutcome(id=str(i), kind="pointwise", record=record, ok=False, error="down")
    result = PointwiseResult(
        criteria=[PointwiseScore(criterion="Clarity", score=5, explanation="-")],
        overall_score=score,
        metadata={"judge": {"provider": "groq", "model": "m"}, "prompt_version": "2.1"},
    )
    return RowOutcome(id=str(i), kind="pointwise", record=record, ok=True, result=result)


def _outcomes(*pairs: tuple[float | None, str | None]) -> list[RowOutcome]:
    return [_outcome(i, score, label) for i, (score, label) in enumerate(pairs)]


# --- human scores on records --------------------------------------------------------------


@pytest.mark.parametrize(
    "raw,scale,scores",
    [
        (0, None, (0.0,)),
        ("0.8", None, (0.8,)),
        ("0.5|1", None, (0.5, 1.0)),
        ("pass", None, (1.0,)),
        (False, None, (0.0,)),
        ("Yes| no", None, (1.0, 0.0)),
        (4, (1, 5), (0.75,)),
        ("4|5|3", (1, 5), (0.75, 1.0, 0.5)),
        ("fail", (1, 5), (0.0,)),
        (-1, (-1, 1), (0.0,)),
    ],
)
def test_human_scores_are_read_on_their_scale(raw, scale, scores):
    records, report = _load(raw, scale=scale)
    assert report.ok, report.issues
    assert not report.issues
    assert records[0].human_scores == pytest.approx(scores)


def test_reference_rows_take_human_scores_too():
    records, report = _load(0.4, reference="r")
    assert report.kind == "reference"
    assert records[0].human_scores == (0.4,)


def test_a_score_off_the_scale_is_an_error_once_the_scale_is_named():
    records, report = _load(3, 7, "good", scale=(1, 5))
    assert [r.id for r in records] == ["0"]
    assert [(i.row, i.severity) for i in report.issues] == [(2, "error"), (3, "error")]
    assert "not between 1 and 5" in report.issues[0].message


def test_without_a_scale_one_odd_score_drops_the_whole_column():
    """On a 1-5 scale a 1 is the worst score. Kept alone, it would read as the best."""
    records, report = _load(1, 4, 5)
    assert report.ok  # the rows themselves are fine, as before the column had a meaning
    assert [r.human_scores for r in records] == [(), (), ()]
    [issue] = report.issues
    assert issue.severity == "warning"
    assert "2 value(s), such as '4'" in issue.message


@pytest.mark.parametrize("raw", ["nan", "inf", "0.5||1", "|", "1,5"])
def test_what_is_not_a_score_is_never_guessed(raw):
    assert _load(raw)[0][0].human_scores == ()
    assert _load(raw, scale=(0, 1))[0] == []


def test_a_scale_needs_two_different_ends():
    with pytest.raises(DatasetError, match="lowest score to its highest"):
        _load(1, scale=(5, 1))


def test_a_human_score_changes_the_dataset_version_but_not_the_row():
    plain, labelled = (PointwiseRecord(id="1", **ROW, human_score=label) for label in (None, "0.5"))
    assert record_fingerprint(plain) == record_fingerprint(labelled)
    assert dataset_fingerprint([plain]) != dataset_fingerprint([labelled])


def test_the_judge_never_sees_the_human_score_and_the_results_keep_it(tmp_path):
    provider = FnProvider(lambda messages: make_pointwise_payload(("Helpfulness", 8)))
    judge = Judge(settings=_settings(cache_enabled=False), provider=provider)
    records, _ = _load("0.123456", None)
    report = DatasetRunner(judge).run(records)
    assert "0.123456" not in json.dumps(provider.calls)
    write_outcomes(report.outcomes, tmp_path / "out.jsonl")
    rows = [json.loads(line) for line in (tmp_path / "out.jsonl").read_text("utf-8").splitlines()]
    assert rows[0]["human_score"] == "0.123456"
    assert not rows[1].get("human_score")


# --- agreement ----------------------------------------------------------------------------


def test_agreement_is_measured_against_the_mean_human_score():
    report = measure_score_agreement(
        _outcomes((0.5, "0.4"), (0.9, "1|0.8"), (0.2, "0"), (None, "1"), (0.7, None))
    )
    assert (report.items, report.votes, report.failed, report.unlabelled) == (3, 4, 1, 1)
    assert report.mean_error.value == pytest.approx(0.1)  # 0.1, 0 and 0.2
    assert report.bias.value == pytest.approx(0.1)
    # The average human score is 1.3 / 3; the labels are 0.0333, 0.4667 and 0.4333 from it.
    assert report.baseline_error == pytest.approx(0.3111, abs=1e-4)
    assert report.judge == "groq/m"
    assert report.pass_rate is None


def test_a_perfect_judge_still_gets_an_interval():
    scores = [i / 9 for i in range(10)]
    report = measure_score_agreement(_outcomes(*[(s, str(s)) for s in scores]))
    assert report.rank_correlation.value == 1
    assert 0.5 < report.rank_correlation.ci_low < 1
    assert report.mean_error.value == 0


def test_a_judge_that_ranks_in_reverse_shows_it():
    scores = [i / 9 for i in range(10)]
    report = measure_score_agreement(_outcomes(*[(1 - s, str(s)) for s in scores]))
    assert report.rank_correlation.value == -1
    assert report.rank_correlation.ci_high < 0


def test_equal_mean_human_scores_are_ties_however_they_were_added_up():
    """0.1, 0.2 and 0.3 average 0.2, like 0.2 alone, though not to the last bit of a float."""
    judge = [0.9, 0.1, 0.5, 0.3, 0.7, 0.2]
    several = ["0.1|0.2|0.3", "0.2", "0|0.2|0.4", "0.5", "0.9", "0.7"]
    single = ["0.2", "0.2", "0.2", "0.5", "0.9", "0.7"]
    found = measure_score_agreement(_outcomes(*zip(judge, several, strict=True)))
    wanted = measure_score_agreement(_outcomes(*zip(judge, single, strict=True)))
    assert found.rank_correlation.value == wanted.rank_correlation.value
    # Scores that differ by the last decimal of a judge's score are no tie.
    assert spearman([1, 2, 3, 4, 5], [0.5, 0.5001, 0.2, 0.1, 0.0]) != spearman(
        [1, 2, 3, 4, 5], [0.5, 0.5, 0.2, 0.1, 0.0]
    )


def test_an_interval_stays_on_the_scale_with_a_handful_of_rows():
    """Two rows give a t interval of several units, on a scale that ends at 1."""
    report = measure_score_agreement(_outcomes((0.9, "0.1|0.9"), (0.2, "0.8|0.1")))
    ceiling = report.human_ceiling
    for found in (report.mean_error, ceiling.human, ceiling.judge):
        assert 0 <= found.ci_low <= found.value <= found.ci_high <= 1
    for found in (report.bias, ceiling.gap):
        assert -1 <= found.ci_low <= found.value <= found.ci_high <= 1
    assert report.bias.ci_low == -1 and report.bias.ci_high == 1  # nothing is known yet


def test_a_bootstrap_estimate_lies_inside_its_own_interval():
    values = [0.0, 0.0, 1.0, 0.0, 0.0]
    for seed in range(20):  # one resample is no interval, and must not pass for one beside it
        found = bootstrap(len(values), lambda index: fmean(values[i] for i in index), 1, seed)
        assert found.ci_low <= found.value <= found.ci_high


def test_no_rank_correlation_without_variation():
    report = measure_score_agreement(_outcomes(*[(0.5, str(i / 9)) for i in range(10)]))
    assert report.rank_correlation is None
    assert any("no rank correlation" in note for note in report.notes)


@pytest.mark.parametrize(
    "labels,levels",
    [(("0", "1"), 2), (("0", "0.5", "1"), 3), (("0.25", "0.75"), 5), (("0.333333", "1"), 4)],
)
def test_the_levels_are_the_fewest_that_hold_every_label(labels, levels):
    report = measure_score_agreement(_outcomes(*[(0.5, label) for label in labels]))
    assert report.levels == levels


def test_free_scores_have_no_kappa():
    report = measure_score_agreement(_outcomes((0.4, "0.37"), (0.6, "0.61")))
    assert (report.levels, report.weighted_kappa) == (None, None)


def test_weighted_kappa_counts_a_miss_by_its_square():
    # On three levels the judge gives 0 1 2 2 and people 0 1 2 1: one miss by one level.
    report = measure_score_agreement(_outcomes((0.0, "0"), (0.5, "0.5"), (1.0, "1"), (1.0, "0.5")))
    # Mean square of the misses 1/4. By chance: E[j2] + E[p2] - 2 E[j] E[p]
    # = 9/4 + 6/4 - 2 * 5/4 * 4/4 = 5/4. So kappa is 1 - 1/5.
    assert report.weighted_kappa.value == pytest.approx(0.8)


def test_the_judge_is_compared_with_how_far_people_are_apart():
    report = measure_score_agreement(_outcomes((0.5, "0.25|0.75"), (1.0, "1|1"), (0.3, "0.5")))
    ceiling = report.human_ceiling
    assert ceiling.items == 2
    assert ceiling.human.value == pytest.approx(0.25)  # 0.5 and 0
    assert ceiling.judge.value == pytest.approx(0.125)  # 0.25 and 0
    assert ceiling.gap.value == pytest.approx(-0.125)


def test_unlabelled_or_failed_data_is_an_error():
    with pytest.raises(ValidationError, match="human_score column"):
        measure_score_agreement(_outcomes((0.5, None)))
    with pytest.raises(ValidationError, match=r"All 1 labelled row\(s\) failed"):
        measure_score_agreement(_outcomes((None, "1")))
    pair = PairwiseRecord(id="1", task_description="t", output_a="a", output_b="b")
    with pytest.raises(ValidationError, match="graded dataset"):
        measure_score_agreement(
            [RowOutcome(id="1", kind="pairwise", record=pair, ok=False, error="x")]
        )


def test_a_recorded_run_gives_the_same_report(tmp_path):
    def grade(messages):
        return make_pointwise_payload(("Helpfulness", 1 + int(single_output(messages)[1:]) % 10))

    judge = Judge(settings=_settings(cache_enabled=False), provider=FnProvider(grade))
    records, _ = _load(*[i / 10 for i in range(10)], None, None)
    run = DatasetRunner(judge).run(records)
    with ExperimentStore(tmp_path / "e.db") as store:
        info = record_dataset_run(store, run, judge, experiment="x")
        stored = store.get_rows(info.id)
    live = measure_score_agreement(run.outcomes, pass_threshold=0.5)
    assert measure_score_agreement(stored, pass_threshold=0.5) == live
    assert live.criteria == ["Helpfulness"]


# --- pass rates ---------------------------------------------------------------------------


def test_the_corrected_rate_is_the_published_estimator():
    """Rogan and Gladen's estimate, and the interval of arXiv 2511.21140, worked by hand."""
    found = corrected_rate((60, 100), sensitivity=(45, 50), specificity=(40, 50))
    assert found.value == pytest.approx((0.6 + 0.8 - 1) / (0.8 + 0.9 - 1), abs=1e-4)

    z2 = 1.959964**2
    p = (60 + z2 / 2) / (100 + z2)
    q1, q0 = 46 / 52, 41 / 52
    skill = q0 + q1 - 1
    theta = (p + q0 - 1) / skill
    shift = 2 * z2 * (-(1 - theta) * q0 * (1 - q0) / 52 + theta * q1 * (1 - q1) / 52)
    variance = (
        p * (1 - p) / (100 + z2)
        + (1 - theta) ** 2 * q0 * (1 - q0) / 52
        + theta**2 * q1 * (1 - q1) / 52
    ) / skill**2
    half = (z2 * variance) ** 0.5
    assert found.ci_low == pytest.approx(theta + shift - half, abs=1e-4)
    assert found.ci_high == pytest.approx(theta + shift + half, abs=1e-4)


@pytest.mark.parametrize("true_rate,sensitivity,specificity", [(0.5, 0.9, 0.8), (0.8, 0.75, 0.7)])
def test_the_interval_holds_the_true_rate(true_rate, sensitivity, specificity):
    """At least 93% of 1,500 simulated runs. The judge's own rate misses far more often."""
    rng = random.Random(7)
    corrected, raw = [], []

    def count(trials: int, chance: float) -> int:
        return sum(rng.random() < chance for _ in range(trials))

    judged_rate = true_rate * sensitivity + (1 - true_rate) * (1 - specificity)
    for _ in range(1500):
        good = count(100, true_rate)
        passed = count(200, judged_rate)
        raw.append(abs(passed / 200 - true_rate) <= 1.96 * (0.25 / 200) ** 0.5)
        try:
            found = corrected_rate(
                (passed, 200),
                sensitivity=(count(good, sensitivity), good),
                specificity=(count(100 - good, specificity), 100 - good),
            )
        except ValidationError:
            continue  # by chance, too few labels of a kind or a judge that looks like a coin
        corrected.append(found.ci_low <= true_rate <= found.ci_high)
    assert len(corrected) > 1300
    assert sum(corrected) / len(corrected) > 0.93
    assert sum(raw) / len(raw) < 0.8


def test_a_correction_needs_enough_labels_of_both_kinds():
    with pytest.raises(ValidationError, match="passed 50 and failed 9"):
        corrected_rate((5, 10), sensitivity=(45, 50), specificity=(9, 9))


@pytest.mark.parametrize("hits", [(25, 25), (10, 40), (28, 28)])
def test_a_judge_near_chance_is_never_corrected(hits):
    with pytest.raises(ValidationError, match="can't be told from one"):
        corrected_rate((5, 10), sensitivity=(hits[0], 50), specificity=(hits[1], 50))


def test_the_pass_rate_covers_only_the_rows_without_a_label():
    labelled = [(0.9, "1")] * 18 + [(0.2, "1")] * 2 + [(0.1, "0")] * 16 + [(0.8, "0")] * 4
    outcomes = _outcomes(*labelled, *[(0.7, None)] * 30, *[(0.1, None)] * 20, (0.9, "0|1"))
    passes = measure_score_agreement(outcomes, pass_threshold=0.7).pass_rate
    assert (passes.human_passes, passes.human_fails, passes.undecided) == (20, 20, 1)
    assert passes.sensitivity.value == 0.9
    assert passes.specificity.value == 0.8
    assert (passes.unlabelled, passes.judge_rate.value) == (50, 0.6)
    assert passes.corrected_rate.value == pytest.approx(0.4 / 0.7, abs=1e-4)
    assert passes.not_corrected is None


def test_a_refused_correction_says_why():
    outcomes = _outcomes(*[(0.9, "1")] * 12, *[(0.1, "0")] * 3, (0.9, None))
    report = measure_score_agreement(outcomes, pass_threshold=0.5)
    assert report.pass_rate.corrected_rate is None
    assert report.pass_rate.judge_rate.value == 1
    assert any("at least 10 of each" in note for note in report.notes)


def test_a_threshold_on_the_human_scale_is_met_by_an_equal_score():
    """Two thirds is stored with six digits, a little below the threshold somebody computes."""
    records, _ = _load(3, scale=(1, 4))
    outcome = _outcome(0, 2 / 3, records[0].human_score)
    passes = measure_score_agreement([outcome], pass_threshold=2 / 3).pass_rate
    assert (passes.human_passes, passes.sensitivity.value) == (1, 1)


@pytest.mark.parametrize("score", range(2, 11))
def test_a_judge_that_agrees_with_people_passes_what_they_pass(score):
    """Judges' scores are stored with four digits: a third as 0.3333, below a third."""
    records, _ = _load(score, scale=(1, 10))
    exact = (score - 1) / 9
    outcome = _outcome(0, round(exact, 4), records[0].human_score)
    passes = measure_score_agreement([outcome], pass_threshold=exact).pass_rate
    assert (passes.human_passes, passes.sensitivity.value) == (1, 1)


def test_one_row_is_one_trial_however_many_people_voted():
    several = rate([(2, 3)])
    assert several.value == pytest.approx(2 / 3, abs=1e-4)
    apart = rate([(1, 1), (1, 1), (0, 1)])
    assert several.ci_low < apart.ci_low and several.ci_high > apart.ci_high


@pytest.mark.parametrize("threshold", [0, 1.01, -1])
def test_an_impossible_threshold_is_an_error(threshold):
    with pytest.raises(ValidationError, match="pass threshold"):
        measure_score_agreement(_outcomes((0.5, "1")), pass_threshold=threshold)


# --- intervals and rendering --------------------------------------------------------------


def test_the_rank_correlation_interval_holds_the_true_value():
    rng = random.Random(3)
    hits = 0
    for _ in range(1000):
        base = [rng.gauss(0, 1) for _ in range(25)]
        other = [0.6 * x + 0.8 * rng.gauss(0, 1) for x in base]
        found = rank_correlation(base, other)
        hits += found.ci_low <= 0.582 <= found.ci_high  # Spearman's rho of a normal pair at 0.6
    assert hits / 1000 > 0.93


def test_the_report_reads_the_same_everywhere():
    labelled = [(0.9, "1|1")] * 12 + [(0.2, "0|0")] * 12 + [(0.3, "1|0")]
    report = measure_score_agreement(_outcomes(*labelled, *[(0.9, None)] * 40), pass_threshold=0.5)
    names = [row[0] for row in score_agreement_rows(report)]
    assert names == [
        "Rank correlation with people",
        "Mean distance to the human score",
        "Judge minus people",
        "Weighted kappa over 2 levels",
        "Two people are apart by",
        "The judge is off a person by",
        "Distance, judge minus people",
        "Passes what people pass",
        "Fails what people fail",
        "Pass rate by the judge",
        "Corrected pass rate",
    ]
    text = score_agreement_markdown(report)
    assert text.startswith("# Judge agreement with human scores")
    assert all(name in text for name in names)
    assert "Don't compare two systems" in text
