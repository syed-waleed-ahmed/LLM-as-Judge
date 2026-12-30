"""How far a judge's grades can be trusted: its scores measured against people's.

The counterpart of :mod:`llm_judge.human_agreement` for outputs that are graded on their own
or against a reference. :func:`measure_score_agreement` takes the outcomes of a dataset run (or
the stored rows of a recorded one) whose records carry ``human_score`` and answers:

* **Does the judge rank outputs as people do?** Spearman's rank correlation.
* **Are its scores right?** The mean distance to people's scores, next to that of always giving
  the average human score; whether it is lenient or harsh; and the quadratically weighted kappa
  when people chose among fixed levels.
* **How well could it do?** Where a row has several people's scores, how far two people are
  apart, and how far the judge is from a person on the same rows.
* **What does a pass rate mean?** With a pass threshold: how often the judge passes what people
  pass (sensitivity) and fails what they fail (specificity).

A judge that passes 10% of the bad outputs and fails 10% of the good ones reports the wrong pass
rate, and more rows don't help: only the interval around the wrong number shrinks. The two error
rates from labelled rows correct for that. :func:`corrected_rate` is the estimator of Rogan and
Gladen with the interval of Lee et al. (arXiv 2511.21140), which carries the uncertainty of both
error rates. In simulations with 60 labelled and 200 other rows it holds the true rate in 94% to
97% of cases, where the interval of the uncorrected rate holds it in anything from 94% to none.

It rests on one assumption: the judge errs on the other rows as it does on the labelled ones. So
the labelled rows should be a random part of the same data. Don't compare two systems by rates
that one set of labels corrected, because the judge can err differently on each system and the
comparison can come out reversed (arXiv 2605.06939). Compare their runs directly instead.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from statistics import fmean
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

from .datasets import PointwiseRecord, RowOutcome
from .estimates import Estimate, Z, bootstrap, estimate, mean, rank_correlation, rate
from .exceptions import ValidationError
from .human_agreement import (
    DEFAULT_RESAMPLES,
    SMALL_SAMPLE,
    PanelMember,
    markdown_table,
    panel_answers,
    panel_notes,
    panel_table,
)
from .models import PointwiseResult

if TYPE_CHECKING:
    from .experiments import StoredRow

#: Labelled rows of each kind (passed and failed by people) that a correction needs.
MIN_LABELS = 10
_MAX_LEVELS = 11


class ScoreCeiling(BaseModel):
    """Rows with several people's scores: how far people are apart, and the judge from them."""

    items: int
    #: Mean distance between two people's scores, and between the judge's and a person's.
    human: Estimate
    judge: Estimate
    #: ``judge - human``: above 0, the judge is further from a person than another person is.
    gap: Estimate


class PassRate(BaseModel):
    """What the judge's passes are worth, and the pass rate of the rows without a label."""

    #: A score of at least this much, from 0 to 1, is a pass, for the judge and for people.
    threshold: float
    #: Labelled rows that people passed and failed. ``undecided`` rows had as many votes for one
    #: as for the other, and are left out.
    human_passes: int
    human_fails: int
    undecided: int = 0
    #: Share of the rows passed by people that the judge passes too.
    sensitivity: Estimate | None = None
    #: Share of the rows failed by people that the judge fails too.
    specificity: Estimate | None = None
    #: Judged rows without a label, and how many of them the judge passed.
    unlabelled: int = 0
    judge_rate: Estimate | None = None
    #: The same rate with the judge's two error rates taken out.
    corrected_rate: Estimate | None = None
    #: Why there is no corrected rate, although there are rows to correct.
    not_corrected: str | None = None


class ScoreLabelAgreement(BaseModel):
    """How close the grades of a recorded run are to its human scores."""

    rows: int
    votes: int
    #: As in :class:`ScoreAgreementReport`.
    rank_correlation: Estimate | None = None
    mean_error: Estimate
    baseline_error: float


class ScoreAgreementReport(BaseModel):
    """The result of :func:`measure_score_agreement`. All scores are on a scale from 0 to 1."""

    #: ``provider/model``, and the prompt and criteria it judged with.
    judge: str
    prompt_version: str | None = None
    criteria: list[str] = Field(default_factory=list)
    #: Labelled rows that were judged, and the scores people gave them.
    items: int
    votes: int
    unlabelled: int = 0
    failed: int = 0
    #: Spearman's rho between the judge's scores and the mean human scores. None below five rows,
    #: or when either side gave every row the same score.
    rank_correlation: Estimate | None = None
    #: Mean distance between the judge's score and the mean human score.
    mean_error: Estimate
    #: The same distance for always giving the average human score.
    baseline_error: float
    #: Mean of the judge's score minus the mean human score: above 0 the judge is lenient.
    bias: Estimate
    #: Quadratically weighted kappa over ``levels`` equally spaced scores, the fewest that hold
    #: every human score. None if there is no such set of up to eleven levels.
    weighted_kappa: Estimate | None = None
    levels: int | None = None
    human_ceiling: ScoreCeiling | None = None
    pass_rate: PassRate | None = None
    #: The members of a panel on their own, the closest first. Empty for a single judge.
    members: list[PanelMember] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class _Item:
    score: float
    votes: tuple[float, ...]

    @property
    def target(self) -> float:
        return fmean(self.votes)


# --- the report ---------------------------------------------------------------------------


def measure_score_agreement(
    rows: Sequence[RowOutcome] | Sequence[StoredRow],
    *,
    pass_threshold: float | None = None,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = 0,
) -> ScoreAgreementReport:
    """Score a pointwise or reference run against the ``human_score`` labels of its records.

    ``rows`` are the outcomes of a run or the stored rows of a recorded one. With
    ``pass_threshold``, rows without a label get a corrected pass rate (see the module's text).
    Raises :class:`~llm_judge.exceptions.ValidationError` when nothing is left to score.
    """
    if pass_threshold is not None and not 0 < pass_threshold <= 1:
        raise ValidationError("The pass threshold lies above 0 and at most at 1.")
    items: list[_Item] = []
    unlabelled: list[float] = []
    failed = 0
    results: list[dict[str, Any]] = []
    for row in rows:
        score, votes, result = _read(row)
        if score is None:
            failed += bool(votes)
        elif votes:
            items.append(_Item(score, votes))
            results.append(result)
        else:
            unlabelled.append(score)
    if not items:
        raise ValidationError(
            f"All {failed} labelled row(s) failed."
            if failed
            else "No judged row has a human score. Add a human_score column."
        )

    judges = sorted({_judge_name(result) for result in results})
    metadata = results[0].get("metadata") or {}
    prompt_version = metadata.get("prompt_version")
    correlation, error, baseline = _closeness(items)
    levels = _levels([vote for i in items for vote in i.votes])
    report = ScoreAgreementReport(
        judge=", ".join(judges),
        prompt_version=None if prompt_version is None else str(prompt_version),
        criteria=[str(c["criterion"]) for c in results[0].get("criteria") or []],
        items=len(items),
        votes=sum(len(i.votes) for i in items),
        unlabelled=len(unlabelled),
        failed=failed,
        rank_correlation=correlation,
        mean_error=error,
        baseline_error=baseline,
        bias=_difference([i.score - i.target for i in items], seed),
        weighted_kappa=_weighted_kappa(items, levels, resamples, seed) if levels else None,
        levels=levels,
        human_ceiling=_ceiling(items, seed),
        pass_rate=None if pass_threshold is None else _pass_rate(items, unlabelled, pass_threshold),
        members=_members(items, results, seed),
    )
    report.notes = _notes(report, mock=any(name.startswith("mock/") for name in judges))
    return report


def agreement_with_scores(rows: Sequence[StoredRow]) -> ScoreLabelAgreement | None:
    """The first figures of :func:`measure_score_agreement`, for a quick look at a recorded run.

    None when no judged row has a human score.
    """
    read = (_read(row) for row in rows)
    items = [_Item(score, votes) for score, votes, _ in read if score is not None and votes]
    if not items:
        return None
    correlation, error, baseline = _closeness(items)
    return ScoreLabelAgreement(
        rows=len(items),
        votes=sum(len(i.votes) for i in items),
        rank_correlation=correlation,
        mean_error=error,
        baseline_error=baseline,
    )


def _closeness(items: Sequence[_Item]) -> tuple[Estimate | None, Estimate, float]:
    """Rank correlation, mean error, and the error of always giving the average human score."""
    average = fmean(i.target for i in items)
    return (
        rank_correlation([i.score for i in items], [i.target for i in items]),
        _distance([abs(i.score - i.target) for i in items]),
        round(fmean(abs(i.target - average) for i in items), 4),
    )


def _read(row: RowOutcome | StoredRow) -> tuple[float | None, tuple[float, ...], dict[str, Any]]:
    """The judge's score, people's scores and the result as a dictionary."""
    if isinstance(row, RowOutcome):
        if not isinstance(row.record, PointwiseRecord):
            raise ValidationError("Agreement with human scores needs a graded dataset.")
        graded = row.result if isinstance(row.result, PointwiseResult) else None
        result = graded.model_dump(include={"criteria", "metadata"}) if graded else {}
        return graded.overall_score if graded else None, row.record.human_scores, result
    label = str(row.flat.get("human_score") or "")
    votes = tuple(map(float, label.split("|"))) if label else ()
    return row.overall_score if row.ok else None, votes, row.result or {}


def _judge_name(result: dict[str, Any]) -> str:
    judge = (result.get("metadata") or {}).get("judge") or {}
    return f"{judge['provider']}/{judge['model']}" if judge else "unknown"


def _distance(values: list[float]) -> Estimate:
    """The mean of distances between scores from 0 to 1, with an interval inside that scale."""
    return mean(values, least=0.0, most=1.0)


def _difference(values: list[float], seed: int) -> Estimate:
    """The mean of differences between scores or distances, which lie between -1 and 1."""
    return mean(values, seed=seed, least=-1.0, most=1.0)


def _ceiling(items: Sequence[_Item], seed: int) -> ScoreCeiling | None:
    shared = [i for i in items if len(i.votes) > 1]
    if not shared:
        return None
    human = [fmean(abs(a - b) for a, b in combinations(i.votes, 2)) for i in shared]
    judge = [fmean(abs(i.score - vote) for vote in i.votes) for i in shared]
    return ScoreCeiling(
        items=len(shared),
        human=_distance(human),
        judge=_distance(judge),
        gap=_difference([j - h for j, h in zip(judge, human, strict=True)], seed),
    )


def _members(
    items: Sequence[_Item], results: Sequence[dict[str, Any]], seed: int
) -> list[PanelMember]:
    """How far each member of a panel is from people, and what the panel takes off that."""
    members = []
    for judge, answers in panel_answers([r.get("metadata") or {} for r in results]).items():
        pairs = list(zip(items, answers, strict=True))
        errors = [abs((a.get("overall_score") or 0.0) - i.target) for i, a in pairs]
        gains = [e - abs(i.score - i.target) for e, i in zip(errors, items, strict=True)]
        members.append(
            PanelMember(judge=judge, result=_distance(errors), panel_gain=_difference(gains, seed))
        )
    return sorted(members, key=lambda member: member.result.value)


def _levels(votes: Sequence[float]) -> int | None:
    """The fewest equally spaced scores from 0 to 1 that every vote is one of."""
    for steps in range(1, _MAX_LEVELS):
        if all(abs(vote * steps - round(vote * steps)) < 1e-3 for vote in votes):
            return steps + 1
    return None


def _weighted_kappa(
    items: Sequence[_Item], levels: int, resamples: int, seed: int
) -> Estimate | None:
    """Kappa over votes, where a miss counts by the square of its size.

    Squared weights need only sums: the mean squared difference, over what it would be if the
    judge's levels and the people's were drawn independently.
    """
    steps = levels - 1
    sums = []
    for item in items:
        judge = int(item.score * steps + 0.5)
        people = [round(vote * steps) for vote in item.votes]
        n = len(people)
        sums.append(
            (
                n,
                sum((judge - person) ** 2 for person in people),
                n * judge,
                n * judge**2,
                sum(people),
                sum(person**2 for person in people),
            )
        )

    def kappa(index: Sequence[int]) -> float | None:
        n, missed, judge, judge2, people, people2 = (
            sum(column) for column in zip(*[sums[i] for i in index], strict=True)
        )
        expected = judge2 / n + people2 / n - 2 * (judge / n) * (people / n)
        return None if expected <= 1e-12 else 1 - missed / n / expected

    return bootstrap(len(sums), kappa, resamples, seed)


# --- pass rates ---------------------------------------------------------------------------


#: Scores are rounded to four digits, so 1/3 is stored as 0.3333 and must still reach 1/3.
_ROUNDING = 6e-5


def _pass_rate(items: Sequence[_Item], unlabelled: Sequence[float], threshold: float) -> PassRate:
    def passes(score: float) -> bool:
        return score >= threshold - _ROUNDING

    judged: dict[bool, list[bool]] = {True: [], False: []}  # the judge's passes by people's
    for item in items:
        votes = sum(map(passes, item.votes))
        if 2 * votes != len(item.votes):
            judged[2 * votes > len(item.votes)].append(passes(item.score))
    good, bad = judged[True], judged[False]
    found = PassRate(
        threshold=threshold,
        human_passes=len(good),
        human_fails=len(bad),
        undecided=len(items) - len(good) - len(bad),
        sensitivity=rate([(p, 1) for p in good]) if good else None,
        specificity=rate([(not p, 1) for p in bad]) if bad else None,
        unlabelled=len(unlabelled),
        judge_rate=rate([(passes(s), 1) for s in unlabelled]) if unlabelled else None,
    )
    if unlabelled:
        try:
            found.corrected_rate = corrected_rate(
                (sum(map(passes, unlabelled)), len(unlabelled)),
                sensitivity=(sum(good), len(good)),
                specificity=(len(bad) - sum(bad), len(bad)),
            )
        except ValidationError as exc:
            found.not_corrected = str(exc)
    return found


def corrected_rate(
    passed: tuple[int, int], *, sensitivity: tuple[int, int], specificity: tuple[int, int]
) -> Estimate:
    """The true pass rate behind a judge's pass rate, with a 95% interval.

    Each argument is ``(count, total)``: rows that the judge passed, of all rows without a label;
    rows that it passed, of those that people passed; rows that it failed, of those that people
    failed. See the module's text for the method and what it assumes. Raises
    :class:`~llm_judge.exceptions.ValidationError` when the labels can't carry a correction: with
    fewer than :data:`MIN_LABELS` of either kind, or when the judge can't be told from chance.
    """
    (k, n), (hits1, m1), (hits0, m0) = passed, sensitivity, specificity
    if min(m1, m0) < MIN_LABELS:
        raise ValidationError(
            f"People passed {m1} and failed {m0} of the labelled rows. A correction needs at "
            f"least {MIN_LABELS} of each."
        )
    # The adjusted counts keep the interval honest for few rows and for rates near 0 or 1.
    n_adj, m1_adj, m0_adj = n + Z**2, m1 + 2, m0 + 2
    p = (k + Z**2 / 2) / n_adj
    q1, q0 = (hits1 + 1) / m1_adj, (hits0 + 1) / m0_adj
    noise1, noise0 = q1 * (1 - q1) / m1_adj, q0 * (1 - q0) / m0_adj
    skill = q1 + q0 - 1  # 0 for a judge that passes good and bad outputs equally often
    if hits1 / m1 + hits0 / m0 <= 1 or skill <= Z * (noise1 + noise0) ** 0.5:
        raise ValidationError(
            "On the labelled rows this judge can't be told from one that passes good and bad "
            "outputs equally often, so its pass rate says nothing about the true one."
        )
    value = (k / n + hits0 / m0 - 1) / (hits1 / m1 + hits0 / m0 - 1)
    centre = (p + q0 - 1) / skill
    shift = 2 * Z**2 * (centre * noise1 - (1 - centre) * noise0)
    spread = p * (1 - p) / n_adj + (1 - centre) ** 2 * noise0 + centre**2 * noise1
    half = Z * spread**0.5 / skill

    def share(number: float) -> float:
        return min(1.0, max(0.0, number))

    return estimate(share(value), share(centre + shift - half), share(centre + shift + half))


# --- rendering ----------------------------------------------------------------------------


def _notes(report: ScoreAgreementReport, *, mock: bool) -> list[str]:
    notes = []
    if mock:
        notes.append(
            "The mock judge is a text heuristic, not an LLM: these numbers say nothing "
            "about a real judge."
        )
    if report.items < SMALL_SAMPLE:
        notes.append(
            f"Only {report.items} labelled row(s) were judged. Below about {SMALL_SAMPLE} the "
            "intervals are rough; label more rows before relying on them."
        )
    if report.failed:
        notes.append(
            f"{report.failed} labelled row(s) failed and are not scored. If hard rows fail more "
            "often, the agreement looks better than it is."
        )
    if report.rank_correlation is None:
        notes.append(
            "There is no rank correlation: it needs five rows, and scores that differ on both "
            "sides."
        )
    if report.human_ceiling is None:
        notes.append(
            "No row has more than one person's score, so there is no distance between people to "
            "compare the judge with."
        )
    if (passes := report.pass_rate) is not None:
        if passes.undecided:
            notes.append(
                f"{passes.undecided} row(s) had as many votes for a pass as against it, and are "
                "left out of the pass rate."
            )
        if passes.not_corrected:
            notes.append(f"The pass rate is not corrected. {passes.not_corrected}")
        if passes.corrected_rate is not None:
            notes.append(
                "The corrected pass rate assumes that the labelled rows are a random part of the "
                "same data. Don't compare two systems by rates that the same labels corrected: "
                "the comparison can come out reversed. Compare their runs instead."
            )
    return notes + panel_notes(report.members)


def score_agreement_rows(report: ScoreAgreementReport) -> list[tuple[str, str, str, str]]:
    """The findings as ``(measure, result, 95% interval, what to read it against)``."""

    def plain(name: str, e: Estimate, against: str) -> tuple[str, str, str, str]:
        return name, f"{e.value:.3f}", f"{e.ci_low:.3f} to {e.ci_high:.3f}", against

    def signed(name: str, e: Estimate, against: str) -> tuple[str, str, str, str]:
        return name, f"{e.value:+.3f}", f"{e.ci_low:+.3f} to {e.ci_high:+.3f}", against

    def percent(name: str, e: Estimate, against: str) -> tuple[str, str, str, str]:
        return name, f"{e.value:.1%}", f"{e.ci_low:.1%} to {e.ci_high:.1%}", against

    rows = []
    if report.rank_correlation:
        rows.append(
            signed("Rank correlation with people", report.rank_correlation, "0 is none, 1 perfect")
        )
    rows += [
        plain(
            "Mean distance to the human score",
            report.mean_error,
            f"always giving the average human score is {report.baseline_error:.3f} off",
        ),
        signed("Judge minus people", report.bias, "above 0 is lenient, below 0 harsh"),
    ]
    if report.weighted_kappa:
        rows.append(
            signed(
                f"Weighted kappa over {report.levels} levels",
                report.weighted_kappa,
                "0 is chance, 1 is perfect",
            )
        )
    if ceiling := report.human_ceiling:
        where = f"the {ceiling.items} rows with several scores"
        rows += [
            plain("Two people are apart by", ceiling.human, where),
            plain("The judge is off a person by", ceiling.judge, "the same rows"),
            signed("Distance, judge minus people", ceiling.gap, "0 is as good as one more person"),
        ]
    if report.members:
        best = report.members[0]
        rows += [
            plain("The panel's best member is off by", best.result, best.judge),
            signed("Closer thanks to the panel", best.panel_gain, "0 is no better than that one"),
        ]
    if passes := report.pass_rate:
        if passes.sensitivity:
            rows.append(
                percent(
                    "Passes what people pass",
                    passes.sensitivity,
                    f"{passes.human_passes} rows that people gave {passes.threshold:g} or more",
                )
            )
        if passes.specificity:
            rows.append(
                percent(
                    "Fails what people fail",
                    passes.specificity,
                    f"{passes.human_fails} rows that people gave less",
                )
            )
        if passes.judge_rate:
            rows.append(
                percent(
                    "Pass rate by the judge",
                    passes.judge_rate,
                    f"the {passes.unlabelled} rows without a label",
                )
            )
        if passes.corrected_rate:
            rows.append(
                percent(
                    "Corrected pass rate",
                    passes.corrected_rate,
                    "the same rows, without the judge's errors",
                )
            )
    return rows


def score_agreement_markdown(report: ScoreAgreementReport) -> str:
    """A self-contained Markdown report, ready to commit next to the dataset."""
    lines = [
        "# Judge agreement with human scores",
        "",
        *markdown_table(
            ("Setting", "Value"),
            ("Judge", report.judge),
            ("Prompt version", report.prompt_version or "-"),
            ("Criteria", ", ".join(report.criteria).replace("|", "\\|")),
            ("Labelled rows judged", f"{report.items} ({report.failed} failed)"),
            ("Human scores", str(report.votes)),
        ),
        "## Findings",
        "",
        "Every score is on a scale from 0 to 1.",
        "",
        *markdown_table(
            ("Measure", "Result", "95% interval", "Read it against"),
            *score_agreement_rows(report),
        ),
        *panel_table(report.members, "Mean distance", lambda e: f"{e.value:.3f}"),
    ]
    if report.notes:
        lines += ["## Notes", "", *(f"- {note}" for note in report.notes), ""]
    return "\n".join(lines)
