"""How far a judge can be trusted: its verdicts measured against human labels.

:func:`measure_human_agreement` takes the outcomes of a pairwise dataset run
whose records carry ``human_winner`` and answers four questions:

* **Does the judge agree with people?** Agreement over every human vote, over
  the votes where neither side called a tie, and Cohen's kappa, next to the
  baseline of always answering the most common label.
* **How well could it do?** Where an item has several votes, how often two
  people agree with each other, and how often the judge does on the same items.
* **Does the order matter?** With both orders judged (``JUDGE_MITIGATE_POSITION_BIAS``),
  how often the verdict changes, whether the first slot is favoured, and what
  averaging the two orders gains.
* **Does length matter?** How often the judge picks the longer answer, compared
  with how often people pick it. Longer answers are often better, so only the
  difference between the two is evidence of bias.

Items are the unit of evidence. Several votes on one item are not independent,
so every interval treats an item's votes as one cluster. Rates get a Wilson
interval on the effective number of votes, which stays honest for small samples
and for rates near 0 or 1. Kappa and differences get a percentile bootstrap over
items.

The numbers describe this judge, prompt, criteria and dataset. They don't carry
over to another task.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from statistics import fmean
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

from .datasets import PairwiseRecord, RowOutcome
from .diagnostics import related_models
from .estimates import Estimate, bootstrap, rate
from .exceptions import ValidationError
from .metrics import count_words
from .models import JudgeResult, PointwiseResult, Winner
from .scoring import decide_winner

if TYPE_CHECKING:
    from .experiments import StoredRow

LABELS = ("A", "B", "tie")
DEFAULT_RESAMPLES = 2000
#: Labelled rows below which an interval is only a rough guide.
SMALL_SAMPLE = 30
_TIE_MARGINS = (0.0, 0.02, 0.04, 0.06, 0.08, 0.1, 0.15, 0.2)


class HumanCeiling(BaseModel):
    """Items with several votes: how often people agree with each other, and the judge with them.

    Both rates are averages over the same items, so they compare directly. Equal rates
    mean the judge matches a person as well as another person does. It can do better:
    where votes split A, A, B, two people agree in one pair of three, while a judge that
    answers A matches two votes of three.
    """

    items: int
    human: Estimate
    judge: Estimate
    #: ``judge - human``.
    gap: Estimate


class PositionCheck(BaseModel):
    """What changed when each pair was also judged with the outputs swapped."""

    items: int
    #: The verdict differed between the two orders in any way.
    flip_rate: Estimate
    #: The judge picked A in one order and B in the other.
    reversal_rate: Estimate
    #: Among verdicts that picked a side, how often it was the output shown first.
    #: Every pair is shown both ways, so 0.5 means no preference. None if all were ties.
    first_position_rate: Estimate | None = None
    #: Agreement with the human votes when only one order is judged.
    single_order_agreement: Estimate
    #: Agreement of the averaged verdict minus ``single_order_agreement``.
    both_orders_gain: Estimate


class LengthCheck(BaseModel):
    """How often the longer answer (in words) won, for the judge and for people.

    Counted over the votes where both picked a side and the lengths differ.
    """

    votes: int
    judge_longer_rate: Estimate
    #: Also the agreement a rule of "always pick the longer answer" would reach.
    human_longer_rate: Estimate
    #: ``judge_longer_rate - human_longer_rate``.
    excess: Estimate


class TieMarginPoint(BaseModel):
    """Agreement if the stored scores were turned into winners with this tie margin.

    The point of the run's own margin has the verdicts of the run.
    """

    tie_margin: float
    agreement: float
    cohen_kappa: float | None
    judge_tie_rate: float
    #: True for the margin the run used.
    current: bool = False


class PanelMember(BaseModel):
    """One judge of a panel, measured on the same labels as the panel."""

    judge: str
    #: Its agreement with the human votes or, for graded data, its mean distance to their scores.
    result: Estimate
    #: How much better the panel did than this member alone: above 0, the panel is better.
    panel_gain: Estimate


class HumanAgreementReport(BaseModel):
    """The result of :func:`measure_human_agreement`."""

    #: ``provider/model``, and the prompt and criteria it judged with.
    judge: str
    prompt_version: str | None = None
    criteria: list[str] = Field(default_factory=list)
    #: Labelled rows that were judged, and the human votes on them.
    items: int
    votes: int
    unlabelled: int = 0
    failed: int = 0
    #: Share of all human votes (ties included) that the verdict matches.
    agreement: Estimate
    #: The same over votes where neither the judge nor the human said tie.
    agreement_without_ties: Estimate | None = None
    votes_without_ties: int = 0
    #: None when it is undefined because every label is the same.
    cohen_kappa: Estimate | None = None
    #: The most common human label, and the agreement of always answering it.
    majority_label: str
    majority_baseline: float
    #: Votes by human label, then by the judge's verdict.
    confusion: dict[str, dict[str, int]]
    human_ceiling: HumanCeiling | None = None
    position: PositionCheck | None = None
    length: LengthCheck | None = None
    #: The members of a panel on their own, the best first. Empty for a single judge.
    members: list[PanelMember] = Field(default_factory=list)
    tie_margins: list[TieMarginPoint] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class LabelAgreement(BaseModel):
    """How often the verdicts of a recorded run match its human labels."""

    rows: int
    votes: int
    #: Share of all human votes (ties included) that the verdict matches.
    agreement: Estimate
    #: The most common human label, and the agreement of always answering it.
    majority_label: str
    majority_baseline: float


@dataclass(frozen=True)
class _Item:
    votes: tuple[str, ...]
    verdict: str
    score_a: float
    score_b: float
    #: Verdicts in the original and swapped order, when both were judged.
    orders: tuple[str, str] | None
    #: The label of the longer output, or None when the lengths are equal.
    longer: str | None

    def matches(self, verdict: str) -> int:
        return self.votes.count(verdict)


def measure_human_agreement(
    outcomes: Sequence[RowOutcome],
    *,
    tie_margin: float | None = None,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = 0,
) -> HumanAgreementReport:
    """Score a pairwise run against the ``human_winner`` labels of its records.

    ``tie_margin`` is the margin the run used; it marks that point in
    ``tie_margins``. Rows that failed or carry no label are counted, not scored.
    Raises :class:`~llm_judge.exceptions.ValidationError` when nothing is left
    to score.
    """
    items: list[_Item] = []
    results: list[JudgeResult] = []
    errors: list[str] = []
    unlabelled = 0
    for outcome in outcomes:
        record = outcome.record
        if not isinstance(record, PairwiseRecord):
            raise ValidationError(
                "Agreement with human labels needs a pairwise dataset. For graded ones, see "
                "llm_judge.calibration.measure_score_agreement."
            )
        if not record.human_votes:
            unlabelled += 1
        elif not outcome.ok or not isinstance(outcome.result, JudgeResult):
            errors.append(outcome.error or "no result")
        else:
            items.append(_item(record, outcome.result))
            results.append(outcome.result)
    if errors and not items:
        raise ValidationError(f"All {len(errors)} labelled row(s) failed. First error: {errors[0]}")
    if not items:
        raise ValidationError(
            "No judged row has a human label. Add a human_winner column with A, B or tie."
        )

    judges = sorted({judge_name(result) for result in results})
    prompt_version = results[0].metadata.get("prompt_version")
    votes = Counter(vote for item in items for vote in item.votes)
    total = votes.total()
    majority_label = max(LABELS, key=lambda label: votes[label])
    decisive = [(i, _decisive(i)) for i in items if i.verdict != "tie" and _decisive(i)]
    kappa_counts = [_kappa_counts(item, item.verdict) for item in items]
    report = HumanAgreementReport(
        judge=", ".join(judges),
        prompt_version=None if prompt_version is None else str(prompt_version),
        criteria=[c.criterion for c in results[0].criteria],
        items=len(items),
        votes=total,
        unlabelled=unlabelled,
        failed=len(errors),
        agreement=rate([(i.matches(i.verdict), len(i.votes)) for i in items]),
        agreement_without_ties=(
            rate([(i.matches(i.verdict), n) for i, n in decisive]) if decisive else None
        ),
        votes_without_ties=sum(n for _, n in decisive),
        cohen_kappa=bootstrap(
            len(items), lambda index: _kappa([kappa_counts[i] for i in index]), resamples, seed
        ),
        majority_label=majority_label,
        majority_baseline=round(votes[majority_label] / total, 4),
        confusion={
            human: {
                verdict: sum(i.matches(human) for i in items if i.verdict == verdict)
                for verdict in LABELS
            }
            for human in LABELS
        },
        human_ceiling=_human_ceiling(items, resamples, seed),
        position=_position(items, resamples, seed),
        length=_length(items, resamples, seed),
        members=_members(items, results, resamples, seed),
        tie_margins=_tie_margins(items, tie_margin),
    )
    report.notes = _notes(report, mock=any(name.startswith("mock/") for name in judges))
    return report


def agreement_with_labels(rows: Sequence[StoredRow]) -> LabelAgreement | None:
    """The first figure of :func:`measure_human_agreement`, for the rows of a recorded run.

    None when no judged row has a label. The other figures need the texts, which a run
    doesn't store by default.
    """
    matches: list[tuple[float, int]] = []
    votes = Counter[str]()
    for row in rows:
        labels = str(row.flat.get("human_winner") or "").split("|")
        if row.ok and row.overall_winner and labels != [""]:
            matches.append((labels.count(row.overall_winner), len(labels)))
            votes.update(labels)
    if not matches:
        return None
    majority_label = max(LABELS, key=lambda label: votes[label])
    return LabelAgreement(
        rows=len(matches),
        votes=votes.total(),
        agreement=rate(matches),
        majority_label=majority_label,
        majority_baseline=round(votes[majority_label] / votes.total(), 4),
    )


def _item(record: PairwiseRecord, result: JudgeResult) -> _Item:
    words_a, words_b = count_words(record.output_a), count_words(record.output_b)
    runs = result.metadata.get("runs")
    orders = None
    if isinstance(runs, dict):
        orders = (
            str(runs["original"]["overall_winner"]),
            str(runs["swapped"]["overall_winner"]),
        )
    return _Item(
        votes=record.human_votes,
        verdict=result.overall_winner.value,
        score_a=result.overall_score_a or 0.0,
        score_b=result.overall_score_b or 0.0,
        orders=orders,
        longer=None if words_a == words_b else "A" if words_a > words_b else "B",
    )


def judge_name(result: JudgeResult | PointwiseResult) -> str:
    """``provider/model`` of the judge that answered."""
    judge = result.metadata.get("judge")
    if not isinstance(judge, dict):
        return "unknown"
    return f"{judge.get('provider')}/{judge.get('model')}"


def _decisive(item: _Item) -> int:
    """How many of the item's human votes picked a side."""
    return len(item.votes) - item.matches("tie")


def _per_vote(gains: Sequence[float], votes: Sequence[int], resamples: int, seed: int) -> Estimate:
    """The gain per vote, where each item has a total gain over its votes."""
    found = bootstrap(
        len(votes),
        lambda index: sum([gains[i] for i in index]) / sum([votes[i] for i in index]),
        resamples,
        seed,
    )
    assert found is not None  # every item has at least one vote
    return found


# --- the separate questions ---------------------------------------------------------------


def _human_ceiling(items: list[_Item], resamples: int, seed: int) -> HumanCeiling | None:
    human, judge = [], []
    for item in items:
        n = len(item.votes)
        if n < 2:
            continue
        agreeing = sum(count * (count - 1) for count in Counter(item.votes).values())
        human.append(agreeing / (n * (n - 1)))
        judge.append(item.matches(item.verdict) / n)
    if not human:
        return None
    gap = bootstrap(
        len(human), lambda index: fmean([judge[i] - human[i] for i in index]), resamples, seed
    )
    assert gap is not None  # a mean is always defined
    return HumanCeiling(
        items=len(human),
        human=rate([(value, 1) for value in human]),
        judge=rate([(value, 1) for value in judge]),
        gap=gap,
    )


def _position(items: list[_Item], resamples: int, seed: int) -> PositionCheck | None:
    pairs = [(item, item.orders) for item in items if item.orders]
    if not pairs:
        return None
    first_picks = []
    single, gains, votes = [], [], []
    for item, (original, swapped) in pairs:
        # Output A is shown first in the original order, and B in the swapped one.
        first = (original == "A") + (swapped == "B")
        first_picks.append((first, (original != "tie") + (swapped != "tie")))
        one_order = (item.matches(original) + item.matches(swapped)) / 2
        single.append((one_order, len(item.votes)))
        gains.append(item.matches(item.verdict) - one_order)
        votes.append(len(item.votes))
    picks = [(first, sides) for first, sides in first_picks if sides]
    return PositionCheck(
        items=len(pairs),
        flip_rate=rate([(original != swapped, 1) for _, (original, swapped) in pairs]),
        reversal_rate=rate([({*orders} == {"A", "B"}, 1) for _, orders in pairs]),
        first_position_rate=rate(picks) if picks else None,
        single_order_agreement=rate(single),
        both_orders_gain=_per_vote(gains, votes, resamples, seed),
    )


def panel_answers(metadata: Sequence[Mapping[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """What each member of a panel said, result by result, from the metadata of the results.

    Empty unless the same panel judged all of them.
    """
    rows = [
        {f"{entry['provider']}/{entry['model']}": entry for entry in data.get("panel") or []}
        for data in metadata
    ]
    if not rows or any(row.keys() != rows[0].keys() for row in rows):
        return {}
    return {judge: [row[judge] for row in rows] for judge in rows[0]}


def panel_notes(members: Sequence[PanelMember]) -> list[str]:
    """What to know before reading the members' figures."""
    if not members:
        return []
    notes = [
        f"The best of the {len(members)} members was found on these same labels, which flatters "
        "it a little."
    ]
    if related := related_models([member.judge for member in members]):
        notes.append(
            f"The panel has related models ({', '.join(related)}). They tend to make the same "
            "mistakes, so they count for less than separate opinions."
        )
    return notes


def _members(
    items: list[_Item], results: list[JudgeResult], resamples: int, seed: int
) -> list[PanelMember]:
    """How each member of a panel agrees with people, and what the panel adds to it."""
    votes = [len(item.votes) for item in items]
    members = []
    for judge, answers in panel_answers([result.metadata for result in results]).items():
        matches = [i.matches(a["overall_winner"]) for i, a in zip(items, answers, strict=True)]
        gains = [i.matches(i.verdict) - m for i, m in zip(items, matches, strict=True)]
        members.append(
            PanelMember(
                judge=judge,
                result=rate(list(zip(matches, votes, strict=True))),
                panel_gain=_per_vote(gains, votes, resamples, seed),
            )
        )
    return sorted(members, key=lambda member: -member.result.value)


def _length(items: list[_Item], resamples: int, seed: int) -> LengthCheck | None:
    judge, human, votes = [], [], []
    for item in items:
        sides = _decisive(item)
        if item.longer is None or item.verdict == "tie" or not sides:
            continue
        judge.append(sides if item.verdict == item.longer else 0)
        human.append(item.matches(item.longer))
        votes.append(sides)
    if not votes:
        return None
    more = [j - h for j, h in zip(judge, human, strict=True)]
    return LengthCheck(
        votes=sum(votes),
        judge_longer_rate=rate(list(zip(judge, votes, strict=True))),
        human_longer_rate=rate(list(zip(human, votes, strict=True))),
        excess=_per_vote(more, votes, resamples, seed),
    )


def _tie_margins(items: list[_Item], current: float | None) -> list[TieMarginPoint]:
    margins = {*_TIE_MARGINS} if current is None else {*_TIE_MARGINS, current}
    votes = sum(len(item.votes) for item in items)
    points = []
    for margin in sorted(margins):
        # At its own margin the run is the answer. A stored score has four decimals, which
        # can turn a gap that was just above the margin into a tie.
        verdicts = [
            i.verdict if margin == current else decide_winner(i.score_a, i.score_b, margin).value
            for i in items
        ]
        pairs = list(zip(items, verdicts, strict=True))
        kappa = _kappa([_kappa_counts(item, verdict) for item, verdict in pairs])
        points.append(
            TieMarginPoint(
                tie_margin=margin,
                agreement=round(sum(item.matches(v) for item, v in pairs) / votes, 4),
                cohen_kappa=None if kappa is None else round(kappa, 4),
                judge_tie_rate=round(verdicts.count(Winner.TIE.value) / len(items), 4),
                current=margin == current,
            )
        )
    return points


def _notes(report: HumanAgreementReport, *, mock: bool) -> list[str]:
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
    if report.position is None:
        notes.append("Each pair was judged in one order only, so position bias was not measured.")
    if report.human_ceiling is None:
        notes.append(
            "No row has more than one human vote, so there is no human-to-human agreement to "
            "compare the judge with."
        )
    if report.cohen_kappa is None:
        notes.append("Cohen's kappa is undefined: the judge and the labels never vary.")
    return notes + panel_notes(report.members)


# --- rendering ----------------------------------------------------------------------------


def human_agreement_rows(report: HumanAgreementReport) -> list[tuple[str, str, str, str]]:
    """The findings as ``(measure, result, 95% interval, what to read it against)``."""

    def percent(name: str, estimate: Estimate, against: str) -> tuple[str, str, str, str]:
        interval = f"{estimate.ci_low:.1%} to {estimate.ci_high:.1%}"
        return name, f"{estimate.value:.1%}", interval, against

    def points(name: str, estimate: Estimate, against: str) -> tuple[str, str, str, str]:
        value, low, high = (
            f"{100 * number:+.1f}" for number in (estimate.value, estimate.ci_low, estimate.ci_high)
        )
        return name, f"{value} points", f"{low} to {high}", against

    rows = [
        percent(
            "Agreement with human votes",
            report.agreement,
            f'always answering "{report.majority_label}" scores {report.majority_baseline:.1%}',
        )
    ]
    if report.agreement_without_ties:
        rows.append(
            percent(
                "Agreement where neither side said tie",
                report.agreement_without_ties,
                f"{report.votes_without_ties} of {report.votes} votes; a coin flip scores 50%",
            )
        )
    if report.cohen_kappa:
        kappa = report.cohen_kappa
        rows.append(
            (
                "Cohen's kappa",
                f"{kappa.value:+.2f}",
                f"{kappa.ci_low:+.2f} to {kappa.ci_high:+.2f}",
                "0 is chance, 1 is perfect",
            )
        )
    if ceiling := report.human_ceiling:
        where = f"the {ceiling.items} rows with several votes"
        rows += [
            percent("Two people agree with each other", ceiling.human, where),
            percent("The judge agrees with a person", ceiling.judge, "the same rows"),
            points("Judge minus people", ceiling.gap, "0 is as good as one more person"),
        ]
    if position := report.position:
        rows += [
            percent(
                "Verdict changed when the order was swapped",
                position.flip_rate,
                f"A and B traded places in {position.reversal_rate.value:.1%}",
            )
        ]
        if position.first_position_rate:
            rows.append(
                percent(
                    "Picked the output shown first",
                    position.first_position_rate,
                    "50% is no preference",
                )
            )
        rows.append(
            points(
                "Gain from judging both orders",
                position.both_orders_gain,
                f"one order alone agrees {position.single_order_agreement.value:.1%}",
            )
        )
    if report.members:
        best = report.members[0]
        rows += [
            percent("The panel's best member alone", best.result, best.judge),
            points("Gain from the panel", best.panel_gain, "0 is no better than that member"),
        ]
    if length := report.length:
        rows += [
            percent(
                "Judge picked the longer answer",
                length.judge_longer_rate,
                f"people did in {length.human_longer_rate.value:.1%} of these {length.votes} votes",
            ),
            points("Length bias, judge minus people", length.excess, "0 is no bias"),
        ]
    return rows


def markdown_table(*rows: Sequence[str]) -> list[str]:
    """The lines of a Markdown table whose first row is its header."""
    header, *body = (f"| {' | '.join(row)} |" for row in rows)
    return [header, "|" + "---|" * len(rows[0]), *body, ""]


def panel_table(
    members: Sequence[PanelMember], measure: str, show: Callable[[Estimate], str]
) -> list[str]:
    """The Markdown section about the members of a panel, or nothing without one."""
    if not members:
        return []
    return [
        "## Members of the panel",
        "",
        "Each member on its own, and how much better the panel did, with its 95% interval.",
        "",
        *markdown_table(
            ("Judge", measure, "The panel is better by"),
            *(
                (
                    m.judge,
                    show(m.result),
                    f"{m.panel_gain.value:+.3f} "
                    f"({m.panel_gain.ci_low:+.3f} to {m.panel_gain.ci_high:+.3f})",
                )
                for m in members
            ),
        ),
    ]


def human_agreement_markdown(report: HumanAgreementReport) -> str:
    """A self-contained Markdown report, ready to commit next to the dataset."""
    lines = [
        "# Judge agreement with human labels",
        "",
        *markdown_table(
            ("Setting", "Value"),
            ("Judge", report.judge),
            ("Prompt version", report.prompt_version or "-"),
            ("Criteria", ", ".join(report.criteria).replace("|", "\\|")),
            ("Labelled rows judged", f"{report.items} ({report.failed} failed)"),
            ("Human votes", str(report.votes)),
        ),
        "## Findings",
        "",
        *markdown_table(
            ("Measure", "Result", "95% interval", "Read it against"),
            *human_agreement_rows(report),
        ),
        *panel_table(report.members, "Agreement", lambda e: f"{e.value:.1%}"),
        "## Verdicts",
        "",
        "Human votes (rows) by the judge's verdict (columns).",
        "",
        *markdown_table(
            ("Human", *(f"Judge {label}" for label in LABELS)),
            *(
                (human, *(str(report.confusion[human][label]) for label in LABELS))
                for human in LABELS
            ),
        ),
        "## Tie margin",
        "",
        "The same stored scores, turned into winners with other values of `JUDGE_TIE_MARGIN`. "
        "Choosing the best margin here and quoting its agreement overstates it: confirm the "
        "choice on rows you didn't use to make it.",
        "",
        *markdown_table(
            ("Tie margin", "Agreement", "Cohen's kappa", "Judge ties"),
            *(
                (
                    f"{p.tie_margin:g}{' (this run)' if p.current else ''}",
                    f"{p.agreement:.1%}",
                    "-" if p.cohen_kappa is None else f"{p.cohen_kappa:+.2f}",
                    f"{p.judge_tie_rate:.1%}",
                )
                for p in report.tie_margins
            ),
        ),
    ]
    if report.notes:
        lines += ["## Notes", "", *(f"- {note}" for note in report.notes), ""]
    return "\n".join(lines)


# --- estimators ---------------------------------------------------------------------------


def _kappa_counts(item: _Item, verdict: str) -> tuple[int, ...]:
    """Per item: matches, then the human and the judge label counts."""
    n = len(item.votes)
    return (
        item.matches(verdict),
        *(item.matches(label) for label in LABELS),
        *(n if verdict == label else 0 for label in LABELS),
    )


def _kappa(counts: Sequence[tuple[int, ...]]) -> float | None:
    """Cohen's kappa over votes, or None when neither side varies."""
    matches, *marginals = (sum(column) for column in zip(*counts, strict=True))
    human, judge = marginals[:3], marginals[3:]
    n = sum(human)
    expected = sum(h * j for h, j in zip(human, judge, strict=True)) / n**2
    if expected == 1:
        return None
    return (matches / n - expected) / (1 - expected)
