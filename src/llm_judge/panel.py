"""A panel of judges: every member judges, and their scores are averaged.

The members work separately, each with its own repairs and, if both orders are judged, its own
two orders. What they gave is kept in ``metadata["panel"]``, and a ``panel_split`` warning marks
an evaluation on which they disagree. If one member fails, so does the evaluation: an average
over fewer judges would not compare with the other rows.

More judges are not automatically better. Models tend to make the same mistakes, above all
models of one family, so a panel can do worse than its best member. Check it on your own labels:
:func:`llm_judge.human_agreement.measure_human_agreement` and
:func:`llm_judge.calibration.measure_score_agreement` report a panel next to its members.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from statistics import fmean
from typing import TYPE_CHECKING, Any, Generic, TypeVar

from .calls import in_context, track_calls, usage_entry
from .exceptions import LLMJudgeError
from .models import (
    Criterion,
    CriterionScore,
    EvaluationWarning,
    JudgeResult,
    PointwiseResult,
    PointwiseScore,
)
from .providers.base import judge_identity
from .providers.panel import member_label
from .providers.quota import QuotaExceededError
from .scoring import decide_winner, weighted_mean

if TYPE_CHECKING:
    from .judge import Judge

#: Overall scores of single outputs that are further apart than this, on the scale from 0 to 1,
#: count as a split. It is a quarter of the scale.
SPLIT_SCORES = 0.25

#: What each order of a comparison gave, by ``original`` and ``swapped``; empty for one order.
Orders = dict[str, dict[str, Any]]

_T = TypeVar("_T")


@dataclass(frozen=True)
class Vote(Generic[_T]):
    """What one member answered."""

    judge: Judge
    answer: _T
    about: dict[str, object]

    @property
    def label(self) -> str:
        return member_label(self.judge.provider)


def ask_members(members: Sequence[Judge], ask: Callable[[Judge], _T]) -> list[Vote[_T]]:
    """Every member's answer, asked for at the same time. Raises if one of them fails."""

    def work(member: Judge) -> Vote[_T]:
        started = time.perf_counter()
        with track_calls() as calls:
            answer = ask(member)
        about = {
            **judge_identity(member.provider),
            "latency_seconds": round(time.perf_counter() - started, 3),
            "usage": usage_entry(calls.usage(member.settings)),
        }
        return Vote(member, answer, about)

    with ThreadPoolExecutor(len(members), thread_name_prefix="llm-judge-panel") as pool:
        futures = [pool.submit(in_context(work), member) for member in members]
    failed = [(m, e) for m, f in zip(members, futures, strict=True) if (e := f.exception())]
    if failed:
        # A spent quota stops a whole run, so it goes before an error of one row.
        failed.sort(key=lambda pair: not isinstance(pair[1], QuotaExceededError))
        member, error = failed[0]
        label = member_label(member.provider)
        # Not twice: a provider may raise the error object that it raised the last time.
        if isinstance(error, LLMJudgeError) and not str(error).startswith(f"{label}: "):
            error.args = (f"{label}: {error}",)
        raise error
    return [future.result() for future in futures]


def merge_pairwise(
    votes: Sequence[Vote[tuple[JudgeResult, Orders]]],
    criteria: list[Criterion],
    tie_margin: float,
    warnings: list[EvaluationWarning],
) -> tuple[JudgeResult, dict[str, object]]:
    """The panel's verdict on two outputs, and what its members said for the metadata."""
    results = [vote.answer[0] for vote in votes]
    merged = []
    for i, crit in enumerate(criteria):
        given = [result.criteria[i] for result in results]
        a = round(fmean(score.output_a_score for score in given), 2)
        b = round(fmean(score.output_b_score for score in given), 2)
        merged.append(
            CriterionScore(
                criterion=crit.name,
                output_a_score=a,
                output_b_score=b,
                output_a_explanation=_quotes(votes, [s.output_a_explanation for s in given]),
                output_b_explanation=_quotes(votes, [s.output_b_explanation for s in given]),
                winner=decide_winner(crit.normalise(a), crit.normalise(b), tie_margin),
            )
        )
    weights = [crit.weight for crit in criteria]
    pairs = list(zip(criteria, merged, strict=True))
    overall_a = weighted_mean([c.normalise(s.output_a_score) for c, s in pairs], weights)
    overall_b = weighted_mean([c.normalise(s.output_b_score) for c, s in pairs], weights)
    verdict = JudgeResult(
        criteria=merged,
        overall_winner=decide_winner(overall_a, overall_b, tie_margin),
        overall_comment=_quotes(votes, [result.overall_comment for result in results]),
        overall_score_a=round(overall_a, 4),
        overall_score_b=round(overall_b, 4),
    )
    if len({result.overall_winner for result in results}) > 1:
        said = ", ".join(f"{v.answer[0].overall_winner.value} by {v.label}" for v in votes)
        warnings.append(_split(f"The members of the panel disagree: {said}."))

    details: dict[str, object] = {}
    orders = [vote.answer[1] for vote in votes]
    if all(orders):
        details["runs"] = {
            order: _mean_verdict([runs[order] for runs in orders], tie_margin)
            for order in ("original", "swapped")
        }
    details["panel"] = [
        {**vote.about, **verdict_summary(result), **({"runs": runs} if runs else {})}
        for vote, result, runs in zip(votes, results, orders, strict=True)
    ]
    return verdict, details


def merge_pointwise(
    votes: Sequence[Vote[PointwiseResult]],
    criteria: list[Criterion],
    warnings: list[EvaluationWarning],
) -> tuple[PointwiseResult, dict[str, object]]:
    """The panel's grade of one output, and what its members gave for the metadata."""
    results = [vote.answer for vote in votes]
    scores = []
    for i, crit in enumerate(criteria):
        given = [result.criteria[i] for result in results]
        scores.append(
            PointwiseScore(
                criterion=crit.name,
                score=round(fmean(score.score for score in given), 2),
                explanation=_quotes(votes, [score.explanation for score in given]),
            )
        )
    overall = weighted_mean(
        [c.normalise(s.score) for c, s in zip(criteria, scores, strict=True)],
        [c.weight for c in criteria],
    )
    grades = [result.overall_score or 0.0 for result in results]
    if max(grades) - min(grades) > SPLIT_SCORES + 1e-9:
        said = ", ".join(f"{g:.2f} by {v.label}" for g, v in zip(grades, votes, strict=True))
        warnings.append(_split(f"The members of the panel score far apart: {said}."))
    grade = PointwiseResult(
        criteria=scores,
        overall_score=round(overall, 4),
        feedback=_quotes(votes, [result.feedback for result in results]),
        missing_information=_distinct(result.missing_information for result in results),
        unsupported_claims=_distinct(result.unsupported_claims for result in results),
    )
    return grade, {
        "panel": [
            {**vote.about, "overall_score": result.overall_score}
            for vote, result in zip(votes, results, strict=True)
        ]
    }


def named_warnings(
    vote: Vote[Any], warnings: Sequence[EvaluationWarning]
) -> list[EvaluationWarning]:
    """A member's own warnings, with its name in front."""
    return [w.model_copy(update={"message": f"{vote.label}: {w.message}"}) for w in warnings]


def verdict_summary(result: JudgeResult) -> dict[str, object]:
    """The verdict without its reasons, for the metadata of a result merged from several."""
    return {
        "overall_winner": result.overall_winner.value,
        "overall_score_a": result.overall_score_a,
        "overall_score_b": result.overall_score_b,
    }


def _mean_verdict(runs: Sequence[dict[str, Any]], tie_margin: float) -> dict[str, object]:
    a = fmean(run["overall_score_a"] for run in runs)
    b = fmean(run["overall_score_b"] for run in runs)
    return {
        "overall_winner": decide_winner(a, b, tie_margin).value,
        "overall_score_a": round(a, 4),
        "overall_score_b": round(b, 4),
    }


def _split(message: str) -> EvaluationWarning:
    return EvaluationWarning(code="panel_split", message=message)


def _quotes(votes: Sequence[Vote[Any]], texts: Sequence[str]) -> str:
    """Each member's text on a line of its own, after its name."""
    return "\n".join(f"[{v.label}] {text}" for v, text in zip(votes, texts, strict=True) if text)


def _distinct(lists: Iterable[list[str]]) -> list[str]:
    return list(dict.fromkeys(text for texts in lists for text in texts))
