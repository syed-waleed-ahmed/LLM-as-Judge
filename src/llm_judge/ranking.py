"""Multi-candidate ranking: compare two or more outputs and build a leaderboard.

Two strategies are available:

* ``"round_robin"`` judges every pair of candidates head to head with the
  pairwise judge: n(n-1)/2 comparisons, doubled when position-bias mitigation
  is on. Candidates are ranked by win rate (a tie counts as half a win), with
  ties broken by the mean normalised overall score. Presentation order
  alternates across pairs, so no candidate is always shown first.
* ``"pointwise"`` grades each candidate independently (n calls) and ranks by
  overall score. It's cheaper but less discriminative than head-to-head
  comparison.

Individual comparison failures are isolated. They're recorded, reported as
warnings, and excluded from the standings. Ranking fails only if every
comparison fails.
"""

from __future__ import annotations

import itertools
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from .calls import in_context, track_calls
from .criteria import CriteriaInput, reference_criteria_warning
from .exceptions import LLMJudgeError, ValidationError
from .models import (
    Criterion,
    EvaluationWarning,
    PairwiseMatch,
    PointwiseResult,
    RankedCandidate,
    RankingResult,
    Winner,
)
from .prompts import PROMPT_VERSION
from .providers.base import judge_identity

if TYPE_CHECKING:
    from .judge import Judge

Strategy = Literal["round_robin", "pointwise"]

# Scores are compared to this precision when deciding whether two candidates
# share a rank.
_RANK_PRECISION = 6
# The score of a match carries four decimals, so the mean of a candidate's scores is known
# to half a unit of the last one. Two means that are closer than a whole unit may be one
# number that was rounded in two ways: 0.7778 and 0.3333 average 0.55555, twice 0.5556
# average 0.5556, and both are 5/9.
_SCORE_UNIT = 1e-4 - 1e-9


@dataclass
class _Standing:
    """A candidate's results over its matches in a round robin."""

    wins: int = 0
    losses: int = 0
    ties: int = 0
    overall_scores: list[float] = field(default_factory=list)

    @property
    def played(self) -> int:
        return self.wins + self.losses + self.ties

    @property
    def win_rate(self) -> float:
        """Share of the matches won, a tie counting as half a win."""
        return (self.wins + 0.5 * self.ties) / self.played

    @property
    def mean_overall_score(self) -> float | None:
        if not self.overall_scores:
            return None
        return sum(self.overall_scores) / len(self.overall_scores)


def normalise_candidates(candidates: Mapping[str, str] | Sequence[str]) -> dict[str, str]:
    """Accept ``{"id": text}`` or a list of texts (ids become "1", "2", ...)."""
    if isinstance(candidates, Mapping):
        items = {str(k).strip(): v for k, v in candidates.items()}
        if any(not k for k in items):
            raise ValidationError("Candidate ids must be non-empty.")
        if len(items) != len(candidates):
            raise ValidationError("Candidate ids must be unique after trimming whitespace.")
        if "tie" in items:
            raise ValidationError("A candidate can't be called 'tie': results use it for a draw.")
        return items
    if isinstance(candidates, str):
        raise ValidationError("Pass candidates as a list of texts or a {id: text} mapping.")
    return {str(i): text for i, text in enumerate(candidates, start=1)}


def _assign_ranks(rows: list[tuple[str, float, float | None]]) -> dict[str, int]:
    """Competition ranking ("1224") over (candidate, score, tie-break) rows."""

    def key(row: tuple[str, float, float | None]) -> tuple[float, float]:
        return (round(row[1], _RANK_PRECISION), row[2] or 0.0)

    ordered = sorted(rows, key=key, reverse=True)
    ranks: dict[str, int] = {}
    first: tuple[float, float] | None = None  # of the candidates that share the current rank
    for position, row in enumerate(ordered, start=1):
        score, mean = key(row)
        if first is not None and score == first[0] and first[1] - mean < _SCORE_UNIT:
            ranks[row[0]] = ranks[ordered[position - 2][0]]
        else:
            ranks[row[0]] = position
            first = (score, mean)
    return ranks


def run_ranking(
    judge: Judge,
    task_description: str,
    candidates: Mapping[str, str] | Sequence[str],
    criteria: CriteriaInput,
    *,
    strategy: Strategy = "round_robin",
    candidate_models: Mapping[str, str | None] | None = None,
    max_workers: int | None = None,
    instructions: str | None = None,
) -> RankingResult:
    """Rank candidates for ``task_description``; see :meth:`Judge.rank`."""
    texts = normalise_candidates(candidates)
    limit = judge.settings.max_candidates
    if not 2 <= len(texts) <= limit:
        raise ValidationError(f"Ranking needs between 2 and {limit} candidates, got {len(texts)}.")
    # By the id as normalise_candidates() reads it: trimmed, and text for a number.
    models = {str(cid).strip(): model for cid, model in (candidate_models or {}).items()}
    if len(models) != len(candidate_models or {}):
        raise ValidationError("candidate_models names a candidate twice after trimming whitespace.")
    unknown = sorted(set(models) - set(texts))
    if unknown:
        raise ValidationError(f"candidate_models names unknown candidates: {unknown}")
    resolved = judge.resolve_criteria(criteria)
    # Validate every text up front so a bad candidate fails fast, not mid-tournament. A text
    # that is cut for the judge is named here once: the leaderboard is read without its matches.
    input_warnings: list[EvaluationWarning] = []
    judge.validate_text("task_description", task_description, input_warnings)
    for cid, text in texts.items():
        judge.validate_text(f"candidate '{cid}'", text, input_warnings)
    workers = max_workers or judge.settings.batch_max_workers
    instructions = judge.validate_instructions(instructions, input_warnings)
    if flag := reference_criteria_warning(resolved):
        input_warnings.append(flag)

    if strategy not in ("round_robin", "pointwise"):
        raise ValidationError(f"Unknown ranking strategy '{strategy}'.")
    play = _round_robin if strategy == "round_robin" else _pointwise

    started = time.perf_counter()
    with track_calls() as calls:
        result = play(judge, task_description, texts, resolved, models, workers, instructions)

    result.metadata = {
        "judge": judge_identity(judge.provider),
        "candidates": {cid: {"model": models.get(cid)} for cid in texts},
        "prompt_version": PROMPT_VERSION,
        "position_bias_mitigated": judge.settings.mitigate_position_bias,
        "latency_seconds": round(time.perf_counter() - started, 3),
        **calls.metadata(judge.settings),
    }
    if instructions:
        result.metadata["instructions"] = instructions
    result.warnings = input_warnings + calls.warnings() + result.warnings
    return result


def _leaderboard(
    rows: list[tuple[str, float, float | None]],
    models: dict[str, str | None],
    standings: Mapping[str, _Standing] | None = None,
) -> list[RankedCandidate]:
    """The candidates best first, from (candidate, score, mean overall score) rows."""
    ranks = _assign_ranks(rows)
    entries = []
    for cid, score, mean in rows:
        standing = standings[cid] if standings else _Standing()
        entries.append(
            RankedCandidate(
                candidate=cid,
                rank=ranks[cid],
                score=round(score, 4),
                mean_overall_score=None if mean is None else round(mean, 4),
                wins=standing.wins,
                losses=standing.losses,
                ties=standing.ties,
                model=models.get(cid),
            )
        )
    return sorted(entries, key=lambda entry: (entry.rank, entry.candidate))


def _standings(ids: Sequence[str], matches: Sequence[PairwiseMatch]) -> dict[str, _Standing]:
    """Wins, losses, ties and scores of every candidate over the matches that worked."""
    standings = {cid: _Standing() for cid in ids}
    for match in matches:
        if match.error:
            continue
        a, b = standings[match.candidate_a], standings[match.candidate_b]
        if match.winner == "tie":
            a.ties += 1
            b.ties += 1
        elif match.winner == match.candidate_a:
            a.wins += 1
            b.losses += 1
        else:
            b.wins += 1
            a.losses += 1
        if match.overall_score_a is not None:
            a.overall_scores.append(match.overall_score_a)
        if match.overall_score_b is not None:
            b.overall_scores.append(match.overall_score_b)
    return standings


def _round_robin(
    judge: Judge,
    task: str,
    texts: dict[str, str],
    criteria: list[Criterion],
    models: dict[str, str | None],
    workers: int,
    instructions: str | None = None,
) -> RankingResult:
    ids = list(texts)

    def play(pair: tuple[int, int]) -> PairwiseMatch:
        i, j = pair
        a, b = ids[i], ids[j]
        # Alternate who is shown first so position bias doesn't systematically
        # favour candidates that appear early in the list.
        first, second = (b, a) if (i + j) % 2 else (a, b)
        try:
            judged = judge.evaluate(
                task,
                texts[first],
                texts[second],
                criteria,
                candidate_a_model=models.get(first),
                candidate_b_model=models.get(second),
                instructions=instructions,
            )
        except LLMJudgeError as exc:
            return PairwiseMatch(
                candidate_a=a, candidate_b=b, presented_first=first, error=str(exc)
            )
        if first != a:  # map the judgment back to (a, b) orientation
            judged = judged.swapped()
        return PairwiseMatch(
            candidate_a=a,
            candidate_b=b,
            presented_first=first,
            winner={Winner.A: a, Winner.B: b, Winner.TIE: "tie"}[judged.overall_winner],
            overall_score_a=judged.overall_score_a,
            overall_score_b=judged.overall_score_b,
            warnings=sorted({w.code for w in judged.warnings}),
        )

    pairs = itertools.combinations(range(len(ids)), 2)
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="llm-judge-rank") as pool:
        matches = list(pool.map(in_context(play), pairs))

    failed = [m for m in matches if m.error]
    if len(failed) == len(matches):
        raise LLMJudgeError(
            f"All {len(matches)} comparisons failed; first error: {failed[0].error}"
        )
    warnings = [
        EvaluationWarning(
            code="comparison_failed",
            message=f"{m.candidate_a} vs {m.candidate_b} failed and was excluded: {m.error}",
        )
        for m in failed
    ]
    standings = _standings(ids, matches)
    warnings.extend(
        EvaluationWarning(
            code="candidate_unranked",
            candidate=cid,
            message=f"Candidate '{cid}' has no successful comparisons and is unranked.",
        )
        for cid, standing in standings.items()
        if not standing.played
    )
    rows = [
        (cid, standing.win_rate, standing.mean_overall_score)
        for cid, standing in standings.items()
        if standing.played
    ]
    return RankingResult(
        strategy="round_robin",
        criteria=[c.name for c in criteria],
        leaderboard=_leaderboard(rows, models, standings),
        matches=matches,
        warnings=warnings,
    )


def _pointwise(
    judge: Judge,
    task: str,
    texts: dict[str, str],
    criteria: list[Criterion],
    models: dict[str, str | None],
    workers: int,
    instructions: str | None = None,
) -> RankingResult:
    def grade(cid: str) -> PointwiseResult | LLMJudgeError:
        try:
            return judge.evaluate_pointwise(
                task,
                texts[cid],
                criteria,
                candidate_model=models.get(cid),
                instructions=instructions,
            )
        except LLMJudgeError as exc:
            return exc

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="llm-judge-rank") as pool:
        outcomes = dict(zip(texts, pool.map(in_context(grade), texts), strict=True))

    grades = {cid: g for cid, g in outcomes.items() if isinstance(g, PointwiseResult)}
    errors = {cid: e for cid, e in outcomes.items() if isinstance(e, LLMJudgeError)}
    if not grades:
        first = next(iter(errors.values()))
        raise LLMJudgeError(f"All {len(outcomes)} gradings failed; first error: {first}")
    return RankingResult(
        strategy="pointwise",
        criteria=[c.name for c in criteria],
        leaderboard=_leaderboard(
            [(cid, g.overall_score or 0.0, g.overall_score) for cid, g in grades.items()], models
        ),
        grades=grades,
        warnings=[
            EvaluationWarning(
                code="candidate_unranked",
                candidate=cid,
                message=f"Grading candidate '{cid}' failed and it is unranked: {error}",
            )
            for cid, error in errors.items()
        ],
    )
