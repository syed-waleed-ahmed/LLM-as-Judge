"""Compare two stored runs and detect regressions.

Rows are paired by id. The per-row metric is:

* pointwise/reference: the normalised overall score (0-1);
* pairwise: the margin ``overall_score_a - overall_score_b`` (-1 to 1), i.e.
  how strongly output A was preferred.

The headline is the mean paired difference (candidate minus baseline) with a
95% confidence interval: Student's t for fewer than 30 pairs, a percentile
bootstrap (2,000 resamples, seeded and therefore reproducible) for up to 5,000
pairs, or a normal approximation for more. With few rows a bootstrap interval is
too narrow: between two equal systems it reports a difference in about 25% of
the comparisons with 3 rows and 17% of those with 5. Assumptions: rows are
independent, and the two runs judged the same tasks the same way. Comparability
warnings flag violations of the second assumption (a different judge, prompt
version, criteria or judging setting, or rows that a fallback judged).

Verdict: ``regression`` / ``improvement`` when the whole interval is below /
above zero *and* the mean change is at least ``min_effect``; otherwise
``no_significant_change``. Fewer than three matched rows gives
``insufficient_data``. These are judge-scored differences, so an LLM judge's
own noise and biases are part of what is measured.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from statistics import NormalDist, fmean, stdev
from typing import Literal

from pydantic import BaseModel, Field

from ..providers.fallback import fallback_judges
from .store import ExperimentError, ExperimentStore, RunInfo, StoredRow

Verdict = Literal["regression", "improvement", "no_significant_change", "insufficient_data"]

_T_MAX_PAIRS = 29
_BOOTSTRAP_RESAMPLES = 2000
_BOOTSTRAP_MAX_PAIRS = 5000
_TOP_ROWS = 20
_MIN_PAIRS = 3  # two rows that move by the same amount would leave an interval of no width


class RowDelta(BaseModel):
    """One row's metric in both runs."""

    row_id: str
    baseline: float
    candidate: float
    delta: float
    baseline_winner: str | None = None
    candidate_winner: str | None = None


class RunComparison(BaseModel):
    """What :func:`compare_runs` found."""

    baseline_id: str
    candidate_id: str
    kind: str
    metric: str
    matched_rows: int
    baseline_only: int
    candidate_only: int
    task_mismatches: int
    baseline_mean: float | None = None
    candidate_mean: float | None = None
    mean_delta: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    ci_method: Literal["t", "bootstrap", "normal", "none"] = "none"
    confidence: float = 0.95
    min_effect: float
    verdict: Verdict
    regressed_rows: int = 0
    improved_rows: int = 0
    winner_flips: int | None = None
    baseline_failed_rows: int = 0
    candidate_failed_rows: int = 0
    regressions: list[RowDelta] = Field(default_factory=list)
    improvements: list[RowDelta] = Field(default_factory=list)
    criteria_deltas: dict[str, float] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


def _metric(row: StoredRow, kind: str) -> float | None:
    if not row.ok:
        return None
    if kind == "pairwise":
        if row.overall_score_a is None or row.overall_score_b is None:
            return None
        return row.overall_score_a - row.overall_score_b
    return row.overall_score


# Two-sided 95% points of Student's t for 1 to 9 degrees of freedom.
_T_975 = (12.7062, 4.3027, 3.1824, 2.7764, 2.5706, 2.4469, 2.3646, 2.3060, 2.2622)


def _t_975(freedom: int) -> float:
    """The 97.5% quantile of Student's t (the table, then the Cornish-Fisher expansion)."""
    if freedom <= len(_T_975):
        return _T_975[freedom - 1]
    z = NormalDist().inv_cdf(0.975)
    return (
        z
        + (z**3 + z) / (4 * freedom)
        + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * freedom**2)
        + (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / (384 * freedom**3)
    )


def confidence_interval(
    deltas: list[float], *, seed: int = 0
) -> tuple[float, float, Literal["t", "bootstrap", "normal"]]:
    """95% CI for the mean of at least two values (see the module docstring)."""
    n = len(deltas)
    if n <= _T_MAX_PAIRS:
        mean = fmean(deltas)
        half = _t_975(n - 1) * stdev(deltas) / math.sqrt(n)
        return mean - half, mean + half, "t"
    if n <= _BOOTSTRAP_MAX_PAIRS:
        rng = random.Random(seed)
        means = sorted(fmean(rng.choices(deltas, k=n)) for _ in range(_BOOTSTRAP_RESAMPLES))
        low = means[int(0.025 * _BOOTSTRAP_RESAMPLES)]
        high = means[int(0.975 * _BOOTSTRAP_RESAMPLES) - 1]
        return low, high, "bootstrap"
    mean = fmean(deltas)
    half = 1.96 * stdev(deltas) / math.sqrt(n)
    return mean - half, mean + half, "normal"


def _criteria_means(rows: list[StoredRow], names: list[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    for name in names:
        values = [r.flat[name] for r in rows if r.ok and isinstance(r.flat.get(name), (int, float))]
        if values:
            out[name] = fmean(values)
    return out


#: Settings that change how a judge scores, by the name a warning gives them.
_COMPARED_SETTINGS = {
    "position-bias mitigation": "mitigate_position_bias",
    "temperature": "temperature",
    "tie margin": "tie_margin",
    "input limit": "max_input_chars",
    "strict replies": "strict_json",
    "reasoning effort": "reasoning_effort",
}


def _comparability(baseline: RunInfo, candidate: RunInfo) -> list[str]:
    """A warning for every difference in how the two runs were judged."""

    def setting(run: RunInfo, name: str) -> object:
        return run.config.get("settings", {}).get(name)

    pairs: list[tuple[str, object, object]] = [
        ("judge model", baseline.judge_model, candidate.judge_model),
        ("judge provider", baseline.judge_provider, candidate.judge_provider),
        ("prompt version", baseline.prompt_version, candidate.prompt_version),
        ("criteria", baseline.criteria, candidate.criteria),
    ]
    if baseline.criteria == candidate.criteria:  # else their definitions differ anyway
        pairs.append(
            (
                "criterion definitions (descriptions, scales or weights)",
                baseline.config.get("criteria"),
                candidate.config.get("criteria"),
            )
        )
    pairs.append(
        (
            "judge instructions",
            baseline.config.get("instructions"),
            candidate.config.get("instructions"),
        )
    )
    for label, name in _COMPARED_SETTINGS.items():
        before, after = setting(baseline, name), setting(candidate, name)
        if before is not None and after is not None:  # else an older run didn't record it
            pairs.append((label, before, after))
    return [
        f"The runs differ in {label} ({_short(a)} vs {_short(b)}); score differences "
        "may reflect the judging setup rather than the outputs."
        for label, a, b in pairs
        if a != b
    ]


def _fallback_warning(pairs: Sequence[tuple[StoredRow, StoredRow]]) -> list[str]:
    """A warning when a fallback judged rows in one run and not, or not the same, in the other.

    A run is stored under the judge it was configured with, whoever answered.
    """
    judged = [(fallback_judges(b.result), fallback_judges(c.result)) for b, c in pairs]
    if all(before == after for before, after in judged):
        return []
    models = sorted({model for both in judged for used in both for model in used})
    return [
        f"A fallback ({', '.join(models)}) judged {sum(bool(b) for b, _ in judged)} of the "
        f"{len(judged)} compared rows in the baseline and {sum(bool(c) for _, c in judged)} in "
        "the candidate, wholly or partly; score differences may reflect the judge rather than "
        "the outputs."
    ]


def _short(value: object, limit: int = 60) -> str:
    """A compact rendering of a config value for warning messages."""
    if isinstance(value, bool):
        text = "on" if value else "off"
    elif isinstance(value, list) and all(isinstance(item, str) for item in value):
        text = ", ".join(value) or "none"
    else:
        text = str(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def compare_runs(
    store: ExperimentStore,
    baseline_id: str,
    candidate_id: str,
    *,
    min_effect: float = 0.02,
    row_threshold: float = 0.1,
    seed: int = 0,
) -> RunComparison:
    """Compare ``candidate`` against ``baseline`` (see the module docstring)."""
    baseline = store.require_run(baseline_id)
    candidate = store.require_run(candidate_id)
    if baseline.kind != candidate.kind:
        raise ExperimentError(f"Can't compare a {baseline.kind} run with a {candidate.kind} run.")
    kind = baseline.kind
    base_rows = {r.row_id: r for r in store.get_rows(baseline.id)}
    cand_rows = {r.row_id: r for r in store.get_rows(candidate.id)}
    shared = [rid for rid in base_rows if rid in cand_rows]
    pairs = _same_task(base_rows, cand_rows)
    deltas = _deltas(pairs, kind)

    comparison = RunComparison(
        baseline_id=baseline.id,
        candidate_id=candidate.id,
        kind=kind,
        metric="overall_score_a - overall_score_b" if kind == "pairwise" else "overall_score",
        matched_rows=len(deltas),
        baseline_only=len(base_rows) - len(shared),
        candidate_only=len(cand_rows) - len(shared),
        task_mismatches=len(shared) - len(pairs),
        min_effect=min_effect,
        verdict="insufficient_data",
        winner_flips=sum(d.baseline_winner != d.candidate_winner for d in deltas)
        if kind == "pairwise"
        else None,
        baseline_failed_rows=sum(not b.ok for b, _ in pairs),
        candidate_failed_rows=sum(not c.ok for _, c in pairs),
        warnings=_comparability(baseline, candidate),
    )
    comparison.warnings += _fallback_warning([(b, c) for b, c in pairs if b.ok and c.ok])
    comparison.warnings += _coverage_warnings(comparison)
    if len(deltas) < 0.5 * len(pairs):
        comparison.warnings.append(
            f"Only {len(deltas)} of {len(pairs)} matched rows succeeded in both runs, too few "
            "for a reliable verdict."
        )
        return comparison

    if kind != "pairwise":
        names = [n for n in baseline.criteria if n in candidate.criteria]
        # The headline's rows only: a row that failed in one run would otherwise shift
        # that run's mean and show up as a criterion change.
        before = _criteria_means([base_rows[d.row_id] for d in deltas], names)
        after = _criteria_means([cand_rows[d.row_id] for d in deltas], names)
        comparison.criteria_deltas = {
            n: round(after[n] - before[n], 4) for n in names if n in before and n in after
        }
    if len(deltas) >= 2:
        _measure_change(comparison, deltas, seed)
        _list_moved_rows(comparison, deltas, row_threshold)
    return comparison


def _same_task(
    baseline: dict[str, StoredRow], candidate: dict[str, StoredRow]
) -> list[tuple[StoredRow, StoredRow]]:
    """The rows of both runs with the same id and the same task."""
    return [
        (row, candidate[rid])
        for rid, row in baseline.items()
        if rid in candidate and row.task_hash == candidate[rid].task_hash
    ]


def _deltas(pairs: Sequence[tuple[StoredRow, StoredRow]], kind: str) -> list[RowDelta]:
    return [d for b, c in pairs if (d := _row_delta(b, c, kind)) is not None]


def row_deltas(
    baseline: Sequence[StoredRow], candidate: Sequence[StoredRow], kind: str
) -> list[RowDelta]:
    """The change of every row that :func:`compare_runs` counts, in the baseline's order."""
    return _deltas(
        _same_task({r.row_id: r for r in baseline}, {r.row_id: r for r in candidate}), kind
    )


def _row_delta(baseline: StoredRow, candidate: StoredRow, kind: str) -> RowDelta | None:
    """The change of one row, or None when either run has no score for it."""
    before, after = _metric(baseline, kind), _metric(candidate, kind)
    if before is None or after is None:
        return None
    return RowDelta(
        row_id=baseline.row_id,
        baseline=round(before, 4),
        candidate=round(after, 4),
        delta=round(after - before, 4),
        baseline_winner=baseline.overall_winner,
        candidate_winner=candidate.overall_winner,
    )


def _coverage_warnings(c: RunComparison) -> list[str]:
    """A warning for every reason why rows were left out of the comparison."""
    warnings = []
    if c.task_mismatches:
        warnings.append(
            f"{c.task_mismatches} row id(s) refer to different tasks in the two runs and were "
            "excluded."
        )
    if c.baseline_only:
        warnings.append(
            f"{c.baseline_only} baseline row(s) are missing from the candidate run "
            "(for example an interrupted or sampled run) and were not compared."
        )
    if c.baseline_failed_rows or c.candidate_failed_rows:
        warnings.append(
            f"{c.candidate_failed_rows} row(s) failed in the candidate run and "
            f"{c.baseline_failed_rows} in the baseline; failed rows were excluded from the "
            "comparison."
        )
    return warnings


def _measure_change(comparison: RunComparison, deltas: list[RowDelta], seed: int) -> None:
    """Fill in the mean change, its confidence interval and the verdict."""
    values = [d.delta for d in deltas]
    mean = fmean(values)
    low, high, method = confidence_interval(values, seed=seed)
    comparison.baseline_mean = round(fmean(d.baseline for d in deltas), 4)
    comparison.candidate_mean = round(fmean(d.candidate for d in deltas), 4)
    comparison.mean_delta = round(mean, 4)
    comparison.ci_low, comparison.ci_high = round(low, 4), round(high, 4)
    comparison.ci_method = method
    if len(deltas) < _MIN_PAIRS:
        return  # the verdict stays "insufficient_data"

    large_enough = abs(mean) >= comparison.min_effect
    if high < 0 and large_enough:
        comparison.verdict = "regression"
    elif low > 0 and large_enough:
        comparison.verdict = "improvement"
    else:
        comparison.verdict = "no_significant_change"
        if method == "t" and large_enough:
            comparison.warnings.append(
                f"The mean changed by {mean:+.3f}, but {len(deltas)} rows are too few to tell "
                "that from chance. Look at the rows that moved most, or compare more rows."
            )


def _list_moved_rows(
    comparison: RunComparison, deltas: list[RowDelta], row_threshold: float
) -> None:
    """Fill in the rows that moved by at least ``row_threshold``, the largest change first."""
    ordered = sorted(deltas, key=lambda d: d.delta)
    worse = [d for d in ordered if d.delta <= -row_threshold]
    better = [d for d in reversed(ordered) if d.delta >= row_threshold]
    comparison.regressed_rows, comparison.improved_rows = len(worse), len(better)
    comparison.regressions, comparison.improvements = worse[:_TOP_ROWS], better[:_TOP_ROWS]
