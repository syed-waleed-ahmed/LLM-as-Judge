"""Values with their 95% confidence intervals, shared by every report.

Each function names the assumption it makes about its items. Votes, rows and runs are not
interchangeable: the item is always the thing that was sampled independently, usually a row.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from statistics import NormalDist, fmean, stdev
from typing import Literal

from pydantic import BaseModel

Z = NormalDist().inv_cdf(0.975)  # two-sided 95%

_T_MAX_VALUES = 29
_BOOTSTRAP_RESAMPLES = 2000
_BOOTSTRAP_MAX_VALUES = 5000
# Two-sided 95% points of Student's t for 1 to 9 degrees of freedom.
_T_975 = (12.7062, 4.3027, 3.1824, 2.7764, 2.5706, 2.4469, 2.3646, 2.3060, 2.2622)


class Estimate(BaseModel):
    """A value with its 95% confidence interval."""

    value: float
    ci_low: float
    ci_high: float


def estimate(value: float, low: float, high: float) -> Estimate:
    # Adding 0.0 turns -0.0 into 0.0, which would print as "-0.000".
    value, low, high = (round(number, 4) + 0.0 for number in (value, low, high))
    return Estimate(value=value, ci_low=low, ci_high=high)


def rate(items: Sequence[tuple[float, int]]) -> Estimate:
    """A pooled rate from ``(matches, trials)`` per item, with a clustered Wilson interval.

    The Wilson interval uses the effective number of trials: the count of
    independent trials that would vary as much as these clusters do. At 0 or 1
    there is no variation to learn from, so each item counts once.
    """
    trials = sum(n for _, n in items)
    share = sum(hits for hits, _ in items) / trials
    effective = float(len(items))
    if 0 < share < 1 and len(items) > 1:  # one item can't show how much items vary
        spread = sum((hits - share * n) ** 2 for hits, n in items)
        variance = spread / trials**2 * len(items) / (len(items) - 1)
        effective = min(trials, share * (1 - share) / variance) if variance else float(trials)
    z2 = Z**2 / effective
    centre = (share + z2 / 2) / (1 + z2)
    half = Z * (share * (1 - share) / effective + z2 / (4 * effective)) ** 0.5 / (1 + z2)
    return estimate(share, max(0.0, centre - half), min(1.0, centre + half))


def bootstrap(
    n: int, statistic: Callable[[Sequence[int]], float | None], resamples: int, seed: int
) -> Estimate | None:
    """``statistic`` over item indices, with a percentile bootstrap interval over items."""
    value = statistic(range(n))
    if value is None:
        return None
    rng = random.Random(seed)
    draws = (statistic(rng.choices(range(n), k=n)) for _ in range(resamples))
    ordered = sorted(d for d in draws if d is not None) or [value]
    tail = int(0.025 * len(ordered))
    # A handful of resamples may all miss the figure they are drawn around.
    low, high = ordered[tail], ordered[len(ordered) - 1 - tail]
    return estimate(value, min(low, value), max(high, value))


def _t_975(freedom: int) -> float:
    """The 97.5% quantile of Student's t (the table, then the Cornish-Fisher expansion)."""
    if freedom <= len(_T_975):
        return _T_975[freedom - 1]
    z = Z
    return (
        z
        + (z**3 + z) / (4 * freedom)
        + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * freedom**2)
        + (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / (384 * freedom**3)
    )


def confidence_interval(
    values: list[float] | None = None, *, seed: int = 0, deltas: list[float] | None = None
) -> tuple[float, float, Literal["t", "bootstrap", "normal"]]:
    """95% interval for the mean of at least two independent values, and its method.

    Student's t for fewer than 30 values, a seeded percentile bootstrap for up to 5,000, and
    a normal approximation for more. ``deltas`` is the name that ``values`` had before 2.7.0.
    """
    if values is None:
        values = deltas
    if values is None:
        raise TypeError("confidence_interval() needs the values")
    n = len(values)
    if n <= _T_MAX_VALUES:
        mean = fmean(values)
        half = _t_975(n - 1) * stdev(values) / math.sqrt(n)
        return mean - half, mean + half, "t"
    if n <= _BOOTSTRAP_MAX_VALUES:
        rng = random.Random(seed)
        means = sorted(fmean(rng.choices(values, k=n)) for _ in range(_BOOTSTRAP_RESAMPLES))
        low = means[int(0.025 * _BOOTSTRAP_RESAMPLES)]
        high = means[int(0.975 * _BOOTSTRAP_RESAMPLES) - 1]
        return low, high, "bootstrap"
    mean = fmean(values)
    half = 1.96 * stdev(values) / math.sqrt(n)
    return mean - half, mean + half, "normal"


def mean(
    values: list[float], *, seed: int = 0, least: float = -math.inf, most: float = math.inf
) -> Estimate:
    """The mean of independent values. A single value says nothing about its spread.

    ``least`` and ``most`` are what the values can be at the two ends. The interval of a
    handful of values is several times as wide as their spread, and would say that a mean
    of scores from 0 to 1 may be 3.
    """
    if len(values) < 2:
        return estimate(values[0], values[0], values[0])
    low, high, _method = confidence_interval(values, seed=seed)
    return estimate(fmean(values), max(least, low), min(most, high))


def _same(a: float, b: float) -> bool:
    """Whether two scores are one number: a mean of 0.1, 0.2 and 0.3 is 0.2 less one bit."""
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


def _ranks(values: Sequence[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and _same(values[order[j + 1]], values[order[i]]):
            j += 1
        average = (i + j) / 2 + 1  # ties share the average rank
        for k in range(i, j + 1):
            ranks[order[k]] = average
        i = j + 1
    return ranks


def spearman(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Spearman's rank correlation, or None when either side has no variation."""
    rx, ry = _ranks(xs), _ranks(ys)
    mx, my = fmean(rx), fmean(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    var_x = sum((a - mx) ** 2 for a in rx)
    var_y = sum((b - my) ** 2 for b in ry)
    if var_x == 0 or var_y == 0:
        return None
    return cov / (var_x * var_y) ** 0.5


def rank_correlation(xs: Sequence[float], ys: Sequence[float]) -> Estimate | None:
    """Spearman's rank correlation over independent pairs, with Bonett and Wright's interval.

    None below 5 pairs, or when either side has no variation. A perfect correlation in a small
    sample is no certainty, so the interval is built as if one pair in ``n`` could disagree.
    """
    n = len(xs)
    rho = spearman(xs, ys) if n >= 5 else None
    if rho is None:
        return None
    limit = 1 - 1 / n
    centre = math.atanh(max(-limit, min(limit, rho)))
    half = Z * math.sqrt((1 + rho**2 / 2) / (n - 3))
    low, high = math.tanh(centre - half), math.tanh(centre + half)
    return estimate(rho, min(low, rho), max(high, rho))
