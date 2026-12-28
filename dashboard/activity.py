"""What recorded runs add up to: which rows need a look, and whether the scores moved."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import streamlit as st

from llm_judge.calibration import ScoreAgreementReport, measure_score_agreement
from llm_judge.experiments import (
    RunComparison,
    RunHealth,
    RunInfo,
    compare_runs,
    run_health,
)
from llm_judge.experiments.flags import CLOSE_CALL

from .runs import BENCHMARKS, PLAYGROUND, rows_of, summary_of
from .session import app_settings, experiment_store


@st.cache_data(show_spinner=False, max_entries=512)
def _cached_health(run_id: str, location: str) -> RunHealth:
    store = experiment_store()
    return run_health(store.require_run(run_id), store.get_rows(run_id))


def health_of(run: RunInfo) -> RunHealth:
    """How the run went. Its rows never change, so this is worked out once."""
    if app_settings().demo_mode:  # the cache is shared by all visitors and outlives their sessions
        return run_health(run, rows_of(run))
    return _cached_health(run.id, experiment_store().location)


@st.cache_data(show_spinner=False, max_entries=128)
def _cached_comparison(baseline_id: str, candidate_id: str, location: str) -> RunComparison:
    return compare_runs(experiment_store(), baseline_id, candidate_id)


def comparison_of(baseline: RunInfo, candidate: RunInfo) -> RunComparison:
    """The change from one run to the other, judged as the Compare page does by default."""
    if app_settings().demo_mode:
        return compare_runs(experiment_store(), baseline.id, candidate.id)
    return _cached_comparison(baseline.id, candidate.id, experiment_store().location)


@st.cache_data(show_spinner=False, max_entries=128)
def _cached_scores(run_id: str, threshold: float | None, location: str) -> ScoreAgreementReport:
    return measure_score_agreement(experiment_store().get_rows(run_id), pass_threshold=threshold)


def score_agreement_of(run: RunInfo, threshold: float | None) -> ScoreAgreementReport:
    """The graded run against its human scores, of which it has at least one."""
    if app_settings().demo_mode:
        return measure_score_agreement(rows_of(run), pass_threshold=threshold)
    return _cached_scores(run.id, threshold, experiment_store().location)


def reviewed_rows() -> dict[str, set[str]]:
    """The rows that a person has reviewed, by run."""
    rows: dict[str, set[str]] = {}
    for review in experiment_store().list_reviews():
        rows.setdefault(review.run_id, set()).add(review.row_id)
    return rows


def flagged(health: RunHealth) -> set[str]:
    """The rows that carry a reliability warning, as "Flagged" on the Run page counts them."""
    return {row_id for row_id, codes in health.flags.items() if set(codes) - {CLOSE_CALL}}


def score_of(run: RunInfo) -> float | None:
    """The run's score as one number: the mean score, or A's mean lead over B."""
    summary = summary_of(run)
    if run.kind != "pairwise":
        return summary.mean_overall_score
    a, b = summary.mean_overall_score_a, summary.mean_overall_score_b
    return None if a is None or b is None else a - b


@dataclass(frozen=True)
class Series:
    """Runs of one experiment whose scores can be read one after the other, oldest first."""

    name: str
    runs: list[RunInfo]

    @property
    def scores(self) -> list[float]:
        return [score for run in self.runs if (score := score_of(run)) is not None]


def recent_series(runs: Sequence[RunInfo], limit: int) -> list[Series]:
    """The experiments among ``runs`` (newest first), the most recently used one first.

    Those with a single run come last, because they have nothing to compare yet. An experiment
    holds versions of the same rows, with two exceptions of this dashboard: the playground's
    runs have nothing in common, and each benchmark is a dataset of its own.
    """
    groups: dict[tuple[str, str, str], list[RunInfo]] = {}
    for run in runs:
        if run.experiment and run.experiment != PLAYGROUND and score_of(run) is not None:
            dataset = run.dataset_source if run.experiment == BENCHMARKS else ""
            groups.setdefault((run.experiment, run.kind, dataset), []).append(run)
    kinds = [(experiment, dataset) for experiment, _, dataset in groups]
    series = []
    ordered = sorted(groups.items(), key=lambda group: len(group[1]) == 1)
    for (experiment, kind, dataset), members in ordered[:limit]:
        name = f"{experiment}: {dataset.removeprefix('sample:')}" if dataset else experiment
        if kinds.count((experiment, dataset)) > 1:
            name += f" ({kind})"
        series.append(Series(name, members[::-1]))
    return series
