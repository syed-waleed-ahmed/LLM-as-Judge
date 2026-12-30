"""Experiment tracking: persist runs, compare them, and detect regressions.

Quick start::

    from llm_judge import Judge
    from llm_judge.datasets import DatasetRunner, load_dataset
    from llm_judge.experiments import ExperimentStore, compare_runs, record_dataset_run

    store = ExperimentStore()            # .llm_judge/experiments.db
    records, report = load_dataset("qa.jsonl")
    judge = Judge()
    run = DatasetRunner(judge).run(records)
    info = record_dataset_run(store, run, judge, experiment="qa", dataset_report=report)
    ...
    print(compare_runs(store, baseline_id, info.id).verdict)
"""

from __future__ import annotations

from ..estimates import confidence_interval
from .backends import StoreUnavailableError
from .compare import RowDelta, RunComparison, compare_runs, row_deltas
from .flags import row_flags, run_tie_margin
from .health import RunHealth, failure_cause, run_health
from .recording import record_dataset_run, reproducibility_config
from .report import run_report
from .review import ReviewedRows, doubtful_rows, random_order, with_review_labels
from .store import (
    Experiment,
    ExperimentError,
    ExperimentStore,
    JudgeProfile,
    Review,
    RunInfo,
    StoredRow,
)

__all__ = [
    "Experiment",
    "ExperimentError",
    "ExperimentStore",
    "JudgeProfile",
    "Review",
    "ReviewedRows",
    "RowDelta",
    "RunComparison",
    "RunHealth",
    "RunInfo",
    "StoreUnavailableError",
    "StoredRow",
    "compare_runs",
    "confidence_interval",
    "doubtful_rows",
    "failure_cause",
    "random_order",
    "record_dataset_run",
    "reproducibility_config",
    "row_deltas",
    "row_flags",
    "run_health",
    "run_report",
    "run_tie_margin",
    "with_review_labels",
]
