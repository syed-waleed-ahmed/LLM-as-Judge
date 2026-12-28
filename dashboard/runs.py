"""Recorded runs on the pages: how one is described, listed, opened, exported and deleted."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Sequence
from datetime import UTC, datetime, tzinfo
from typing import Any
from zoneinfo import ZoneInfo

import streamlit as st

from llm_judge.csv_safety import csv_text
from llm_judge.datasets import DatasetSummary
from llm_judge.experiments import (
    ExperimentError,
    RunInfo,
    StoredRow,
    StoreUnavailableError,
)

from .session import app_settings, experiment_store
from .text import plain

RUN_PAGE = "dashboard/views/run.py"
COMPARE_PAGE = "dashboard/views/compare.py"
EXPERIMENTS_PAGE = "dashboard/views/experiments.py"
#: The experiments that this dashboard fills by itself.
PLAYGROUND, BENCHMARKS = "playground", "benchmarks"
STATUS_NAMES = {
    "completed": "Completed",
    "completed_with_errors": "Completed with errors",
    "interrupted": "Interrupted",
}
KIND_NAMES = {
    "pairwise": "Pairwise (A against B)",
    "pointwise": "Pointwise (one output)",
    "reference": "Against a reference",
}


def visitor_timezone() -> tzinfo:
    """The timezone of the visitor's browser, or UTC when it isn't known."""
    try:
        name = st.context.timezone
        return ZoneInfo(name) if name else UTC
    except Exception:  # an unknown name, or no browser
        return UTC


def local_datetime(stamp: str) -> datetime:
    """A stored time, in the visitor's timezone."""
    return datetime.fromisoformat(stamp).astimezone(visitor_timezone())


def local_time(stamp: str) -> str:
    """A stored time as the visitor's clock shows it: "28 Dec 2026, 14:05"."""
    moment = local_datetime(stamp)
    return f"{moment.day} {moment:%b %Y, %H:%M}"


def time_column(label: str = "Recorded") -> Any:
    """A column of times from :func:`local_datetime`, written as :func:`local_time` does."""
    return st.column_config.DatetimeColumn(
        label, format="D MMM YYYY, HH:mm", timezone=str(visitor_timezone()), width=150
    )


def run_label(run: RunInfo) -> str:
    """One line that tells a run from others of the same name, for a list to choose from."""
    return f"{run.name} [{run.kind}] {local_time(run.created_at)}"


def run_labels(
    runs: Iterable[RunInfo], label: Callable[[RunInfo], str] = run_label
) -> dict[str, str]:
    """The labels of these runs for a list to choose from, by run id, no two of them alike.

    The browser returns the label of what was chosen, and for two equal ones Streamlit takes the
    last: the page would go on with another run than the one it shows. So a run whose label is
    taken gets the end of its id. The older run keeps the plain label, because a label that
    changed when somebody records another run would lose the choice on a page that is open.
    """
    listed = list(runs)
    labels = dict.fromkeys((run.id for run in listed), "")  # in the order they came in
    taken: set[str] = set()
    for run in sorted(reversed(listed), key=lambda run: run.created_at):
        text = label(run)
        labels[run.id] = f"{text} ({run.id.rpartition('-')[2]})" if text in taken else text
        taken.add(text)
    return labels


def judge_name(run: RunInfo) -> str:
    """``provider/model``, and the fallbacks that answered for it."""
    fallbacks = "".join(f", fallback {judge}" for judge in run.summary.get("fallback_rows") or {})
    return f"{run.judge_provider}/{run.judge_model}{fallbacks}"


def summary_of(run: RunInfo) -> DatasetSummary:
    """The run's stored summary. Fields that an older version didn't know are left out."""
    known = {k: v for k, v in run.summary.items() if k in DatasetSummary.model_fields}
    return DatasetSummary.model_validate(
        {"kind": run.kind, "total": run.total, "succeeded": run.succeeded, "failed": run.failed}
        | known
    )


def headline(run: RunInfo) -> str:
    """The result of a run in a few characters."""
    if not run.succeeded:
        return "No result"
    summary = summary_of(run)
    if run.kind == "pairwise":
        return f"A {summary.wins_a}, B {summary.wins_b}, tie {summary.ties}"
    return "-" if summary.mean_overall_score is None else f"Mean {summary.mean_overall_score:.3f}"


def run_table(runs: Sequence[RunInfo]) -> list[dict[str, Any]]:
    """One row per run, for the columns of :func:`run_columns`."""
    return [
        {
            "run": run.name,
            "created": local_datetime(run.created_at),
            "experiment": run.experiment or "",
            "result": headline(run),
            "rows": run.total,
            "failed": run.total - run.succeeded,
            "flags": sum((run.summary.get("warning_counts") or {}).values()),
            "judge": judge_name(run),
            "kind": run.kind,
            "status": STATUS_NAMES.get(run.status, run.status),
        }
        for run in runs
    ]


def run_columns() -> dict[str, Any]:
    number = st.column_config.NumberColumn
    text = st.column_config.TextColumn
    return {
        "run": text("Run", width=230),
        "created": time_column(),
        "experiment": text("Experiment", width=110),
        "result": text("Result", width=120),
        "rows": number("Rows", width=60),
        "failed": number("Failed", width=65, help="Rows without a verdict, failed or not reached."),
        "flags": number("Flags", width=60, help="Reliability warnings on all rows together."),
        "judge": text("Judge", width=180),
        "kind": text("Kind", width=85),
        "status": text("Status", width=110),
    }


@st.cache_data(show_spinner=False, max_entries=64)
def _cached_rows(run_id: str, location: str) -> list[StoredRow]:
    return experiment_store().get_rows(run_id)


def rows_of(run: RunInfo) -> list[StoredRow]:
    """The stored rows of a run. They never change, so they are read once."""
    if app_settings().demo_mode:  # the cache is shared by all visitors and outlives their sessions
        return experiment_store().get_rows(run.id)
    return _cached_rows(run.id, experiment_store().location)


def rows_csv(runs: Sequence[RunInfo]) -> Callable[[], str]:
    """Writes the rows of the runs as one CSV, once a visitor asks for it.

    More than one run adds the columns that tell them apart. The rows are read now, because
    Streamlit calls the function outside the visitor's session.
    """
    stored = [(run, rows_of(run)) for run in runs]

    def write() -> str:
        table: list[dict[str, Any]] = []
        for run, rows in stored:
            origin = {"run_id": run.id, "run": run.name} if len(stored) > 1 else {}
            table += [{**origin, **row.flat} for row in rows]
        return csv_text(table)

    return write


def rows_jsonl(run: RunInfo) -> Callable[[], str]:
    """Writes a run's rows with their full results, as ``llm-judge experiments export`` does."""
    stored = rows_of(run)
    return lambda: "".join(
        json.dumps({**row.flat, "result": row.result}, ensure_ascii=False) + "\n" for row in stored
    )


def find_run(run_id: str) -> RunInfo | None:
    """The run that a link names, or None if it is gone or only the start of several ids."""
    try:
        return experiment_store().get_run(run_id) if run_id else None
    except StoreUnavailableError:
        raise
    except ExperimentError:
        return None


def delete_runs(runs: Sequence[RunInfo]) -> None:
    """Delete the runs that still exist. Somebody else may have deleted one meanwhile."""
    for run in runs:
        if find_run(run.id):
            experiment_store().delete_run(run.id)


def open_run(run_id: str) -> None:
    st.switch_page(RUN_PAGE, query_params={"id": run_id})


@st.dialog("Delete for good?")
def confirm_delete(runs: Sequence[RunInfo], *, leave: bool = False) -> None:
    """Name what would be lost, and delete it only on a second click.

    ``leave`` goes to the Experiments page afterwards, for a page that shows the run itself.
    """
    for run in runs:
        st.markdown(
            f"**{plain(run.name)}**  \nRecorded {local_time(run.created_at)}, {run.total} row(s) "
            f"judged by {plain(run.judge_model)}.",
            help=f"Run {run.id}",
        )
    st.write("The scores, the explanations and people's reviews of these rows go with it.")
    keep, delete = st.columns(2)
    if keep.button("Keep", key="runs:keep", width="stretch"):
        st.rerun()
    if delete.button("Delete", key="runs:delete-now", type="primary", width="stretch"):
        delete_runs(runs)
        if leave:
            st.switch_page(EXPERIMENTS_PAGE)
        st.rerun()
