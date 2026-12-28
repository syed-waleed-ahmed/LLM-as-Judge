"""Benchmarks: run a bundled sample dataset and compare the systems in it."""

from __future__ import annotations

from typing import Any

import streamlit as st

from dashboard.judge_bar import judge_bar, run_button
from dashboard.render import render_summary
from dashboard.results import (
    forget_results,
    record_safely,
    run_safely,
    save_result,
    saved_result,
    show_stop_reason,
)
from dashboard.session import current_judge, experiment_store, row_limit
from llm_judge.datasets import SAMPLE_DATASETS, DatasetRunner, load_sample, summarize
from llm_judge.experiments import record_dataset_run
from llm_judge.providers.base import provider_name

st.title("Benchmarks")
st.caption(
    f"{len(SAMPLE_DATASETS)} small, original, synthetic datasets. Their candidate systems "
    "(system-alpha, system-beta) are neutral labels, not real models. They're too small to "
    "rank real models; use them to see the pipeline work end to end."
)
judge_bar()

name = st.selectbox(
    "Benchmark",
    list(SAMPLE_DATASETS),
    key="bm:name",
    format_func=lambda n: f"{n} ({SAMPLE_DATASETS[n].kind})",
) or next(iter(SAMPLE_DATASETS))
sample = SAMPLE_DATASETS[name]
st.markdown(f"{sample.description}  \nCriteria: {', '.join(sample.criteria)}")
records = load_sample(name)[: row_limit()]
st.caption(f"{len(records)} row(s). Each run is recorded in the 'benchmarks' experiment.")


def record(saved: dict[str, Any]) -> None:
    """Record a finished run of this benchmark; nothing is judged again."""
    saved["info"] = record_safely(
        lambda: record_dataset_run(
            experiment_store(),
            saved["run"],
            saved["judge"],
            experiment="benchmarks",
            name=f"{name} · {provider_name(saved['judge'].provider)}",
            dataset_source=f"sample:{name}",
        )
    )


if run_button("Run benchmark", key="bm:run", calls=len(records), pairs=sample.kind == "pairwise"):
    forget_results("bm")
    judge = current_judge()
    bar = st.progress(0.0, text="Starting...")

    def progress(done: int, total: int) -> None:
        bar.progress(done / max(total, 1), text=f"{done}/{total} rows")

    run = run_safely(
        lambda: DatasetRunner(judge, list(sample.criteria), progress=progress).run(records)
    )
    if run:
        result: dict[str, Any] = {"run": run, "judge": judge, "info": None}
        save_result("bm", name, result)
        if run.succeeded:
            record(result)

if saved := saved_result("bm", name):
    run = saved["run"]
    show_stop_reason(run.stop_reason)
    if run.succeeded:
        if provider_name(saved["judge"].provider) == "mock":
            st.warning(
                "These scores come from the mock heuristic, not an LLM. Pick a live judge at "
                "the top of the page for real judgments.",
                icon=":material/science:",
            )
        render_summary(summarize(run), key="bm")
        if saved["info"]:
            st.caption(
                f"Recorded as run `{saved['info'].id}`. Compare runs on the Experiments page."
            )
        else:
            st.button("Record this run", key="bm:record", on_click=record, args=(saved,))
