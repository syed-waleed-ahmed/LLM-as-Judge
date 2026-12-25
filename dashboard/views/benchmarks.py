"""Benchmarks: run a bundled sample dataset and compare the systems in it."""

from __future__ import annotations

import streamlit as st

from dashboard.render import render_summary
from dashboard.results import (
    forget_results,
    run_safely,
    save_result,
    saved_result,
    show_stop_reason,
)
from dashboard.session import current_judge, experiment_store, row_limit
from llm_judge.datasets import SAMPLE_DATASETS, DatasetRunner, load_sample, summarize
from llm_judge.experiments import record_dataset_run

st.title("Benchmarks")
st.caption(
    f"{len(SAMPLE_DATASETS)} small, original, synthetic datasets. Their candidate systems "
    "(system-alpha, system-beta) are neutral labels, not real models. They're too small to "
    "rank real models; use them to see the pipeline work end to end."
)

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

if st.button("Run benchmark", type="primary", key="bm:run"):
    forget_results("bm")
    judge = current_judge()
    bar = st.progress(0.0, text="Starting...")

    def progress(done: int, total: int) -> None:
        bar.progress(done / max(total, 1), text=f"{done}/{total} rows")

    run = run_safely(
        lambda: DatasetRunner(judge, list(sample.criteria), progress=progress).run(records)
    )
    if run:
        provider = getattr(judge.provider, "name", "judge")
        info = None
        if run.succeeded:
            info = record_dataset_run(
                experiment_store(),
                run,
                judge,
                experiment="benchmarks",
                name=f"{name} · {provider}",
                dataset_source=f"sample:{name}",
            )
        save_result("bm", name, (run, provider, info))

if saved := saved_result("bm", name):
    run, provider, info = saved
    show_stop_reason(run.stop_reason)
    if info:
        if provider == "mock":
            st.warning(
                "These scores come from the mock heuristic, not an LLM. Switch to the live "
                "judge in the sidebar for real judgments.",
                icon=":material/science:",
            )
        render_summary(summarize(run), key="bm")
        st.caption(f"Recorded as run `{info.id}`. Compare runs on the Experiments page.")
