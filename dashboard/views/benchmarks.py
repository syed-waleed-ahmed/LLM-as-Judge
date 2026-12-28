"""Benchmarks: run a bundled sample dataset and compare the systems in it."""

from __future__ import annotations

import streamlit as st

from dashboard.background import dataset_run, record_controls
from dashboard.inputs import kept
from dashboard.judge_bar import judge_bar
from dashboard.render import render_summary
from dashboard.runs import BENCHMARKS
from dashboard.session import judge_mode, row_limit, session_settings
from llm_judge.datasets import SAMPLE_DATASETS, load_sample, summarize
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
    key=kept("bm:name"),
    format_func=lambda n: f"{n} ({SAMPLE_DATASETS[n].kind})",
) or next(iter(SAMPLE_DATASETS))
sample = SAMPLE_DATASETS[name]
st.markdown(f"{sample.description}  \nCriteria: {', '.join(sample.criteria)}")
records = load_sample(name)[: row_limit()]
st.caption(f"{len(records)} row(s). Each run is recorded in the '{BENCHMARKS}' experiment.")

judge_label = session_settings().provider if judge_mode() == "live" else "mock"
run = dataset_run(
    "bm",
    name,
    records,
    list(sample.criteria),
    label="Run benchmark",
    name=f"{name} · {judge_label}",
    source=f"sample:{name}",
    experiment=BENCHMARKS,
)
if run is not None and run.report is not None and run.report.succeeded:
    if provider_name(run.judge.provider) == "mock":
        st.warning(
            "These scores come from the mock heuristic, not an LLM. Pick a live judge at "
            "the top of the page for real judgments.",
            icon=":material/science:",
        )
    render_summary(summarize(run.report), key="bm")
    record_controls("bm", run, BENCHMARKS)
