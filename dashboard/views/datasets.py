"""Datasets: upload or pick a dataset, validate it, run it, download the results."""

from __future__ import annotations

import tempfile
from functools import partial
from pathlib import Path

import streamlit as st

from dashboard import charts
from dashboard.background import DatasetRun, dataset_run, record_controls
from dashboard.inputs import criteria_picker, instructions_input, kept
from dashboard.judge_bar import judge_bar
from dashboard.layout import chart_theme
from dashboard.render import render_human_agreement, render_summary
from dashboard.session import app_settings, row_limit
from dashboard.text import plain
from llm_judge.datasets import (
    SAMPLE_DATASETS,
    DatasetReport,
    Record,
    RunReport,
    load_dataset,
    load_sample,
    sample_text,
    summarize,
    write_outcomes,
)
from llm_judge.exceptions import LLMJudgeError
from llm_judge.human_agreement import measure_human_agreement


def _uploaded_file() -> tuple[str, str, list[Record], DatasetReport] | None:
    """The uploaded dataset, read once: its id, its name, its rows and what was found in it.

    Streamlit forgets a file when another page opens. This keeps it, because a run of its rows
    can go on meanwhile and its results belong to them.
    """
    state = st.session_state
    upload = st.file_uploader(
        "Dataset file", type=["csv", "jsonl", "json", "yaml", "yml"], key="ds:upload"
    )
    if upload is None:
        # Removed with its button, unless the page has only just opened.
        if state.get("page_opened"):
            state["ds:file-in-box"] = False
        elif state.pop("ds:file-in-box", False):
            state.pop("ds:file", None)
        if kept_file := state.get("ds:file"):
            st.caption(f"Still using {plain(kept_file[1])}. Upload another file to replace it.")
        return kept_file
    state["ds:file-in-box"] = True
    file: tuple[str, str, list[Record], DatasetReport] | None = state.get("ds:file")
    if file is None or file[0] != upload.file_id:
        file = None
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / f"upload{Path(upload.name).suffix.lower()}"
            path.write_bytes(upload.getvalue())
            try:
                file = (upload.file_id, upload.name, *load_dataset(path, settings=settings))
            except LLMJudgeError as exc:
                st.error(f"Can't read this file: {plain(str(exc).replace(path.name, upload.name))}")
        state["ds:file"] = file
    return file


def _results(run: DatasetRun, report: RunReport, experiment: str) -> None:
    """What the judge made of the rows, with the downloads."""
    render_summary(summarize(report), key="ds")
    if any(o.ok and getattr(o.record, "human_winner", None) for o in report.outcomes):
        render_human_agreement(
            measure_human_agreement(report.outcomes, tie_margin=run.judge.settings.tie_margin)
        )
    scores = [getattr(o.result, "overall_score", None) for o in report.outcomes if o.ok]
    values = [score for score in scores if isinstance(score, float)]
    if values:
        st.markdown("#### Score distribution")
        st.plotly_chart(
            charts.score_histogram(values, theme=chart_theme(), x_title="Overall score (0-1)"),
            key="ds:hist",
            config=charts.CHART_CONFIG,
        )
    with st.container(horizontal=True, vertical_alignment="center"):
        for suffix in ("csv", "jsonl"):
            st.download_button(
                f"Download {suffix.upper()}",
                partial(_result_file, report, suffix),
                f"results.{suffix}",
                key=f"ds:{suffix}",
                on_click="ignore",
            )
    record_controls("ds", run, experiment)


def _result_file(report: RunReport, suffix: str) -> str:
    """The rows as ``llm-judge batch`` writes them, made when somebody asks for the file."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"results.{suffix}"
        write_outcomes(report.outcomes, path)
        return path.read_text(encoding="utf-8")


settings = app_settings()
st.title("Datasets")
st.caption(
    "CSV, JSON, JSONL or YAML. The kind is inferred from the columns: output_a/output_b "
    "(pairwise), output (pointwise), or output + reference (reference). Pairwise rows with a "
    "human_winner column (A, B, tie, or votes such as A|A|tie) also show how well the judge "
    "agrees with people."
)
judge_bar()

source = st.radio(
    "Source", ["Bundled sample", "Upload a file"], horizontal=True, key=kept("ds:source")
)
records: list[Record] = []
report: DatasetReport | None = None
name = upload_id = ""
if source == "Bundled sample":
    name = st.selectbox("Sample", list(SAMPLE_DATASETS), key=kept("ds:sample")) or next(
        iter(SAMPLE_DATASETS)
    )
    st.caption(SAMPLE_DATASETS[name].description)
    st.download_button(
        "Download this sample",
        sample_text(name),
        f"{name}.jsonl",
        key="ds:sample-dl",
        on_click="ignore",
    )
    records, report = load_dataset(load_sample(name, settings=settings), settings=settings)
elif upload := _uploaded_file():
    upload_id, name, records, report = upload

if report is not None:
    with st.expander(
        f"Validation: {report.valid_rows} of {report.rows} rows valid "
        f"({f'{report.kind} dataset' if report.kind else 'unknown kind'})",
        expanded=not report.ok,
    ):
        if report.fingerprint:
            st.caption(f"Dataset fingerprint (version): `{report.fingerprint}`")
        for issue in report.issues:
            where = f"row {issue.row}" if issue.row else "dataset"
            (st.error if issue.severity == "error" else st.warning)(
                f"{where}: {plain(issue.message)}"
            )
        st.dataframe(report.preview, hide_index=True)

if records:
    limit = row_limit()
    if len(records) > limit:
        st.info(f"Evaluating the first {limit} of {len(records)} rows (row limit).")
        records = records[:limit]
    default = (
        SAMPLE_DATASETS[name].criteria
        if source == "Bundled sample"
        else (
            ["Correctness", "Completeness"]
            if report and report.kind == "reference"
            else ["Helpfulness"]
        )
    )
    # One picker per dataset, so switching samples restores that sample's criteria.
    picker_key = f"ds:{name}" if source == "Bundled sample" else f"ds:upload:{upload_id}"
    criteria = criteria_picker(
        picker_key, default=default, reference=report is not None and report.kind != "pairwise"
    )
    guidance = instructions_input("ds")
    experiment = st.text_input("Record as experiment (optional)", key=kept("ds:experiment"))
    experiment = experiment.strip()
    run = dataset_run(
        "ds",
        (picker_key, len(records), criteria, guidance),
        records,
        criteria,
        instructions=guidance,
        label=f"Evaluate {len(records)} row(s)",
        name=Path(name).stem or "dataset",
        source=name if source != "Bundled sample" else f"sample:{name}",
        experiment=experiment,
        problem="" if criteria else "Choose at least one criterion.",
    )
    if run is not None and run.report is not None:
        _results(run, run.report, experiment)
