"""Datasets: upload or pick a dataset, validate it, run it, download the results."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import streamlit as st

from dashboard import charts
from dashboard.background import DatasetRun, dataset_run, record_controls, show_progress
from dashboard.inputs import criteria_picker, instructions_input, kept
from dashboard.judge_bar import judge_bar
from dashboard.layout import chart_theme
from dashboard.render import (
    pass_threshold_input,
    render_human_agreement,
    render_judge_badge,
    render_score_agreement,
    render_summary,
)
from dashboard.reviews import remember_texts
from dashboard.session import app_settings, row_limit
from dashboard.text import plain
from llm_judge.calibration import measure_score_agreement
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


@dataclass(frozen=True)
class _Upload:
    """An uploaded dataset, read once for each scale of its human scores."""

    id: str
    name: str
    human_scale: tuple[float, float] | None
    records: list[Record]
    report: DatasetReport


def _uploaded_file() -> _Upload | None:
    """The uploaded dataset.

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
            st.caption(f"Still using {plain(kept_file.name)}. Upload another file to replace it.")
        return kept_file
    state["ds:file-in-box"] = True
    low, high = (state.get(f"ds:{end}:{upload.file_id}") for end in ("lowest", "highest"))
    scale = (low, high) if low is not None and high is not None and low < high else None
    file: _Upload | None = state.get("ds:file")
    if file is None or (file.id, file.human_scale) != (upload.file_id, scale):
        file = None
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / f"upload{Path(upload.name).suffix.lower()}"
            path.write_bytes(upload.getvalue())
            try:
                found = load_dataset(path, settings=settings, human_scale=scale)
                file = _Upload(upload.file_id, upload.name, scale, *found)
            except LLMJudgeError as exc:
                st.error(f"Can't read this file: {plain(str(exc).replace(path.name, upload.name))}")
            else:
                remember_texts(file.records)
        state["ds:file"] = file
    if file and (scale or any(i.field == "human_score" for i in file.report.issues)):
        _ask_for_scale(upload.file_id, scale)
    return file


def _ask_for_scale(file_id: str, scale: tuple[float, float] | None) -> None:
    if scale is None:
        st.warning(
            "The human scores in this file are not all between 0 and 1, so they are left out. "
            "Enter the lowest and highest score that people could give to use them.",
            icon=":material/straighten:",
        )
    with st.container(horizontal=True):
        for label, end, example in (
            ("Lowest human score", "lowest", "e.g. 1"),
            ("Highest human score", "highest", "e.g. 5"),
        ):
            st.number_input(
                label, value=None, placeholder=example, key=f"ds:{end}:{file_id}", width=200
            )


def _results(run: DatasetRun, report: RunReport, experiment: str) -> None:
    """What the judge made of the rows, with the downloads."""
    if report.succeeded:
        render_judge_badge(run.judged_by)
    render_summary(summarize(report), key="ds")
    if any(o.ok and getattr(o.record, "human_winner", None) for o in report.outcomes):
        render_human_agreement(
            measure_human_agreement(report.outcomes, tie_margin=run.judge.settings.tie_margin)
        )
    if any(o.ok and getattr(o.record, "human_score", None) for o in report.outcomes):
        st.markdown("#### Agreement with human scores")
        threshold = pass_threshold_input(kept("ds:pass"))
        render_score_agreement(measure_score_agreement(report.outcomes, pass_threshold=threshold))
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
    "(pairwise), output (pointwise), or output + reference (reference). To see how well the "
    "judge agrees with people, add a human_winner column to pairs (A, B, tie, or votes such as "
    "A|A|tie), or a human_score column to single outputs (0.8, pass, or scores such as 4|5|4)."
)
judge_bar()

source = st.radio(
    "Source", ["Bundled sample", "Upload a file"], horizontal=True, key=kept("ds:source")
)
records: list[Record] = []
report: DatasetReport | None = None
name = upload_id = ""
if source == "Bundled sample":
    st.session_state["ds:file-in-box"] = False  # hidden, which is not the same as removed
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
    upload_id, name, records, report = upload.id, upload.name, upload.records, upload.report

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

if not records:
    show_progress("ds")  # of rows whose file was removed meanwhile
else:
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
        (picker_key, len(records), criteria, guidance, report and report.fingerprint),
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
