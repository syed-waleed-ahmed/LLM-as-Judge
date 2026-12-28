"""Datasets: upload or pick a dataset, validate it, run it, download the results."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import streamlit as st

from dashboard import charts
from dashboard.inputs import criteria_picker
from dashboard.judge_bar import judge_bar, run_button
from dashboard.layout import chart_theme
from dashboard.render import render_human_agreement, render_summary
from dashboard.results import (
    forget_results,
    record_safely,
    run_safely,
    save_result,
    saved_result,
    show_stop_reason,
)
from dashboard.session import app_settings, current_judge, experiment_store, row_limit
from dashboard.text import plain
from llm_judge.datasets import (
    SAMPLE_DATASETS,
    DatasetRunner,
    load_dataset,
    load_sample,
    sample_text,
    summarize,
    write_outcomes,
)
from llm_judge.exceptions import LLMJudgeError
from llm_judge.experiments import record_dataset_run
from llm_judge.human_agreement import measure_human_agreement

settings = app_settings()
st.title("Datasets")
st.caption(
    "CSV, JSON, JSONL or YAML. The kind is inferred from the columns: output_a/output_b "
    "(pairwise), output (pointwise), or output + reference (reference). Pairwise rows with a "
    "human_winner column (A, B, tie, or votes such as A|A|tie) also show how well the judge "
    "agrees with people."
)
judge_bar()

source = st.radio("Source", ["Bundled sample", "Upload a file"], horizontal=True, key="ds:source")
records, report = [], None
upload_id = upload_name = ""
if source == "Bundled sample":
    name = st.selectbox("Sample", list(SAMPLE_DATASETS), key="ds:sample") or next(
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
    records = load_sample(name, settings=settings)
    records, report = load_dataset(records, settings=settings)
else:
    upload = st.file_uploader(
        "Dataset file", type=["csv", "jsonl", "json", "yaml", "yml"], key="ds:upload"
    )
    if upload is not None:
        upload_id, upload_name = upload.file_id, upload.name
        suffix = Path(upload.name).suffix.lower()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / f"upload{suffix}"
            path.write_bytes(upload.getvalue())
            try:
                records, report = load_dataset(path, settings=settings)
            except LLMJudgeError as exc:  # not an evaluation: don't count it as one
                st.error(f"Can't read this file: {plain(str(exc).replace(path.name, upload.name))}")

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
    record_as = st.text_input("Record as experiment (optional)", key="ds:experiment")
    inputs = (picker_key, len(records), criteria)

    def record(saved: dict[str, Any]) -> None:
        """Record a finished run under the name typed above; nothing is judged again."""
        saved["experiment"] = str(st.session_state.get("ds:experiment") or "").strip()
        saved["info"] = record_safely(
            lambda: record_dataset_run(
                experiment_store(),
                saved["run"],
                saved["judge"],
                experiment=saved["experiment"],
                dataset_source=upload_name or (report.source if report else "upload"),
            )
        )

    clicked = run_button(
        f"Evaluate {len(records)} row(s)",
        key="ds:run",
        calls=len(records),
        pairs=report is not None and report.kind == "pairwise",
    )
    if clicked:
        forget_results("ds")
    if clicked and (criteria or st.error("Choose at least one criterion.")):
        bar = st.progress(0.0, text="Starting...")
        judge = current_judge()

        def progress(done: int, total: int) -> None:
            bar.progress(done / max(total, 1), text=f"{done}/{total} rows")

        run = run_safely(lambda: DatasetRunner(judge, criteria, progress=progress).run(records))
        if run:
            result = {"run": run, "judge": judge, "info": None, "experiment": ""}
            save_result("ds", inputs, result)
            if record_as.strip() and run.succeeded:
                record(result)

    if saved := saved_result("ds", inputs):
        run = saved["run"]
        show_stop_reason(run.stop_reason)
        render_summary(summarize(run), key="ds")
        if any(o.ok and getattr(o.record, "human_winner", None) for o in run.outcomes):
            render_human_agreement(
                measure_human_agreement(run.outcomes, tie_margin=saved["judge"].settings.tie_margin)
            )
        scores = [
            (o.result.overall_score if hasattr(o.result, "overall_score") else None)
            for o in run.outcomes
            if o.ok and o.result is not None
        ]
        values = [s for s in scores if isinstance(s, float)]
        if values:
            st.markdown("#### Score distribution")
            st.plotly_chart(
                charts.score_histogram(values, theme=chart_theme(), x_title="Overall score (0-1)"),
                key="ds:hist",
                config=charts.CHART_CONFIG,
            )
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "results.csv"
            jsonl_path = Path(tmp) / "results.jsonl"
            write_outcomes(run.outcomes, csv_path)
            write_outcomes(run.outcomes, jsonl_path)
            csv_text = csv_path.read_text(encoding="utf-8")
            jsonl_text = jsonl_path.read_text(encoding="utf-8")
        left, right = st.columns(2)
        left.download_button(
            "Download CSV", csv_text, "results.csv", key="ds:csv", on_click="ignore"
        )
        right.download_button(
            "Download JSONL", jsonl_text, "results.jsonl", key="ds:jsonl", on_click="ignore"
        )
        if saved["info"]:
            st.success(
                f"Recorded run `{saved['info'].id}` in experiment '{plain(saved['experiment'])}'."
            )
        elif run.succeeded:
            st.button(
                "Record this run",
                key="ds:record",
                on_click=record,
                args=(saved,),
                disabled=not record_as.strip(),
                help="Name the experiment above, then record these results without judging again.",
            )
