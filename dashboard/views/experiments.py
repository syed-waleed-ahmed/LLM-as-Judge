"""Experiments: browse recorded runs, compare two, and check for regressions."""

from __future__ import annotations

import streamlit as st

from dashboard import charts
from dashboard.layout import chart_theme, end_page
from dashboard.session import app_settings, experiment_store
from dashboard.text import plain
from llm_judge.experiments import RunInfo, compare_runs, run_report

settings = app_settings()
store = experiment_store()
st.title("Experiments")
st.caption(
    "Recorded runs, a report for each, and a comparison of two runs of the same kind that "
    "says whether the candidate regressed."
    + (
        " Public demo: runs live only in your browser session and disappear when it ends."
        if settings.demo_mode
        else ""
    )
)

runs = store.list_runs(limit=200)
if not runs:
    st.info(
        "No runs yet. Run a benchmark, or evaluate a dataset with 'Record as experiment', "
        "then come back to compare runs.",
        icon=":material/history:",
    )
    st.page_link("dashboard/views/benchmarks.py", label="Run a benchmark", icon=":material/speed:")
    end_page()

st.dataframe(
    [
        {
            "id": r.id,
            "name": r.name,
            "experiment": r.experiment or "-",
            "kind": r.kind,
            "status": r.status,
            "judge": f"{r.judge_provider}/{r.judge_model}"
            + "".join(f", fallback {judge}" for judge in r.summary.get("fallback_rows") or {}),
            "rows ok": f"{r.succeeded}/{r.total}",
            "created": r.created_at,
        }
        for r in runs
    ],
    hide_index=True,
)

labels = {r.id: f"{r.name} [{r.kind}] {r.created_at}" for r in runs}

st.markdown("#### Report")
report_id = st.selectbox(
    "Run", [r.id for r in runs], format_func=labels.__getitem__, key="ex:report"
)
if report_id is not None:
    st.download_button(
        "Download report (Markdown)",
        run_report(store, report_id),
        file_name=f"report-{report_id}.md",
        mime="text/markdown",
        key="ex:report-dl",
        on_click="ignore",
        icon=":material/description:",
        help="A shareable summary: how the run was judged, results, failures and "
        "reproducibility details.",
    )


@st.dialog("Delete this run?")
def confirm_delete(run: RunInfo) -> None:
    """Name what would be lost, and delete it only on a second click."""
    st.markdown(plain(run.name), help=f"Run {run.id}")
    st.write(
        f"Recorded {run.created_at}, {run.total} row(s) judged by {plain(run.judge_model)}. "
        "Its scores and explanations will be deleted for good."
    )
    keep, delete = st.columns(2)
    if keep.button("Keep the run", key="ex:keep", width="stretch"):
        st.rerun()
    if delete.button("Delete the run", key="ex:delete-now", type="primary", width="stretch"):
        store.delete_run(run.id)
        st.rerun()


if not settings.demo_mode:
    with st.expander("Delete a run"):
        doomed = st.selectbox(
            "Run", [r.id for r in runs], format_func=labels.__getitem__, key="ex:del"
        )
        if doomed is not None and st.button("Delete run...", key="ex:delete"):
            confirm_delete(next(r for r in runs if r.id == doomed))

st.markdown("#### Compare two runs")
left, right = st.columns(2)
baseline_id = left.selectbox(
    "Baseline", [r.id for r in runs][::-1], format_func=labels.__getitem__, key="ex:base"
)
if baseline_id is None:
    end_page()
baseline_kind = next(r.kind for r in runs if r.id == baseline_id)
candidates = [r.id for r in runs if r.kind == baseline_kind and r.id != baseline_id]
if not candidates:
    st.caption(f"Record another {baseline_kind} run to compare against this one.")
    end_page()
candidate_id = right.selectbox(
    "Candidate", candidates, format_func=labels.__getitem__, key="ex:cand"
)
if candidate_id is None:
    end_page()
min_effect = st.slider(
    "Minimum effect size",
    0.0,
    0.2,
    0.02,
    0.01,
    key="ex:effect",
    help="The smallest mean change (on the 0-1 score) that counts as a regression or improvement.",
)

comparison = compare_runs(store, baseline_id, candidate_id, min_effect=min_effect)
verdict = comparison.verdict
message = {
    "regression": ("Regression detected", st.error, ":material/trending_down:"),
    "improvement": ("Improvement detected", st.success, ":material/trending_up:"),
    "no_significant_change": ("No significant change", st.info, ":material/trending_flat:"),
    "insufficient_data": ("Not enough matched rows to compare", st.info, ":material/help:"),
}[verdict]
message[1](message[0], icon=message[2])

if comparison.mean_delta is not None:
    # The verdict needs the whole interval on one side of zero and a mean change at
    # least the minimum effect: both conditions are visible on the line.
    st.plotly_chart(
        charts.ruling_line(
            comparison.mean_delta,
            band=min_effect,
            extent=charts.nice_extent(
                comparison.ci_low, comparison.ci_high, comparison.mean_delta, 2 * min_effect
            ),
            theme=chart_theme(),
            left_label="Regression",
            right_label="Improvement",
            band_label=f"Smaller than the minimum effect, ±{min_effect:g}",
            value_label=f"{comparison.mean_delta:+z.3f}",
            interval=(
                (comparison.ci_low, comparison.ci_high)
                if comparison.ci_low is not None and comparison.ci_high is not None
                else None
            ),
        ),
        key="ex:ruling",
        config=charts.CHART_CONFIG,
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Baseline mean", f"{comparison.baseline_mean:.3f}")
    c2.metric("Candidate mean", f"{comparison.candidate_mean:.3f}")
    # A figure of its own, not a green or red delta: only the verdict says whether it counts.
    c3.metric("Mean change", f"{comparison.mean_delta:+z.3f}")
    c4.metric("Matched rows", comparison.matched_rows)
    st.caption(
        "On the line, the diamond is the mean change and the bar its 95% confidence "
        f"interval, [{comparison.ci_low:+.3f}, {comparison.ci_high:+.3f}] "
        f"({comparison.ci_method}). Metric: {comparison.metric}. "
        "These are judge-scored differences, so the judge's own noise is part of them."
    )
for warning in comparison.warnings:
    st.warning(warning, icon=":material/info:")
st.download_button(
    "Download comparison report (Markdown)",
    run_report(store, candidate_id, baseline_id=baseline_id, min_effect=min_effect),
    file_name=f"report-{candidate_id}-vs-{baseline_id}.md",
    mime="text/markdown",
    key="ex:compare-dl",
    on_click="ignore",
    icon=":material/description:",
)

base_rows = {r.row_id: r for r in store.get_rows(baseline_id)}
cand_rows = {r.row_id: r for r in store.get_rows(candidate_id)}
deltas: list[tuple[str, float, float]] = []
for row_id, b in base_rows.items():
    c = cand_rows.get(row_id)
    if c is None or not (b.ok and c.ok):
        continue
    if baseline_kind == "pairwise":
        b_a, b_b, c_a, c_b = (
            b.overall_score_a,
            b.overall_score_b,
            c.overall_score_a,
            c.overall_score_b,
        )
        if b_a is None or b_b is None or c_a is None or c_b is None:
            continue
        before, after = b_a - b_b, c_a - c_b
    else:
        if b.overall_score is None or c.overall_score is None:
            continue
        before, after = b.overall_score, c.overall_score
    deltas.append((row_id, before, after))

if deltas:
    st.plotly_chart(
        charts.delta_bars(
            [row for row, _, _ in deltas],
            [after - before for _, before, after in deltas],
            theme=chart_theme(),
        ),
        key="ex:delta",
        config=charts.CHART_CONFIG,
    )
    st.dataframe(
        [
            {"row": row, "baseline": before, "candidate": after, "change": after - before}
            for row, before, after in sorted(deltas, key=lambda d: d[2] - d[1])
        ],
        hide_index=True,
    )

with st.expander("Run details"):
    for run_id in (baseline_id, candidate_id):
        run = store.require_run(run_id)
        st.markdown(f"**{run.name}** (`{run.id}`)")
        st.json(
            {
                "judge": f"{run.judge_provider}/{run.judge_model}",
                "prompt_version": run.prompt_version,
                "criteria": run.criteria,
                "dataset": run.dataset_source,
                "dataset_fingerprint": run.dataset_fingerprint,
                "llm_judge_version": run.config.get("llm_judge_version"),
            },
            expanded=False,
        )
