"""Compare two recorded runs: did the candidate regress, and in which rows?"""

from __future__ import annotations

import streamlit as st

from dashboard import charts
from dashboard.inspector import render_row_change
from dashboard.layout import chart_theme, end_page
from dashboard.render import metric_row
from dashboard.runs import find_run, rows_of, run_labels
from dashboard.session import experiment_store
from dashboard.tables import KEYBOARD_HINT, chosen_rows, selectable_table
from dashboard.text import plain
from llm_judge.experiments import RunInfo, compare_runs, row_deltas, run_report

store = experiment_store()
st.title("Compare runs")
st.caption(
    "Rows are paired by id. The candidate regressed when the whole confidence interval of the "
    "mean change lies below zero and the change is at least the minimum effect."
)

runs = {r.id: r for r in store.list_runs(limit=500)}
for name in ("baseline", "candidate"):  # a linked run can be older than the newest 500
    linked = st.query_params.get(name, "")
    if linked not in runs and (found := find_run(linked)):
        runs[found.id] = found
        st.query_params[name] = found.id  # a link may give only the start of the id
kinds = [r.kind for r in runs.values()]
if not any(kinds.count(kind) > 1 for kind in set(kinds)):
    st.info(
        "Record two runs of the same kind to compare them, for example before and after a "
        "change to your system.",
        icon=":material/compare_arrows:",
    )
    st.page_link("dashboard/views/benchmarks.py", label="Run a benchmark", icon=":material/speed:")
    end_page()


def others(run: RunInfo) -> list[str]:
    """The runs this one can be compared with, newest first."""
    return [r.id for r in runs.values() if r.kind == run.kind and r.id != run.id]


def first_pair() -> tuple[str, str]:
    """The runs that the link names, or the newest run and the one before it."""
    candidate = runs.get(st.query_params.get("candidate", ""))
    baseline = runs.get(st.query_params.get("baseline", ""))
    if candidate is None:
        pool = others(baseline) if baseline else [r.id for r in runs.values() if others(r)]
        candidate = runs[pool[0]] if pool else next(r for r in runs.values() if others(r))
    if baseline is None or baseline.id not in others(candidate):
        rest = others(candidate)
        if not rest:
            st.warning(f"There is no other {candidate.kind} run to compare that one with.")
            candidate = next(r for r in runs.values() if others(r))
            rest = others(candidate)
        order = list(runs)
        older = [r for r in rest if order.index(r) > order.index(candidate.id)]
        baseline = runs[(older or rest)[0]]
    return baseline.id, candidate.id


def swap() -> None:
    state = st.session_state
    state["cmp:base"], state["cmp:cand"] = state["cmp:cand"], state["cmp:base"]


state = st.session_state
opened = state.get("page_opened") or "cmp:base" not in state or "cmp:cand" not in state
if opened or state["cmp:base"] not in runs or state["cmp:cand"] not in runs:
    state["cmp:base"], state["cmp:cand"] = first_pair()

labels = run_labels(runs.values())
pickers = st.container(horizontal=True, vertical_alignment="bottom")
baseline_id = pickers.selectbox(
    "Baseline",
    [r.id for r in runs.values() if others(r)],
    format_func=labels.__getitem__,
    key="cmp:base",
)
options = others(runs[baseline_id])
if state["cmp:cand"] not in options:  # the new baseline is of another kind, or the candidate
    state["cmp:cand"] = options[0]
pickers.button("Swap", key="cmp:swap", on_click=swap)
candidate_id = pickers.selectbox(
    "Candidate", options, format_func=labels.__getitem__, key="cmp:cand"
)
st.query_params.from_dict({"baseline": baseline_id, "candidate": candidate_id})
min_effect = st.slider(
    "Minimum effect size",
    0.0,
    0.2,
    0.02,
    0.01,
    key="cmp:effect",
    help="The smallest mean change (on the 0-1 score) that counts as a regression or improvement.",
)

comparison = compare_runs(store, baseline_id, candidate_id, min_effect=min_effect)
message, alert, icon = {
    "regression": ("Regression detected", st.error, ":material/trending_down:"),
    "improvement": ("Improvement detected", st.success, ":material/trending_up:"),
    "no_significant_change": ("No significant change", st.info, ":material/trending_flat:"),
    "insufficient_data": ("Not enough matched rows to compare", st.info, ":material/help:"),
}[comparison.verdict]
alert(message, icon=icon)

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
        key="cmp:ruling",
        config=charts.CHART_CONFIG,
    )
    metric_row(
        ("Baseline mean", f"{comparison.baseline_mean:.3f}"),
        ("Candidate mean", f"{comparison.candidate_mean:.3f}"),
        # A figure of its own, not a green or red delta: only the verdict says whether it counts.
        ("Mean change", f"{comparison.mean_delta:+z.3f}"),
        ("Matched rows", comparison.matched_rows),
    )
    st.caption(
        "On the line, the diamond is the mean change and the bar its 95% confidence "
        f"interval, [{comparison.ci_low:+.3f}, {comparison.ci_high:+.3f}] "
        f"({comparison.ci_method}). "
        + (
            "The score of a pairwise row is A's lead over B: in a regression, A lost ground. "
            if runs[baseline_id].kind == "pairwise"
            else "The score is each row's overall score, from 0 to 1. "
        )
        + "These are judge-scored differences, so the judge's own noise is part of them."
    )
for warning in comparison.warnings:
    st.warning(plain(warning), icon=":material/info:")
st.download_button(
    "Comparison report",
    lambda: run_report(store, candidate_id, baseline_id=baseline_id, min_effect=min_effect),
    file_name=f"report-{candidate_id}-vs-{baseline_id}.md",
    mime="text/markdown",
    key="cmp:report",
    on_click="ignore",
    icon=":material/description:",
    help="The same comparison as shareable Markdown.",
)

base_rows = rows_of(runs[baseline_id])
cand_rows = rows_of(runs[candidate_id])
kind = runs[baseline_id].kind
deltas = row_deltas(base_rows, cand_rows, kind)
if not deltas:
    end_page()

st.markdown("#### Row by row")
if comparison.winner_flips:
    st.caption(f"{comparison.winner_flips} of {len(deltas)} rows have another winner now.")
changed_only = st.toggle(
    "Only rows that changed",
    key="cmp:changed",
    help="Rows whose score or winner differs between the two runs.",
)
moved = [d for d in deltas if d.delta or d.baseline_winner != d.candidate_winner]
listed = sorted(moved if changed_only else deltas, key=lambda d: d.delta)
if not listed:
    st.info("Every row has the same score and winner in both runs.", icon=":material/check_circle:")
    end_page()
if moved:
    st.plotly_chart(
        charts.delta_bars(
            [d.row_id for d in listed], [d.delta for d in listed], theme=chart_theme()
        ),
        key="cmp:delta",
        config=charts.CHART_CONFIG,
    )
ids = [d.row_id for d in listed]
picked = chosen_rows("cmp:rows", ids)
number = st.column_config.NumberColumn
selectable_table(
    [
        {
            "row": d.row_id,
            "baseline": d.baseline,
            "candidate": d.candidate,
            "change": d.delta,
            **(
                {"winner": f"{d.baseline_winner} to {d.candidate_winner}"}
                if d.baseline_winner != d.candidate_winner
                else {}
            ),
        }
        for d in listed
    ],
    key="cmp:rows",
    mode="single-row",
    columns={
        "row": "Row",
        "baseline": number("Baseline", format="%.3f"),
        "candidate": number("Candidate", format="%.3f"),
        "change": number("Change", format="%+.3f"),
        "winner": "New winner",
    },
)
if not picked:
    st.caption("Select a row to read both judgments side by side.", help=KEYBOARD_HINT)
    end_page()
row_id = picked[0]
st.markdown(f"#### Row {plain(row_id)}")
render_row_change(
    (runs[baseline_id], next(r for r in base_rows if r.row_id == row_id)),
    (runs[candidate_id], next(r for r in cand_rows if r.row_id == row_id)),
)
