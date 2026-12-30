"""Analytics: how recorded runs compare in scores, warnings, agreement with people and effort.

Every number on this page is computed from stored results. Nothing is
estimated by an LLM.
"""

from __future__ import annotations

from collections import Counter
from statistics import fmean, median, pstdev

import streamlit as st

from dashboard import charts
from dashboard.activity import health_of
from dashboard.inputs import kept
from dashboard.layout import align_links, chart_theme, end_page
from dashboard.render import flag_name, metric_row
from dashboard.runs import (
    KIND_NAMES,
    RUN_PAGE,
    judge_name,
    local_datetime,
    open_run,
    rows_of,
    run_columns,
    run_label,
    run_labels,
    run_table,
    summary_of,
    time_column,
)
from dashboard.session import app_settings, experiment_store
from dashboard.tables import KEYBOARD_HINT, chosen_rows, selectable_table
from dashboard.text import plain
from llm_judge.experiments import RunInfo, failure_cause, run_tie_margin
from llm_judge.models import Usage

#: Runs the page can choose from, and those it draws.
_READ, _DRAWN = 500, 50

settings = app_settings()
store = experiment_store()
theme = chart_theme()
number = st.column_config.NumberColumn
st.title("Analytics")
st.caption(
    "Computed from the runs recorded in "
    + ("this browser session" if settings.demo_mode else "the experiment database")
    + ". Every number comes from stored results; none is estimated by an LLM."
)

runs = store.list_runs(limit=_READ)
if not runs:
    st.info(
        "No recorded runs yet. Run a benchmark, or evaluate a dataset with 'Record as "
        "experiment', and the analysis appears here.",
        icon=":material/insights:",
    )
    st.page_link("dashboard/views/benchmarks.py", label="Run a benchmark", icon=":material/speed:")
    end_page()
align_links()

# --- scope -----------------------------------------------------------------------------
ALL_RUNS, ALL_JUDGES = "All runs", "All judges"
left, middle, right = st.columns(3)
scope = left.selectbox(
    "Experiment",
    [ALL_RUNS, *sorted({r.experiment for r in runs if r.experiment})],
    key=kept("an:scope"),
)
in_scope = [r for r in runs if scope in (ALL_RUNS, r.experiment)]
judges = sorted({f"{r.judge_provider}/{r.judge_model}" for r in in_scope})
judge = middle.selectbox("Judge", [ALL_JUDGES, *judges], key=kept("an:judge"))
in_scope = [r for r in in_scope if judge in (ALL_JUDGES, f"{r.judge_provider}/{r.judge_model}")]
kind = right.selectbox(
    "Kind",
    [name for name in KIND_NAMES if any(r.kind == name for r in in_scope)],
    format_func=KIND_NAMES.__getitem__,
    key=kept("an:kind"),
)
# list_runs is newest first; analytics read oldest to newest.
matching = [r for r in in_scope if r.kind == kind]
selected: list[RunInfo] = matching[:_DRAWN][::-1]
names = [r.name for r in selected]
pairwise = kind == "pairwise"
if len(matching) > _DRAWN:
    st.caption(f"The newest {_DRAWN} of {len(matching)} runs. Choose an experiment to see others.")


def _scales(run: RunInfo) -> dict[str, tuple[float, float]]:
    scales = {}
    for c in run.config.get("criteria") or []:
        if "scale_min" in c and "scale_max" in c:
            scales[c["name"]] = (float(c["scale_min"]), float(c["scale_max"]))
    return scales


def _normalise(value: float, scale: tuple[float, float]) -> float:
    low, high = scale
    return (value - low) / (high - low) if high > low else 0.0


def _choose_run(key: str) -> RunInfo:
    """Choose one of the runs, the newest first, with a link to its page."""
    by_id = {r.id: r for r in reversed(selected)}
    run_id = st.selectbox(
        "Run", list(by_id), format_func=run_labels(by_id.values()).__getitem__, key=kept(key)
    )
    run = by_id[run_id]
    st.page_link(RUN_PAGE, label="Open this run", query_params={"id": run.id})
    return run


def trends() -> None:
    summaries = [summary_of(r) for r in selected]
    if pairwise:
        series = [
            ("Output A", [s.mean_overall_score_a for s in summaries]),
            ("Output B", [s.mean_overall_score_b for s in summaries]),
        ]
    else:
        series = [("Mean score", [s.mean_overall_score for s in summaries])]
    if len(selected) < 2:
        st.caption("Record at least two runs of this kind to see a trend.")
    st.plotly_chart(
        charts.trend_lines(names, series, theme=theme, y_title="Mean overall score (0-1)"),
        key="an:trend",
        config=charts.CHART_CONFIG,
    )
    differs = [
        what
        for what, values in (
            ("judges", {(r.judge_provider, r.judge_model) for r in selected}),
            ("prompt versions", {r.prompt_version for r in selected}),
            ("datasets", {r.dataset_source for r in selected}),
        )
        if len(values) > 1
    ]
    if differs:
        st.warning(
            f"These runs used different {' and '.join(differs)}, so part of any trend may come "
            "from that rather than from the outputs.",
            icon=":material/info:",
        )
    ids = [r.id for r in selected]
    picked = chosen_rows("an:runs", ids)
    if st.button(
        "Open",
        key="an:open",
        icon=":material/open_in_full:",
        disabled=not picked,
        help=f"Select a run in the table. {KEYBOARD_HINT}",
    ):
        open_run(picked[0])
    table = [
        {"number": i, **row, **{name: values[i - 1] for name, values in series}}
        for i, row in enumerate(run_table(selected), 1)
    ]
    selectable_table(
        table,
        key="an:runs",
        mode="single-row",
        columns={
            "number": number("No.", width=45),
            **run_columns(),
            **{name: number(name, format="%.3f", width=85) for name, _ in series},
        },
    )


def distribution() -> None:
    run = _choose_run("an:dist")
    ok_rows = [row for row in rows_of(run) if row.ok]
    if pairwise:
        scores = [
            row.overall_score_a - row.overall_score_b
            for row in ok_rows
            if row.overall_score_a is not None and row.overall_score_b is not None
        ]
        figure = charts.margin_histogram(
            scores,
            theme=theme,
            x_title="Score margin (left: A scored higher, right: B did)",
            tie_margin=run_tie_margin(run),
        )
    else:
        scores = [row.overall_score for row in ok_rows if row.overall_score is not None]
        figure = charts.score_histogram(scores, theme=theme, x_title="Overall score (0-1)")
    if not scores:
        st.caption("This run has no successfully scored rows.")
        return
    st.plotly_chart(figure, key="an:hist", config=charts.CHART_CONFIG)
    metric_row(
        ("Rows", len(scores)),
        ("Mean", charts.lead(fmean(scores)) if pairwise else f"{fmean(scores):.3f}"),
        ("Median", charts.lead(median(scores)) if pairwise else f"{median(scores):.3f}"),
        ("Spread (SD)", f"{pstdev(scores):.3f}"),
    )


def criteria() -> None:
    run = _choose_run("an:crit")
    means = summary_of(run).criteria_means
    scales = _scales(run)
    shown = [n for n in means if n in scales]
    if not shown:
        st.caption("No per-criterion scores were recorded for this run.")
        return
    if pairwise:
        figure = charts.criterion_comparison(
            shown,
            [_normalise(means[n].get("A", 0.0), scales[n]) for n in shown],
            [_normalise(means[n].get("B", 0.0), scales[n]) for n in shown],
            scale=None,
            theme=theme,
        )
    else:
        figure = charts.ranked_bars(
            shown,
            [_normalise(means[n].get("score", 0.0), scales[n]) for n in shown],
            theme=theme,
            x_title="Mean score, normalised to 0-1",
        )
    st.plotly_chart(figure, key="an:crit-chart", config=charts.CHART_CONFIG)
    st.dataframe(
        [
            {
                "criterion": n,
                "scale": f"{scales[n][0]:g}-{scales[n][1]:g}",
                **{f"mean ({side})": v for side, v in means[n].items()},
            }
            for n in shown
        ],
        hide_index=True,
    )


SIGNALS = {
    "position_inconsistent": "The verdict changed when the outputs were swapped. This measures "
    "position bias directly, and needs both orders.",
    "possible_verbosity_bias": "The winner was much longer than the other output.",
    "self_preference_risk": "A candidate is related to a model that judged it.",
    "identical_outputs": "Both outputs were the same text, yet one won.",
    "possible_prompt_injection": "An output contained text aimed at the judge.",
    "panel_split": "The members of a panel gave different verdicts, or scores far apart.",
    "provider_fallback": "A fallback provider answered instead of the configured judge.",
}


def warnings() -> None:
    st.caption(
        "Share of the judged rows that carried each reliability warning. These are heuristic "
        "signals: a flag isn't proof of bias, and no flag isn't proof of its absence."
    )
    counts = [summary_of(r).warning_counts for r in selected]
    codes = [*SIGNALS, *sorted({code for c in counts for code in c} - set(SIGNALS))]
    latest = selected[-1]
    if latest.succeeded:
        st.markdown(f"The latest run, {plain(run_label(latest))}:")
        st.plotly_chart(
            charts.ranked_bars(
                [flag_name(code) for code in codes],
                [counts[-1].get(code, 0) / latest.succeeded for code in codes],
                theme=theme,
                x_title="Share of rows",
            ),
            key="an:bias",
            config=charts.CHART_CONFIG,
        )
    st.dataframe(
        [
            {"run": r.name, "created": local_datetime(r.created_at)}
            | {code: c.get(code, 0) / r.succeeded if r.succeeded else None for code in codes}
            for r, c in zip(selected, counts, strict=True)
        ],
        hide_index=True,
        column_config={
            "run": "Run",
            "created": time_column(),
            **{code: number(flag_name(code), format="percent") for code in codes},
        },
    )
    with st.expander("What each signal means"):
        for code, meaning in SIGNALS.items():
            st.markdown(f"- **{flag_name(code)}**: {meaning}")
    if pairwise and not any(
        r.config.get("settings", {}).get("mitigate_position_bias") for r in selected
    ):
        st.caption(
            "None of these runs judged both orders, so position bias couldn't be measured. "
            "Switch it on at the top of the page that judges."
        )


def agreement() -> None:
    if pairwise:
        _agreement_with_votes()
    else:
        _agreement_with_scores()


def _agreement_with_votes() -> None:
    st.caption(
        "How often the verdicts match people's, for runs whose dataset has a human_winner "
        "column. Read each figure against always giving the most common label: a judge that is "
        "no better than that adds nothing."
    )
    labelled = [(r, labels) for r in selected if (labels := health_of(r).labels)]
    if not labelled:
        st.info("None of these runs has human labels.", icon=":material/how_to_vote:")
        return
    st.plotly_chart(
        charts.interval_trend(
            [r.name for r, _ in labelled],
            [
                (found.agreement.value, found.agreement.ci_low, found.agreement.ci_high)
                for _, found in labelled
            ],
            theme=theme,
            name="Judge",
            y_title="Agreement with human votes",
            number=".0%",
            reference=("Always the most common label", [a.majority_baseline for _, a in labelled]),
            value_range=(0, 1),
        ),
        key="an:agreement",
        config=charts.CHART_CONFIG,
    )
    st.dataframe(
        [
            {
                "number": i,
                "run": r.name,
                "created": local_datetime(r.created_at),
                "judge": judge_name(r),
                "rows": found.rows,
                "votes": found.votes,
                "agreement": found.agreement.value,
                "low": found.agreement.ci_low,
                "high": found.agreement.ci_high,
                "baseline": found.majority_baseline,
            }
            for i, (r, found) in enumerate(labelled, 1)
        ],
        hide_index=True,
        column_config={
            "number": number("No.", width=45),
            "run": "Run",
            "created": time_column(),
            "judge": "Judge",
            "rows": number("Labelled rows"),
            "votes": number("Votes"),
            "agreement": number("Agreement", format="percent"),
            "low": number("95% from", format="percent"),
            "high": number("to", format="percent"),
            "baseline": number("Most common label", format="percent"),
        },
    )
    _agreement_notes([(r, found.rows) for r, found in labelled])


def _agreement_with_scores() -> None:
    st.caption(
        "How close the judge's scores are to people's, for runs whose dataset has a human_score "
        "column. The rank correlation says whether both put the outputs in the same order: 1 is "
        "the same order, 0 is no relation."
    )
    labelled = [(r, scores) for r in selected if (scores := health_of(r).scores)]
    if not labelled:
        st.info("None of these runs has human scores.", icon=":material/how_to_vote:")
        return
    ranked = [(r, rho) for r, found in labelled if (rho := found.rank_correlation)]
    numbers = {r.id: i for i, (r, _) in enumerate(ranked, 1)}  # as on the chart's axis
    if ranked:
        st.plotly_chart(
            charts.interval_trend(
                [r.name for r, _ in ranked],
                [(rho.value, rho.ci_low, rho.ci_high) for _, rho in ranked],
                theme=theme,
                name="Judge",
                y_title="Rank correlation with people",
                number=".2f",
                value_range=(min(0, *(rho.ci_low for _, rho in ranked)), 1),
            ),
            key="an:agreement",
            config=charts.CHART_CONFIG,
        )
    st.dataframe(
        [
            {
                "number": numbers.get(r.id),
                "run": r.name,
                "created": local_datetime(r.created_at),
                "judge": judge_name(r),
                "rows": found.rows,
                "votes": found.votes,
                "correlation": found.rank_correlation and found.rank_correlation.value,
                "low": found.rank_correlation and found.rank_correlation.ci_low,
                "high": found.rank_correlation and found.rank_correlation.ci_high,
                "error": found.mean_error.value,
                "baseline": found.baseline_error,
            }
            for r, found in labelled
        ],
        hide_index=True,
        column_config={
            "number": number("No.", width=45),
            "run": "Run",
            "created": time_column(),
            "judge": "Judge",
            "rows": number("Labelled rows"),
            "votes": number("Scores"),
            "correlation": number("Rank correlation", format="%.2f"),
            "low": number("95% from", format="%.2f"),
            "high": number("to", format="%.2f"),
            "error": number("Mean distance", format="%.3f"),
            "baseline": number(
                "Always the average",
                format="%.3f",
                help="The mean distance of always giving the average human score. A judge that is "
                "further off adds nothing.",
            ),
        },
    )
    _agreement_notes([(r, found.rows) for r, found in labelled])


def _agreement_notes(labelled: list[tuple[RunInfo, int]]) -> None:
    if any(r.judge_provider == "mock" for r, _ in labelled):
        st.caption("The mock judge is a text heuristic. It says nothing about an LLM judge.")
    if any(rows < 30 for _, rows in labelled):
        st.caption(
            "Below about 30 labelled rows the intervals are rough. Overlapping intervals are no "
            "sign of a change."
        )


def effort() -> None:
    health = [health_of(r) for r in selected]
    usage = [summary_of(r).usage for r in selected]
    timed = [
        (r, h.latency_median, h.latency_p95)
        for r, h in zip(selected, health, strict=True)
        if h.latency_median is not None and h.latency_p95 is not None
    ]
    # As on the chart's axis, which has no place for a run without a time per verdict.
    numbers = {r.id: i for i, (r, _, _) in enumerate(timed, 1)}
    if timed:
        st.plotly_chart(
            charts.interval_trend(
                [r.name for r, _, _ in timed],
                [(middle, middle, slow) for _, middle, slow in timed],
                theme=theme,
                name="Median",
                y_title="Seconds per verdict",
                number=".2~f",
            ),
            key="an:latency",
            config=charts.CHART_CONFIG,
        )
        st.caption(
            "The diamond is the median time per verdict and the bar reaches to the 95th "
            "percentile (the slowest row, below 20). Retries and waiting for a rate limit count; "
            "answers from the cache don't."
            + (
                " A run without a number in the table has no such time, and is not on the chart."
                if len(timed) < len(selected)
                else ""
            )
        )
    known = [u for u in usage if u is not None and u.calls]
    if known:
        missing = len(selected) - len(known)
        st.markdown(
            f"Together: {Usage.total(known).describe()}"
            + (f". {missing} run(s) didn't record their calls." if missing else ".")
        )
    st.dataframe(
        [
            {
                "number": numbers.get(r.id) if timed else i,
                "run": r.name,
                "created": local_datetime(r.created_at),
                "judge": judge_name(r),
                "rows": r.total,
                "without": r.total - r.succeeded,
                "cached": h.cached_rows,
                "fallback": h.fallback_rows,
                "calls": u.calls if u else None,
                "tokens_in": u.prompt_tokens if u and u.prompt_tokens else None,
                "tokens_out": u.completion_tokens if u and u.completion_tokens else None,
                "cost": u.cost if u else None,
                "median": h.latency_median,
                "p95": h.latency_p95,
                "duration": r.duration_seconds,
            }
            for i, (r, h, u) in enumerate(zip(selected, health, usage, strict=True), 1)
        ],
        hide_index=True,
        column_config={
            "number": number("No.", width=45),
            "run": "Run",
            "created": time_column(),
            "judge": "Judge",
            "rows": number("Rows"),
            "without": number("No verdict", help="Rows that failed, or were not reached."),
            "cached": number("From cache"),
            "fallback": number("By a fallback"),
            "calls": number("Judge calls"),
            "tokens_in": number("Tokens in", format="localized"),
            "tokens_out": number("Tokens out", format="localized"),
            "cost": number("Cost", format="%.4g", help="At the prices in JUDGE_PRICES."),
            "median": number("Median (s)", format="%.2f"),
            "p95": number("95th pct. (s)", format="%.2f"),
            "duration": number("Whole run (s)", format="%.1f"),
        },
    )
    causes: Counter[str] = Counter()
    affected: Counter[str] = Counter()
    examples: dict[str, str] = {}  # each run names a cause by a message of its own
    for h in health:
        for message, count in h.failures.items():
            cause = failure_cause(message)
            causes[cause] += count
            affected[cause] += 1
            examples.setdefault(cause, message)
    if causes:
        st.markdown("#### Why rows failed")
        st.dataframe(
            [
                {"reason": examples[cause], "rows": count, "runs": affected[cause]}
                for cause, count in causes.most_common()
            ],
            hide_index=True,
            column_config={
                "reason": st.column_config.TextColumn("Reason", width="large"),
                "rows": number("Rows", width="small"),
                "runs": number("Runs", width="small"),
            },
        )


TABS = {
    "Trends": trends,
    "Scores": distribution,
    "Criteria": criteria,
    "Warnings": warnings,
    "Agreement with people": agreement,
    "Time and tokens": effort,
}
# Only the open tab runs: some read every row of every run, which takes a while the first time.
for tab, show in zip(
    st.tabs(list(TABS), key="an:tab", on_change="rerun"), TABS.values(), strict=True
):
    if tab.open:
        with tab:
            show()
