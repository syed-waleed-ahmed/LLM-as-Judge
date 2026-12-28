"""Overview: recent runs and what in them needs a look, or how to begin when there are none."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

import streamlit as st

from dashboard import charts
from dashboard.activity import (
    Series,
    comparison_of,
    flagged,
    health_of,
    recent_series,
    reviewed_rows,
)
from dashboard.judge_bar import judge_bar
from dashboard.layout import align_links, end_page
from dashboard.render import metric_row
from dashboard.reviews import REVIEW_PAGE
from dashboard.runs import (
    COMPARE_PAGE,
    EXPERIMENTS_PAGE,
    RUN_PAGE,
    headline,
    judge_name,
    local_time,
    summary_of,
)
from dashboard.session import app_settings, experiment_store, judge_mode, live_status
from dashboard.text import plain
from llm_judge.experiments import RunComparison, RunInfo
from llm_judge.models import Usage

VIEWS = "dashboard/views"
#: Runs the page reads, newest first.
_READ = 500
_RECENT, _EXPERIMENTS = 6, 4
#: Runs in a sparkline.
_TREND = 12


def welcome() -> None:
    settings = app_settings()
    align_links()
    st.title("LLM-as-Judge")
    st.markdown(
        "Grade LLM outputs with an LLM judge: compare two answers, score one against criteria "
        "or a reference answer, or judge a whole dataset and see what changed since the last run."
    )
    if judge_mode() == "live":
        st.success(
            f"Live judging with **{settings.provider}**. Results are real LLM judgments.",
            icon=":material/gavel:",
        )
    else:
        available, detail = live_status(settings)
        hint = "" if available else f" (live judging unavailable: {plain(detail.rstrip('.'))})"
        st.info(
            "You're using the **offline mock judge**, a deterministic heuristic rather than an "
            f"LLM. It shows how everything works without any API key{hint}.",
            icon=":material/science:",
        )
    start, trust = st.columns(2, gap="large")
    with start:
        st.markdown("#### Start here")
        for page, label, icon, text in (
            (
                "playground",
                "Judge one example",
                ":material/compare:",
                "A against B, a grade, a check against a reference, or a ranking.",
            ),
            (
                "datasets",
                "Judge your own dataset",
                ":material/table:",
                "CSV, JSON, JSONL or YAML. Record the run to compare the next one with it.",
            ),
            (
                "benchmarks",
                "Run a bundled sample",
                ":material/speed:",
                "Five or six rows, enough to see a run from start to finish.",
            ),
        ):
            with st.container(gap=None):
                st.page_link(f"{VIEWS}/{page}.py", label=f"**{label}**", icon=icon)
                st.caption(text)
    with trust:
        st.markdown("#### Before you trust a verdict")
        st.markdown(
            "- Judge pairs **in both orders**. A judge can prefer whichever answer it reads "
            "first, and only the second order shows that.\n"
            "- Add people's verdicts to a dataset, in a `human_winner` or `human_score` column, "
            "and its run shows how well the judge **agrees with people**.\n"
            "- **Repeat** a judgment on the Reliability page to see how much the scores vary.\n"
            "- Read the **flagged rows**. A warning never changes a score, so the decision "
            "stays yours."
        )


def month_so_far(runs: Sequence[RunInfo]) -> None:
    since = datetime.now(UTC) - timedelta(days=30)
    recent = [r for r in runs if datetime.fromisoformat(r.created_at) >= since]
    st.markdown("#### Last 30 days")
    if not recent:
        st.caption("Nothing was recorded.")
        return
    more = "+" if len(recent) == _READ else ""
    parts = [summary.usage for r in recent if (summary := summary_of(r)).usage is not None]
    usage = Usage.total(parts)
    figures = [
        ("Runs", f"{len(recent):,}{more}", None),
        ("Rows judged", f"{sum(r.succeeded for r in recent):,}{more}", None),
        (
            "Rows without a verdict",
            f"{sum(r.total - r.succeeded for r in recent):,}{more}",
            "Rows that failed, or that a stopped run did not reach.",
        ),
    ]
    if usage.calls:
        figures.append(("Judge calls", f"{usage.calls:,}{more}", None))
    if tokens := usage.prompt_tokens + usage.completion_tokens:
        figures.append(
            (
                "Tokens",
                f"{tokens:,}{more}",
                f"{usage.prompt_tokens:,} in and {usage.completion_tokens:,} out, as the judge's "
                "server reported them.",
            )
        )
    if usage.cost is not None:
        figures.append(("Cost", f"{usage.cost:,.4g}{more}", "At the prices in JUDGE_PRICES."))
    metric_row(*figures)


def recent_runs(runs: Sequence[RunInfo]) -> None:
    st.markdown("#### Recent runs")
    reviewed = reviewed_rows()
    for run in runs[:_RECENT]:
        health = health_of(run)
        waiting = flagged(health) - reviewed.get(run.id, set())
        with st.container(gap=None):
            with st.container(horizontal=True, vertical_alignment="center", gap="small"):
                st.page_link(
                    RUN_PAGE,
                    label=f"**{plain(run.name)}**",
                    query_params={"id": run.id},
                    width="stretch",
                )
                if run.failed:
                    st.page_link(
                        RUN_PAGE,
                        label=f"{run.failed} failed",
                        icon=":material/error:",
                        help=f"{run.failed} of {run.total} rows have no verdict. See why.",
                        query_params={"id": run.id, "view": "failed"},
                        width="content",
                    )
                if waiting:
                    st.page_link(
                        REVIEW_PAGE,
                        label=f"{len(waiting)} flagged",
                        icon=":material/flag:",
                        help="Rows with a reliability warning that nobody has reviewed.",
                        query_params={"run": run.id, "queue": "doubtful"},
                        width="content",
                    )
            facts = [headline(run), judge_name(run), local_time(run.created_at)]
            if (seconds := health.latency_median) is not None and seconds >= 0.1:
                facts.append(f"{seconds:.1f} s per verdict")
            st.caption(plain(" · ".join(facts)))
    st.page_link(EXPERIMENTS_PAGE, label="**All runs**")


#: What a verdict means for the change that is shown, in words.
_VERDICTS = {
    "regression": "Worse than the run before",
    "improvement": "Better than the run before",
    "no_significant_change": "No clear change since the run before",
    "insufficient_data": "Too few rows in common with the run before to tell",
}


def change_note(comparison: RunComparison) -> str:
    note = _VERDICTS[comparison.verdict]
    if comparison.verdict != "insufficient_data" and comparison.ci_low is not None:
        note += f" (95% interval {comparison.ci_low:+.3f} to {comparison.ci_high:+.3f})"
    caveats = len(comparison.warnings)
    return f"{note}." + (f" Mind {caveats} caveat(s) in the comparison." if caveats else "")


def experiment_trend(series: Series) -> None:
    latest = series.runs[-1]
    scores = series.scores[-_TREND:]
    score = charts.lead(scores[-1]) if latest.kind == "pairwise" else f"{scores[-1]:.3f}"
    comparison = comparison_of(series.runs[-2], latest) if len(scores) > 1 else None
    clear = comparison is not None and comparison.verdict in ("regression", "improvement")
    delta = comparison.mean_delta if comparison else None
    box = st.container(border=True, gap="small")
    box.metric(
        plain(series.name),
        score,
        delta=None if delta is None else f"{delta:+z.3f}",
        # Green or red would say that the change counts, and only the verdict can.
        delta_color="normal" if clear else "off",
        delta_arrow="auto" if clear else "off",
        # The line fills its box, so between two runs any change would look like a steep one.
        chart_data=scores if len(scores) > 2 else None,
    )
    if comparison is None:
        box.caption("One run so far. Record another to see what changed.")
        return
    box.caption(change_note(comparison))
    box.page_link(
        COMPARE_PAGE,
        label="Compare the last two runs",
        icon=":material/compare_arrows:",
        query_params={"baseline": series.runs[-2].id, "candidate": latest.id},
    )


runs = experiment_store().list_runs(limit=_READ)
if not runs:
    welcome()
    end_page()

st.title("Overview")
judge_bar()
month_so_far(runs)
align_links()
series = recent_series(runs, _EXPERIMENTS)
# Streamlit stacks columns on a phone only. In a window between the two, a card got too narrow
# for its own figure.
st.html('<style>.st-key-overview [data-testid="stColumn"] { min-width: min(14rem, 100%); }</style>')
body = st.container(key="overview")
left, right = body.columns([3, 2], gap="medium") if series else (body, None)
with left:
    recent_runs(runs)
if right is not None:
    with right:
        st.markdown(
            "#### Experiments",
            help="The mean score of the latest run, from 0 to 1, or A's mean lead over B. The line "
            f"shows up to {_TREND} runs, scaled to fit.",
        )
        for entry in series:
            experiment_trend(entry)
