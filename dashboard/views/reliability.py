"""Reliability: how stable is the judge, and how much do two judges agree?"""

from __future__ import annotations

from collections import Counter

import streamlit as st

from dashboard import charts
from dashboard.inputs import kept
from dashboard.judge_bar import judge_bar, run_button
from dashboard.layout import chart_theme
from dashboard.render import metric_row, render_judge_badge
from dashboard.results import ask, saved_result
from dashboard.runs import COMPARE_PAGE, RUN_PAGE, run_label, run_labels
from dashboard.session import (
    app_settings,
    current_judge,
    experiment_store,
    judge_mode,
    session_settings,
)
from dashboard.text import plain
from llm_judge.providers.base import judge_identity
from llm_judge.reliability import judge_agreement, measure_consistency

settings = app_settings()
max_chars = settings.demo_max_input_chars if settings.demo_mode else None
st.title("Judge reliability")
st.caption(
    "LLM judges are noisy. Measure it before trusting a result. Intervals come from repeated "
    "samples, never from the model's own confidence."
)
judge_bar(temperature=False)

consistency_tab, agreement_tab = st.tabs(["Repeated-judgment consistency", "Judge agreement"])

with consistency_tab:
    task = st.text_input(
        "Task",
        key=kept("rel:task", "Explain what an API is to a non-technical reader"),
        max_chars=max_chars,
    )
    left, right = st.columns(2)
    output_a = left.text_area(
        "Output A",
        key=kept(
            "rel:a",
            "An API is like a waiter: it carries your order to the kitchen and brings back "
            "what you asked for.",
        ),
        max_chars=max_chars,
    )
    output_b = right.text_area(
        "Output B",
        key=kept("rel:b", "An API is an application programming interface."),
        max_chars=max_chars,
    )
    max_samples = 5 if settings.demo_mode else 10
    samples = st.slider("Samples", 2, max_samples, key=kept("rel:samples", min(5, max_samples)))
    temperature = st.slider(
        "Judge temperature",
        0.0,
        1.0,
        step=0.1,
        key=kept("rel:temperature", 0.7),
        help="At 0, only provider nondeterminism shows. Higher values probe sensitivity.",
    )
    if judge_mode() == "mock":
        st.caption("The mock judge is deterministic, so expect perfect consistency.")
    tie = session_settings().tie_margin
    inputs = (task, output_a, output_b, samples, temperature, tie)
    if run_button(f"Judge {samples} times", key="rel:run", calls=samples, pairs=True):
        if not (task.strip() and output_a.strip() and output_b.strip()):
            st.error("Fill in the task and both outputs.")
        else:
            judge = current_judge(temperature=temperature)
            ask(
                "rel",
                inputs,
                lambda: {
                    "judge": judge_identity(judge.provider),
                    "report": measure_consistency(
                        judge,
                        task,
                        output_a=output_a,
                        output_b=output_b,
                        samples=samples,
                        max_workers=2,
                    ),
                },
            )
    if saved := saved_result("rel", inputs):
        report = saved["report"]
        render_judge_badge(saved)
        rate = report.agreement_rate
        metric_row(
            ("Agreement with modal verdict", "n/a" if rate is None else f"{rate:.0%}"),
            ("Modal verdict", report.modal_winner or "-"),
            ("Successful samples", f"{report.succeeded}/{report.samples}"),
        )
        if report.mean is not None:
            st.plotly_chart(
                charts.ruling_line(
                    report.mean,
                    band=tie,
                    extent=1.0,
                    theme=chart_theme(),
                    left_label="A preferred",
                    right_label="B preferred",
                    band_label=f"Tie within ±{tie:g}",
                    value_label=charts.lead(report.mean),
                    a_minus_b=True,
                    interval=(
                        (report.ci_low, report.ci_high)
                        if report.ci_low is not None and report.ci_high is not None
                        else None
                    ),
                ),
                key="rel:ruling",
                config=charts.CHART_CONFIG,
            )
            st.caption(
                f"Score margin (A minus B) over the samples: mean {report.mean:+.3f}, sd "
                f"{report.std:.3f}, 95% CI [{report.ci_low:+.3f}, "
                f"{report.ci_high:+.3f}]. The diamond is the mean and the bar the interval."
            )
        st.dataframe(
            [{"verdict": k, "samples": v} for k, v in report.winner_counts.items()],
            hide_index=True,
        )
        for note in report.notes:
            st.info(note, icon=":material/info:")
        for error, count in Counter(report.errors).items():
            st.warning(f"{count} of {report.samples} samples failed: {plain(error)}")

with agreement_tab:
    st.caption(
        "Compare two recorded runs over the same rows, typically the same benchmark judged by "
        "two different judges."
    )
    runs = experiment_store().list_runs(limit=200)
    if len(runs) < 2:
        st.info(
            "Record at least two runs (e.g. on the Benchmarks page) to compare judges.",
            icon=":material/history:",
        )
        st.page_link(
            "dashboard/views/benchmarks.py", label="Run a benchmark", icon=":material/speed:"
        )
    else:
        labels = run_labels(runs, lambda r: f"{run_label(r)}, {r.judge_provider}/{r.judge_model}")
        left, right = st.columns(2)
        run_a = left.selectbox("Run A", list(labels), format_func=labels.__getitem__, key="rel:ra")
        kind = next(r.kind for r in runs if r.id == run_a)
        others = [r.id for r in runs if r.kind == kind and r.id != run_a]
        run_b = right.selectbox("Run B", others, format_func=labels.__getitem__, key="rel:rb")
        if run_a is not None and run_b is not None:
            agreement = judge_agreement(experiment_store(), run_a, run_b)
            figures = [("Matched rows", str(agreement.matched_rows))]
            if agreement.cohen_kappa is not None:
                figures += [
                    ("Winner agreement", f"{agreement.raw_agreement:.0%}"),
                    ("Cohen's kappa", f"{agreement.cohen_kappa:+.2f}"),
                ]
            if agreement.mean_absolute_difference is not None:
                rho = agreement.spearman
                figures += [
                    ("Spearman rho", "n/a" if rho is None else f"{rho:+.2f}"),
                    ("Mean |score difference|", f"{agreement.mean_absolute_difference:.3f}"),
                ]
            metric_row(*figures)
            for note in agreement.notes:
                st.caption(note)
            if agreement.matched_rows:
                with st.container(horizontal=True):
                    st.page_link(
                        COMPARE_PAGE,
                        label="See the rows where they differ",
                        icon=":material/compare_arrows:",
                        query_params={"baseline": run_a, "candidate": run_b},
                        width="content",
                    )
                    for name, run_id in (("A", run_a), ("B", run_b)):
                        st.page_link(
                            RUN_PAGE,
                            label=f"Open run {name}",
                            query_params={"id": run_id},
                            width="content",
                        )
        elif run_a is not None:
            st.caption(f"Record another {kind} run to compare with this one.")
