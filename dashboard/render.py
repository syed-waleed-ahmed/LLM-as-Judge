"""How evaluation results look on the pages."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

import streamlit as st

from llm_judge import (
    Criterion,
    EvaluationWarning,
    JudgeResult,
    PointwiseResult,
    RankingResult,
    Usage,
    Winner,
)
from llm_judge.calibration import ScoreAgreementReport, score_agreement_rows
from llm_judge.datasets import DatasetSummary
from llm_judge.human_agreement import (
    HumanAgreementReport,
    LabelAgreement,
    human_agreement_rows,
)

from . import charts
from .layout import chart_theme
from .session import session_settings
from .text import plain

MOCK_NOTICE = "Mock judge: a deterministic text heuristic, not an LLM. Use it to explore the UI."
#: Badge color per criterion winner: the colors of Output A and Output B in the charts.
_WINNER_BADGE = {
    Winner.A: ":blue-badge[A wins]",
    Winner.B: ":orange-badge[B wins]",
    Winner.TIE: ":gray-badge[Tie]",
}


def metric_row(*figures: tuple[str, int | str, str | None] | tuple[str, int | str]) -> None:
    """Figures side by side, as (label, value) or (label, value, explanation).

    Each is as wide as its text and the row wraps. Equal columns cut a figure in a narrow window.
    """
    with st.container(horizontal=True, gap="medium"):
        for label, value, *explanation in figures:
            st.metric(label, value, help=next(iter(explanation), None), width="content")


def render_judge_badge(metadata: dict[str, Any]) -> None:
    judge = metadata.get("judge")
    if not isinstance(judge, dict):
        return
    provider, model = judge.get("provider"), judge.get("model")
    if provider == "mock":
        st.badge("Mock judge (not an LLM)", icon=":material/science:", color="yellow")
        st.caption(MOCK_NOTICE)
    else:
        members = metadata.get("panel")
        name = f"a panel of {len(members)}" if members else f"{provider}/{model}"
        # The theme's red is the readable neighbour of the judge's ink: Streamlit's
        # "primary" badge would put 2.8:1 text on the dark theme (tests/test_theme.py).
        st.badge(f"Judged by {name}", icon=":material/gavel:", color="red")
    if metadata.get("instructions"):
        if provider == "mock":
            st.caption("The mock judge ignores instructions; they apply to live judges only.")
        else:
            st.caption("Judged with your instructions.")


def render_warnings(warnings: Sequence[EvaluationWarning]) -> None:
    """Reliability flags, shown beside the scores (they never change them)."""
    for warning in warnings:
        st.warning(
            f"**{flag_name(warning.code)}.** {plain(warning.message)}", icon=":material/flag:"
        )


def _download(label: str, payload: Any, file_name: str, key: str) -> None:
    st.download_button(
        label,
        data=json.dumps(payload, indent=2, ensure_ascii=False),
        file_name=file_name,
        mime="application/json",
        key=key,
        on_click="ignore",  # downloading must not rerun the page and clear the results
        icon=":material/download:",
    )


def _order_margins(metadata: dict[str, Any]) -> list[tuple[str, float]]:
    """A minus B in each order, when position-bias mitigation judged both."""
    runs = metadata.get("runs")
    if not isinstance(runs, dict):
        return []
    margins = []
    for order, name in (("original", "In the original order"), ("swapped", "With A and B swapped")):
        run = runs.get(order)
        if not isinstance(run, dict):
            continue
        a, b = run.get("overall_score_a"), run.get("overall_score_b")
        if isinstance(a, int | float) and isinstance(b, int | float):
            margins.append((name, float(a) - float(b)))
    return margins


def flag_name(code: str) -> str:
    """A warning's code as words: "Position inconsistent"."""
    return code.replace("_", " ").capitalize()


def _effort(metadata: dict[str, Any]) -> list[str]:
    """How long a judgment took, and what it used if its judge reported that."""
    notes = []
    latency = metadata.get("latency_seconds")
    if metadata.get("cache_hit"):
        notes.append("Answered from the cache, without a judge call.")
    elif isinstance(latency, int | float):
        notes.append(f"Judged in {latency:g} s.")
    usage = metadata.get("usage")
    if isinstance(usage, dict) and usage.get("calls"):
        notes.append(f"{Usage.model_validate(usage).describe()}.")
    return notes


def render_panel(metadata: dict[str, Any]) -> None:
    """What each member of a panel gave on its own, if a panel judged."""
    members = metadata.get("panel")
    if not isinstance(members, list) or not members:
        return
    st.markdown("#### Judge by judge")
    st.dataframe(
        [
            {
                "judge": m.get("model"),
                "provider": m.get("provider"),
                "verdict": {"A": "A wins", "B": "B wins"}.get(m.get("overall_winner"), "Tie"),
                "a": m.get("overall_score_a"),
                "b": m.get("overall_score_b"),
                "score": m.get("overall_score"),
                "seconds": m.get("latency_seconds"),
                "calls": (m.get("usage") or {}).get("calls"),
            }
            for m in members
        ],
        hide_index=True,
        column_order=[
            "judge",
            *(["score"] if "overall_score" in members[0] else ["verdict", "a", "b"]),
            "seconds",
            "calls",
            "provider",
        ],
        column_config={
            "judge": st.column_config.TextColumn("Judge", width=170),
            "verdict": st.column_config.TextColumn("Verdict", width=70),
            "a": st.column_config.NumberColumn("A scored", format="%.2f", width=75),
            "b": st.column_config.NumberColumn("B scored", format="%.2f", width=75),
            "score": st.column_config.NumberColumn("Score", format="%.2f"),
            "seconds": st.column_config.NumberColumn("Seconds", format="%.1f"),
            "calls": "Calls",
            "provider": "Provider",
        },
    )


def render_verdict(result: JudgeResult, key: str, tie_margin: float | None = None) -> None:
    """The overall verdict, drawn on a ruling line between the two outputs.

    A stored result brings the ``tie_margin`` it was judged with; otherwise it is the session's.
    """
    judge = "panel" if result.metadata.get("panel") else "judge"
    verdict = {
        Winner.A: "Output A is preferred overall.",
        Winner.B: "Output B is preferred overall.",
        Winner.TIE: f"The {judge} calls it a tie overall.",
    }[result.overall_winner]
    st.subheader(verdict)
    a, b = result.overall_score_a, result.overall_score_b
    if a is None or b is None:
        return
    margin = a - b
    tie = session_settings().tie_margin if tie_margin is None else tie_margin
    marks = _order_margins(result.metadata)
    st.plotly_chart(
        charts.ruling_line(
            margin,
            band=tie,
            extent=1.0,
            theme=chart_theme(),
            left_label=f"A scored {a:.2f}",
            right_label=f"B scored {b:.2f}",
            band_label=f"Tie within ±{tie:g}",
            value_label={
                Winner.A: charts.lead(margin),
                Winner.B: charts.lead(margin),
                Winner.TIE: f"{abs(margin):.2f} apart",
            }[result.overall_winner],
            marks=marks,
            a_minus_b=True,
        ),
        key=f"{key}:verdict",
        config=charts.CHART_CONFIG,
    )
    notes = [
        f"Overall scores are weighted means on a 0-1 scale, and a difference within "
        f"{tie:g} counts as a tie."
    ]
    if marks and all(abs(x - margin) < 0.005 for _, x in marks):
        notes.append("The margin is the same in both orders of the outputs.")
    elif marks:
        notes.append(
            "The rings are the margin in each order: "
            + " and ".join(f"{charts.lead(x)} {name[0].lower()}{name[1:]}" for name, x in marks)
            + "."
        )
    st.caption(" ".join(notes + _effort(result.metadata)))


def render_pairwise(
    result: JudgeResult,
    criteria: Sequence[Criterion],
    key: str,
    tie_margin: float | None = None,
    show_judge: bool = True,
) -> None:
    """A comparison. ``show_judge`` is off where the page has named the judge already."""
    if show_judge:
        render_judge_badge(result.metadata)
    render_verdict(result, key, tie_margin)
    if result.overall_comment:
        st.markdown(plain(result.overall_comment))
    render_warnings(result.warnings)
    render_panel(result.metadata)

    st.markdown("#### By criterion")
    scales = {(c.scale_min, c.scale_max) for c in criteria}
    by_name = {c.name: c for c in criteria}
    names = [s.criterion for s in result.criteria]
    if len(scales) == 1:
        a = [s.output_a_score for s in result.criteria]
        b = [s.output_b_score for s in result.criteria]
        scale: tuple[float, float] | None = next(iter(scales))
    else:
        a = [by_name[s.criterion].normalise(s.output_a_score) for s in result.criteria]
        b = [by_name[s.criterion].normalise(s.output_b_score) for s in result.criteria]
        scale = None
    st.plotly_chart(
        charts.criterion_comparison(names, a, b, scale=scale, theme=chart_theme()),
        key=f"{key}:chart",
        config=charts.CHART_CONFIG,
    )
    for score in result.criteria:
        st.markdown(f"**{plain(score.criterion)}** {_WINNER_BADGE[score.winner]}")
        left, right = st.columns(2)
        for column, side, value, why in (
            (left, "A", score.output_a_score, score.output_a_explanation),
            (right, "B", score.output_b_score, score.output_b_explanation),
        ):
            column.markdown(f"**{side} scored {value:g}**  \n{plain(why or 'No explanation.')}")
    _download("Download JSON", result.model_dump(mode="json"), "judgment.json", f"{key}:dl")


def render_pointwise(
    result: PointwiseResult,
    key: str,
    criteria: Sequence[Criterion] = (),
    show_judge: bool = True,
) -> None:
    """A graded output. Pass the criteria to show each score against its scale."""
    if show_judge:
        render_judge_badge(result.metadata)
    title = "Reference grading" if result.mode == "reference" else "Pointwise grading"
    st.subheader(f"{title}: {result.overall_score:.2f} overall")
    tops = {c.name: c.scale_max for c in criteria}
    figures = []
    for score in result.criteria:
        top = tops.get(score.criterion)
        shown = f"{score.score:g} of {top:g}" if top is not None else f"{score.score:g}"
        figures.append((plain(score.criterion), shown))
    metric_row(*figures)
    if notes := _effort(result.metadata):
        st.caption(" ".join(notes))
    if result.feedback:
        st.info(plain(result.feedback), icon=":material/lightbulb:")
    if result.mode == "reference":
        left, right = st.columns(2)
        with left:
            st.markdown("**Missing information**")
            for item in result.missing_information or ["None found."]:
                st.markdown(f"- {plain(item)}")
        with right:
            st.markdown("**Unsupported claims (possible hallucinations)**")
            for item in result.unsupported_claims or ["None found."]:
                st.markdown(f"- {plain(item)}")
        if result.reference_metrics:
            m = result.reference_metrics
            semantic = (
                f", semantic similarity {m.semantic_similarity:.3f} ({m.embedding_model})"
                if m.semantic_similarity is not None
                else ""
            )
            st.caption(
                f"Similarity to the reference (no LLM): token F1 {m.token_f1:.3f}, "
                f"exact match {'yes' if m.exact_match else 'no'}{semantic}."
            )
    render_warnings(result.warnings)
    render_panel(result.metadata)
    st.markdown("#### By criterion")
    for score in result.criteria:
        st.markdown(
            f"**{plain(score.criterion)}, {score.score:g}**  \n"
            f"{plain(score.explanation or 'No explanation.')}"
        )
    _download("Download JSON", result.model_dump(mode="json"), "grade.json", f"{key}:dl")


def render_ranking(result: RankingResult, key: str) -> None:
    render_judge_badge(result.metadata)
    first = [f"'{plain(r.candidate)}'" for r in result.leaderboard if r.rank == 1]
    if len(first) > 1:
        st.subheader(f"Leaderboard: {', '.join(first[:-1])} and {first[-1]} share first place")
    else:
        st.subheader(f"Leaderboard: {''.join(first) or '-'} ranks first")
    measure = "Win rate" if result.strategy == "round_robin" else "Overall score"
    st.plotly_chart(
        charts.ranked_bars(
            [r.candidate for r in result.leaderboard],
            [r.score for r in result.leaderboard],
            theme=chart_theme(),
            x_title=f"{measure} (0-1)",
        ),
        key=f"{key}:chart",
        config=charts.CHART_CONFIG,
    )
    st.dataframe(
        [
            {
                "rank": r.rank,
                "candidate": r.candidate,
                measure.lower(): r.score,
                "W-L-T": f"{r.wins}-{r.losses}-{r.ties}"
                if result.strategy == "round_robin"
                else "",
                "mean overall score": r.mean_overall_score,
            }
            for r in result.leaderboard
        ],
        hide_index=True,
    )
    render_warnings(result.warnings)
    _download("Download JSON", result.model_dump(mode="json"), "ranking.json", f"{key}:dl")


def render_human_agreement(report: HumanAgreementReport) -> None:
    """How a labelled run compares with its human votes, each number next to its yardstick."""
    st.markdown("#### Agreement with human labels")
    _measures(human_agreement_rows(report), report.notes)


def render_label_agreement(found: LabelAgreement) -> None:
    """How often the verdicts of a recorded run match the human votes on its rows."""
    agreement = found.agreement
    st.metric("Agreement with human votes", f"{agreement.value:.1%}")
    st.markdown(
        f"On {found.rows} labelled row(s) with {found.votes} vote(s); 95% interval "
        f"{agreement.ci_low:.1%} to {agreement.ci_high:.1%}. Always answering "
        f"'{found.majority_label}' would match {found.majority_baseline:.1%}."
    )


def render_score_agreement(report: ScoreAgreementReport) -> None:
    """How far the grades of a labelled run are from people's scores."""
    st.caption(
        f"{report.items} row(s) with {report.votes} human score(s). Every score is on a scale "
        "from 0 to 1."
    )
    _measures(score_agreement_rows(report), report.notes)


def pass_threshold_input(key: str) -> float | None:
    """The score that counts as a pass, or None to leave pass rates out."""
    return st.number_input(
        "Pass threshold (optional)",
        min_value=0.01,
        max_value=1.0,
        value=None,
        step=0.05,
        placeholder="e.g. 0.7",
        key=key,
        width=240,
        help="Counts a score of at least this much, from 0 to 1, as a pass, for the judge and for "
        "people. Shows how often the judge passes what people pass, and corrects its pass rate on "
        "the rows without a human score.",
    )


def _measures(rows: Sequence[tuple[str, str, str, str]], notes: Sequence[str]) -> None:
    headers = ("Measure", "Result", "95% interval", "Read it against")
    st.dataframe([dict(zip(headers, row, strict=True)) for row in rows], hide_index=True)
    for note in notes:
        st.caption(note)


def render_summary(summary: DatasetSummary, key: str) -> None:
    figures = [
        ("Rows evaluated", f"{summary.succeeded}/{summary.total}"),
        ("Failed", str(summary.failed)),
    ]
    if summary.kind == "pairwise":
        wins = f"{summary.wins_a} / {summary.wins_b} / {summary.ties}"
        figures.append(("Wins A / B / ties", wins))
    elif summary.mean_overall_score is not None:
        figures.append(("Mean overall score", f"{summary.mean_overall_score:.3f}"))
    metric_row(*figures)
    if summary.mean_token_f1 is not None:
        st.caption(
            f"Mean token F1 against the reference: {summary.mean_token_f1:.3f}. Rows with "
            f"unsupported claims: {summary.rows_with_unsupported_claims}."
        )
    if summary.models:
        pairwise = summary.kind == "pairwise"
        st.markdown("#### By model")
        st.plotly_chart(
            charts.ranked_bars(
                [m.model for m in summary.models],
                [(m.win_rate if pairwise else m.mean_overall_score) or 0.0 for m in summary.models],
                theme=chart_theme(),
                x_title="Win rate (ties count half)" if pairwise else "Mean overall score (0-1)",
                hover_suffix=[f" over {m.rows} row(s)" for m in summary.models],
            ),
            key=f"{key}:models",
            config=charts.CHART_CONFIG,
        )
        # Only what this kind of dataset has: outputs judged on their own win and lose nothing.
        numbers = (
            {"wins": "Wins", "losses": "Losses", "ties": "Ties", "win_rate": "Win rate"}
            if pairwise
            else {"mean_overall_score": "Mean overall score"}
        )
        names = {"model": "Model", "rows": "Rows", **numbers}
        st.dataframe(
            [{label: getattr(m, name) for name, label in names.items()} for m in summary.models],
            hide_index=True,
            column_config={
                label: st.column_config.NumberColumn(format="%.3f")
                for label in ("Win rate", "Mean overall score")
            },
        )
    if summary.usage is not None and summary.usage.calls:
        st.caption(f"{summary.usage.describe()}.")
    if summary.warning_counts:
        counts = ", ".join(f"{k.replace('_', ' ')} x{v}" for k, v in summary.warning_counts.items())
        st.caption(f"Reliability warnings: {counts}")
    for judge, rows in summary.fallback_rows.items():
        st.caption(plain(f"The fallback {judge} judged {rows} of {summary.succeeded} rows."))
