"""Everything that is stored about one judged row, and how two runs judged it."""

from __future__ import annotations

from typing import Any

import streamlit as st

from llm_judge import Criterion, JudgeResult, PointwiseResult, Winner, resolve_criterion
from llm_judge.experiments import RunInfo, StoredRow, row_flags, run_tie_margin

from . import charts
from .render import flag_name, render_pairwise, render_pointwise
from .session import app_settings
from .text import plain

_TEXT_NAMES = {
    "task_description": "Task",
    "output_a": "Output A",
    "output_b": "Output B",
    "output": "Output",
    "reference": "Reference answer",
}
_WINNERS = {"A": "A", "B": "B", "tie": "Tie"}


def run_criteria(run: RunInfo) -> list[Criterion]:
    """The criteria a run was judged on. An old run may have stored their names only."""
    stored = run.config.get("criteria") or [{"name": name} for name in run.criteria]
    return [
        Criterion.model_validate(c) if "scale_min" in c else resolve_criterion(c["name"])
        for c in stored
    ]


def row_table(run: RunInfo, rows: list[StoredRow]) -> list[dict[str, Any]]:
    """One line per stored row, for the columns of :func:`row_columns`."""
    tie_margin = run_tie_margin(run)
    table = []
    for row in rows:
        metadata = (row.result or {}).get("metadata") or {}
        line: dict[str, Any] = {"row": row.row_id}
        if run.kind == "pairwise":
            line |= {
                "winner": _WINNERS.get(row.overall_winner or "", ""),
                "a": row.overall_score_a,
                "b": row.overall_score_b,
            }
        else:
            line["score"] = row.overall_score
        line |= {
            "flags": ", ".join(flag_name(f) for f in row_flags(row, tie_margin=tie_margin)),
            "seconds": None if metadata.get("cache_hit") else metadata.get("latency_seconds"),
        }
        models = [m for m in row.models.values() if m]
        if models:
            line["models"] = " against ".join(models)
        if not row.ok:
            line["error"] = row.error
        table.append(line)
    return table


def row_columns() -> dict[str, Any]:
    number, text = st.column_config.NumberColumn, st.column_config.TextColumn
    return {
        "row": text("Row"),
        "winner": text("Winner", width="small"),
        "a": number("A", format="%.2f", width="small", help="Overall score of output A (0-1)."),
        "b": number("B", format="%.2f", width="small", help="Overall score of output B (0-1)."),
        "score": number("Score", format="%.2f", width="small", help="Overall score (0-1)."),
        "flags": text("Flags", width="large"),
        "seconds": number("Seconds", format="%.2f", width="small", help="Time the judge took."),
        "models": text("Models"),
        "error": text("Error", width="large"),
    }


def render_texts(row: StoredRow) -> None:
    """The judged texts, if the run stored them."""
    if row.inputs is None:
        if not app_settings().demo_mode:
            st.caption(
                "This run stored only hashes of the judged texts. Set `JUDGE_STORE_INPUTS=true` "
                "to keep the texts of new runs."
            )
        return
    texts = {name: text for name, text in row.inputs.items() if text}
    task = texts.pop("task_description", "")
    st.markdown("**Task**")
    _render_text(task)
    if texts:
        for column, (name, text) in zip(st.columns(len(texts)), texts.items(), strict=True):
            with column:
                st.markdown(f"**{_TEXT_NAMES.get(name, name)}**")
                _render_text(text)


def _render_text(text: str) -> None:
    """A judged text as it was written, in a box that scrolls when it is long."""
    with st.container(border=True, height=220 if len(text) > 600 else "content"):
        st.markdown(plain(text))


def render_row(run: RunInfo, row: StoredRow, key: str) -> None:
    """One judged row: its texts, the verdict, the reasoning and the raw result."""
    render_texts(row)
    if not row.ok or row.result is None:
        st.error(
            f"This row was not judged. {plain(row.error or 'No reason was stored.')}",
            icon=":material/error:",
        )
        return
    criteria = run_criteria(run)
    if run.kind == "pairwise":
        render_pairwise(
            JudgeResult.model_validate(row.result),
            criteria,
            key,
            tie_margin=run_tie_margin(run),
            show_judge=False,
        )
    else:
        render_pointwise(
            PointwiseResult.model_validate(row.result), key, criteria, show_judge=False
        )
    with st.expander("Raw result"):
        st.json(row.result, expanded=1)


def render_row_change(
    baseline: tuple[RunInfo, StoredRow], candidate: tuple[RunInfo, StoredRow]
) -> None:
    """How two runs judged the same row, side by side."""
    if candidate[1].inputs or not baseline[1].inputs:
        render_texts(candidate[1])
    else:
        render_texts(baseline[1])
    if candidate[1].content_fingerprint == baseline[1].content_fingerprint:
        st.caption(
            "Both runs judged the same texts, so any difference comes from the judge or its setup."
        )
    before, after = st.columns(2)
    for column, title, (run, row) in (
        (before, "Baseline", baseline),
        (after, "Candidate", candidate),
    ):
        with column:
            st.markdown(f"**{title}: {plain(run.name)}**")
            _render_reasoning(run, row)


def _render_reasoning(run: RunInfo, row: StoredRow) -> None:
    if not row.ok or row.result is None:
        st.markdown(f"Not judged. {plain(row.error or '')}")
        return
    if run.kind == "pairwise":
        judged = JudgeResult.model_validate(row.result)
        a, b = judged.overall_score_a, judged.overall_score_b
        winner = judged.overall_winner
        lead = winner.value if a is None or b is None else charts.lead(a - b)
        st.markdown(f"Verdict: {'a tie, ' if winner is Winner.TIE else ''}{lead}")
        if judged.overall_comment:
            st.markdown(plain(judged.overall_comment))
        for score in judged.criteria:
            st.markdown(
                f"**{plain(score.criterion)}**, A {score.output_a_score:g} and "
                f"B {score.output_b_score:g}  \n"
                f"A: {plain(score.output_a_explanation or 'No explanation.')}  \n"
                f"B: {plain(score.output_b_explanation or 'No explanation.')}"
            )
        warnings = judged.warnings
    else:
        graded = PointwiseResult.model_validate(row.result)
        st.markdown(f"Scored {graded.overall_score:.2f}")
        if graded.feedback:
            st.markdown(plain(graded.feedback))
        for criterion in graded.criteria:
            st.markdown(
                f"**{plain(criterion.criterion)}, {criterion.score:g}**  \n"
                f"{plain(criterion.explanation or 'No explanation.')}"
            )
        warnings = graded.warnings
    if warnings:
        st.caption("Flags: " + ", ".join(dict.fromkeys(flag_name(w.code) for w in warnings)) + ".")
