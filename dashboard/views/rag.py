"""RAG evaluation: faithfulness, answer relevance, and context precision/recall."""

from __future__ import annotations

import streamlit as st

from dashboard.inputs import kept, rows_editor
from dashboard.judge_bar import judge_bar, run_button
from dashboard.render import metric_row, render_judge_badge, render_warnings
from dashboard.results import ask, saved_result
from dashboard.session import app_settings, current_judge
from dashboard.text import plain
from llm_judge.rag import MAX_CONTEXTS

settings = app_settings()
max_chars = settings.demo_max_input_chars if settings.demo_mode else None

st.title("RAG evaluation")
st.caption(
    "Checks a retrieval-augmented answer against the passages that were retrieved for it. "
    "The judge returns claim-level verdicts; the metrics are computed from them."
)
judge_bar(orders=False, panel=False)

question = st.text_input(
    "Question",
    key=kept(
        "rag:question",
        "What is the range of the Aurora 3 e-bike, and how long does it take to charge?",
    ),
    max_chars=max_chars,
)
st.caption(f"Retrieved contexts, in rank order (up to {MAX_CONTEXTS}).")
table = rows_editor(
    "rag:contexts",
    [
        {"passage": "The Aurora 3 e-bike has a 500 Wh battery and a range of up to 80 km."},
        {"passage": "Our showroom is open Monday to Saturday from 10:00 to 18:00."},
        {"passage": "A full charge of the Aurora 3 battery takes about 5 hours."},
    ],
)
answer = st.text_area(
    "Generated answer",
    key=kept(
        "rag:answer",
        "The Aurora 3 has a range of up to 80 km and charges fully in about 5 hours. "
        "It also comes with a free helmet.",
    ),
    max_chars=max_chars,
)
reference = st.text_area(
    "Reference answer (optional, enables context recall)",
    key=kept("rag:reference", "Up to 80 km; a full charge takes about 5 hours."),
    max_chars=max_chars,
)

contexts = [str(row.get("passage") or "").strip() for row in table]
contexts = [c for c in contexts if c]
inputs = (question, contexts, answer, reference)
if run_button("Evaluate", key="rag:run", panel=False):
    if not question.strip() or not answer.strip() or not contexts:
        st.error("Give a question, at least one context and an answer.")
    else:
        judge = current_judge()
        ask(
            "rag",
            inputs,
            lambda: judge.evaluate_rag(
                question, contexts, answer, reference=reference.strip() or None
            ),
        )

if result := saved_result("rag", inputs):
    render_judge_badge(result.metadata)

    def pct(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.0%}"

    metric_row(
        ("Faithfulness", pct(result.faithfulness), "Claims supported by contexts"),
        ("Answer relevance", pct(result.answer_relevance)),
        (
            "Context precision",
            pct(result.context_precision),
            "Average precision of relevant contexts in rank order",
        ),
        (
            "Context recall",
            pct(result.context_recall),
            "Reference statements covered by the contexts (needs a reference)",
        ),
    )
    render_warnings(result.warnings)
    st.markdown("#### Claims in the answer")
    st.dataframe(
        [
            {
                "claim": c.claim,
                "supported": "yes" if c.supported else "no",
                "supporting contexts": ", ".join(map(str, c.context_ids)) or "-",
            }
            for c in result.claims
        ],
        hide_index=True,
    )
    st.markdown("#### Retrieved contexts")
    st.dataframe(
        [
            {
                "rank": v.context_id,
                "relevant": "yes" if v.relevant else "no",
                "reason": v.reason,
            }
            for v in result.contexts
        ],
        hide_index=True,
    )
    if result.answer_relevance_explanation:
        st.caption(f"Answer relevance: {plain(result.answer_relevance_explanation)}")
