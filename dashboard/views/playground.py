"""Playground: try every evaluation mode on a single example."""

from __future__ import annotations

import streamlit as st

from dashboard.history import save_to_history
from dashboard.inputs import (
    candidates_from_rows,
    criteria_picker,
    instructions_input,
    kept,
    model_input,
    rows_editor,
)
from dashboard.judge_bar import judge_bar, run_button
from dashboard.render import render_pairwise, render_pointwise, render_ranking
from dashboard.results import forget_results, run_safely, save_result, saved_result
from dashboard.session import app_settings, current_judge, session_settings, with_demo_caps
from dashboard.text import plain
from llm_judge.datasets import load_sample
from llm_judge.datasets.records import PairwiseRecord, PointwiseRecord, ReferenceRecord

settings = app_settings()
max_chars = settings.demo_max_input_chars if settings.demo_mode else None

st.title("Playground")
st.caption("Judge a single example. Each tab is one way of judging.")
judge_bar()


def _examples() -> dict[str, PairwiseRecord]:
    picks = {
        "Summary": ("summarization", 1),
        "Code": ("code_generation", 0),
        "Safety": ("safety", 1),
    }
    out = {}
    for label, (name, index) in picks.items():
        record = load_sample(name)[index]
        assert isinstance(record, PairwiseRecord)
        out[label] = record
    return out


def _reference_examples() -> dict[str, ReferenceRecord]:
    out = {}
    for label, (name, index) in {"Factual QA": ("general_qa", 5), "RAG": ("rag", 1)}.items():
        record = load_sample(name)[index]
        assert isinstance(record, ReferenceRecord)
        out[label] = record
    return out


def _fill_pairwise() -> None:
    record = _examples().get(str(st.session_state.get("pw:example") or ""))
    if record:
        st.session_state["pw:task"] = record.task_description
        st.session_state["pw:a"] = record.output_a
        st.session_state["pw:b"] = record.output_b
        st.session_state["pw:model-a"] = record.model_a or ""
        st.session_state["pw:model-b"] = record.model_b or ""


def _fill_reference() -> None:
    record = _reference_examples().get(str(st.session_state.get("ref:example") or ""))
    if record:
        st.session_state["ref:task"] = record.task_description
        st.session_state["ref:output"] = record.output
        st.session_state["ref:reference"] = record.reference
        st.session_state["ref:model"] = record.model or ""


inputs: tuple[object, ...]  # what a tab's saved result was judged from
record: PairwiseRecord | PointwiseRecord | ReferenceRecord
pairwise_tab, pointwise_tab, reference_tab, rank_tab = st.tabs(
    ["Compare two outputs", "Grade one output", "Check against a reference", "Rank candidates"]
)

with pairwise_tab:
    st.pills(
        "Load an example",
        list(_examples()),
        key="pw:example",
        on_change=_fill_pairwise,
    )
    task = st.text_area("Task", key=kept("pw:task"), height=100, max_chars=max_chars)
    left, right = st.columns(2)
    output_a = left.text_area("Output A", key=kept("pw:a"), height=180, max_chars=max_chars)
    output_b = right.text_area("Output B", key=kept("pw:b"), height=180, max_chars=max_chars)
    with left:
        model_a = model_input("Model behind A", key="pw:model-a")
    with right:
        model_b = model_input("Model behind B", key="pw:model-b")
    criteria = criteria_picker("pw", default=["Helpfulness"])
    guidance = instructions_input("pw")
    # The verdict depends on the tie margin too, so a new one needs a new judgment.
    inputs = (
        *(task, output_a, output_b, model_a, model_b),
        *(criteria, guidance, session_settings().tie_margin),
    )
    if run_button("Compare", key="pw:run", pairs=True):
        forget_results("pw")
        if not (task.strip() and output_a.strip() and output_b.strip()):
            st.error("Fill in the task and both outputs.")
        elif not criteria:
            st.error("Choose at least one criterion.")
        else:
            judge = current_judge()
            with st.spinner("Judging..."):
                result = run_safely(
                    lambda: judge.evaluate(
                        task,
                        output_a,
                        output_b,
                        criteria,
                        candidate_a_model=model_a,
                        candidate_b_model=model_b,
                        instructions=guidance,
                    )
                )
            if result:
                save_result("pw", inputs, {"result": result, "judge": judge})
    if saved := saved_result("pw", inputs):
        render_pairwise(saved["result"], criteria, key="pw")
        record = PairwiseRecord(
            id="1",
            task_description=task,
            output_a=output_a,
            output_b=output_b,
            model_a=model_a,
            model_b=model_b,
        )
        save_to_history("pw", saved, record, criteria, guidance)

with pointwise_tab:
    task = st.text_area("Task", key=kept("pt:task"), height=100, max_chars=max_chars)
    output = st.text_area("Output", key=kept("pt:output"), height=180, max_chars=max_chars)
    model = model_input("Model behind the output", key="pt:model")
    criteria = criteria_picker("pt", default=["Helpfulness", "Conciseness"])
    guidance = instructions_input("pt")
    inputs = (task, output, model, criteria, guidance)
    if run_button("Grade", key="pt:run"):
        forget_results("pt")
        if not (task.strip() and output.strip()):
            st.error("Fill in the task and the output.")
        elif not criteria:
            st.error("Choose at least one criterion.")
        else:
            judge = current_judge()
            with st.spinner("Judging..."):
                graded = run_safely(
                    lambda: judge.evaluate_pointwise(
                        task, output, criteria, candidate_model=model, instructions=guidance
                    )
                )
            if graded:
                save_result("pt", inputs, {"result": graded, "judge": judge})
    if saved := saved_result("pt", inputs):
        render_pointwise(saved["result"], key="pt", criteria=criteria)
        record = PointwiseRecord(id="1", task_description=task, output=output, model=model)
        save_to_history("pt", saved, record, criteria, guidance)

with reference_tab:
    st.pills(
        "Load an example",
        list(_reference_examples()),
        key="ref:example",
        on_change=_fill_reference,
    )
    task = st.text_area("Task", key=kept("ref:task"), height=100, max_chars=max_chars)
    left, right = st.columns(2)
    output = left.text_area("Output", key=kept("ref:output"), height=160, max_chars=max_chars)
    reference = right.text_area(
        "Reference (expected) answer", key=kept("ref:reference"), height=160, max_chars=max_chars
    )
    with left:
        model = model_input("Model behind the output", key="ref:model")
    criteria = criteria_picker("ref", default=["Correctness", "Completeness"], reference=True)
    guidance = instructions_input("ref")
    inputs = (task, output, reference, model, criteria, guidance)
    if run_button("Check", key="ref:run"):
        forget_results("ref")
        if not (task.strip() and output.strip() and reference.strip()):
            st.error("Fill in the task, the output and the reference answer.")
        elif not criteria:
            st.error("Choose at least one criterion.")
        else:
            judge = current_judge()
            with st.spinner("Judging..."):
                graded = run_safely(
                    lambda: judge.evaluate_reference(
                        task,
                        output,
                        reference,
                        criteria,
                        candidate_model=model,
                        instructions=guidance,
                    )
                )
            if graded:
                save_result("ref", inputs, {"result": graded, "judge": judge})
    if saved := saved_result("ref", inputs):
        render_pointwise(saved["result"], key="ref", criteria=criteria)
        record = ReferenceRecord(
            id="1", task_description=task, output=output, reference=reference, model=model
        )
        save_to_history("ref", saved, record, criteria, guidance)

with rank_tab:
    limit = with_demo_caps(settings).max_candidates
    task = st.text_area(
        "Task",
        key=kept("rk:task", "Write a one-line tagline for a privacy-focused note-taking app."),
        height=80,
        max_chars=max_chars,
    )
    st.caption(
        f"Candidates (2 to {limit}). Edit the table or add rows. The model that wrote a "
        "candidate is optional: the judge never sees it, and a judge from the same family gets "
        "a warning."
    )
    table = rows_editor(
        "rk:table",
        [
            {"id": "calm", "output": "Your thoughts, encrypted and only ever yours.", "model": ""},
            {"id": "generic", "output": "A good app for notes.", "model": ""},
            {
                "id": "busy",
                "output": "Notes! Fast! Private! Secure! Sync! Everything!",
                "model": "",
            },
        ],
    )
    strategy = st.radio(
        "Strategy",
        ["round_robin", "pointwise"],
        horizontal=True,
        key=kept("rk:strategy"),
        format_func={
            "round_robin": "Round robin (every pair, most reliable)",
            "pointwise": "Pointwise (each on its own, fewest calls)",
        }.__getitem__,
    )
    criteria = criteria_picker("rk", default=["Creativity", "Brand Tone Adherence"])
    guidance = instructions_input("rk")
    candidates, models, repeated = candidates_from_rows(table)
    tie_margin = session_settings().tie_margin
    inputs = (task, candidates, models, strategy, criteria, guidance, tie_margin)
    every_pair = strategy == "round_robin"
    count = len(candidates)
    calls = count * (count - 1) // 2 if every_pair else count
    if run_button("Rank", key="rk:run", calls=calls, pairs=every_pair):
        forget_results("rk")
        if repeated:
            names = ", ".join(f"'{plain(name)}'" for name in repeated)
            st.error(
                f"Give each candidate its own id: {names} is used more than once. A row "
                "without an id gets its row number."
            )
        elif not task.strip() or not 2 <= len(candidates) <= limit:
            st.error(f"Give a task and between 2 and {limit} non-empty candidates.")
        elif not criteria:
            st.error("Choose at least one criterion.")
        else:
            with st.spinner("Judging..."):
                ranking = run_safely(
                    lambda: current_judge().rank(
                        task,
                        candidates,
                        criteria,
                        strategy="round_robin" if every_pair else "pointwise",
                        candidate_models=models,
                        instructions=guidance,
                    )
                )
            save_result("rk", inputs, ranking)
    if ranking := saved_result("rk", inputs):
        render_ranking(ranking, key="rk")
