"""Agent evaluation: deterministic trajectory checks plus a judged grade."""

from __future__ import annotations

import json

import streamlit as st
from pydantic import ValidationError as PydanticValidationError

from dashboard.inputs import kept
from dashboard.judge_bar import judge_bar, run_button
from dashboard.render import metric_row, render_pointwise
from dashboard.results import ask, saved_result
from dashboard.session import app_settings, current_judge
from dashboard.text import plain
from llm_judge.agents import AgentTrace

settings = app_settings()
#: A trace is JSON around its texts, so the demo gives it ten times the room of one text.
max_chars = settings.demo_max_input_chars * 10 if settings.demo_mode else None
#: Checks that the page draws; a trace can have more than a thousand.
_SHOWN_CHECKS = 50

EXAMPLE = {
    "task": "What is the weather in Paris right now? Answer in one sentence.",
    "tools": [
        {
            "name": "geocode",
            "description": "Find coordinates for a place",
            "required_args": ["place"],
        },
        {
            "name": "weather",
            "description": "Current weather at coordinates",
            "required_args": ["lat", "lon"],
        },
    ],
    "expected_tools": ["geocode", "weather"],
    "max_steps": 6,
    "steps": [
        {"type": "thought", "content": "I need Paris's coordinates first."},
        {"type": "tool_call", "tool": "geocode", "arguments": {"place": "Paris"}},
        {"type": "tool_result", "tool": "geocode", "content": '{"lat": 48.86, "lon": 2.35}'},
        {"type": "tool_call", "tool": "weather", "arguments": {"lat": 48.86}},
        {"type": "tool_result", "tool": "weather", "error": True, "content": "missing lon"},
        {"type": "tool_call", "tool": "weather", "arguments": {"lat": 48.86, "lon": 2.35}},
        {"type": "tool_result", "tool": "weather", "content": "Sunny, 21 C"},
    ],
    "final_answer": "It is currently sunny and 21 C in Paris.",
}

st.title("Agent evaluation")
st.caption(
    "Paste or upload an agent trace (any framework, converted to this simple JSON form). "
    "Deterministic checks catch invalid or failed tool use; the judge grades the trajectory."
)
judge_bar(orders=False)

upload = st.file_uploader("Trace file (JSON)", type=["json"], key="ag:upload")
default = json.dumps(EXAMPLE, indent=2)
if upload:
    try:
        default = upload.getvalue().decode("utf-8-sig")  # editors on Windows may add a mark
    except UnicodeDecodeError:
        default = ""
        st.error(f"Can't read {plain(upload.name)}: it's not valid UTF-8 text. Save it as UTF-8.")
    if max_chars and len(default) > max_chars:
        st.error(
            f"{plain(upload.name)} has {len(default):,} characters; this demo takes a trace of "
            f"up to {max_chars:,}."
        )
        default = ""
# Keyed by the upload, so a new file replaces the text instead of being ignored
# (a keyed widget keeps its old value when only ``value=`` changes).
if upload:
    text = st.text_area(
        "Trace", value=default, height=360, key=f"ag:trace:{upload.file_id}", max_chars=max_chars
    )
else:
    text = st.text_area(
        "Trace", height=360, key=kept("ag:trace:example", default), max_chars=max_chars
    )

if run_button("Evaluate", key="ag:run"):
    try:
        trace = AgentTrace.model_validate_json(text)
    except PydanticValidationError as exc:
        problem = exc.errors()[0]
        where = ".".join(str(part) for part in problem.get("loc", ()))
        st.error(
            f"The trace is not valid{f' at {plain(where)}' if where else ''}: "
            f"{plain(problem.get('msg'))}"
        )
    else:
        judge = current_judge()
        ask("ag", text, lambda: judge.evaluate_agent(trace))

if result := saved_result("ag", text):
    m = result.metrics
    recall = m.expected_tool_recall
    metric_row(
        ("Steps", m.steps),
        ("Tool calls", m.tool_calls),
        ("Invalid / failed calls", f"{m.invalid_tool_calls} / {m.failed_tool_calls}"),
        ("Expected tools used", "n/a" if recall is None else f"{recall:.0%}"),
    )
    if result.checks:
        st.markdown("#### Trajectory checks")
        st.caption("Deterministic checks of the trace; no LLM is involved.")
        for check in result.checks[:_SHOWN_CHECKS]:
            where = f"step {check.step}: " if check.step else ""
            message = f"{where}{plain(check.message)}"
            if check.severity == "error":
                st.error(message, icon=":material/error:")
            else:
                st.warning(message, icon=":material/warning:")
        if len(result.checks) > _SHOWN_CHECKS:
            st.caption(f"And {len(result.checks) - _SHOWN_CHECKS:,} more of the same kinds.")
    else:
        st.success("No trajectory problems found.", icon=":material/check_circle:")
    st.markdown("#### Judged grade")
    render_pointwise(result.grade, key="ag")
