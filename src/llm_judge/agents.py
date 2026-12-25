"""Agent trajectory evaluation: deterministic trace checks plus a judged grade.

An agent run is described framework-agnostically as an :class:`AgentTrace`
(the task, the available tools, the ordered steps, and the final answer).
Evaluation has two independent parts:

* **Deterministic checks** (no LLM): unknown tools, missing required
  arguments, malformed calls, failed tool results, repeated identical calls,
  step-budget overruns, expected tools never used, and a missing final answer.
  They come with counts in :class:`AgentMetrics`.
* **A judged grade**: the trajectory is rendered as text and graded pointwise
  on agent criteria (task completion, tool selection, step efficiency, final
  answer quality), optionally against a reference answer.

The two are reported side by side rather than blended into one opaque number.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from .models import RESULT_SCHEMA_VERSION, Criterion, PointwiseResult

if TYPE_CHECKING:
    from .judge import Judge

DEFAULT_AGENT_CRITERIA = ("Task Completion", "Tool Selection", "Step Efficiency")
_MAX_STEPS = 200
_MAX_STEP_CHARS = 2_000
# Room for the note that replaces the steps left out of a long trace.
_OMISSION_NOTE_CHARS = 120


class ToolSpec(BaseModel):
    """A tool that was available to the agent."""

    name: str = Field(..., min_length=1)
    description: str = ""
    required_args: list[str] = Field(default_factory=list)


class AgentStep(BaseModel):
    """One step of an agent run: a thought, a tool call, its result or a message."""

    type: Literal["thought", "tool_call", "tool_result", "message"]
    content: str = ""
    tool: str | None = None
    arguments: dict[str, Any] = Field(default_factory=dict)
    error: bool = False


class AgentTrace(BaseModel):
    """An agent run to evaluate, independent of the agent framework."""

    task: str = Field(..., min_length=1)
    steps: list[AgentStep] = Field(default_factory=list, max_length=_MAX_STEPS)
    final_answer: str = ""
    tools: list[ToolSpec] = Field(default_factory=list)
    expected_tools: list[str] = Field(default_factory=list)
    reference_answer: str | None = None
    max_steps: int | None = Field(default=None, ge=1)


class TraceCheck(BaseModel):
    """A problem the deterministic checks found, with the step it occurred in."""

    code: str
    severity: Literal["error", "warning"]
    message: str
    step: int | None = None


class AgentMetrics(BaseModel):
    """Counts taken from the trace alone, without a judge."""

    steps: int
    tool_calls: int
    invalid_tool_calls: int
    failed_tool_calls: int
    repeated_calls: int
    expected_tool_recall: float | None = None
    within_step_budget: bool | None = None


class AgentResult(BaseModel):
    """The deterministic findings and the judged grade of one agent run."""

    schema_version: str = RESULT_SCHEMA_VERSION
    metrics: AgentMetrics
    checks: list[TraceCheck]
    grade: PointwiseResult
    #: The judged overall score (0-1). Deterministic findings are in ``checks``.
    overall_score: float | None


def _invalid_call(step: AgentStep, index: int, tools: dict[str, ToolSpec]) -> TraceCheck | None:
    """What is wrong with a tool call, judged by the tools the agent had."""
    if not step.tool:
        return TraceCheck(
            code="malformed_tool_call",
            severity="error",
            step=index,
            message="Tool call without a tool name.",
        )
    if not tools:
        return None
    if step.tool not in tools:
        return TraceCheck(
            code="unknown_tool",
            severity="error",
            step=index,
            message=f"Called '{step.tool}', which is not an available tool.",
        )
    missing = [a for a in tools[step.tool].required_args if a not in step.arguments]
    if missing:
        return TraceCheck(
            code="missing_arguments",
            severity="error",
            step=index,
            message=f"'{step.tool}' is missing required argument(s) {missing}.",
        )
    return None


def _check_steps(trace: AgentTrace) -> list[TraceCheck]:
    """Invalid and repeated tool calls and failed results, in the order of the steps."""
    checks: list[TraceCheck] = []
    tools = {t.name: t for t in trace.tools}
    seen_calls: set[str] = set()
    for index, step in enumerate(trace.steps, start=1):
        if step.type == "tool_call":
            invalid = _invalid_call(step, index, tools)
            if invalid:
                checks.append(invalid)
            if not step.tool:
                continue
            signature = json.dumps([step.tool, step.arguments], sort_keys=True, default=str)
            if signature in seen_calls:
                checks.append(
                    TraceCheck(
                        code="repeated_call",
                        severity="warning",
                        step=index,
                        message=f"Repeated an identical call to '{step.tool}'.",
                    )
                )
            seen_calls.add(signature)
        elif step.type == "tool_result" and step.error:
            source = f"Tool {step.tool}" if step.tool else "Tool"
            checks.append(
                TraceCheck(
                    code="tool_error",
                    severity="warning",
                    step=index,
                    message=f"{source} returned an error.",
                )
            )
    return checks


def check_trace(trace: AgentTrace) -> tuple[AgentMetrics, list[TraceCheck]]:
    """Run the deterministic trajectory checks."""
    checks = _check_steps(trace)
    found = Counter(check.code for check in checks)

    within_budget = None if trace.max_steps is None else len(trace.steps) <= trace.max_steps
    if within_budget is False:
        checks.append(
            TraceCheck(
                code="over_step_budget",
                severity="warning",
                message=f"{len(trace.steps)} steps exceed the budget of {trace.max_steps}.",
            )
        )

    calls = [step for step in trace.steps if step.type == "tool_call"]
    expected = set(trace.expected_tools)
    unused = expected - {call.tool for call in calls}
    checks.extend(
        TraceCheck(
            code="expected_tool_unused",
            severity="warning",
            message=f"Expected tool '{name}' was never called.",
        )
        for name in sorted(unused)
    )
    if not trace.final_answer.strip():
        checks.append(
            TraceCheck(
                code="no_final_answer",
                severity="error",
                message="The agent produced no final answer.",
            )
        )

    metrics = AgentMetrics(
        steps=len(trace.steps),
        tool_calls=len(calls),
        invalid_tool_calls=found["malformed_tool_call"]
        + found["unknown_tool"]
        + found["missing_arguments"],
        failed_tool_calls=found["tool_error"],
        repeated_calls=found["repeated_call"],
        expected_tool_recall=(round(1 - len(unused) / len(expected), 4) if expected else None),
        within_step_budget=within_budget,
    )
    return metrics, checks


def _clip(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= _MAX_STEP_CHARS else text[:_MAX_STEP_CHARS] + " [...]"


def render_trace(trace: AgentTrace, max_chars: int | None = None) -> str:
    """A compact, readable text form of the trajectory for the judge.

    With ``max_chars``, later steps are dropped (with an explicit marker) so the
    text fits. The tools and the final answer are always kept, so the judge
    never grades a trajectory whose outcome was cut off.
    """
    return _render_trace(trace, max_chars)[0]


def _render_trace(trace: AgentTrace, max_chars: int | None) -> tuple[str, int]:
    """The rendered trace, and how many later steps were left out of it."""
    head, steps, tail = _trace_sections(trace)
    if max_chars is None:
        return "\n".join([*head, *steps, *tail]), 0
    budget = max_chars - len("\n".join([*head, *tail])) - _OMISSION_NOTE_CHARS
    kept: list[str] = []
    omitted = 0
    used = 0
    for line in steps:
        if used + len(line) + 1 > budget:
            omitted = len(steps) - len(kept)
            kept.append(f"[... {omitted} later step(s) omitted to fit the input limit ...]")
            break
        kept.append(line)
        used += len(line) + 1
    return "\n".join([*head, *kept, *tail]), omitted


def _trace_sections(trace: AgentTrace) -> tuple[list[str], list[str], list[str]]:
    """The lines of the rendered trace: before the steps, the steps, and after them."""
    head: list[str] = []
    if trace.tools:
        head.append("Available tools:")
        for tool in trace.tools:
            required = f" (required: {', '.join(tool.required_args)})" if tool.required_args else ""
            head.append(f"- {tool.name}: {tool.description}{required}")
        head.append("")
    head.append("Trajectory:")
    steps = [_step_line(i, step) for i, step in enumerate(trace.steps, start=1)]
    tail = ["", f"Final answer: {trace.final_answer.strip() or '(none)'}"]
    return head, steps or ["(no steps)"], tail


def _step_line(index: int, step: AgentStep) -> str:
    if step.type == "tool_call":
        arguments = json.dumps(step.arguments, ensure_ascii=False, default=str)
        return f"[{index}] tool_call {step.tool or '?'} {_clip(arguments)}"
    if step.type == "tool_result":
        status = " (error)" if step.error else ""
        return f"[{index}] tool_result{status} {step.tool or ''}: {_clip(step.content)}"
    return f"[{index}] {step.type}: {_clip(step.content)}"


def run_agent_evaluation(
    judge: Judge,
    trace: AgentTrace | dict[str, Any],
    criteria: Sequence[Criterion | str] | None = None,
    *,
    candidate_model: str | None = None,
) -> AgentResult:
    """Evaluate an agent trajectory; see :meth:`Judge.evaluate_agent`."""
    if not isinstance(trace, AgentTrace):
        trace = AgentTrace.model_validate(trace)
    metrics, checks = check_trace(trace)
    task = f"An AI agent was given this task:\n{trace.task}"
    if trace.max_steps:
        task += f"\n(Step budget: {trace.max_steps}.)"
    rendered, omitted_steps = _render_trace(trace, judge.settings.max_input_chars)
    if omitted_steps:
        checks.append(
            TraceCheck(
                code="trace_truncated",
                severity="warning",
                message="The trace was longer than the input limit; later steps were not "
                "shown to the judge (the final answer was kept).",
            )
        )
    grade = judge.evaluate_pointwise(
        task,
        rendered,
        list(criteria) if criteria else list(DEFAULT_AGENT_CRITERIA),
        reference=trace.reference_answer,
        candidate_model=candidate_model,
    )
    return AgentResult(
        metrics=metrics, checks=checks, grade=grade, overall_score=grade.overall_score
    )
