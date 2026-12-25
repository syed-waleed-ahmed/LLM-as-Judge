"""Commands that judge one input: evaluate, grade, rank, rag, agent and consistency."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from pydantic import ValidationError as PydanticValidationError

from ..agents import AgentTrace
from ..criteria import DEFAULT_REFERENCE_CRITERIA
from ..reliability import measure_consistency
from .common import (
    CliError,
    Commands,
    add_instructions_options,
    add_json_option,
    add_task_options,
    build_criteria,
    build_judge,
    guidance,
    optional_text,
    parse_criteria,
    read_file,
    required_text,
)
from .output import (
    print_agent,
    print_consistency,
    print_grade,
    print_json,
    print_judgment,
    print_rag,
    print_ranking,
)

# --- evaluate -----------------------------------------------------------------------------


def add_evaluate(commands: Commands) -> None:
    p = commands.add_parser("evaluate", help="Judge a single pair of outputs.")
    add_task_options(p)
    p.add_argument("--output-a", help="Output A text (inline).")
    p.add_argument("--output-a-file", help="Path to Output A.")
    p.add_argument("--output-b", help="Output B text (inline).")
    p.add_argument("--output-b-file", help="Path to Output B.")
    p.add_argument(
        "--criteria",
        default="Helpfulness",
        help="Comma-separated criteria names (presets or custom). Default: Helpfulness.",
    )
    p.add_argument(
        "--weights",
        default=None,
        help='Relative criterion weights, e.g. "Helpfulness=2,Conciseness=1". Default: 1 each.',
    )
    p.add_argument("--model-a", default=None, help="Name of the model that produced Output A.")
    p.add_argument("--model-b", default=None, help="Name of the model that produced Output B.")
    p.add_argument(
        "--mitigate-bias",
        action="store_true",
        help="Run each pair in both orders and average to reduce position bias.",
    )
    add_instructions_options(p)
    add_json_option(p)
    p.set_defaults(handler=_evaluate)


def _evaluate(args: argparse.Namespace) -> int:
    task = required_text(args.task, args.task_file, "task")
    output_a = required_text(args.output_a, args.output_a_file, "output-a")
    output_b = required_text(args.output_b, args.output_b_file, "output-b")
    criteria = build_criteria(args.criteria, args.weights)
    result = build_judge(args).evaluate(
        task,
        output_a,
        output_b,
        criteria,
        candidate_a_model=args.model_a,
        candidate_b_model=args.model_b,
        instructions=guidance(args),
    )
    if args.json:
        print_json(result)
    else:
        print_judgment(result)
    return 0


# --- grade --------------------------------------------------------------------------------


def add_grade(commands: Commands) -> None:
    p = commands.add_parser(
        "grade", help="Grade a single output, optionally against a reference answer."
    )
    add_task_options(p)
    p.add_argument("--output", help="Output text (inline).")
    p.add_argument("--output-file", help="Path to the output.")
    p.add_argument("--reference", help="Expected answer (inline); enables reference grading.")
    p.add_argument("--reference-file", help="Path to the expected answer.")
    p.add_argument(
        "--criteria",
        default=None,
        help="Comma-separated criteria. Default: Helpfulness, or Correctness,Completeness "
        "with a reference.",
    )
    p.add_argument("--weights", default=None, help='Relative weights, e.g. "Correctness=2".')
    p.add_argument("--model", default=None, help="Name of the model that produced the output.")
    add_instructions_options(p)
    add_json_option(p)
    p.set_defaults(handler=_grade)


def _grade(args: argparse.Namespace) -> int:
    task = required_text(args.task, args.task_file, "task")
    output = required_text(args.output, args.output_file, "output")
    reference = optional_text(args.reference, args.reference_file)
    default = ",".join(DEFAULT_REFERENCE_CRITERIA) if reference is not None else "Helpfulness"
    criteria = build_criteria(args.criteria or default, args.weights)
    result = build_judge(args).evaluate_pointwise(
        task,
        output,
        criteria,
        reference=reference,
        candidate_model=args.model,
        instructions=guidance(args),
    )
    if args.json:
        print_json(result)
    else:
        print_grade(result)
    return 0


# --- rank ---------------------------------------------------------------------------------


def add_rank(commands: Commands) -> None:
    p = commands.add_parser("rank", help="Rank several candidate outputs for one task.")
    add_task_options(p)
    p.add_argument(
        "--candidates-file",
        required=True,
        help='JSON file: {"id": "text", ...}, or a list of {"id", "output", "model"} objects.',
    )
    p.add_argument(
        "--strategy",
        choices=["round_robin", "pointwise"],
        default="round_robin",
        help="round_robin compares every pair; pointwise grades each candidate (cheaper).",
    )
    p.add_argument("--criteria", default="Helpfulness", help="Comma-separated criteria names.")
    p.add_argument("--weights", default=None, help='Relative weights, e.g. "Helpfulness=2".')
    p.add_argument("--workers", type=int, default=None, help="Max concurrent requests.")
    p.add_argument(
        "--mitigate-bias",
        action="store_true",
        help="Judge every pair in both orders (round_robin only; doubles the calls).",
    )
    add_instructions_options(p)
    add_json_option(p)
    p.set_defaults(handler=_rank)


def _rank(args: argparse.Namespace) -> int:
    task = required_text(args.task, args.task_file, "task")
    texts, models = _load_candidates(args.candidates_file)
    criteria = build_criteria(args.criteria, args.weights)
    result = build_judge(args).rank(
        task,
        texts,
        criteria,
        strategy=args.strategy,
        candidate_models={k: v for k, v in models.items() if v},
        max_workers=args.workers,
        instructions=guidance(args),
    )
    if args.json:
        print_json(result)
    else:
        print_ranking(result)
    return 0


def _load_candidates(path: str) -> tuple[dict[str, str], dict[str, str | None]]:
    """Read candidates (and optional models) from a JSON file."""
    try:
        data = json.loads(read_file(path))
    except (json.JSONDecodeError, RecursionError) as exc:
        raise CliError(f"{path} is not valid JSON: {exc}") from None
    if isinstance(data, dict) and all(isinstance(v, str) for v in data.values()):
        return {str(k): v for k, v in data.items()}, {}
    if isinstance(data, list) and all(isinstance(item, dict) for item in data):
        texts: dict[str, str] = {}
        models: dict[str, str | None] = {}
        for i, item in enumerate(data, start=1):
            cid = str(item.get("id") or i)
            if cid in texts:
                raise CliError(f"duplicate candidate id '{cid}' in {path}")
            output = item.get("output")
            texts[cid] = "" if output is None else str(output)  # the judge refuses an empty one
            models[cid] = item.get("model")
        return texts, models
    raise CliError(f'{path} must hold {{"id": "text"}} or a list of {{"id", "output"}} objects')


# --- rag ----------------------------------------------------------------------------------


def add_rag(commands: Commands) -> None:
    p = commands.add_parser("rag", help="Evaluate a RAG answer against its retrieved contexts.")
    p.add_argument("--question", required=True, help="The user question.")
    p.add_argument(
        "--context",
        action="append",
        default=[],
        help="A retrieved passage (repeat, in rank order).",
    )
    p.add_argument(
        "--contexts-file",
        default=None,
        help="JSON list of passages, or a text file (not named .json) with passages "
        "separated by blank lines.",
    )
    p.add_argument("--answer", help="The generated answer (inline).")
    p.add_argument("--answer-file", help="Path to the generated answer.")
    p.add_argument("--reference", help="Expected answer; enables context recall.")
    add_json_option(p)
    p.set_defaults(handler=_rag)


def _rag(args: argparse.Namespace) -> int:
    contexts = list(args.context)
    if args.contexts_file:
        contexts.extend(_load_contexts(args.contexts_file))
    if not contexts:
        raise CliError("provide --context (repeatable) or --contexts-file")
    answer = required_text(args.answer, args.answer_file, "answer")
    result = build_judge(args).evaluate_rag(
        args.question, contexts, answer, reference=args.reference
    )
    if args.json:
        print_json(result)
    else:
        print_rag(result)
    return 0


# A list of strings or objects. Plain text may start with "[1]" or a Markdown link.
_JSON_LIST_START_RE = re.compile(r"""\s*\[\s*["'{]""")


def _load_contexts(path: str) -> list[str]:
    """Read passages from a JSON list or from text with blank lines between them."""
    text = read_file(path)
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, RecursionError) as exc:
        if Path(path).suffix.lower() == ".json" or _JSON_LIST_START_RE.match(text):
            raise CliError(f"{path} is not valid JSON: {exc}") from None
        data = None
    if data is None:
        return [p.strip() for p in text.split("\n\n") if p.strip()]
    if isinstance(data, list) and all(isinstance(c, str) for c in data):
        return data
    raise CliError("--contexts-file JSON must be a list of strings")


# --- agent --------------------------------------------------------------------------------


def add_agent(commands: Commands) -> None:
    p = commands.add_parser("agent", help="Evaluate an agent trajectory from a JSON trace file.")
    p.add_argument("--trace-file", required=True, help="AgentTrace JSON (see llm_judge.agents).")
    p.add_argument(
        "--criteria", default=None, help="Comma-separated criteria (default: agent set)."
    )
    p.add_argument("--model", default=None, help="Name of the agent's model.")
    add_json_option(p)
    p.set_defaults(handler=_agent)


def _agent(args: argparse.Namespace) -> int:
    try:
        trace = AgentTrace.model_validate_json(read_file(args.trace_file))
    except PydanticValidationError as exc:
        raise CliError(f"invalid trace file: {exc}") from None
    criteria = parse_criteria(args.criteria) if args.criteria else None
    result = build_judge(args).evaluate_agent(trace, criteria, candidate_model=args.model)
    if args.json:
        print_json(result)
    else:
        print_agent(result)
    return 0


# --- consistency --------------------------------------------------------------------------


def _temperature(value: str) -> float:
    number = float(value)
    if not 0 <= number <= 2:
        raise argparse.ArgumentTypeError("must be between 0 and 2")
    return number


def add_consistency(commands: Commands) -> None:
    p = commands.add_parser(
        "consistency", help="Judge one input repeatedly and report how stable the verdict is."
    )
    add_task_options(p)
    p.add_argument("--output-a", help="Output A (pairwise check).")
    p.add_argument("--output-b", help="Output B (pairwise check).")
    p.add_argument("--output", help="A single output (pointwise check).")
    p.add_argument("--criteria", default="Helpfulness", help="Comma-separated criteria names.")
    p.add_argument("--samples", type=int, default=5, help="Number of repeated judgments (2-50).")
    p.add_argument(
        "--temperature",
        type=_temperature,
        default=None,
        help="Judge sampling temperature for this check (default: JUDGE_TEMPERATURE).",
    )
    add_json_option(p)
    p.set_defaults(handler=_consistency)


def _consistency(args: argparse.Namespace) -> int:
    task = required_text(args.task, args.task_file, "task")
    report = measure_consistency(
        build_judge(args),
        task,
        output_a=args.output_a,
        output_b=args.output_b,
        output=args.output,
        criteria=parse_criteria(args.criteria),
        samples=args.samples,
    )
    if args.json:
        print_json(report)
    else:
        print_consistency(report)
    return 0 if report.succeeded >= 2 else 1
