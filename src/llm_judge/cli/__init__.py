"""Command-line interface for llm_judge.

Examples::

    llm-judge list-criteria
    llm-judge evaluate --task "Summarise the text" \\
        --output-a-file a.txt --output-b-file b.txt \\
        --criteria "Helpfulness,Conciseness"
    llm-judge batch --input data.csv --output results.csv \\
        --criteria Creativity --workers 8

Each command module adds its commands to the parser, together with the function
that handles them and returns the exit code: 0 for success, 1 when the checked
thing failed (rows, a health check, a regression gate), 2 for an error in the
input or the configuration, and 130 for an interrupted run.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Callable

from .. import __version__
from ..exceptions import LLMJudgeError
from ..logging_config import configure_logging
from . import datasets, evaluations, experiments, service
from .common import CliError, Commands
from .output import for_a_terminal, make_console_safe

# In the order in which --help lists them.
_ADD_COMMANDS: tuple[Callable[[Commands], None], ...] = (
    evaluations.add_evaluate,
    datasets.add_batch,
    datasets.add_validate,
    datasets.add_stress,
    datasets.add_datasets,
    experiments.add_experiments,
    datasets.add_benchmark,
    evaluations.add_grade,
    evaluations.add_rank,
    evaluations.add_rag,
    evaluations.add_agent,
    evaluations.add_consistency,
    service.add_list_criteria,
    service.add_serve,
    service.add_providers,
    service.add_health,
    service.add_version,
)


def build_parser() -> argparse.ArgumentParser:
    """The parser of the whole command line."""
    parser = argparse.ArgumentParser(
        prog="llm-judge",
        description="LLM-as-Judge: evaluate and compare model outputs.",
    )
    parser.add_argument("--version", action="version", version=f"llm-judge {__version__}")
    parser.add_argument(
        "--log-level",
        default=None,
        help="Logging level (DEBUG, INFO, WARNING, ERROR). Default from env/INFO.",
    )
    parser.add_argument(
        "--provider",
        default=None,
        help="Judge backend: groq, ollama, openai_compatible or mock (offline, not an LLM). "
        "Default from JUDGE_PROVIDER, else groq.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for add in _ADD_COMMANDS:
        add(commands)
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns a process exit code."""
    make_console_safe(sys.stdout)
    make_console_safe(sys.stderr)
    args = build_parser().parse_args(argv)
    # Until the settings are loaded, which also reads them from .env.
    configure_logging(
        args.log_level or os.environ.get("LOG_LEVEL", "INFO"), os.environ.get("LOG_FORMAT", "text")
    )
    handler: Callable[[argparse.Namespace], int] = args.handler
    stdout, stderr = sys.stdout, sys.stderr
    if not getattr(args, "terminal_as_is", False):
        sys.stdout, sys.stderr = for_a_terminal(stdout), for_a_terminal(stderr)
    try:
        return handler(args)
    except (LLMJudgeError, CliError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    finally:
        sys.stdout, sys.stderr = stdout, stderr
