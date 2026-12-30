"""What several commands share: option groups, input files, criteria and settings."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TypeAlias

from pydantic import ValidationError as PydanticValidationError

from .. import config
from .. import judge as judge_module
from ..config import Settings
from ..criteria import resolve_criterion
from ..datasets.io import iter_rows
from ..exceptions import describe_problems
from ..judge import Judge
from ..logging_config import configure_logging
from ..models import Criterion

#: What ``add_subparsers`` returns; every command adds its own parser to it.
Commands: TypeAlias = "argparse._SubParsersAction[argparse.ArgumentParser]"


class CliError(Exception):
    """A usage or input problem: reported on stderr with exit code 2."""


# --- options ------------------------------------------------------------------------------


def at_least_one(value: str) -> int:
    """The type of an option that takes a whole number from 1 up."""
    try:
        number = int(value)
    except ValueError:
        number = 0
    if number < 1:
        raise argparse.ArgumentTypeError("must be a whole number, at least 1")
    return number


def add_instructions_options(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--instructions",
        default=None,
        help='Optional guidance for the judge, e.g. "Penalise answers without sources."',
    )
    p.add_argument("--instructions-file", default=None, help="Read the guidance from a file.")


def add_criteria_options(p: argparse.ArgumentParser, *, default: str) -> None:
    p.add_argument(
        "--criteria",
        default=None,
        help=f"Comma-separated criteria names, presets or your own. Default: {default}.",
    )
    p.add_argument(
        "--criteria-file",
        default=None,
        help="Read the criteria from a .json or .yaml file instead: a list of objects with a "
        "name and, optionally, description, scale_min, scale_max, weight and levels (what the "
        "scores mean).",
    )
    p.add_argument(
        "--weights",
        default=None,
        help='Relative criterion weights, e.g. "Helpfulness=2,Conciseness=1".',
    )


def add_task_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--task", help="Task description (inline).")
    p.add_argument("--task-file", help="Path to a file with the task description.")


def add_json_option(p: argparse.ArgumentParser) -> None:
    p.add_argument("--json", action="store_true", help="Print raw JSON instead of a summary.")


# --- input files --------------------------------------------------------------------------


def read_file(path: str) -> str:
    """A UTF-8 file's text, without the byte order mark that some Windows programs add."""
    try:
        return Path(path).read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        raise CliError(f"{path} is not UTF-8 text") from None
    except OSError as exc:
        raise CliError(f"can't read {path}: {exc.strerror}") from None


def required_text(value: str | None, file_value: str | None, name: str) -> str:
    """A text argument given inline or as ``--<name>-file``."""
    if file_value:
        return read_file(file_value)
    if value is not None:
        return value
    raise CliError(f"provide --{name} or --{name}-file")


def optional_text(value: str | None, file_value: str | None) -> str | None:
    if file_value:
        return read_file(file_value)
    return value


def guidance(args: argparse.Namespace) -> str | None:
    """The judge instructions from ``--instructions`` or ``--instructions-file``, if any."""
    text = optional_text(args.instructions, args.instructions_file)
    return text if text and text.strip() else None


# --- criteria and settings ----------------------------------------------------------------


def parse_criteria(raw: str) -> list[str]:
    return [c.strip() for c in raw.split(",") if c.strip()]


def _parse_weights(raw: str | None) -> dict[str, float]:
    """Parse ``"Name=2,Other=0.5"`` into a mapping, rejecting bad input."""
    weights: dict[str, float] = {}
    if not raw:
        return weights
    for item in (part.strip() for part in raw.split(",")):
        if not item:
            continue
        name, sep, value = item.rpartition("=")
        try:
            if not sep or not name.strip():
                raise ValueError
            weights[name.strip()] = float(value)
        except ValueError:
            raise CliError(f"invalid weight '{item}'; expected Name=number") from None
    return weights


def _criteria_from_file(path: str) -> list[Criterion]:
    criteria = []
    for number, row in enumerate(iter_rows(path, max_bytes=1_000_000, max_rows=100), start=1):
        name = str(row.get("name") or "")
        try:
            base = resolve_criterion(name).model_dump() if name else {}
            unknown = sorted(set(row) - set(Criterion.model_fields))
            if unknown:
                raise CliError(f"{path}: criterion {number} has unknown fields: {unknown}")
            given = {key: value for key, value in row.items() if value is not None}
            criteria.append(Criterion.model_validate({**base, **given}))
        except PydanticValidationError as exc:
            problem = exc.errors()[0]
            field = ".".join(str(part) for part in problem["loc"])
            raise CliError(
                f"{path}: criterion {number}: {field + ': ' if field else ''}{problem['msg']}"
            ) from None
    if not criteria:
        raise CliError(f"{path} holds no criteria")
    return criteria


def given_criteria(args: argparse.Namespace) -> list[Criterion] | None:
    """The criteria of ``--criteria`` or ``--criteria-file``, or None to leave them to the library.

    Its defaults depend on the data.
    """
    if args.criteria or args.criteria_file:
        return chosen_criteria(args, "")
    if args.weights:
        raise CliError("--weights needs --criteria or --criteria-file")
    return None


def chosen_criteria(args: argparse.Namespace, default: str) -> list[Criterion]:
    """The criteria of a command, by default those named in ``default``, with any ``--weights``."""
    if args.criteria and args.criteria_file:
        raise CliError("use either --criteria or --criteria-file")
    if args.criteria_file:
        listed = _criteria_from_file(args.criteria_file)
        found = {c.name: c for c in listed}
        if len(found) < len(listed):
            raise CliError(f"{args.criteria_file} names a criterion more than once")
    else:
        found = {name: resolve_criterion(name) for name in parse_criteria(args.criteria or default)}
    weights = _parse_weights(args.weights)
    unknown = [n for n in weights if n not in found]
    if unknown:
        raise CliError(f"--weights names criteria that are not used: {unknown}")
    criteria: list[Criterion] = []
    for name, criterion in found.items():
        if name in weights:
            try:
                criterion = Criterion.model_validate(
                    {**criterion.model_dump(), "weight": weights[name]}
                )
            except PydanticValidationError:
                raise CliError(
                    f"weight for '{name}' must be greater than 0 and at most 100"
                ) from None
        criteria.append(criterion)
    return criteria


def load_settings(args: argparse.Namespace) -> Settings:
    """The configured settings with the overrides of this command (--provider, ...)."""
    updates: dict[str, object] = {}
    if args.provider:
        updates["provider"] = args.provider.strip().lower().replace("-", "_")
    if getattr(args, "mitigate_bias", False):
        updates["mitigate_position_bias"] = True
    if hasattr(args, "single_order"):
        updates["mitigate_position_bias"] = not args.single_order
    if getattr(args, "temperature", None) is not None:
        updates["temperature"] = args.temperature
    try:
        settings = config.get_settings()
    except PydanticValidationError as exc:
        raise CliError(f"invalid settings: {describe_problems(exc)}") from None
    configure_logging(args.log_level or settings.log_level, settings.log_format)
    return settings.model_copy(update=updates) if updates else settings


def build_judge(args: argparse.Namespace) -> Judge:
    """A judge with the settings of this command."""
    return judge_module.Judge(settings=load_settings(args))
