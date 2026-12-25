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
from ..judge import Judge
from ..models import Criterion

#: What ``add_subparsers`` returns; every command adds its own parser to it.
Commands: TypeAlias = "argparse._SubParsersAction[argparse.ArgumentParser]"


class CliError(Exception):
    """A usage or input problem: reported on stderr with exit code 2."""


# --- options ------------------------------------------------------------------------------


def add_instructions_options(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--instructions",
        default=None,
        help='Optional guidance for the judge, e.g. "Penalise answers without sources."',
    )
    p.add_argument("--instructions-file", default=None, help="Read the guidance from a file.")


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


def build_criteria(raw_criteria: str, raw_weights: str | None) -> list[Criterion]:
    """Resolve criteria names and apply any ``--weights``."""
    names = parse_criteria(raw_criteria)
    weights = _parse_weights(raw_weights)
    unknown = [n for n in weights if n not in names]
    if unknown:
        raise CliError(f"--weights names criteria not in --criteria: {unknown}")
    criteria: list[Criterion] = []
    for name in names:
        criterion = resolve_criterion(name)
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
        # Without the values: one of them could be a key put in the wrong variable.
        problems = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
        raise CliError(f"invalid settings: {problems}") from None
    return settings.model_copy(update=updates) if updates else settings


def build_judge(args: argparse.Namespace) -> Judge:
    """A judge with the settings of this command."""
    return judge_module.Judge(settings=load_settings(args))
