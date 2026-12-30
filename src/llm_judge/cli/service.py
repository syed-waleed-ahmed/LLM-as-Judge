"""Commands about the installation: criteria, providers, health, version and the API server."""

from __future__ import annotations

import argparse
import sys
from typing import Any

from .. import __version__
from ..criteria import CRITERIA_PRESETS, REFERENCE_CRITERIA_PRESETS
from ..logging_config import level_number
from ..providers import registry
from ..providers.base import check_health
from .common import CliError, Commands, load_settings

_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


def add_list_criteria(commands: Commands) -> None:
    p = commands.add_parser("list-criteria", help="List built-in criteria presets.")
    p.set_defaults(handler=_list_criteria)


def _list_criteria(args: argparse.Namespace) -> int:
    print("Available criteria presets:\n")
    for name, criterion in CRITERIA_PRESETS.items():
        print(f"  {name}\n    {criterion.description}\n")
    print("Reference criteria (for `grade --reference`):\n")
    for name, criterion in REFERENCE_CRITERIA_PRESETS.items():
        print(f"  {name}\n    {criterion.description}\n")
    return 0


def add_serve(commands: Commands) -> None:
    p = commands.add_parser("serve", help="Run the REST API server (needs the [api] extra).")
    p.add_argument("--host", default="127.0.0.1", help="Interface to bind (default: localhost).")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(handler=_serve)


def _serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn

        from ..api import create_app
        from ..api.security import parse_keys
    except ImportError:
        raise CliError(
            "the API server needs FastAPI and Uvicorn: pip install 'llm-as-judge-platform[api]'"
        ) from None
    settings = load_settings(args)
    if args.host not in _LOCAL_HOSTS and not parse_keys(settings.api_keys):
        print(
            f"warning: serving on {args.host} without JUDGE_API_KEYS. Anyone who can reach "
            "this server can use (and exhaust) your provider quota.",
            file=sys.stderr,
        )
    print(f"LLM-as-Judge API on http://{args.host}:{args.port} (docs at /docs)")
    options: dict[str, Any] = {}
    if settings.log_format == "json":
        # Uvicorn's own set-up would undo ours, and the API logs each request itself.
        options = {"log_config": None, "access_log": False}
    name = (args.log_level or settings.log_level).strip().lower()
    # Uvicorn has names of its own ("trace") and fails on any other, such as "warn".
    level = name if name in uvicorn.config.LOG_LEVELS else level_number(name)
    uvicorn.run(create_app(settings), host=args.host, port=args.port, log_level=level, **options)
    return 0


def add_providers(commands: Commands) -> None:
    p = commands.add_parser(
        "providers", help="List judge providers and whether each is configured."
    )
    p.set_defaults(handler=_providers)


def _providers(args: argparse.Namespace) -> int:
    settings = load_settings(args)
    print("Judge providers:\n")
    for name in registry.provider_names():
        info = registry.provider_info(name)
        ready, detail = registry.configuration_status(name, settings)
        marker = "*" if name == settings.provider else " "
        status = "configured" if ready else "not configured"
        print(f"{marker} {name:<18} {status:<15} {info.cost}")
        print(f"    {info.description}")
        print(f"    {detail}\n")
    print("* active provider (set with JUDGE_PROVIDER or --provider).")
    print('  "configured" means the settings are present; run `llm-judge health` to test.')
    return 0


def add_health(commands: Commands) -> None:
    p = commands.add_parser(
        "health", help="Check that the active provider is reachable (no inference)."
    )
    p.set_defaults(handler=_health)


def _health(args: argparse.Namespace) -> int:
    settings = load_settings(args)
    health = check_health(registry.build_provider(settings))
    if health is None:
        print(f"{settings.provider}: no health check available")
        return 0
    status = "OK" if health.ok else "FAILED"
    print(f"{health.provider} ({health.model}): {status} - {health.detail}")
    return 0 if health.ok else 1


def add_version(commands: Commands) -> None:
    p = commands.add_parser("version", help="Print the version.")
    p.set_defaults(handler=_version)


def _version(args: argparse.Namespace) -> int:
    print(f"llm-judge {__version__}")
    return 0
