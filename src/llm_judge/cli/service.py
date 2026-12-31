"""Commands about the installation: criteria, providers, health, version and the API server."""

from __future__ import annotations

import argparse
import ipaddress
import os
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
    # The web server colours its own lines on a terminal, with escape sequences.
    p.set_defaults(handler=_serve, terminal_as_is=True)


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
    options = _proxy_options(settings.api_trusted_proxies)
    if args.host not in _LOCAL_HOSTS and not parse_keys(settings.api_keys):
        print(
            f"warning: serving on {args.host} without JUDGE_API_KEYS. Anyone who can reach "
            "this server can use (and exhaust) your provider quota.",
            file=sys.stderr,
        )
    print(f"LLM-as-Judge API on http://{args.host}:{args.port} (docs at /docs)")
    if settings.log_format == "json":
        # Uvicorn's own set-up would undo ours, and the API logs each request itself.
        options |= {"log_config": None, "access_log": False}
    name = (args.log_level or settings.log_level).strip().lower()
    # Uvicorn has names of its own ("trace") and fails on any other, such as "warn".
    level = name if name in uvicorn.config.LOG_LEVELS else level_number(name)
    uvicorn.run(create_app(settings), host=args.host, port=args.port, log_level=level, **options)
    return 0


def _proxy_options(trusted_proxies: str) -> dict[str, Any]:
    """From whom Uvicorn believes X-Forwarded-For: the proxies that the operator named.

    Left to itself it believes the server's own machine. A client there could then give
    itself a new address with every request, and the rate limit would never reach it.
    """
    entries = [entry.strip() for entry in trusted_proxies.split(",") if entry.strip()]
    for number, entry in enumerate(entries, start=1):
        # As Uvicorn reads them. What it can't read, it takes for a name and never trusts.
        read = ipaddress.ip_network if "/" in entry else ipaddress.ip_address
        try:
            read(entry)
        except ValueError:
            raise CliError(
                f"JUDGE_API_TRUSTED_PROXIES: entry {number} is no IP address or network. Name "
                "your reverse proxies like 127.0.0.1 or 10.0.0.0/8, comma-separated."
            ) from None
    # Uvicorn's own variable counts as the operator's word too.
    trusted = ",".join(entries) or os.environ.get("FORWARDED_ALLOW_IPS", "").strip()
    if not trusted:
        return {"proxy_headers": False}
    return {"proxy_headers": True, "forwarded_allow_ips": trusted}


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
