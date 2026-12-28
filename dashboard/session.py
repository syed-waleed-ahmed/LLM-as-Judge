"""The settings, the judge and the experiment store of one visitor's session.

Two operating modes:

* **Local** (default): full features, runs persist to ``JUDGE_DB_PATH``.
* **Public demo** (``JUDGE_DEMO_MODE=true``, e.g. on Streamlit Community
  Cloud): live judging is capped per visitor session and per day, inputs are
  size-limited, and each visitor's runs live only in their own session, so
  nothing is shared between visitors or persisted.

The judge is either the configured live provider (when it has credentials) or
the offline mock. Every result says which one produced it.
"""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import Any

import streamlit as st

from llm_judge import Judge, __version__
from llm_judge.config import Settings
from llm_judge.experiments import ExperimentStore
from llm_judge.logging_config import configure_logging
from llm_judge.providers import (
    CallBudget,
    MockProvider,
    QuotaProvider,
    build_provider,
    configuration_status,
)
from llm_judge.providers.registry import MODEL_SETTINGS

#: Judging settings a visitor may change for their own session (Settings page).
SESSION_SETTINGS = ("temperature", "tie_margin")
#: The choices of judge that outlive the page they were made on.
_JUDGE_CHOICES = ("judge_mode", "mitigate_bias", *(f"set:{name}" for name in SESSION_SETTINGS))
#: Rows one dataset run evaluates at most, outside the public demo.
_MAX_ROWS = 200
_DEMO_MAX_CRITERIA = 8
_DEMO_MAX_INSTRUCTIONS_CHARS = 1_000


def _secrets_to_env() -> None:
    """Expose Streamlit secrets (Streamlit Community Cloud) as environment settings."""
    try:
        secrets = {k: st.secrets[k] for k in st.secrets}
    except Exception:  # no secrets.toml: local runs use .env / the environment instead
        return
    for key, value in secrets.items():
        if key.startswith(("JUDGE_", "GROQ_")) and isinstance(value, (str, int, float, bool)):
            os.environ.setdefault(key, str(value))


def package_version_mismatch(root: Path) -> tuple[str, str] | None:
    """(installed, source) versions when the imported package isn't this checkout's code.

    A deployment that reuses an old install while the repository updates would
    otherwise fail with an unexplained ImportError on the newest pages.
    """
    init = root / "src" / "llm_judge" / "__init__.py"
    try:
        match = re.search(r'^__version__ = "([^"]+)"', init.read_text(encoding="utf-8"), re.M)
    except OSError:
        return None
    if match and match.group(1) != __version__:
        return __version__, match.group(1)
    return None


def app_settings() -> Settings:
    """The server-wide settings, from the environment or Streamlit secrets."""
    _secrets_to_env()
    settings = Settings()
    configure_logging(settings.log_level, settings.log_format)
    return settings


def live_status(settings: Settings) -> tuple[bool, str]:
    """Whether a live (non-mock) judge is available, with an explanation."""
    if settings.provider == "mock":
        return False, "JUDGE_PROVIDER is set to mock."
    return configuration_status(settings.provider, settings)


def judge_mode() -> str:
    """``"live"`` or ``"mock"``, as chosen at the top of an evaluation page."""
    return str(st.session_state.get("judge_mode", "mock"))


def mitigates_bias() -> bool:
    """Whether this session judges pairs in both orders."""
    default = app_settings().mitigate_position_bias
    return bool(st.session_state.get("mitigate_bias", default))


def session_settings() -> Settings:
    """The settings with this session's choices applied: the Settings page's, and a profile's."""
    settings = app_settings()
    state = st.session_state
    overrides: dict[str, Any] = {
        name: state[f"set:{name}"]
        for name in SESSION_SETTINGS
        if state.get(f"set:{name}") is not None
    }
    if state.get("judge:provider"):
        overrides["provider"] = state["judge:provider"]
        if state.get("judge:model") and (field := MODEL_SETTINGS.get(state["judge:provider"])):
            overrides[field] = state["judge:model"]
        # A judge can't fall back to itself, and the registry refuses a setup that says so.
        overrides["fallback_providers"] = ",".join(
            name
            for name in settings.fallback_providers.split(",")
            if name.strip() != state["judge:provider"]
        )
    return settings.model_copy(update=overrides) if overrides else settings


def keep_judge_choices() -> None:
    """Start with a live judge if there is one, and keep the visitor's choices on every page.

    Streamlit drops a widget's value once its page isn't shown, so without this the choices
    would be gone by the time a visitor judges anything. Writing a value back keeps it.
    """
    state = st.session_state
    options = ["live", "mock"] if live_status(session_settings())[0] else ["mock"]
    if state.get("judge_mode") not in options:
        state["judge_mode"] = options[0]
    state.setdefault("mitigate_bias", app_settings().mitigate_position_bias)
    for key in _JUDGE_CHOICES:
        if key in state:
            state[key] = state[key]


def with_demo_caps(settings: Settings) -> Settings:
    """The settings with what a visitor of the public demo may send at most."""
    if not settings.demo_mode:
        return settings
    return settings.model_copy(
        update={
            "max_input_chars": settings.demo_max_input_chars,
            "max_candidates": settings.demo_max_candidates,
            "max_criteria": min(settings.max_criteria, _DEMO_MAX_CRITERIA),
            "max_instructions_chars": min(
                settings.max_instructions_chars, _DEMO_MAX_INSTRUCTIONS_CHARS
            ),
        }
    )


def stored_texts_note() -> str:
    """What a recorded run keeps of the texts that were judged."""
    if app_settings().demo_mode:
        return "In this demo, runs and the judged texts are kept in memory for your session only."
    if app_settings().store_inputs:
        return (
            "The judged texts are stored with each run, because `JUDGE_STORE_INPUTS` is on. "
            "Everyone who can read the database, or has a key for its API, can read them."
        )
    return (
        "Raw task text, outputs and references are stored only as hashes, although judge "
        "explanations can quote them."
    )


#: What is kept of a dataset run besides its record (see dashboard/background.py).
UNRECORDED_NOTE = (
    "The verdicts of a dataset run that is unfinished or not recorded are kept next to the "
    "database for up to 30 days, so that the run can continue."
)


def row_limit() -> int:
    """The most rows that one dataset run evaluates."""
    settings = app_settings()
    return settings.demo_max_rows if settings.demo_mode else _MAX_ROWS


@st.cache_resource(show_spinner=False, max_entries=32)
def _shared_judge(live: bool, fingerprint: str, _settings: Settings) -> Judge:
    """One judge per set of server settings and temperature, shared by every session.

    Sharing it keeps one HTTP client, and lets every session wait out a pause that the
    provider asked for. ``fingerprint`` is a hash of all settings, so any change to them (a
    rotated key, another model or endpoint) gives a new judge; Streamlit ignores ``_settings``.
    """
    provider = build_provider(_settings) if live else MockProvider()
    return Judge(provider=provider, settings=_settings)


@st.cache_resource(show_spinner=False)
def _daily_budget(limit: int) -> CallBudget:
    return CallBudget(limit, name="shared daily demo budget", window_seconds=24 * 3600)


def _session_budget(settings: Settings) -> CallBudget:
    if "session_budget" not in st.session_state:
        st.session_state.session_budget = CallBudget(
            settings.demo_session_calls, name="per-session demo budget"
        )
    budget: CallBudget = st.session_state.session_budget
    return budget


def demo_budgets(settings: Settings) -> tuple[CallBudget, CallBudget]:
    """This session's live-call budget and the shared daily one (public demo)."""
    return _session_budget(settings), _daily_budget(settings.demo_daily_calls)


def current_judge(*, mitigate: bool | None = None, temperature: float | None = None) -> Judge:
    """The judge for this session, with demo safeguards applied when enabled."""
    # This session's choices; an explicit argument still wins.
    session = with_demo_caps(session_settings())
    if temperature is None:
        temperature = session.temperature
    if mitigate is None:
        mitigate = mitigates_bias()
    live = judge_mode() == "live"
    # Everything a visitor can't change stays as the server has it. A demo session keeps its
    # runs in memory only, next to the texts on its pages, so its runs hold the texts too.
    own = {
        name: getattr(session, name)
        for name in ("provider", "fallback_providers", *MODEL_SETTINGS.values())
    }
    server = app_settings()
    server = server.model_copy(
        update={
            **own,
            "temperature": temperature,
            "store_inputs": server.store_inputs or server.demo_mode,
        }
    )
    fingerprint = hashlib.sha256(server.model_dump_json().encode()).hexdigest()
    judge = _shared_judge(live, fingerprint, server).with_settings(
        mitigate_position_bias=mitigate,
        tie_margin=session.tie_margin,
        max_input_chars=session.max_input_chars,
        max_candidates=session.max_candidates,
        max_criteria=session.max_criteria,
        max_instructions_chars=session.max_instructions_chars,
    )
    if live and session.demo_mode:  # the copy is this session's own, so its budget is too
        judge.provider = QuotaProvider(judge.provider, demo_budgets(session))
    return judge


def experiment_store() -> ExperimentStore:
    """Session-only store in demo mode; the configured SQLite file otherwise."""
    settings = app_settings()
    if settings.demo_mode:
        if "demo_store" not in st.session_state:
            st.session_state.demo_store = ExperimentStore(":memory:")
        store: ExperimentStore = st.session_state.demo_store
        return store
    return _local_store(settings.db_path)


@st.cache_resource(show_spinner=False)
def _local_store(path: str) -> ExperimentStore:
    return ExperimentStore(path)
