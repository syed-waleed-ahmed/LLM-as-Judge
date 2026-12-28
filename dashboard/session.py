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

import streamlit as st

from llm_judge import Judge, __version__
from llm_judge.config import Settings
from llm_judge.experiments import ExperimentStore
from llm_judge.providers import (
    CallBudget,
    MockProvider,
    QuotaProvider,
    build_provider,
    configuration_status,
)

#: Judging settings a visitor may change for their own session (Settings page).
SESSION_SETTINGS = ("temperature", "tie_margin")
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
    return Settings()


def live_status(settings: Settings) -> tuple[bool, str]:
    """Whether a live (non-mock) judge is available, with an explanation."""
    if settings.provider == "mock":
        return False, "JUDGE_PROVIDER is set to mock."
    return configuration_status(settings.provider, settings)


def judge_mode() -> str:
    """``"live"`` or ``"mock"``, as chosen in the sidebar."""
    return str(st.session_state.get("judge_mode", "mock"))


def session_settings() -> Settings:
    """The settings with this session's choices from the Settings page applied."""
    settings = app_settings()
    overrides = {
        name: st.session_state[f"set:{name}"]
        for name in SESSION_SETTINGS
        if st.session_state.get(f"set:{name}") is not None
    }
    return settings.model_copy(update=overrides) if overrides else settings


def keep_session_settings() -> None:
    """Keep the Settings page's choices while other pages are open.

    Streamlit drops a widget's value once its page isn't shown, so without this the choices
    would be gone by the time a visitor judges anything. Writing a value back keeps it.
    """
    for name in SESSION_SETTINGS:
        key = f"set:{name}"
        if key in st.session_state:
            st.session_state[key] = st.session_state[key]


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
    if app_settings().store_inputs:
        return (
            "The judged texts are stored with each run, because `JUDGE_STORE_INPUTS` is on. "
            "Everyone who can read the database, or has a key for its API, can read them."
        )
    return (
        "Raw task text, outputs and references are stored only as hashes, although judge "
        "explanations can quote them."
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
    # Per-session choices from the Settings page; an explicit argument still wins.
    session = with_demo_caps(session_settings())
    if temperature is None:
        temperature = session.temperature
    if mitigate is None:
        mitigate = bool(st.session_state.get("mitigate_bias", False))
    live = judge_mode() == "live"
    # A demo session keeps its runs in memory only, next to the texts on its pages, so its runs
    # can hold the judged texts too.
    server = app_settings()
    server = server.model_copy(
        update={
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
