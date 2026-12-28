"""Judge profiles: named setups of the judge, its criteria and its instructions.

A profile holds choices, never keys: the server's own settings say how to reach a provider.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import streamlit as st
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from llm_judge import Criterion
from llm_judge.experiments import StoreUnavailableError
from llm_judge.providers import configuration_status, provider_names
from llm_judge.providers.registry import MODEL_SETTINGS

from .session import (
    app_settings,
    experiment_store,
    judge_mode,
    live_status,
    mitigates_bias,
    session_settings,
)
from .text import plain


class Profile(BaseModel):
    """The choices that a profile holds."""

    model_config = ConfigDict(extra="ignore")

    provider: str
    #: Empty for the model that the server is configured with.
    model: str = Field(default="", max_length=200)
    temperature: float = Field(default=0.0, ge=0, le=2)
    both_orders: bool = False
    tie_margin: float = Field(default=0.06, ge=0, le=0.5)
    criteria: list[Criterion] = Field(default_factory=list)
    instructions: str = ""

    def describe(self) -> str:
        """Everything but the criteria and the instructions, in a few words."""
        return ", ".join(
            (
                f"{self.provider}/{self.model}" if self.model else self.provider,
                "both orders" if self.both_orders else "one order",
                f"temperature {self.temperature:g}",
                f"tie margin {self.tie_margin:g}",
            )
        )


def load_profiles() -> dict[str, Profile]:
    """The stored profiles by name. One that this version can't read is left out."""
    profiles = {}
    for stored in experiment_store().list_profiles():
        try:
            profiles[stored.name] = Profile.model_validate(stored.settings)
        except ValidationError:
            continue
    return profiles


def usable_profiles() -> dict[str, Profile]:
    """The stored profiles whose judge has the settings it needs here.

    Read once per visit to a page: the database can be slow to reach, or down, and judging
    needs neither.
    """
    state = st.session_state
    if state.get("page_opened") or "usable_profiles" not in state:
        providers = selectable_providers()
        try:
            stored = load_profiles()
        except StoreUnavailableError:  # what was read before is better than nothing
            stored = state.get("usable_profiles", {})
        else:
            _leave_if_gone(stored)
        state["usable_profiles"] = {n: p for n, p in stored.items() if p.provider in providers}
    profiles: dict[str, Profile] = state["usable_profiles"]
    return profiles


def _leave_if_gone(stored: Mapping[str, Profile]) -> None:
    """Somebody else may have deleted the profile in use. Its choices must not stay unnoticed."""
    name = st.session_state.get("profile")
    if name and name not in stored:
        leave_profile()
        st.toast(
            f"The profile '{plain(name)}' was deleted. The server's own judge is back.",
            icon=":material/gavel:",
        )


def save_profile(name: str, profile: Profile, *, replaces: str = "") -> None:
    """Store a profile. ``replaces`` is the name it had, for one that was renamed."""
    experiment_store().save_profile(name, profile.model_dump(mode="json"))
    if replaces and replaces != name:
        experiment_store().delete_profile(replaces)
    st.session_state.pop("usable_profiles", None)


def delete_profile(name: str) -> None:
    experiment_store().delete_profile(name)
    st.session_state.pop("usable_profiles", None)
    if st.session_state.get("profile") == name:
        leave_profile()


def selectable_providers() -> list[str]:
    """The judges a profile can name: those with the settings they need.

    A visitor of the public demo can only pick its own judge and the mock.
    """
    settings = app_settings()
    names = [settings.provider, "mock"] if settings.demo_mode else provider_names()
    return [n for n in dict.fromkeys(names) if configuration_status(n, settings)[0]]


def current_setup() -> Profile:
    """What this session judges with, as a profile without criteria and instructions."""
    settings = session_settings()
    live = judge_mode() == "live"
    field = MODEL_SETTINGS.get(settings.provider)
    return Profile(
        provider=settings.provider if live else "mock",
        model=(getattr(settings, field) or "") if live and field else "",
        temperature=settings.temperature,
        both_orders=mitigates_bias(),
        tie_margin=settings.tie_margin,
    )


def use_profile(name: str, profile: Profile) -> None:
    """Judge with a profile from now on, in this session."""
    state = st.session_state
    leave_profile()  # else the judge of the last profile stays behind one that names the mock
    state["profile"] = name
    if profile.provider == "mock":
        state["judge_mode"] = "mock"
    else:
        state["judge_mode"] = "live"
        # The demo's live budget is for the judge that its operator chose.
        if not app_settings().demo_mode:
            state["judge:provider"], state["judge:model"] = profile.provider, profile.model
    state["mitigate_bias"] = profile.both_orders
    state["set:temperature"] = profile.temperature
    state["set:tie_margin"] = profile.tie_margin
    # Each form on the evaluation pages takes these over when it is drawn next.
    state["form_version"] = int(state.get("form_version", 0)) + 1
    state["form_criteria"] = profile.criteria
    state["form_instructions"] = profile.instructions


def leave_profile() -> None:
    """Judge as the server is configured again. What the forms hold stays."""
    # Without a choice, keep_judge_choices() takes the live judge if there is one.
    st.session_state["judge_mode"] = "live" if live_status(app_settings())[0] else "mock"
    for name in (
        *("profile", "judge:provider", "judge:model", "set:temperature", "set:tie_margin"),
        *("mitigate_bias", "form_criteria", "form_instructions"),
    ):
        st.session_state.pop(name, None)


def active_profile(profiles: Mapping[str, Profile]) -> tuple[str, bool] | None:
    """The name of the profile in use, and whether the judge has been changed since."""
    name = st.session_state.get("profile")
    profile = profiles.get(str(name)) if name else None
    if profile is None:
        return None
    setup = current_setup()
    chosen: dict[str, Any] = profile.model_dump(exclude={"criteria", "instructions", "model"})
    changed = chosen != setup.model_dump(exclude={"criteria", "instructions", "model"}) or (
        bool(profile.model) and profile.model != setup.model
    )
    return str(name), changed
