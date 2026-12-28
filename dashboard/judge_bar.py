"""The judge at the top of an evaluation page: which one it is, and how to change it."""

from __future__ import annotations

import streamlit as st

from llm_judge.providers.registry import panel_labels

from .profiles import (
    Profile,
    active_profile,
    current_setup,
    leave_profile,
    usable_profiles,
    use_profile,
)
from .session import app_settings, judge_mode, live_status, mitigates_bias, session_settings
from .text import plain

PROFILES_PAGE = "dashboard/views/profiles.py"
SETTINGS_PAGE = "dashboard/views/settings.py"


def judge_bar(*, orders: bool = True, temperature: bool = True, panel: bool = True) -> None:
    """Say which judge this page uses, with the controls to change it.

    Call it before the page judges anything. ``orders`` is off on a page that never compares
    two outputs, ``temperature`` on one with a temperature of its own, and ``panel`` on one that
    asks only the first member of a panel.
    """
    profiles = usable_profiles()  # first: it leaves a profile that was deleted
    settings = session_settings()
    live = judge_mode() == "live"
    members = panel_labels(settings) if live else []
    active = active_profile(profiles)
    setup = current_setup()
    judge = f"{setup.provider}/{setup.model}" if setup.model else setup.provider
    if members:
        judge = f"panel of {len(members)}" if panel else members[0]
    with st.container(horizontal=True, vertical_alignment="center"):
        with st.popover(
            f"Judge: {plain(judge) if live else 'mock (not an LLM)'}", icon=":material/gavel:"
        ):
            _profile_choice(profiles, active[0] if active else None)
            available, detail = live_status(settings)
            st.radio(
                "Judge",
                ["live", "mock"] if available else ["mock"],
                key="judge_mode",
                format_func={
                    "live": f"Live LLM ({settings.provider})",
                    "mock": "Mock (offline, not an LLM)",
                }.__getitem__,
            )
            if members:
                note = "" if panel else " On this page only the first of them judges."
                st.caption(plain(f"Panel: {detail}.{note}"))
            if not available:
                st.caption(f"Live judging unavailable: {plain(detail)}")
            if orders:
                st.toggle(
                    "Judge pairs in both orders",
                    key="mitigate_bias",
                    help="Averages out a judge's liking for the first or second place, and shows "
                    "when the order changed the verdict. Takes twice the calls.",
                )
            if st.session_state.get("open_page") != "settings":
                st.page_link(SETTINGS_PAGE, label="Temperature and tie margin")
            st.page_link(PROFILES_PAGE, label="Save or edit judge profiles")
        parts = []
        if active:
            parts.append(f"profile '{active[0]}'{' (changed)' if active[1] else ''}")
        if orders:
            parts.append("both orders" if setup.both_orders else "one order")
        if live and temperature:
            parts.append(f"temperature {setup.temperature:g}")
        if orders:
            parts.append(f"tie margin {setup.tie_margin:g}")
        if parts:
            text = ", ".join(parts)
            st.caption(plain(text[0].upper() + text[1:]), width="content")


def _profile_choice(profiles: dict[str, Profile], active: str | None) -> None:
    if not profiles:
        return
    st.session_state["bar:profile"] = active

    def choose() -> None:
        name = st.session_state["bar:profile"]
        if name is None:
            leave_profile()
        else:
            use_profile(name, profiles[name])

    st.selectbox(
        "Profile",
        list(profiles),
        index=None,
        placeholder="None",
        key="bar:profile",
        on_change=choose,
        help="A saved setup. Its criteria and instructions replace those in the forms.",
    )


def run_button(
    label: str, *, key: str, calls: int = 1, pairs: bool = False, panel: bool = True
) -> bool:
    """The button that starts judging, and next to it how many judge calls that takes.

    ``pairs`` says that the calls compare two outputs, so judging both orders doubles them.
    ``panel`` says that every member of a panel makes them, not only the first.
    """
    both = pairs and mitigates_bias()
    members = len(panel_labels(session_settings())) if panel else 0
    with st.container(horizontal=True, vertical_alignment="center"):
        clicked = st.button(label, type="primary", key=key)
        if calls and judge_mode() == "live":
            total = calls * (2 if both else 1) * (members or 1)
            text = f"Takes {total:,} judge call{'' if total == 1 else 's'}"
            why = ["both orders"] * both + [f"{members} judges"] * bool(members)
            if why:
                text += f", for {' and '.join(why)}"
            if app_settings().demo_mode:
                text += ", from the demo's quota"
            st.caption(
                f"{text}.",
                width="content",
                help="A reply that can't be used is asked for again, which takes another call.",
            )
    return clicked
