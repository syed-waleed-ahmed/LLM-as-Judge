"""The frame around every page: the theme, the sidebar and the end of a page."""

from __future__ import annotations

from typing import NoReturn

import streamlit as st

from . import charts
from .session import app_settings, demo_budgets, judge_mode, keep_session_settings, live_status

#: Where Streamlit writes small text in the primary color.
_ACCENT_TEXT = (
    '[data-testid="stTab"][data-selected]',
    '[data-testid="stTab"][data-hovered]',
    '[data-testid="stSliderThumbValue"]',
    '[data-variant="segmented_control"][data-selected]',
    '[data-variant="pills"][data-selected]',
)
#: The dark theme's ``linkColor`` in .streamlit/config.toml.
_DARK_LINK_COLOR = "#E79AA6"


def chart_theme() -> charts.Theme:
    """The chart colors for the visitor's light or dark theme."""
    try:
        mode = st.context.theme.type
    except Exception:  # pragma: no cover - older Streamlit or bare mode
        mode = None
    return charts.theme_for(mode)


def render_readable_accents() -> None:
    """Lighten the accents that Streamlit writes in the primary color on the dark theme.

    White button labels need a primary color this dark, and as small text on the dark page
    it's below 4.5:1 (tests/test_theme.py). The link color is its readable neighbour. On the
    light theme the two are the same color.
    """
    if chart_theme() is charts.DARK:
        selectors = ", ".join(f".stApp {accent}" for accent in _ACCENT_TEXT)
        st.html(f"<style>{selectors} {{ color: {_DARK_LINK_COLOR}; }}</style>")


def render_sidebar() -> None:
    """The choice of judge and of position-bias mitigation, on every page."""
    keep_session_settings()
    settings = app_settings()
    available, detail = live_status(settings)
    with st.sidebar:
        st.markdown("### Judge")
        options = ["live", "mock"] if available else ["mock"]
        if st.session_state.get("judge_mode") not in options:
            st.session_state.judge_mode = options[0]
        labels = {
            "live": f"Live LLM ({settings.provider})",
            "mock": "Mock (offline, not an LLM)",
        }
        st.radio(
            "Judge",
            options,
            key="judge_mode",
            format_func=labels.__getitem__,
            label_visibility="collapsed",
        )
        if not available:
            st.caption(f"Live judging unavailable: {detail}")
        st.toggle(
            "Mitigate position bias",
            key="mitigate_bias",
            help="Judge pairs in both orders and average. More reliable; twice the calls.",
        )


def render_sidebar_status() -> None:
    """Quota and demo notices, rendered after the page so the counts are current."""
    settings = app_settings()
    with st.sidebar:
        if settings.demo_mode and judge_mode() == "live":
            session, daily = demo_budgets(settings)
            st.caption(
                f"Demo quota: {session.remaining}/{session.limit} live judge calls left "
                f"this session; {daily.remaining} left today across all visitors."
            )
        if settings.demo_mode:
            st.caption("Public demo: inputs are capped and nothing you enter is stored.")


def end_page() -> NoReturn:
    """End a page early. ``st.stop()`` ends app.py too, so the sidebar's status goes first."""
    render_sidebar_status()
    st.stop()
