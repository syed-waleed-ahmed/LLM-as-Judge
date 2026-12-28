"""The frame around every page: the theme, the sidebar and the end of a page."""

from __future__ import annotations

from typing import NoReturn

import streamlit as st

from . import charts
from .background import running_note
from .session import app_settings, demo_budgets, judge_mode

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


def render_accessible_styles() -> None:
    """Correct what Streamlit's own styles leave hard to see.

    A table's toolbar shows only under the mouse, also while the keyboard is in it.

    On the dark theme, Streamlit writes some accents in the primary color. White button labels
    need a primary color this dark, and as small text on the dark page it's below 4.5:1
    (tests/test_theme.py). The link color is its readable neighbour. On the light theme the two
    are the same color.
    """
    rules = ['.stApp [data-testid="stElementToolbar"]:focus-within { opacity: 1; }']
    if chart_theme() is charts.DARK:
        selectors = ", ".join(f".stApp {accent}" for accent in _ACCENT_TEXT)
        rules.append(f"{selectors} {{ color: {_DARK_LINK_COLOR}; }}")
    st.html(f"<style>{' '.join(rules)}</style>")


def align_links() -> None:
    """Start the text of this page's links where the text above and below them starts.

    A page link has padding for its hover color, which indents it by that much.
    """
    st.html(
        '<style>[data-testid="stMain"] [data-testid="stPageLink-NavLink"] '
        "{ transform: translateX(-0.5rem); }</style>"
    )


def render_sidebar_status() -> None:
    """Quota and demo notices, rendered after the page so the counts are current."""
    settings = app_settings()
    with st.sidebar:
        running_note()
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
