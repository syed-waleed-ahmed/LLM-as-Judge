"""Tables whose selection follows the rows themselves, and columns shared by several pages."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal

import streamlit as st

#: How to select a row without a mouse, which the table itself doesn't say.
KEYBOARD_HINT = "With the keyboard, move with the arrow keys and press Shift+Space."
#: Rows a table shows before it scrolls.
_VISIBLE_ROWS = 10
_ROW_PX, _HEADER_PX = 35, 38


def choose_rows(key: str, ids: Sequence[str]) -> None:
    """Select rows from code. The table shows it the next time it is drawn."""
    st.session_state[f"choose:{key}"] = list(ids)


def chosen_rows(key: str, ids: Sequence[str]) -> list[str]:
    """The ids of the selected rows, for a table that is about to show ``ids``.

    Streamlit remembers a selection as row numbers. A filter moves the rows, so the numbers
    are read against the table as the visitor saw it, and written again for the new one. A
    row that a filter hides is no longer selected. The selection survives a visit to
    another page.
    """
    state = st.session_state
    current = _positions(key)
    asked = state.pop(f"choose:{key}", None)
    if asked is not None:
        chosen = asked
    elif current is None or state.get("page_opened"):
        chosen = state.get(f"chosen:{key}", [])
    else:
        shown = state.get(f"shown:{key}", [])
        chosen = [shown[i] for i in current if i < len(shown)]
    positions = [i for i, row_id in enumerate(ids) if row_id in chosen]
    if set(positions) != set(current or []):
        state[key] = {"selection": {"rows": positions, "columns": [], "cells": []}}
    state[f"shown:{key}"] = list(ids)
    state[f"chosen:{key}"] = [ids[i] for i in positions]
    return list(state[f"chosen:{key}"])


def _positions(key: str) -> list[int] | None:
    """The row numbers selected in the browser, or None before the table was first drawn."""
    value = st.session_state.get(key)
    return list(value["selection"]["rows"]) if value else None


def selectable_table(
    rows: Sequence[Mapping[str, Any]],
    *,
    key: str,
    mode: Literal["single-row", "multi-row"],
    columns: Mapping[str, Any],
) -> None:
    """Draw the table that :func:`chosen_rows` was asked about."""
    st.dataframe(
        list(rows),
        key=key,
        hide_index=True,
        on_select="rerun",
        selection_mode=mode,
        column_config=dict(columns),
        height=_HEADER_PX + _ROW_PX * min(len(rows), _VISIBLE_ROWS),
    )
