"""Inputs that several pages share, and keeping what a visitor typed while they look around."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import streamlit as st

from llm_judge import (
    CRITERIA_PRESETS,
    REFERENCE_CRITERIA_PRESETS,
    Criterion,
    resolve_criterion,
)
from llm_judge.exceptions import ValidationError

from .session import app_settings, with_demo_caps
from .text import plain

#: Longest name a criterion can have (see ``Criterion.name``).
MAX_CRITERION_NAME = 120


def kept(key: str, default: Any = None) -> str:
    """``key`` for an input whose value should survive a visit to another page.

    Streamlit drops a page's inputs before the next page's code runs. ``keep_inputs`` copies
    them on every run, and this puts them back when the page opens again. The default goes
    in session state too, because Streamlit warns when a widget has both.
    """
    state = st.session_state
    state.setdefault("kept_inputs", set()).add(key)
    # A page that has just opened draws its inputs anew, so they need the value even when
    # session state still has it: a click right after typing can reopen the same page.
    if key not in state or state.get("page_opened"):
        value = state.get("kept_values", {}).get(key, state.get(key, default))
        if value is not None:
            state[key] = value
    return key


def keep_inputs(page: str) -> None:
    """Copy the ``kept`` inputs; call this before ``page`` runs.

    It never writes to the inputs themselves: that would be sent to the browser and replace
    text the visitor is still typing.
    """
    state = st.session_state
    values = state.setdefault("kept_values", {})
    for key in state.get("kept_inputs", ()):
        if key in state:
            values[key] = state[key]
    state.page_opened = state.get("open_page") != page
    state.open_page = page
    if state.page_opened:
        for name in [str(n) for n in state if str(n).startswith("edited:")]:
            state[f"rows:{name.removeprefix('edited:')}"] = state[name]


def forget_inputs() -> None:
    """Drop everything the visitor typed on the pages that aren't open."""
    tables = [n for n in st.session_state if str(n).startswith(("edited:", "rows:"))]
    for name in ("kept_inputs", "kept_values", *tables):
        st.session_state.pop(name, None)


def criteria_picker(
    key: str, *, default: Sequence[str], reference: bool = False
) -> list[Criterion]:
    """Preset multiselect + custom criteria + per-criterion weights."""
    presets = list(REFERENCE_CRITERIA_PRESETS if reference else {}) + list(CRITERIA_PRESETS)
    chosen = st.multiselect("Criteria", presets, key=kept(f"{key}:criteria", list(default)))
    custom_raw = st.text_input(
        "Custom criteria (comma-separated)",
        key=kept(f"{key}:custom"),
        placeholder="e.g. Politeness",
    )
    names = chosen + [c.strip() for c in custom_raw.split(",") if c.strip()]
    bases: dict[str, Criterion] = {}  # by name in any case: "helpfulness" is Helpfulness
    for name in names:
        try:
            base = resolve_criterion(name)
        except ValidationError:
            st.error(
                f"'{plain(name[:40])}...' was left out: a criterion's name can have at most "
                f"{MAX_CRITERION_NAME} characters. Put longer guidance in the judge instructions."
            )
            continue
        bases.setdefault(base.name.casefold(), base)
    criteria = []
    with st.expander("Weights"):
        st.caption("Relative importance in the overall score.")
        for base in bases.values():
            weight = st.slider(
                plain(base.name), 0.5, 5.0, step=0.5, key=kept(f"{key}:w:{base.name}", 1.0)
            )
            criteria.append(Criterion(**{**base.model_dump(), "weight": weight}))
    return criteria


def rows_editor(key: str, default: list[dict[str, str]]) -> list[dict[str, Any]]:
    """An editable table whose rows survive a visit to another page.

    Session state can't hold an editor's own value, so the next visit starts from the edited
    rows. They stay out of the table until then: new data would reset the open editor.
    """
    columns = list(default[0])
    edited: list[dict[str, Any]] = st.data_editor(
        st.session_state.setdefault(f"rows:{key}", default),
        num_rows="dynamic",
        key=key,
        width="stretch",
    )
    # A table without rows would lose its columns, so an emptied one keeps a blank row.
    st.session_state[f"edited:{key}"] = [
        {column: str(row.get(column) or "") for column in columns} for row in edited
    ] or [dict.fromkeys(columns, "")]
    return edited


def candidates_from_rows(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, str], list[str]]:
    """Candidates by id from an edited table, and the ids that more than one row uses.

    Rows without an output are skipped, and a row without an id gets its row number.
    """
    candidates: dict[str, str] = {}
    repeated: list[str] = []
    for number, row in enumerate(rows, start=1):
        output = str(row.get("output") or "")
        if not output.strip():
            continue
        name = str(row.get("id") or "").strip() or str(number)
        if name in candidates and name not in repeated:
            repeated.append(name)
        candidates[name] = output
    return candidates, repeated


def instructions_input(key: str) -> str | None:
    """Optional free-text guidance for the judge. Returns None when left blank."""
    with st.expander("Judge instructions (optional)"):
        text = st.text_area(
            "Guidance for the judge",
            key=kept(f"{key}:instructions"),
            height=90,
            max_chars=with_demo_caps(app_settings()).max_instructions_chars,
            placeholder="e.g. Penalise answers that state facts without a source.",
            help=(
                "Added to the judge's prompt as evaluator guidance. It can change how "
                "outputs are scored, but not the response format."
            ),
        )
    return text.strip() or None
