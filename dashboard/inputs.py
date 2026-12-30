"""Inputs that several pages share, and keeping what a visitor typed while they look around."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import streamlit as st
from pydantic import ValidationError as PydanticValidationError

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


#: What a visitor keeps after deleting their data: the call budget, and choices without text.
_NOT_DATA = ("session_budget", "judge_mode", "mitigate_bias", "open_page", "page_opened")


def forget_inputs() -> None:
    """Drop everything the visitor typed, opened or got, so nothing added later is missed.

    The widgets of the Settings page stay, because it is open: the button for this is there.
    """
    for name in [str(n) for n in st.session_state]:
        if name not in _NOT_DATA and not name.startswith("set:"):
            st.session_state.pop(name, None)


def fill(key: str, value: Any) -> None:
    """Give a ``kept`` input a value from code. Call it before the input is drawn."""
    st.session_state[key] = value
    st.session_state.setdefault("kept_values", {})[key] = value


def _new_form_values(key: str) -> bool:
    """Whether a profile was chosen since the form ``key`` last took over its values."""
    state = st.session_state
    version = state.get("form_version", 0)
    if state.get(f"form:{key}", 0) == version:
        return False
    state[f"form:{key}"] = version
    return True


def fill_criteria(key: str, criteria: Sequence[Criterion]) -> None:
    """Put these criteria, with their details, in the picker ``key`` before it is drawn."""
    fill(f"{key}:criteria", [c.name for c in criteria])
    for c in criteria:
        for detail, value in _details(c).items():
            fill(f"{key}:{detail}:{c.name}", value)


def _is_preset(name: str) -> bool:
    return name in CRITERIA_PRESETS or name in REFERENCE_CRITERIA_PRESETS


def _details(criterion: Criterion) -> dict[str, Any]:
    """The editable parts of a criterion, by the short name in their inputs' keys."""
    name, description = criterion.name, criterion.description
    if not _is_preset(name) and description == resolve_criterion(name).description:
        description = ""  # nobody described it, and the box says so better than a stand-in
    return {
        "description": description,
        "low": criterion.scale_min,
        "high": criterion.scale_max,
        "weight": float(criterion.weight),
        "levels": "\n".join(f"{level.score}: {level.description}" for level in criterion.levels),
    }


def _read_levels(text: str) -> dict[int, str]:
    """What the scores mean, from lines such as "5: Right but incomplete"."""
    levels: dict[int, str] = {}
    for line in filter(None, (line.strip() for line in text.splitlines())):
        score, _, meaning = line.partition(":")
        if not score.strip().isdecimal() or not meaning.strip():
            raise ValueError(f"'{line[:60]}' is not a score, a colon and what it means")
        if int(score) in levels:
            raise ValueError(f"{int(score)} is described twice")
        levels[int(score)] = meaning.strip()
    return levels


def criteria_picker(
    key: str,
    *,
    default: Sequence[str],
    reference: bool = False,
    from_profile: bool = True,
) -> list[Criterion]:
    """Pick criteria or name new ones, and say what each means, its scale and its weight.

    A judge profile that the visitor picks replaces them, unless ``from_profile`` is off. One
    without criteria brings back the page's own.
    """
    if from_profile and _new_form_values(key):
        given = st.session_state.get("form_criteria")
        if given is not None:
            fill_criteria(key, given or [resolve_criterion(name) for name in default])
    presets = list(REFERENCE_CRITERIA_PRESETS if reference else {}) + list(CRITERIA_PRESETS)
    limit = with_demo_caps(app_settings()).max_criteria
    state_key = kept(f"{key}:criteria", list(default)[:limit])
    held = list(st.session_state.get(state_key) or [])
    if len(held) > limit:  # a profile with more criteria than this server takes at once
        fill(state_key, held[:limit])
        st.toast(f"Only the first {limit} of {len(held)} criteria are kept: the limit here.")
    chosen = st.multiselect(
        "Criteria",
        presets,
        key=state_key,
        accept_new_options=True,
        max_selections=limit,
        placeholder="Choose criteria, or type your own",
        help="Type a name that isn't in the list to add your own criterion.",
    )
    bases: dict[str, Criterion] = {}  # by name in any case: "helpfulness" is Helpfulness
    for name in (c.strip() for c in chosen):
        if not name:
            continue
        try:
            base = resolve_criterion(name)
        except ValidationError:
            st.error(
                f"'{plain(name[:40])}...' was left out: a criterion's name can have at most "
                f"{MAX_CRITERION_NAME} characters. Put longer guidance in its description."
            )
            continue
        bases.setdefault(base.name.casefold(), base)
    unexplained = [
        base.name
        for base in bases.values()
        if not _is_preset(base.name)
        and not str(st.session_state.get(kept(f"{key}:description:{base.name}", "")) or "").strip()
    ]
    criteria: list[Criterion] = []
    if not bases:
        return criteria
    with st.expander("Descriptions, scales and weights"):
        st.caption(
            "The judge reads the descriptions, and what the scores mean if you say so. A weight "
            "is a criterion's share of the overall score relative to the others."
        )
        for base in bases.values():
            if criterion := _criterion_details(key, base):
                criteria.append(criterion)
    if unexplained:
        st.caption(
            f"Describe {' and '.join(plain(name) for name in unexplained)} above: without that, "
            "the judge goes by the name alone."
        )
    return criteria


def _criterion_details(key: str, base: Criterion) -> Criterion | None:
    """The inputs for one criterion, or None (and a message) when they don't fit together."""
    values = _details(base)
    keys = {detail: kept(f"{key}:{detail}:{base.name}", value) for detail, value in values.items()}
    st.markdown(f"**{plain(base.name)}**")
    text, low, high, weight = st.columns([6, 1, 1, 1], vertical_alignment="bottom")
    description = text.text_area(
        f"What {plain(base.name)} means",
        key=keys["description"],
        height=80,
        max_chars=1000,
        label_visibility="collapsed",
        placeholder="What the judge should look for",
    )
    lowest = low.number_input("Lowest", 0, 99, step=1, key=keys["low"])
    highest = high.number_input("Highest", 1, 100, step=1, key=keys["high"])
    share = weight.number_input("Weight", 0.1, 100.0, step=0.5, format="%g", key=keys["weight"])
    meanings = st.text_area(
        f"What the scores of {plain(base.name)} mean (optional)",
        key=keys["levels"],
        height=110,
        max_chars=2000,
        placeholder="1: Wrong or off topic\n5: Right but incomplete\n10: Right and complete",
        help="One score per line. A few are enough: the judge uses the others for outputs in "
        "between. It makes scores easier to interpret and to repeat.",
    )
    if highest <= lowest:
        st.error(f"The highest score of {plain(base.name)} must be above its lowest.")
        return None
    try:
        return Criterion.model_validate(
            {
                "name": base.name,
                "description": description.strip() or base.description,
                "scale_min": lowest,
                "scale_max": highest,
                "weight": share,
                "levels": _read_levels(meanings),
            }
        )
    except PydanticValidationError as exc:
        problem = exc.errors()[0]["msg"].removeprefix("Value error, ")
    except ValueError as exc:
        problem = str(exc)
    st.error(f"What the scores of {plain(base.name)} mean can't be used: {plain(problem)}")
    return None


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


def model_input(label: str, *, key: str) -> str | None:
    """Optional: which model wrote an output. Returns None when left blank."""
    name = st.text_input(
        label,
        key=kept(key),
        max_chars=200,
        placeholder="Model name, optional",
        help="The judge never sees this. If the model is from the judge's own family, the "
        "result warns that the judge may favour it.",
    )
    return name.strip() or None


def candidates_from_rows(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, str], dict[str, str | None], list[str]]:
    """Candidates and their models by id from an edited table, and the ids used twice.

    Rows without an output are skipped, and a row without an id gets its row number.
    """
    candidates: dict[str, str] = {}
    models: dict[str, str | None] = {}
    repeated: list[str] = []
    for number, row in enumerate(rows, start=1):
        output = str(row.get("output") or "")
        if not output.strip():
            continue
        name = str(row.get("id") or "").strip() or str(number)
        if name in candidates and name not in repeated:
            repeated.append(name)
        candidates[name] = output
        models[name] = str(row.get("model") or "").strip() or None
    return candidates, models, repeated


def instructions_input(key: str, *, from_profile: bool = True) -> str | None:
    """Optional free-text guidance for the judge. Returns None when left blank."""
    if from_profile and _new_form_values(f"{key}:instructions"):
        instructions = st.session_state.get("form_instructions")
        if instructions is not None:
            fill(f"{key}:instructions", instructions)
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
