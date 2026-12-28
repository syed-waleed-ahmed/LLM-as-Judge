"""Judge profiles: save a setup of the judge under a name, and judge with it on any page."""

from __future__ import annotations

from typing import Any

import streamlit as st

from dashboard.inputs import criteria_picker, fill, fill_criteria, instructions_input, kept
from dashboard.judge_bar import judge_bar
from dashboard.profiles import (
    Profile,
    active_profile,
    current_setup,
    delete_profile,
    load_profiles,
    save_profile,
    selectable_providers,
    use_profile,
)
from dashboard.session import app_settings
from dashboard.tables import choose_rows, chosen_rows, selectable_table
from dashboard.text import plain
from llm_judge.providers.registry import MODEL_SETTINGS, configuration_status

_NAME_CHARS = 80
settings = app_settings()
providers = selectable_providers()
profiles = load_profiles()
state = st.session_state


def load(name: str = "", profile: Profile | None = None) -> None:
    """Put a profile in the form. Without one, start a new profile from the judge in use."""
    chosen = profile or current_setup()
    state["prof:editing"] = name
    fill("prof:name", name)
    fill("prof:provider", chosen.provider)
    fill("prof:model", chosen.model)
    fill("prof:temperature", chosen.temperature)
    fill("prof:tie_margin", chosen.tie_margin)
    fill("prof:both_orders", chosen.both_orders)
    fill_criteria("prof", chosen.criteria)
    fill("prof:instructions", chosen.instructions)


def delete(name: str, profile: Profile) -> None:
    delete_profile(name)
    if state.get("prof:editing") == name:
        load()
    state["prof:deleted"] = (name, profile)


def undo(name: str, profile: Profile) -> None:
    save_profile(name, profile)
    choose_rows("prof:table", [name])
    state["prof:message"] = f"'{name}' is back."


if apply := state.pop("prof:apply", None):  # before the judge's controls are drawn
    use_profile(*apply)
if "prof:editing" not in state:
    load()

st.title("Judge profiles")
st.caption(
    "Save how you judge under a name: the judge, its criteria and its instructions. Pick a "
    "profile under Judge at the top of any evaluation page. API keys are never part of one."
    + (" This is a public demo, so profiles last for this session." if settings.demo_mode else "")
)
judge_bar()
if message := state.pop("prof:message", None):
    st.success(plain(message), icon=":material/check:")
if deleted := state.pop("prof:deleted", None):
    with st.container(horizontal=True, vertical_alignment="center"):
        st.markdown(f"Deleted '{plain(deleted[0])}'.", width="content")
        st.button("Undo", key="prof:undo", icon=":material/undo:", on_click=undo, args=deleted)

# --- saved profiles ----------------------------------------------------------------------
if profiles:
    names = list(profiles)
    selected = chosen_rows("prof:table", names)
    in_use = active_profile(profiles)
    text = st.column_config.TextColumn
    selectable_table(
        [
            {
                "name": name,
                "in_use": "Yes" if in_use and in_use[0] == name else "",
                "judge": p.provider + (f"/{p.model}" if p.model else ""),
                "orders": "both" if p.both_orders else "one",
                "temperature": p.temperature,
                "tie_margin": p.tie_margin,
                "criteria": ", ".join(c.name for c in p.criteria) or "each page's own",
                "instructions": p.instructions or "none",
            }
            for name, p in profiles.items()
        ],
        key="prof:table",
        mode="single-row",
        columns={
            "name": text("Profile", width=180),
            "in_use": text("In use", width=65),
            "judge": text("Judge", width=190),
            "orders": text("Orders", width=65),
            "temperature": st.column_config.NumberColumn("Temperature", width=95),
            "tie_margin": st.column_config.NumberColumn("Tie margin", width=85),
            "criteria": text("Criteria", width=220),
            "instructions": text("Instructions", width=220),
        },
    )
    name = selected[0] if selected else ""
    profile = profiles.get(name)
    ready = profile is not None and profile.provider in providers
    with st.container(horizontal=True, vertical_alignment="center"):
        st.button(
            "Use",
            key="prof:use",
            type="primary",
            disabled=not ready,
            on_click=use_profile,
            args=(name, profile),
        )
        st.button(
            "Edit", key="prof:edit", disabled=not profile, on_click=load, args=(name, profile)
        )
        st.button(
            "Delete",
            key="prof:delete",
            disabled=not profile,
            on_click=delete,
            args=(name, profile),
        )
        if not profile:
            st.caption("Select a profile in the table to use, edit or delete it.", width="content")
        elif not ready:
            st.caption(
                f"The settings for {plain(profile.provider)} are missing on this server, so "
                "this profile can't be used. Settings lists what each judge needs.",
                width="content",
            )

# --- new or edited profile -----------------------------------------------------------------
editing = str(state["prof:editing"])
with st.container(horizontal=True, vertical_alignment="center"):
    st.markdown(f"#### {f'Edit {plain(editing)}' if editing else 'New profile'}", width="content")
    if editing:
        st.button("New profile", key="prof:new", icon=":material/add:", on_click=load)
if not editing:
    st.caption("The form starts from the judge you're using now.")

new_name = st.text_input("Name", key=kept("prof:name"), max_chars=_NAME_CHARS).strip()
left, right = st.columns(2)
# A profile can name a judge whose settings were removed since; the choice still has to show it.
options = list(dict.fromkeys([*providers, state.get(kept("prof:provider"), providers[0])]))
provider = (
    left.selectbox(
        "Judge",
        options,
        key=kept("prof:provider"),
        on_change=fill,  # another provider doesn't have this one's model
        args=("prof:model", ""),
    )
    or options[0]
)
model = ""
if provider == "mock":
    right.caption("The mock judge is a heuristic, not an LLM. It has no model to choose.")
elif provider == "panel":
    right.caption(
        "Its members are the ones this server has in JUDGE_PANEL: "
        f"{plain(configuration_status('panel', settings)[1])}."
    )
elif settings.demo_mode or provider not in MODEL_SETTINGS:
    right.caption("The model is the one that this server is configured with.")
else:
    configured = getattr(settings, MODEL_SETTINGS[provider])
    model = right.text_input(
        "Model",
        key=kept("prof:model"),
        max_chars=200,
        placeholder=f"{configured} (this server's setting)",
        help="Leave it empty to follow the server's setting.",
    ).strip()
temperature = left.slider("Judge temperature", 0.0, 2.0, step=0.1, key=kept("prof:temperature"))
tie_margin = right.slider("Tie margin", 0.0, 0.5, step=0.01, key=kept("prof:tie_margin"))
both_orders = st.toggle("Judge pairs in both orders", key=kept("prof:both_orders"))
criteria = criteria_picker("prof", default=[], reference=True, from_profile=False)
if not criteria:
    st.caption("Without criteria, each page keeps its own.")
instructions = instructions_input("prof", from_profile=False)

if st.button("Save changes" if editing else "Save profile", type="primary", key="prof:save"):
    values: dict[str, Any] = {
        "provider": provider,
        "model": model,
        "temperature": temperature,
        "both_orders": both_orders,
        "tie_margin": tie_margin,
        "criteria": criteria,
        "instructions": instructions or "",
    }
    if not new_name:
        st.error("Give the profile a name.")
    elif new_name != editing and new_name in profiles:
        st.error(f"There is already a profile called '{plain(new_name)}'. Choose another name.")
    elif len(criteria) != len(state.get("prof:criteria") or []):
        st.error("Correct the criteria first, or remove the ones that can't be used.")
    else:
        saved = Profile(**values)
        save_profile(new_name, saved, replaces=editing)
        if editing and state.get("profile") == editing:
            state["prof:apply"] = (new_name, saved)  # the pages judge with it, so it changes there
        state["prof:editing"] = new_name
        state["prof:message"] = f"Saved '{new_name}'."
        choose_rows("prof:table", [new_name])
        st.rerun()
