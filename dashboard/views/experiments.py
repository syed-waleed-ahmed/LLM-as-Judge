"""Experiments: find recorded runs, and open, compare, export or delete them."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import streamlit as st

from dashboard.inputs import kept
from dashboard.layout import end_page
from dashboard.runs import (
    COMPARE_PAGE,
    KIND_NAMES,
    STATUS_NAMES,
    confirm_delete,
    open_run,
    rows_csv,
    run_columns,
    run_table,
)
from dashboard.session import app_settings, experiment_store
from dashboard.tables import KEYBOARD_HINT, chosen_rows, selectable_table

#: Runs one table lists. The filters reach the ones before them.
_LISTED = 200
_PERIODS = {
    "Last 24 hours": timedelta(days=1),
    "Last 7 days": timedelta(days=7),
    "Last 30 days": timedelta(days=30),
}
_FILTERS = ("ex:search", "ex:experiment", "ex:judge", "ex:kind", "ex:status", "ex:period")

settings = app_settings()
store = experiment_store()
st.title("Experiments")
st.caption(
    "Recorded runs, newest first. Open one to read the judge's reasoning row by row, or "
    "compare two to see whether the candidate regressed."
    + (
        " Public demo: runs live only in your browser session and disappear when it ends."
        if settings.demo_mode
        else ""
    )
)

if not store.count_runs():
    st.info(
        "No runs yet. Run a benchmark, or evaluate a dataset with 'Record as experiment', "
        "then come back to inspect and compare runs.",
        icon=":material/history:",
    )
    st.page_link("dashboard/views/benchmarks.py", label="Run a benchmark", icon=":material/speed:")
    end_page()


def clear_filters() -> None:
    for name in _FILTERS:
        st.session_state[name] = "" if name == "ex:search" else None


with st.container(horizontal=True, vertical_alignment="bottom"):
    search = st.text_input(
        "Search",
        key=kept("ex:search"),
        placeholder="Name, dataset, judge or run id",
        width=210,
    )
    experiment = st.selectbox(
        "Experiment",
        [e.name for e in store.list_experiments() if e.runs],
        index=None,
        placeholder="All",
        key=kept("ex:experiment"),
        width=150,
    )
    judge = st.selectbox(
        "Judge",
        store.list_judges(),
        index=None,
        placeholder="All",
        key=kept("ex:judge"),
        width=170,
    )
    kind = st.selectbox(
        "Kind",
        list(KIND_NAMES),
        index=None,
        placeholder="All",
        format_func=KIND_NAMES.__getitem__,
        key=kept("ex:kind"),
        width=140,
    )
    status = st.selectbox(
        "Status",
        list(STATUS_NAMES),
        index=None,
        placeholder="All",
        format_func=STATUS_NAMES.__getitem__,
        key=kept("ex:status"),
        width=140,
    )
    period = st.selectbox(
        "Recorded",
        list(_PERIODS),
        index=None,
        placeholder="Any time",
        key=kept("ex:period"),
        width=140,
    )
filtered = bool(search.strip() or experiment or judge or kind or status or period)

since = datetime.now(UTC) - _PERIODS[period] if period else None
runs = store.list_runs(
    experiment=experiment,
    kind=kind,
    status=status,
    judge=judge,
    search=search,
    since=since,
    limit=_LISTED,
)
chosen = set(chosen_rows("ex:runs", [r.id for r in runs]))
if not runs:
    st.info("No run matches these filters.", icon=":material/search_off:")
    st.button("Clear filters", key="ex:clear", on_click=clear_filters)
    end_page()
selected = [r for r in runs if r.id in chosen]

actions = st.container(horizontal=True, vertical_alignment="center")
selectable_table(run_table(runs), key="ex:runs", mode="multi-row", columns=run_columns())
if len(runs) == _LISTED:
    total = store.count_runs(
        experiment=experiment, kind=kind, status=status, judge=judge, search=search, since=since
    )
    if total > _LISTED:
        st.caption(f"The newest {_LISTED} of {total:,} runs. Filter to reach the others.")

with actions:
    if st.button(
        "Open",
        key="ex:open",
        type="primary",
        icon=":material/open_in_full:",
        disabled=len(selected) != 1,
        help="Select one run in the table.",
    ):
        open_run(selected[0].id)
    comparable = len(selected) == 2 and selected[0].kind == selected[1].kind
    if st.button(
        "Compare",
        key="ex:compare",
        icon=":material/compare_arrows:",
        disabled=not comparable,
        help="Select two runs of the same kind. The older one is the baseline.",
    ):
        st.switch_page(
            COMPARE_PAGE,
            query_params={"baseline": selected[1].id, "candidate": selected[0].id},
        )
    st.download_button(
        "Export rows",
        rows_csv(selected) if selected else "",
        file_name=f"rows-{selected[0].id}.csv" if len(selected) == 1 else "rows.csv",
        mime="text/csv",
        key="ex:export",
        on_click="ignore",
        icon=":material/download:",
        disabled=not selected,
        help="The judged rows of the selected runs as one CSV file.",
    )
    if not settings.demo_mode and st.button(
        "Delete",
        key="ex:delete",
        icon=":material/delete:",
        disabled=not selected,
        help="Asks for a confirmation first.",
    ):
        confirm_delete(selected)
    st.markdown(
        f"{len(selected)} selected" if selected else "Select runs in the table's first column.",
        width="content",
        help=KEYBOARD_HINT,
    )
    if filtered:
        st.button("Clear filters", key="ex:clear", type="tertiary", on_click=clear_filters)
