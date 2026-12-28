"""One recorded run: its results, and the judge's reasoning for every row."""

from __future__ import annotations

import streamlit as st

from dashboard.activity import health_of, score_agreement_of
from dashboard.inspector import render_row, row_columns, row_table, run_criteria
from dashboard.layout import end_page
from dashboard.render import (
    pass_threshold_input,
    render_judge_badge,
    render_label_agreement,
    render_score_agreement,
    render_summary,
)
from dashboard.reviews import (
    REVIEW_PAGE,
    describe_review,
    render_review_agreement,
    texts_of,
)
from dashboard.runs import (
    COMPARE_PAGE,
    EXPERIMENTS_PAGE,
    STATUS_NAMES,
    confirm_delete,
    local_time,
    rows_csv,
    rows_jsonl,
    rows_of,
    summary_of,
)
from dashboard.session import app_settings, experiment_store
from dashboard.tables import choose_rows, chosen_rows, selectable_table
from dashboard.text import plain
from llm_judge.experiments import (
    ExperimentError,
    RunInfo,
    StoredRow,
    StoreUnavailableError,
    row_flags,
    run_report,
    run_tie_margin,
)
from llm_judge.experiments.flags import CLOSE_CALL

store = experiment_store()


def find_run(run_id: str) -> RunInfo | None:
    try:
        return store.get_run(run_id) if run_id else None
    except StoreUnavailableError:
        raise
    except ExperimentError:  # the start of several ids
        return None


st.page_link(EXPERIMENTS_PAGE, label="All runs", icon=":material/arrow_back:")
wanted = st.query_params.get("id", "")
run = find_run(wanted)
if run is None:
    st.title("Run")
    st.info(
        f"There is no run '{plain(wanted)}' here. It may have been deleted, or belong to "
        "another session or database."
        if wanted
        else "Open a run from the Experiments page.",
        icon=":material/history:",
    )
    end_page()

run_id = run.id
st.title(plain(run.name))
st.caption(
    plain(
        " · ".join(
            part
            for part in (
                run.experiment,
                f"{run.kind} evaluation",
                run.dataset_source,
                f"recorded {local_time(run.created_at)}",
                STATUS_NAMES.get(run.status, run.status).lower(),
            )
            if part
        )
    )
)
render_judge_badge(
    {
        "judge": {"provider": run.judge_provider, "model": run.judge_model},
        "instructions": run.config.get("instructions"),
    }
)

with st.container(horizontal=True, vertical_alignment="center"):
    if st.button("Compare with another run", key="run:compare", icon=":material/compare_arrows:"):
        st.switch_page(COMPARE_PAGE, query_params={"candidate": run.id})
    if run.succeeded and st.button("Review rows", key="run:review", icon=":material/rate_review:"):
        st.switch_page(REVIEW_PAGE, query_params={"run": run.id})
    st.download_button(
        "Report",
        lambda: run_report(store, run_id),
        file_name=f"report-{run.id}.md",
        mime="text/markdown",
        key="run:report",
        on_click="ignore",
        icon=":material/description:",
        help="A shareable Markdown summary: how the run was judged, results, failures and "
        "reproducibility details.",
    )
    st.download_button(
        "Rows (CSV)",
        rows_csv([run]),
        file_name=f"rows-{run.id}.csv",
        mime="text/csv",
        key="run:csv",
        on_click="ignore",
        icon=":material/download:",
    )
    st.download_button(
        "Rows (JSONL)",
        rows_jsonl(run),
        file_name=f"rows-{run.id}.jsonl",
        mime="application/jsonl",
        key="run:jsonl",
        on_click="ignore",
        icon=":material/download:",
        help="With every explanation and the full result of each row.",
    )
    if not app_settings().demo_mode and st.button(
        "Delete", key="run:delete", icon=":material/delete:"
    ):
        confirm_delete([run], leave=True)

rows = rows_of(run)
tie_margin = run_tie_margin(run)
flags = {row.row_id: row_flags(row, tie_margin=tie_margin) for row in rows}
views: dict[str, tuple[str, list[StoredRow]]] = {
    "all": ("All", rows),
    "flagged": ("Flagged", [r for r in rows if set(flags[r.row_id]) - {CLOSE_CALL}]),
    "close": ("Close calls", [r for r in rows if CLOSE_CALL in flags[r.row_id]]),
    "failed": ("Failed", [r for r in rows if not r.ok]),
}
if run.kind != "pairwise":  # a single score has no other side to be close to
    del views["close"]

health = health_of(run)
labelled = health.labels or health.scores
reviews = store.list_reviews(run.id)
tabs = ["Rows", "Summary", "How it was judged"]
if labelled or reviews:
    tabs.insert(2, "Agreement with people")
rows_tab, summary_tab, *people_tab, setup_tab = st.tabs(tabs)

with rows_tab:
    state = st.session_state
    asked = st.query_params.get("view")
    if "run:view" not in state or state.get("page_opened"):
        state["run:view"] = asked if asked in views else "all"
    elif state["run:view"] not in views:  # a close call, and now a run of another kind
        state["run:view"] = "all"
    view = (
        st.segmented_control(
            "Show",
            list(views),
            format_func=lambda name: f"{views[name][0]} ({len(views[name][1])})",
            required=True,
            key="run:view",
            help="Flagged rows carry a reliability warning. In a close call, a small change of "
            "the scores would have changed the verdict."
            if run.kind == "pairwise"
            else "Flagged rows carry a reliability warning.",
        )
        or "all"
    )
    if view != "all":
        st.query_params["view"] = view
    else:
        st.query_params.pop("view", None)
    shown = views[view][1]
    ids = [r.row_id for r in shown]
    table_key = f"run:rows:{run.id}"
    linked = st.query_params.get("row")
    if state.get("page_opened") and linked in ids:
        choose_rows(table_key, [linked])
    picked = chosen_rows(table_key, ids)
    if not shown:
        st.info(
            "This run stored no rows." if view == "all" else "No row of this run is in this group.",
            icon=":material/check_circle:",
        )
    else:
        if not picked:  # the inspector starts with the first row rather than empty
            choose_rows(table_key, ids[:1])
            picked = chosen_rows(table_key, ids)
        st.query_params["row"] = picked[0]
        selectable_table(
            row_table(run, shown), key=table_key, mode="single-row", columns=row_columns()
        )
        position = ids.index(picked[0])
        with st.container(horizontal=True, vertical_alignment="center"):
            st.button(
                "Previous",
                key="run:previous",
                icon=":material/chevron_left:",
                disabled=position == 0,
                on_click=choose_rows,
                args=(table_key, ids[position - 1 : position]),
            )
            st.button(
                "Next",
                key="run:next",
                icon=":material/chevron_right:",
                disabled=position == len(ids) - 1,
                on_click=choose_rows,
                args=(table_key, ids[position + 1 : position + 2]),
            )
            st.markdown(f"Row {position + 1} of {len(ids)}", width="content")
        st.markdown(f"#### Row {plain(picked[0])}")
        for review in reviews:
            if review.row_id == picked[0]:
                st.info(describe_review(review), icon=":material/rate_review:")
        row = shown[position].model_copy(update={"inputs": texts_of(run).get(picked[0])})
        render_row(run, row, key=f"run:row:{picked[0]}")

with summary_tab:
    render_summary(summary_of(run), key="run:summary")
    if run.duration_seconds:
        st.caption(f"The run took {run.duration_seconds:,.1f} s.")
    if run.notes:
        st.markdown(f"**Notes**  \n{plain(run.notes)}")

for tab in people_tab:
    with tab:
        if labelled:
            st.markdown("#### Labels in the dataset")
        if health.labels:
            render_label_agreement(health.labels)
            st.caption(
                "Cohen's kappa, position bias and length bias are in the report of "
                "`llm-judge validate`, and on the Datasets page after a run: they need the texts."
            )
        elif health.scores:
            threshold = pass_threshold_input("run:pass")
            render_score_agreement(score_agreement_of(run, threshold))
        if reviews:
            st.markdown("#### Reviews")
            render_review_agreement(run, rows, reviews, key="run:reviews")

with setup_tab:
    criteria = run_criteria(run)
    if criteria:
        st.markdown("**Criteria**")
        st.dataframe(
            [
                {
                    "criterion": c.name,
                    "description": c.description,
                    "scale": f"{c.scale_min:g} to {c.scale_max:g}",
                    "weight": c.weight,
                }
                | (
                    {"scores": "; ".join(f"{x.score}: {x.description}" for x in c.levels)}
                    if c.levels
                    else {}
                )
                for c in criteria
            ],
            hide_index=True,
        )
    if run.config.get("instructions"):
        st.markdown(f"**Judge instructions**  \n{plain(run.config['instructions'])}")
    st.markdown("**Settings and versions**")
    st.json(
        {
            "judge": f"{run.judge_provider}/{run.judge_model}",
            "prompt_version": run.prompt_version,
            "llm_judge_version": run.config.get("llm_judge_version"),
            "settings": run.config.get("settings"),
            "dataset": run.dataset_source,
            "dataset_fingerprint": run.dataset_fingerprint,
            "server_fingerprints": run.summary.get("fingerprints"),
            "run_id": run.id,
        },
        expanded=2,
    )
