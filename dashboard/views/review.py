"""Review: a person answers the judge's question on its rows, before seeing its answer."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Literal

import streamlit as st

from dashboard.inputs import kept
from dashboard.inspector import render_row, render_texts, run_criteria
from dashboard.layout import end_page
from dashboard.render import flag_name
from dashboard.reviews import (
    labelled_jsonl,
    remember_texts,
    render_review_agreement,
    texts_of,
)
from dashboard.runs import RUN_PAGE, find_run, rows_of, run_labels
from dashboard.session import app_settings, experiment_store
from dashboard.text import plain
from llm_judge import Criterion
from llm_judge.datasets import load_dataset
from llm_judge.exceptions import LLMJudgeError
from llm_judge.experiments import Review, RunInfo, StoredRow, doubtful_rows, random_order
from llm_judge.experiments.store import ReviewSource

Answer = tuple[Literal["A", "B", "tie"] | None, float | None]
QUEUES = {
    "random": (
        "Random sample",
        "Rows picked by chance. They measure how often the judge agrees with people. Stop when you "
        "like: about 30 rows give a rough figure, and 100 a useful one.",
    ),
    "doubtful": (
        "Doubtful rows",
        "Rows that carry a warning or were a close call, the most doubtful first. They are where "
        "to look for mistakes, and don't count towards the agreement.",
    ),
}

store = experiment_store()
state = st.session_state


def next_row() -> None:
    state["rv:answered"] = None


def skip(run_id: str, row_id: str) -> None:
    state.setdefault("rv:skipped", {}).setdefault(run_id, set()).add(row_id)


def come_back(run_id: str) -> None:
    state["rv:skipped"].pop(run_id, None)


def ask_for_texts(missing: int, *, all_of_them: bool) -> None:
    """Without its texts a row can't be reviewed. The visitor may still have the dataset."""
    st.info(
        f"{'This run' if all_of_them else 'For the other rows, this run'} stored only hashes of "
        f"the judged texts. Open the dataset it judged to review its {missing} row(s). The file "
        "is matched by content and kept for this session only. To keep the texts of new runs, "
        "set `JUDGE_STORE_INPUTS=true`.",
        icon=":material/lock:",
    )
    upload = st.file_uploader(
        "Dataset of this run", type=["csv", "jsonl", "json", "yaml", "yml"], key="rv:upload"
    )
    if upload is None:
        return
    if state.get("rv:read") == upload.file_id:
        st.warning("This file doesn't hold the texts of these rows. Was it changed since the run?")
        return
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"upload{Path(upload.name).suffix.lower()}"
        path.write_bytes(upload.getvalue())
        try:
            records, _ = load_dataset(path, settings=app_settings())
        except LLMJudgeError as exc:
            st.error(f"Can't read this file: {plain(str(exc).replace(path.name, upload.name))}")
            return
    state["rv:read"] = upload.file_id
    remember_texts(records)
    st.rerun()


def show_criteria(criteria: list[Criterion]) -> None:
    with st.expander("What to judge on", expanded=any(c.levels for c in criteria)):
        for criterion in criteria:
            st.markdown(
                f"- **{plain(criterion.name)}**"
                + (f": {plain(criterion.description)}" if criterion.description else "")
                + "".join(f"\n    - {x.score}: {plain(x.description)}" for x in criterion.levels)
            )
        if run.config.get("instructions"):
            st.markdown(f"Instructions to the judge: {plain(run.config['instructions'])}")


def answer_key(name: str, row_id: str) -> str:
    """With the run, because every run has its own row "1". An answer must not reach another's."""
    return f"rv:{name}:{run.id}:{row_id}"


def verdict_buttons(row_id: str) -> Answer | None:
    choices: tuple[tuple[str, Literal["A", "B", "tie"], str], ...] = (
        ("A is better", "A", "A"),
        ("Equally good", "tie", "E"),
        ("B is better", "B", "B"),
    )
    with st.container(horizontal=True):
        for label, verdict, key in choices:
            if st.button(label, key=answer_key(verdict, row_id), shortcut=key):
                return verdict, None
        skip_button(row_id)
    return None


def score_buttons(row_id: str, criteria: list[Criterion]) -> Answer | None:
    """The score on the scale of the criteria, or from 0 to 10 when they differ."""
    scales = {(c.scale_min, c.scale_max) for c in criteria}
    low, high = scales.pop() if len(scales) == 1 else (0.0, 10.0)
    steps = high - low
    key = answer_key("score", row_id)
    label = f"Your overall score, from {low:g} (worst) to {high:g} (best)"
    score: float | None
    if steps == int(steps) <= 10:
        score = st.segmented_control(
            label, [low + i for i in range(int(steps) + 1)], format_func=lambda s: f"{s:g}", key=key
        )
    else:
        score = st.number_input(
            label, min_value=low, max_value=high, value=None, key=key, width=320
        )
    with st.container(horizontal=True):
        save = st.button(
            "Save", key=answer_key("save", row_id), type="primary", disabled=score is None
        )
        if save and score is not None:
            return None, (score - low) / steps
        skip_button(row_id)
    return None


def skip_button(row_id: str) -> None:
    st.button(
        "Skip",
        key=answer_key("skip", row_id),
        type="tertiary",
        on_click=skip,
        args=(run.id, row_id),
        help="Leaves the row out and says so next to the agreement.",
    )


def show_answer(row: StoredRow, review: Review, reasons: list[str]) -> None:
    """The person's answer next to the judge's, once it can't influence it any more."""
    if review.verdict is not None:
        same = review.verdict == row.overall_winner
        judged = {"A": "A is better", "B": "B is better", "tie": "Equally good"}
        st.markdown(
            f"#### {'You agree with the judge' if same else 'You and the judge differ'}\n"
            f"You said: {judged[review.verdict]}. "
            f"The judge said: {judged[row.overall_winner or 'tie']}."
        )
    else:
        st.markdown(
            f"#### You gave {review.score:.2f}, the judge {row.overall_score or 0:.2f}\n"
            "Both on a scale from 0 (worst) to 1 (best)."
        )
    if reasons:
        st.caption(f"Flags on this row: {', '.join(flag_name(r) for r in reasons)}.")
    with st.container(horizontal=True):
        st.button("Next row", key="rv:next", type="primary", on_click=next_row, shortcut="N")
        if st.button(
            "Undo my answer",
            key="rv:undo",
            type="tertiary",
            help="You have seen the judge's answer by now, so a new answer from you to this row "
            "won't count towards the agreement.",
        ):
            store.delete_review(run.id, row.row_id, reviewer=review.reviewer)
            state.setdefault("rv:seen", set()).add((run.id, row.row_id))
            next_row()
            st.rerun()
    if review.comment:
        st.markdown(f"Your comment: {plain(review.comment)}")
    render_row(run, row, key=f"rv:row:{row.row_id}")


st.title("Review")
st.caption(
    "Answer the judge's question yourself. Its verdict stays hidden until you have, because "
    "seeing it first would pull your answer towards it."
)
runs: dict[str, RunInfo] = {r.id: r for r in store.list_runs(limit=500) if r.succeeded}
linked = st.query_params.get("run", "")
if linked not in runs and (found := find_run(linked)) and found.succeeded:
    linked = found.id  # a link may give only the start of the id
    runs[linked] = found
if not runs:
    st.info(
        "Record a run first. Its rows can then be reviewed here.", icon=":material/rate_review:"
    )
    st.page_link("dashboard/views/datasets.py", label="Judge a dataset", icon=":material/table:")
    end_page()

if state.get("page_opened"):
    next_row()
    if linked in runs:
        state["rv:run"] = linked
        state.setdefault("kept_values", {})["rv:run"] = linked
    if (asked := st.query_params.get("queue")) in QUEUES:
        state.setdefault("kept_values", {})["rv:queue"] = asked
chosen = state.get("rv:run") or state.get("kept_values", {}).get("rv:run")
if chosen and chosen not in runs:
    if found := find_run(chosen):  # older than the newest 500
        runs[found.id] = found
    else:
        state.pop("rv:run", None)
        state["kept_values"].pop("rv:run", None)
        next_row()
        st.warning("The run you were reviewing was deleted. This is another one.")
left, right = st.columns([3, 2])
run_id = left.selectbox(
    "Run",
    list(runs),
    format_func=run_labels(runs.values()).__getitem__,
    key=kept("rv:run"),
    on_change=next_row,
)
run = runs[run_id]
name = right.text_input(
    "Your name (optional)",
    key=kept("rv:name"),
    on_change=next_row,
    max_chars=80,
    help="Keeps the answers of several people apart. With two answers per row you can see how "
    "often people agree with each other.",
).strip()

rows = rows_of(run)
reviews = store.list_reviews(run.id)
reasons = {row.row_id: why for row, why in doubtful_rows(run, rows)}
queue = (
    st.segmented_control(
        "Rows to review",
        list(QUEUES),
        format_func=lambda q: QUEUES[q][0],
        key=kept("rv:queue", "random"),
        required=True,
        on_change=next_row,
    )
    or "random"
)
st.caption(QUEUES[queue][1])
st.query_params.from_dict({"run": run.id, "queue": queue})

mine = {review.row_id: review for review in reviews if review.reviewer == name}
texts = texts_of(run)
by_id = {row.row_id: row for row in rows}
answered = state.get("rv:answered")
asked_row = ""
if answered in mine and answered in by_id:
    row = by_id[answered]
    shown = row.model_copy(update={"inputs": texts.get(answered)})
    show_answer(shown, mine[answered], reasons.get(answered, []))
else:
    sample = [row.row_id for row in random_order(run, rows)]
    if queue == "random":
        waiting = [by_id[row_id] for row_id in sample if row_id not in mine]
    else:  # one person's look at a doubtful row is enough
        seen = {review.row_id for review in reviews}
        waiting = [by_id[row_id] for row_id in reasons if row_id not in seen]
    skipped = state.get("rv:skipped", {}).get(run.id, set())
    todo = [row for row in waiting if row.row_id not in skipped]
    readable = [row for row in todo if row.row_id in texts]
    if readable:
        row = readable[0]
        asked_row = row.row_id
        st.markdown(
            f"#### Row {sample.index(row.row_id) + 1} of the sample"
            if queue == "random"
            else f"#### {len(readable):,} row(s) to go"
        )
        render_texts(row.model_copy(update={"inputs": texts[row.row_id]}))
        criteria = run_criteria(run)
        show_criteria(criteria)
        comment = st.text_input(
            "Comment (optional)", key=answer_key("comment", row.row_id), max_chars=2000
        )
        answer = (
            verdict_buttons(row.row_id)
            if run.kind == "pairwise"
            else score_buttons(row.row_id, criteria)
        )
        if answer is not None:
            blind = (run.id, row.row_id) not in state.get("rv:seen", ())
            picked: ReviewSource = "random" if queue == "random" else "flagged"
            store.save_review(
                run.id,
                row.row_id,
                verdict=answer[0],
                score=answer[1],
                comment=comment,
                reviewer=name,
                source=picked if blind else "seen",
                reasons=reasons.get(row.row_id, []),
            )
            state["rv:answered"] = row.row_id
            st.rerun()
    elif todo:
        ask_for_texts(len(todo), all_of_them=not texts)
    else:
        st.success(
            "Nothing is left to review here."
            if waiting or reviews or queue == "random"
            else "No row of this run is doubtful.",
            icon=":material/check_circle:",
        )
    if skipped:
        st.button(
            f"Show the {len(skipped)} skipped row(s) again",
            key="rv:again",
            type="tertiary",
            on_click=come_back,
            args=(run.id,),
        )

st.markdown("#### Agreement so far")
labelled = ""
if asked_row in {review.row_id for review in reviews}:
    st.caption(
        "Somebody else has answered the row above already. The agreement says something about "
        "that answer and the judge's, so it shows once you have answered."
    )
else:
    labelled = labelled_jsonl(run, render_review_agreement(run, rows, reviews, key="rv"), texts)
with st.container(horizontal=True, vertical_alignment="center"):
    if labelled:
        st.download_button(
            "Download the sample as a labelled dataset",
            labelled,
            file_name=f"reviewed-{run.id}.jsonl",
            mime="application/jsonl",
            key="rv:download",
            on_click="ignore",
            icon=":material/download:",
            help="For `llm-judge validate`, to try another judge or prompt on the same labels.",
        )
    st.page_link(RUN_PAGE, label="Open the run", query_params={"id": run.id})
