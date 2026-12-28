"""People's reviews of judged rows: the texts to review, and what the reviews say so far."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence

import streamlit as st

from llm_judge.calibration import measure_score_agreement
from llm_judge.datasets import SAMPLE_DATASETS, Record, load_sample, record_fingerprint
from llm_judge.datasets.records import REQUIRED_FIELDS, kind_of
from llm_judge.experiments import (
    Review,
    ReviewedRows,
    RunInfo,
    StoredRow,
    with_review_labels,
)
from llm_judge.human_agreement import SMALL_SAMPLE, agreement_with_labels

from .render import pass_threshold_input, render_label_agreement, render_score_agreement
from .runs import local_time, rows_of
from .session import app_settings
from .text import plain

REVIEW_PAGE = "dashboard/views/review.py"
#: Texts of datasets that the visitor opened, by the fingerprint of their row.
_TEXTS = "known_texts"
_SAMPLE = "sample:"


def remember_texts(records: Iterable[Record]) -> None:
    """Keep the texts of these rows for this session, so that runs over them can be reviewed."""
    st.session_state.setdefault(_TEXTS, {}).update(_by_content(records))


def texts_of(run: RunInfo) -> dict[str, dict[str, str]]:
    """The judged texts by row id, for the rows whose texts are known.

    A run stores hashes of its texts unless ``JUDGE_STORE_INPUTS`` is on. The texts then come
    from a bundled sample or a dataset opened in this session, if the hash is the same.
    """
    known: dict[str, dict[str, str]] = dict(st.session_state.get(_TEXTS, {}))
    name = run.dataset_source.removeprefix(_SAMPLE)
    if run.dataset_source.startswith(_SAMPLE) and name in SAMPLE_DATASETS:
        known |= _by_content(load_sample(name, settings=app_settings()))
    texts = {row.row_id: row.inputs or known.get(row.content_fingerprint) for row in rows_of(run)}
    return {row_id: found for row_id, found in texts.items() if found}


def _by_content(records: Iterable[Record]) -> dict[str, dict[str, str]]:
    return {
        record_fingerprint(record): record.model_dump(include=set(REQUIRED_FIELDS[kind_of(record)]))
        for record in records
    }


def describe_review(review: Review) -> str:
    """A review in one line of Markdown."""
    who = f"{plain(review.reviewer)}, " if review.reviewer else ""
    answer = {"A": "A is better", "B": "B is better", "tie": "Equally good"}.get(
        review.verdict or "", f"Score {review.score:.2f}" if review.score is not None else ""
    )
    comment = f"  \n{plain(review.comment)}" if review.comment else ""
    return f"**{answer}** ({who}{local_time(review.created_at)}){comment}"


def render_review_agreement(
    run: RunInfo, rows: Sequence[StoredRow], reviews: Sequence[Review], *, key: str
) -> ReviewedRows:
    """What the reviews of the random sample say about the judge."""
    found = with_review_labels(run, rows, reviews)
    if not found.reviewed:
        st.caption(
            "No row of the random sample has been reviewed. Reviews of doubtful rows find "
            "mistakes, but they can't measure the judge: it errs on those rows most."
        )
        return found
    if run.kind == "pairwise":
        if labels := agreement_with_labels(found.rows):
            render_label_agreement(labels)
    else:
        threshold = pass_threshold_input(f"{key}:pass")
        render_score_agreement(measure_score_agreement(found.rows, pass_threshold=threshold))
    notes = []
    if found.reviewed < SMALL_SAMPLE:
        notes.append(f"Below about {SMALL_SAMPLE} reviewed rows this is only a rough figure.")
    if found.left_out:
        notes.append(
            f"{found.left_out} row(s) of the sample were skipped, or answered by somebody who "
            "knew the judge's answer. If those were the hard ones, the agreement looks better "
            "than it is."
        )
    extra = len({review.row_id for review in reviews}) - found.reviewed
    if extra:
        notes.append(f"{extra} reviewed row(s) outside the random sample are not counted.")
    if notes:
        st.caption(" ".join(notes))
    return found


def labelled_jsonl(run: RunInfo, found: ReviewedRows, texts: dict[str, dict[str, str]]) -> str:
    """The reviewed sample as a dataset that ``llm-judge validate`` reads."""
    column = "human_winner" if run.kind == "pairwise" else "human_score"
    return "".join(
        json.dumps(
            {"id": row.row_id, **texts[row.row_id], column: row.flat[column]}, ensure_ascii=False
        )
        + "\n"
        for row in found.rows
        if row.flat[column] and row.row_id in texts
    )
