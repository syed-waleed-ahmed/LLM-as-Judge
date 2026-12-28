"""Saving one evaluation from the Playground as a recorded run."""

from __future__ import annotations

import textwrap
import threading
from typing import Any

import streamlit as st

from llm_judge import Criterion
from llm_judge.datasets import RunReport
from llm_judge.datasets.records import Record, kind_of
from llm_judge.datasets.runner import RowOutcome
from llm_judge.experiments import record_dataset_run

from .results import record_safely
from .runs import PLAYGROUND, RUN_PAGE
from .session import experiment_store, stored_texts_note

_NAME_CHARS = 60
_saving = threading.Lock()


def save_to_history(
    key: str,
    saved: dict[str, Any],
    record: Record,
    criteria: list[Criterion],
    instructions: str | None,
) -> None:
    """A button that records the result in ``saved``, then a link to the recorded run.

    It becomes a run of one row, so every page that reads runs can open it, compare it and
    export it. Nothing is judged again.
    """

    def save() -> None:
        with _saving:
            if not saved.get("info"):  # else the second click of a double click
                store_run()

    def store_run() -> None:
        outcome = RowOutcome(
            id=record.id, kind=kind_of(record), ok=True, record=record, result=saved["result"]
        )
        report = RunReport(
            kind=kind_of(record),
            outcomes=[outcome],
            total=1,
            criteria=[c.name for c in criteria],
            criteria_details=[c.model_dump() for c in criteria],
            instructions=instructions,
        )
        saved["info"] = record_safely(
            lambda: record_dataset_run(
                experiment_store(),
                report,
                saved["judge"],
                experiment=PLAYGROUND,
                name=_name(record.task_description),
            )
        )

    if info := saved.get("info"):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.caption(f"Saved in the '{PLAYGROUND}' experiment.", width="content")
            st.page_link(
                RUN_PAGE,
                label="Open the run",
                icon=":material/open_in_new:",
                query_params={"id": info.id},
            )
    else:
        st.button(
            "Save to history",
            key=f"{key}:save",
            icon=":material/bookmark_add:",
            on_click=save,
            help=f"Records this result as a run. {stored_texts_note()}",
        )


def _name(task: str) -> str:
    """A run's name from the start of its task, cut between words when there are any."""
    line = " ".join(task.split())
    start = textwrap.shorten(line, _NAME_CHARS, placeholder="…")
    return start if len(start) > 1 or len(line) <= 1 else f"{line[: _NAME_CHARS - 1]}…"
