"""Running evaluations from a page and keeping their results for the session."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar

import streamlit as st

from llm_judge.exceptions import ConfigurationError, LLMJudgeError
from llm_judge.experiments import ExperimentError, RunInfo
from llm_judge.providers import QuotaExceededError

from .text import plain

T = TypeVar("T")
#: Marks results saved by this copy of the module. After a reload (dashboard/reload.py) the
#: old ones are instances of classes that no longer exist, so they aren't shown again.
_LOADED = object()
_KEEP_EXPLORING = "Pick 'Mock' under Judge at the top of the page to keep exploring."


def run_safely(action: Callable[[], T]) -> T | None:
    """Run an evaluation, turning library errors into friendly messages."""
    try:
        result = action()
    except QuotaExceededError as exc:
        st.warning(f"{plain(exc)} {_KEEP_EXPLORING}")
        return None
    except ConfigurationError as exc:
        st.error(f"Configuration problem: {plain(exc)}")
        return None
    except LLMJudgeError as exc:
        st.error(f"Evaluation failed: {plain(exc)}")
        return None
    st.session_state.evaluations = int(st.session_state.get("evaluations", 0)) + 1
    return result


def record_safely(record: Callable[[], RunInfo]) -> RunInfo | None:
    """Record a finished run. If the store fails, say so and keep the results on the page."""
    try:
        return record()
    except ExperimentError as exc:
        show_not_recorded(exc)
        return None


def show_not_recorded(reason: object) -> None:
    """Say that the store failed, and that nothing is lost."""
    st.error(
        f"The run was not recorded. {plain(reason)} The results are still here: download them, "
        "or record them again.",
        icon=":material/cloud_off:",
    )


def show_stop_reason(stop_reason: str | None) -> None:
    """Explain a dataset run that stopped early (e.g. a used-up call budget)."""
    if stop_reason:
        st.warning(
            f"{plain(stop_reason)} {_KEEP_EXPLORING}",
            icon=":material/hourglass_empty:",
        )


def save_result(key: str, inputs: object, result: object) -> None:
    """Keep a result for this session, with the inputs it was judged from."""
    st.session_state[f"result:{key}"] = (_LOADED, inputs, result)


def saved_result(key: str, inputs: object) -> Any:
    """The saved result for exactly these inputs, or None.

    Every interaction reruns the page. Without this, naming an experiment or moving a
    switch would clear a result that took live calls to produce. A result for other inputs
    stays hidden: a verdict next to text it wasn't given would mislead.
    """
    saved = st.session_state.get(f"result:{key}")
    if saved is None or saved[0] is not _LOADED or saved[1] != inputs:
        return None
    return saved[2]


def last_result(key: str) -> Any:
    """The saved result for ``key``, whatever it was judged from."""
    saved = st.session_state.get(f"result:{key}")
    return saved[2] if saved is not None and saved[0] is _LOADED else None


def forget_results(key: str = "") -> None:
    """Drop the saved result for ``key``, or every saved result."""
    for name in list(st.session_state):
        if str(name) == f"result:{key}" or (not key and str(name).startswith("result:")):
            del st.session_state[name]
