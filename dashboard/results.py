"""Running evaluations from a page and keeping their results for the session."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any, Literal

import streamlit as st

from llm_judge.exceptions import ConfigurationError, LLMJudgeError
from llm_judge.experiments import ExperimentError, RunInfo
from llm_judge.providers import QuotaExceededError

from .text import plain

#: Marks results saved by this copy of the module. After a reload (dashboard/reload.py) the
#: old ones are instances of classes that no longer exist, so they aren't shown again.
_LOADED = object()
_KEEP_EXPLORING = "Pick 'Mock' under Judge at the top of the page to keep exploring."
#: Nobody has read an answer this soon after it came, so a click is still the one before it.
_DOUBLE_CLICK_SECONDS = 0.7


class _Answer:
    """A result of this session, from the moment its question is asked.

    Every click runs the page's script again, in a new thread if the old one still waits for the
    judge. Without a place that both threads know, a double click would ask the judge twice, and
    any other click meanwhile would throw away an answer that was already paid for.
    """

    def __init__(self, inputs: object) -> None:
        self.loaded = _LOADED
        self.inputs = inputs
        self.result: Any = None
        #: Why there is no result, and how to show that.
        self.problem: tuple[Literal["warning", "error"], str] | None = None
        self.ended = threading.Event()
        self._ended_at = 0.0

    def get(self, action: Callable[[], object]) -> None:
        """Ask. No Streamlit call may happen in here: it could end this thread's script."""
        try:
            self.result = action()
        except QuotaExceededError as exc:
            self.problem = "warning", f"{plain(exc)} {_KEEP_EXPLORING}"
        except ConfigurationError as exc:
            self.problem = "error", f"Configuration problem: {plain(exc)}"
        except LLMJudgeError as exc:
            self.problem = "error", f"Evaluation failed: {plain(exc)}"
        finally:
            self.end()

    def end(self) -> None:
        self._ended_at = time.monotonic()
        self.ended.set()

    @property
    def expected(self) -> bool:
        """Whether a click can only be a second one for the same answer."""
        if not self.ended.is_set():
            return True
        answered = self.result is not None or self.problem is not None
        return answered and time.monotonic() - self._ended_at < _DOUBLE_CLICK_SECONDS


def _answer(key: str) -> _Answer | None:
    answer = st.session_state.get(f"result:{key}")
    return answer if getattr(answer, "loaded", None) is _LOADED else None


def already_asked(key: str, inputs: object) -> bool:
    """Whether the judge has only just been asked, or still thinks about these inputs."""
    answer = _answer(key)
    return answer is not None and answer.inputs == inputs and answer.expected


def ask(key: str, inputs: object, action: Callable[[], object]) -> None:
    """Judge ``inputs`` with ``action`` and keep the result for :func:`saved_result`.

    ``action`` may not use Streamlit, so build the judge before.
    """
    if already_asked(key, inputs):
        return
    with st.spinner("Judging..."):
        answer = st.session_state[f"result:{key}"] = _Answer(inputs)
        answer.get(action)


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


def save_result(key: str, inputs: object, result: object = None) -> Callable[[object], None]:
    """Keep a result for this session, with the inputs it was judged from.

    The returned function replaces it. A script can end at any Streamlit call, so whatever must
    not get lost is stored with that function, right when it is there.
    """
    answer = st.session_state[f"result:{key}"] = _Answer(inputs)
    answer.result = result
    answer.end()

    def replace(value: object) -> None:
        answer.result = value

    return replace


def saved_result(key: str, inputs: object) -> Any:
    """The saved result for exactly these inputs, or None. Waits if the judge is still busy.

    Every interaction reruns the page. Without this, naming an experiment or moving a
    switch would clear a result that took live calls to produce. A result for other inputs
    stays hidden: a verdict next to text it wasn't given would mislead.
    """
    answer = _answer(key)
    if answer is None or answer.inputs != inputs:
        return None
    if not answer.ended.is_set():
        with st.spinner("Judging..."):
            answer.ended.wait()
    if answer.problem:
        kind, text = answer.problem
        (st.warning if kind == "warning" else st.error)(text)
        answer.problem = None  # shown once, until the judge is asked again
    return answer.result


def last_result(key: str) -> Any:
    """The saved result for ``key``, whatever it was judged from."""
    answer = _answer(key)
    return answer.result if answer else None


def forget_results(key: str = "") -> None:
    """Drop the saved result for ``key``, or every saved result."""
    for name in list(st.session_state):
        if str(name) == f"result:{key}" or (not key and str(name).startswith("result:")):
            del st.session_state[name]
