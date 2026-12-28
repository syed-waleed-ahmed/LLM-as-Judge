"""Asking the judge from a page: once per question, whatever is clicked meanwhile."""

from __future__ import annotations

import threading
from typing import Any

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from dashboard import history, results
from llm_judge import Judge
from llm_judge.config import Settings
from llm_judge.datasets import PairwiseRecord
from llm_judge.exceptions import ProviderError
from llm_judge.experiments import ExperimentStore
from llm_judge.providers import MockProvider


def _page() -> AppTest:
    """A page with one question. Every run of it counts as a click on its button."""

    def script() -> None:
        import streamlit as st

        from dashboard.results import ask, saved_result

        question = st.session_state["question"]
        if st.session_state["click"]:
            ask("page", question, st.session_state["judge"])
        st.write(f"Answer: {saved_result('page', question)}")

    at = AppTest.from_function(script, default_timeout=20)
    at.session_state["question"] = "q"
    at.session_state["click"] = True
    return at


def _counting(answers: list[Any]) -> Any:
    calls: list[Any] = []

    def judge() -> Any:
        calls.append(1)
        answer = answers[len(calls) - 1]
        if isinstance(answer, Exception):
            raise answer
        return answer

    judge.calls = calls  # type: ignore[attr-defined]
    return judge


def test_a_double_click_asks_the_judge_once(monkeypatch):
    monkeypatch.setattr(results, "_DOUBLE_CLICK_SECONDS", 60)  # however slow this computer is
    at = _page()
    at.session_state["judge"] = judge = _counting(["first", "second", "third"])
    at.run()
    at.run()
    assert at.markdown[0].value == "Answer: first" and len(judge.calls) == 1
    at.session_state["question"] = "another"  # not the same click, however fast it came
    at.run()
    assert at.markdown[0].value == "Answer: second"
    monkeypatch.setattr(results, "_DOUBLE_CLICK_SECONDS", 0)  # some time later
    at.run()
    assert at.markdown[0].value == "Answer: third" and len(judge.calls) == 3


@pytest.mark.parametrize("click", [True, False])
def test_a_page_that_starts_again_waits_for_the_answer_on_its_way(click):
    """Streamlit runs the page again in a new thread and stops the old one once it can. The
    judge was asked twice then, and the first answer was thrown away."""
    at = _page()
    at.session_state["judge"] = judge = _counting(["asked again"])
    at.session_state["click"] = click
    answer = results._Answer("q")

    class Arriving(threading.Event):
        """The answer comes as soon as somebody waits for it."""

        def wait(self, timeout: float | None = None) -> bool:
            answer.get(lambda: "the first")
            return super().wait(timeout)

    answer.ended = Arriving()
    at.session_state["result:page"] = answer
    at.run()
    assert at.markdown[0].value == "Answer: the first" and not judge.calls


def test_a_script_that_ends_while_it_asks_does_not_block_the_next_one():
    at = _page()
    at.session_state["judge"] = _counting(["fine"])
    answer = results._Answer("q")
    with pytest.raises(KeyboardInterrupt):
        answer.get(lambda: (_ for _ in ()).throw(KeyboardInterrupt))
    at.session_state["result:page"] = answer
    at.run()
    assert at.markdown[0].value == "Answer: fine"


def test_a_problem_is_shown_once_and_the_judge_can_be_asked_again():
    at = _page()
    at.session_state["judge"] = judge = _counting([ProviderError("server down"), "better"])
    at.run()
    assert [e.value for e in at.error] == ["Evaluation failed: server down"]
    at.session_state["click"] = False
    at.run()
    assert not at.error
    at.session_state["click"] = True
    at.run()
    assert at.markdown[0].value == "Answer: better" and len(judge.calls) == 2


def test_a_double_click_saves_one_run(tmp_path, monkeypatch):
    """Both clicks reach the same callback, and the second can come while the first records."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("JUDGE_DB_PATH", str(tmp_path / "experiments.db"))
    save: list[Any] = []
    monkeypatch.setattr(history.st, "button", lambda *a, on_click, **k: save.append(on_click))
    judge = Judge(MockProvider(), Settings(_env_file=None, provider="mock"))
    record = PairwiseRecord(id="1", task_description="t", output_a="a", output_b="b")
    saved = {"judge": judge, "result": judge.evaluate("t", "a", "b", "Clarity")}
    history.save_to_history("pw", saved, record, [], None)
    clicks = [threading.Thread(target=save[0]) for _ in range(3)]
    for click in clicks:
        click.start()
    for click in clicks:
        click.join()
    with ExperimentStore(str(tmp_path / "experiments.db")) as store:
        assert store.count_runs() == 1
