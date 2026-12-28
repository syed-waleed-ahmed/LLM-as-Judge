"""Dataset runs in the background: other pages, cancelling, continuing, and who sees them."""

from __future__ import annotations

import gc
import threading
import time
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")
import streamlit as st
from streamlit.testing.v1 import AppTest

from dashboard import background
from dashboard.background import DatasetRun
from llm_judge.exceptions import ProviderError
from llm_judge.experiments import ExperimentStore
from llm_judge.providers import MockProvider

from .test_app import APP, _open, uploads

#: A pairwise sample with this many rows, whose only default criterion set is fixed.
SAMPLE, ROWS = "summarization", 5


class Gate(MockProvider):
    """A live judge that answers only as often as it is allowed to."""

    name = "groq"
    model = "openai/gpt-oss-120b"

    def __init__(self) -> None:
        super().__init__()
        self.permits = threading.Semaphore(0)
        self.calls = 0
        self.fail = False
        self.prompts: list[str] = []

    def allow(self, calls: int = 1_000) -> None:
        self.permits.release(calls)

    def complete_json(self, messages: Any) -> str:
        assert self.permits.acquire(timeout=20), "the test never let this call through"
        self.calls += 1
        self.prompts.append("\n".join(str(m["content"]) for m in messages))
        if self.fail:
            raise ProviderError("The server broke.", retryable=False)
        return super().complete_json(messages)


@pytest.fixture
def server(tmp_path, monkeypatch):
    """Starts browser sessions of one server, whose live judge is a :class:`Gate`."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("JUDGE_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "not-a-real-key")
    monkeypatch.setenv("JUDGE_DB_PATH", str(tmp_path / "data" / "experiments.db"))
    monkeypatch.setenv("JUDGE_BATCH_MAX_WORKERS", "1")
    monkeypatch.setattr("dashboard.background._QUICK_SECONDS", 0.0)
    gate = Gate()
    monkeypatch.setattr("dashboard.session.build_provider", lambda settings, name=None: gate)

    class Server:
        judge = gate
        folder = tmp_path / "data" / "checkpoints"

        def session(self) -> AppTest:
            at = AppTest.from_file(APP, default_timeout=60)
            at.run()
            assert not at.exception
            _open(at, "datasets")
            at.selectbox(key="ds:sample").select(SAMPLE).run()
            return at

        def restart(self) -> None:
            """Everything in memory is gone, as after a crash; files stay."""
            st.cache_resource.clear()

        def store(self) -> ExperimentStore:
            return ExperimentStore(str(tmp_path / "data" / "experiments.db"))

    st.cache_resource.clear()
    yield Server()
    for job in background._server_queue().list():
        job.cancel()
    gate.allow()  # let blocked worker threads end
    st.cache_resource.clear()


def _run_of(at: AppTest, slot: str = "ds") -> DatasetRun:
    run: DatasetRun = at.session_state[f"result:{slot}"][2]
    return run


def _until(at: AppTest, rows: int) -> None:
    """Wait until the run in progress has this many verdicts."""
    deadline = time.time() + 20
    while _run_of(at).job.done < rows:
        assert time.time() < deadline, f"only {_run_of(at).job.done} rows after 20 s"
        time.sleep(0.01)


def _finish(at: AppTest) -> AppTest:
    assert _run_of(at).job.wait(20)
    at.run()
    assert not at.exception, at.exception
    return at


def _rows_evaluated(at: AppTest) -> list[str]:
    return [str(m.value) for m in at.metric if m.label == "Rows evaluated"]


def _button(at: AppTest, key: str) -> Any:
    return next((b for b in at.button if b.key == key), None)


# --- while a run goes on --------------------------------------------------------------------


def test_a_run_goes_on_while_the_visitor_looks_at_other_pages(server):
    """Leaving the page used to end the run and throw away what had been judged."""
    at = server.session()
    at.button(key="ds:run").click().run()
    assert not at.exception
    assert _button(at, "ds:run") is None  # one at a time
    assert _button(at, "ds:cancel")
    server.judge.allow(2)
    _until(at, 2)
    _open(at, "about")
    assert any("2 of 5 rows" in link.label for link in at.sidebar.get("page_link"))
    server.judge.allow()
    _run_of(at).job.wait(20)
    _open(at, "datasets")
    assert at.selectbox(key="ds:sample").value == SAMPLE
    assert _rows_evaluated(at) == ["5/5"] or _rows_evaluated(at) == ["5"]
    assert server.judge.calls == ROWS


def test_a_named_run_is_recorded_even_if_its_page_is_closed(server):
    at = server.session()
    at.text_input(key="ds:experiment").set_value("overnight").run()
    at.button(key="ds:run").click().run()
    run = _run_of(at)
    del at  # the tab was closed
    server.judge.allow()
    assert run.job.wait(20)
    (stored,) = server.store().list_runs()
    assert (stored.experiment, stored.succeeded, stored.status) == ("overnight", ROWS, "completed")
    assert not list(server.folder.glob("*.jsonl"))  # recorded, so nothing is left to continue


def test_changed_inputs_do_not_hide_that_a_run_has_ended(server):
    at = server.session()
    at.button(key="ds:run").click().run()
    server.judge.allow()
    _run_of(at).job.wait(20)
    at.selectbox(key="ds:sample").select("safety").run()
    assert any("The run of summarization has ended" in m.value for m in at.markdown)
    assert not _rows_evaluated(at)
    at.selectbox(key="ds:sample").select(SAMPLE).run()
    assert _rows_evaluated(at)
    at.selectbox(key="ds:sample").select("safety").run()
    assert not any("has ended" in m.value for m in at.markdown)  # it has been seen


def test_the_progress_says_when_the_provider_asked_for_a_pause(server):
    at = server.session()
    at.button(key="ds:run").click().run()
    _run_of(at).judge._cooldown.extend(30)
    at.run()
    assert not at.exception
    # AppTest has no progress element of its own, so read what was sent to the browser.
    assert any("rate limit" in str(element.proto) for element in at.get("progress"))


# --- cancelling and continuing ----------------------------------------------------------------


def _cancel_after(server, at: AppTest, rows: int) -> int:
    """Start a run, cancel it after ``rows`` verdicts, and return how many it ended with."""
    at.button(key="ds:run").click().run()
    server.judge.allow(rows)
    _until(at, rows)
    at.button(key="ds:cancel").click().run()
    server.judge.allow(1)  # the one call that was on its way
    _finish(at)
    report = _run_of(at).report
    assert report is not None
    return len(report.outcomes)


def test_a_cancelled_run_keeps_its_rows_and_can_go_on(server):
    at = server.session()
    at.text_input(key="ds:experiment").set_value("mine").run()
    judged = _cancel_after(server, at, 2)
    assert judged == 3  # the row in progress was finished, the ones behind it were not begun
    assert any("Cancelled. 3 of 5 rows" in i.value for i in at.info)
    assert _rows_evaluated(at)
    assert not server.store().list_runs()  # a cancelled run is recorded only on request
    assert at.button(key="ds:run").label == "Judge the remaining 2 row(s)"
    assert "Takes 2 judge calls." in "\n".join(c.value for c in at.caption)
    server.judge.allow()
    at.button(key="ds:run").click().run()
    _finish(at)
    assert server.judge.calls == ROWS  # nothing was judged twice
    (stored,) = server.store().list_runs()
    assert stored.succeeded == ROWS


def test_a_restarted_server_continues_where_it_stopped(server):
    _cancel_after(server, server.session(), 2)
    server.restart()
    at = server.session()
    assert any("already" in i.value or "earlier run judged 3" in i.value for i in at.info)
    server.judge.allow()
    at.button(key="ds:run").click().run()
    _finish(at)
    assert server.judge.calls == ROWS
    assert _rows_evaluated(at)


def test_results_that_were_never_recorded_can_be_shown_again(server):
    at = server.session()
    server.judge.allow()
    at.button(key="ds:run").click().run()
    _finish(at)
    assert at.button(key="ds:run").label == f"Evaluate {ROWS} row(s)"  # they are on the page
    server.restart()
    at = server.session()
    assert at.button(key="ds:run").label == f"Show the {ROWS} judged row(s)"
    assert "Takes " not in "\n".join(c.value for c in at.caption)
    at.button(key="ds:run").click().run()
    _finish(at)
    assert _rows_evaluated(at) and server.judge.calls == ROWS


def test_starting_over_judges_every_row_again(server):
    at = server.session()
    _cancel_after(server, at, 2)
    server.judge.allow()
    at.button(key="ds:restart").click().run()
    _finish(at)
    assert server.judge.calls == 3 + ROWS
    assert not any("Cancelled" in i.value for i in at.info)


def test_failed_rows_can_be_tried_again(server):
    at = server.session()
    at.text_input(key="ds:experiment").set_value("mine").run()
    at.button(key="ds:run").click().run()
    server.judge.allow(3)
    _until(at, 3)
    server.judge.fail = True
    server.judge.allow()
    _finish(at)
    assert at.button(key="ds:run").label == "Try the 2 failed row(s) again"
    server.judge.fail = False
    before = server.judge.calls
    at.button(key="ds:run").click().run()
    _finish(at)
    assert server.judge.calls == before + 2
    newest = server.store().list_runs()[0]
    assert (newest.succeeded, newest.total) == (ROWS, ROWS)


def test_another_judging_setup_starts_from_the_beginning(server):
    at = server.session()
    _cancel_after(server, at, 2)
    at.text_area(key="ds:instructions").set_value("Prefer numbers.").run()
    assert at.button(key="ds:run").label == f"Evaluate {ROWS} row(s)"
    server.judge.allow()
    at.button(key="ds:run").click().run()
    _finish(at)
    assert server.judge.calls == 3 + ROWS
    assert "Prefer numbers." in server.judge.prompts[-1]


# --- several sessions -------------------------------------------------------------------------


def test_two_tabs_with_the_same_run_share_it(server):
    """Two runs writing one checkpoint would corrupt it, and judge every row twice."""
    first, second = server.session(), server.session()
    first.button(key="ds:run").click().run()
    server.judge.allow(1)
    _until(first, 1)
    second.run()
    second.button(key="ds:run").click().run()
    assert _run_of(second).job is _run_of(first).job
    server.judge.allow()
    _finish(first)
    _finish(second)
    assert _rows_evaluated(first) == _rows_evaluated(second) != []
    assert server.judge.calls == ROWS


@pytest.fixture
def demo(server, monkeypatch):
    monkeypatch.setenv("JUDGE_DEMO_MODE", "true")
    monkeypatch.setenv("JUDGE_DEMO_SESSION_CALLS", "3")
    return server


def test_a_demo_run_stops_at_the_quota_and_leaves_nothing_behind(demo):
    at = demo.session()
    demo.judge.allow()
    at.button(key="ds:run").click().run()
    _finish(at)
    assert demo.judge.calls == 3
    assert any("per-session demo budget" in w.value for w in at.warning)
    assert at.button(key="ds:run").label == "Judge the remaining 2 row(s)"
    folder = Path(at.session_state["checkpoints"].name)
    assert folder.exists() and not demo.folder.exists()
    _open(at, "settings")
    at.button(key="set:forget").click().run()
    assert not at.exception
    assert not folder.exists()


def test_deleting_a_demo_session_stops_its_run(demo):
    at = demo.session()
    at.button(key="ds:run").click().run()
    run = _run_of(at)
    _open(at, "settings")
    at.button(key="set:forget").click().run()
    demo.judge.allow()
    assert run.job.wait(20)
    assert run.job.status == "cancelled" and demo.judge.calls <= 1
    assert "checkpoints" not in at.session_state
    folder = run.checkpoint.parent
    del run, at
    deadline = time.time() + 10  # the worker lets go of the folder a moment later
    while folder.exists() and time.time() < deadline:
        gc.collect()
        time.sleep(0.05)
    assert not folder.exists()


@pytest.mark.parametrize("mode", ["true", "false"])
def test_only_a_demo_visitor_has_a_queue_of_their_own(server, monkeypatch, mode):
    monkeypatch.setenv("JUDGE_DEMO_MODE", mode)

    def script():
        import streamlit as st

        from dashboard import background

        own, shared = background._session_queue(), background._server_queue()
        st.write("own" if background._queue() is own else "shared")
        assert background._queue() in (own, shared)

    at = AppTest.from_function(script, default_timeout=60)
    at.run()
    assert not at.exception
    assert at.markdown[0].value == ("own" if mode == "true" else "shared")


# --- uploads ----------------------------------------------------------------------------------


@uploads
def test_an_uploaded_file_and_its_results_survive_other_pages(server):
    at = server.session()
    at.radio(key="ds:source").set_value("Upload a file").run()
    content = b"question,output_a,output_b\nExplain DNS,DNS maps names to IPs.,No.\n"
    at.file_uploader(key="ds:upload").set_value(("pairs.csv", content, "text/csv")).run()
    server.judge.allow()
    at.button(key="ds:run").click().run()
    _finish(at)
    assert _rows_evaluated(at)
    _open(at, "about")
    _open(at, "datasets")
    assert any("Still using pairs.csv" in c.value for c in at.caption)
    assert _rows_evaluated(at)
    at.run()
    assert _rows_evaluated(at)


# --- the checkpoint folder ---------------------------------------------------------------------


def test_old_checkpoints_are_removed_and_a_read_only_folder_is_avoided(tmp_path):
    import os

    from dashboard.background import _checkpoints_beside

    folder = tmp_path / "checkpoints"
    folder.mkdir()
    old, new, other = folder / "old.jsonl", folder / "new.jsonl", folder / "notes.txt"
    for file in (old, new, other):
        file.write_text("{}", encoding="utf-8")
    month_ago = time.time() - 31 * 24 * 3600
    os.utime(old, (month_ago, month_ago))
    os.utime(other, (month_ago, month_ago))
    st.cache_resource.clear()
    assert _checkpoints_beside(str(tmp_path)) == folder
    assert not old.exists() and new.exists() and other.exists()
    blocked = tmp_path / "file"
    blocked.write_text("", encoding="utf-8")
    assert _checkpoints_beside(str(blocked)) is None


def test_folders_of_a_killed_server_go_when_the_next_one_starts(tmp_path, monkeypatch):
    import os
    import tempfile

    from dashboard.background import _delete_abandoned_visits

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    old, busy, new, other = (
        tmp_path / name
        for name in ("llm-judge-visit-a", "llm-judge-visit-b", "llm-judge-visit-c", "x")
    )
    days_ago = time.time() - 2 * 24 * 3600
    for folder in (old, busy, new, other):
        folder.mkdir()
        (folder / "rows.jsonl").write_text("{}", encoding="utf-8")
        if folder != new:
            os.utime(folder / "rows.jsonl", (days_ago, days_ago))
    (busy / "rows.jsonl").write_text("{}{}", encoding="utf-8")  # still being written
    for folder in (old, busy, other):
        os.utime(folder, (days_ago, days_ago))
    st.cache_resource.clear()
    _delete_abandoned_visits()
    assert not old.exists()
    assert busy.exists() and new.exists() and other.exists()
