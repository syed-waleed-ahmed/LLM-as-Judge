"""The background job queue: state changes, and use without the API's dependencies."""

from __future__ import annotations

import subprocess
import sys
import threading

import pytest

from llm_judge import jobs
from llm_judge.datasets import DatasetError, PairwiseRecord, RunReport
from llm_judge.jobs import Job, JobManager

RECORD = PairwiseRecord(id="1", task_description="t", output_a="a", output_b="b")


@pytest.fixture
def manager():
    queue = JobManager()
    yield queue
    queue.shutdown()


def _meanwhile(monkeypatch, turn: int, action) -> None:
    """Run ``action`` on another thread while the worker reads the clock for the ``turn``-th time.

    The worker reads it when it starts a job and when it finishes one, so this lands between the
    checks and the changes of those steps. A worker that holds the job's lock keeps the action
    waiting, so it isn't waited for longer than a moment.
    """
    real, reads = jobs._now, []

    def now() -> str:
        if threading.current_thread().name.startswith("llm-judge-job"):
            reads.append(1)
            if len(reads) == turn:
                thread = threading.Thread(target=action)
                thread.start()
                thread.join(0.3)
        return real()

    monkeypatch.setattr(jobs, "_now", now)


def _report(records, stop, progress) -> RunReport:
    return RunReport(kind="pairwise", outcomes=[], total=0)


def _submit(manager: JobManager, run=_report) -> Job:
    return manager.submit([RECORD], "pairwise", run, payload=1)[0]


def _wait(manager: JobManager) -> None:
    manager._executor.submit(lambda: None).result(10)  # one worker: runs after the job


def test_a_job_reported_as_cancelled_never_starts(manager, monkeypatch):
    ran, seen = [], []

    def run(records, stop, progress):
        ran.append(stop.is_set())
        return _report(records, stop, progress)

    def cancel() -> None:
        seen.append(manager.cancel(manager.list()[0].id).info().status)

    _meanwhile(monkeypatch, 1, cancel)
    job = _submit(manager, run)
    _wait(manager)
    assert len(ran) == 1 and seen != ["cancelled"]
    assert job.info().status == "completed"


def test_a_finished_job_always_says_when_it_finished(manager, monkeypatch):
    seen = []
    _meanwhile(monkeypatch, 2, lambda: seen.append(manager.list()[0].info()))
    job = _submit(manager)
    _wait(manager)
    assert job.info().finished_at
    assert [i.status for i in seen if i.finished_at is None] in ([], ["running"])


def test_cancelling_a_finished_job_leaves_it_as_it_ended(manager):
    job = _submit(manager)
    _wait(manager)
    before = job.info()
    assert manager.cancel(job.id).info() == before and before.status == "completed"


def test_the_job_queue_works_without_the_api_dependencies():
    code = (
        "import sys; sys.modules['fastapi'] = None; sys.modules['uvicorn'] = None; "
        "import llm_judge.jobs as jobs; jobs.JobManager().shutdown()"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_the_queue_can_still_be_imported_from_the_api_package():
    pytest.importorskip("fastapi")
    from llm_judge.api import jobs as former
    from llm_judge.api import schemas

    assert former.JobManager is JobManager
    assert schemas.JobInfo is jobs.JobInfo


def test_the_api_package_alone_still_shows_the_queue():
    pytest.importorskip("fastapi")
    # In a program that imports nothing else, as code written for 2.6.4 did.
    code = "import llm_judge.api; llm_judge.api.jobs.JobManager().shutdown()"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_a_job_can_be_waited_for():
    manager = JobManager()
    release = threading.Event()

    def run(records, stop, progress):
        release.wait(10)
        raise DatasetError("broken")

    job, _ = manager.submit([], "pairwise", run, payload=1)
    waiting, _ = manager.submit([], "pairwise", run, payload=2)
    assert job.active and not job.wait(0.01)
    waiting.cancel()
    assert waiting.wait(0) and not waiting.active  # it never started, so it has ended
    release.set()
    assert job.wait(10)
    assert (job.status, job.error, job.active) == ("failed", "broken", False)
    manager.shutdown(wait=False)


def test_only_a_library_error_is_worded_for_the_reader_of_a_job(caplog):
    """Another error's text may name a file of the machine it happened on, so the log gets it."""
    manager = JobManager()

    def unexpected(records, stop, progress):
        raise PermissionError(13, "Permission denied", "/srv/private-folder/rows.jsonl")

    def worded(records, stop, progress):
        raise DatasetError("Record ids must be unique to run (and resume) a dataset.")

    with caplog.at_level("ERROR"):
        first, _ = manager.submit([], "pairwise", unexpected, payload=1)
        second, _ = manager.submit([], "pairwise", worded, payload=2)
        assert first.wait(10) and second.wait(10)
    assert first.status == "failed" and "private-folder" not in first.error
    assert "private-folder" in caplog.text  # the person who runs the program reads it there
    assert second.error == "Record ids must be unique to run (and resume) a dataset."
    manager.shutdown(wait=False)
