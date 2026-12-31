"""Jobs that outlive the server: they continue after a restart, and their texts go when they end."""

from __future__ import annotations

import json
import shutil
import threading
import warnings
from datetime import UTC, datetime, timedelta

import pytest

pytest.importorskip("fastapi")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    from fastapi.testclient import TestClient

from llm_judge.api import create_app
from llm_judge.config import Settings
from llm_judge.datasets import PairwiseRecord
from llm_judge.exceptions import ConfigurationError
from llm_judge.experiments import ExperimentStore, StoreUnavailableError
from llm_judge.job_files import KEEP_DAYS, JobFolder
from llm_judge.jobs import Job, JobManager
from llm_judge.judge import Judge

from .conftest import FnProvider, make_entry, make_payload, slots

TEXT = "a text that must not stay on the disk"
ADDRESS = "postgresql://judge:***@db.internal:5432/runs"
ROWS = [
    {"id": f"r{n}", "task_description": f"{TEXT} {n}", "output_a": f"a{n}", "output_b": f"b{n}"}
    for n in range(4)
]


class Server:
    """A server on ``folder``. ``hold_after`` rows, its judge waits until ``release`` is set."""

    def __init__(self, folder, store, *, hold_after=None, model="fn-model", **settings):
        self.judged: list[str] = []
        self.holding, self.release = threading.Event(), threading.Event()
        self._hold_after = hold_after
        self.settings = Settings(
            _env_file=None,
            provider="mock",
            api_rate_limit_per_minute=0,
            batch_max_workers=1,
            api_jobs_dir=str(folder),
            **settings,
        )
        provider = FnProvider(self._judge)
        provider.model = model
        judge = Judge(provider, self.settings)
        self.app = create_app(self.settings, judge=judge, store=store)
        self.client = TestClient(self.app)

    def _judge(self, messages):
        if self._hold_after is not None and len(self.judged) >= self._hold_after:
            self.holding.set()
            assert self.release.wait(20)
        self.judged.append(slots(messages)[0])
        return make_payload(make_entry("Helpfulness", 8, 5))

    def __enter__(self):
        self.client.__enter__()
        return self

    def __exit__(self, *exc):
        self.release.set()
        self.client.__exit__(*exc)

    def submit(self, key="k", **body):
        payload = {"rows": ROWS, "experiment": "kept", **body}
        headers = {"Idempotency-Key": key}
        return self.client.post("/api/v1/jobs", json=payload, headers=headers).json()["id"]

    def get(self, job_id, path=""):
        return self.client.get(f"/api/v1/jobs/{job_id}{path}").json()

    def ended(self, job_id):
        assert self.app.state.llm_judge.jobs.get(job_id).wait(20)
        return self.get(job_id)

    def stop_now(self):
        """Stop the server while the held row is still in progress."""
        self.app.state.llm_judge.jobs._closing = True
        for job in self.app.state.llm_judge.jobs.list():
            job.stop.set()


@pytest.fixture
def store():
    return ExperimentStore(":memory:")


@pytest.fixture
def folder(tmp_path):
    return tmp_path / "jobs"


def _texts_in(folder):
    """The files with something that a client sent to be judged."""
    files = [*folder.glob("*.json"), *folder.glob("*.jsonl")]
    return sorted(path.name for path in files if TEXT in path.read_text("utf-8"))


def test_a_restarted_server_judges_only_the_rows_that_are_left(folder, store):
    with Server(folder, store, hold_after=2) as first:
        job_id = first.submit()
        waiting = first.submit("second", run_name="waited")
        assert first.holding.wait(20)
        first.stop_now()
    assert len(first.judged) == 3  # the row in progress was finished and kept
    assert store.count_runs() == 0  # a part of the run isn't recorded: it goes on
    assert _texts_in(folder) == sorted([f"{job_id}.json", f"{waiting}.json"])

    with Server(folder, store) as second:
        job, other = second.ended(job_id), second.ended(waiting)
        assert (job["status"], job["done"], job["error"]) == ("completed", 4, None)
        assert job["summary"]["succeeded"] == 4
        assert [row["id"] for row in second.get(job_id, "/rows")["rows"]] == [r["id"] for r in ROWS]
        assert other["status"] == "completed"
        assert second.submit() == job_id  # the same key still gives the same job
    assert second.judged == ["a3", "a0", "a1", "a2", "a3"]
    assert store.count_runs() == 2
    assert _texts_in(folder) == []


def test_a_job_continues_after_a_crash(folder, store, tmp_path):
    copy = tmp_path / "after-the-crash"
    with Server(folder, store, hold_after=2) as first:
        job_id = first.submit()
        assert first.holding.wait(20)
        # What is on the disk at this moment is what a killed server leaves behind.
        shutil.copytree(folder, copy, ignore=shutil.ignore_patterns("*.lock*"))
    with Server(copy, ExperimentStore(":memory:")) as second:
        assert second.ended(job_id)["status"] == "completed"
    assert second.judged == ["a2", "a3"]


def test_an_ended_job_is_still_known_after_a_restart(folder, store):
    with Server(folder, store) as first:
        job_id = first.submit()
        before = first.ended(job_id)
        rows = first.get(job_id, "/rows")
    with Server(folder, store) as second:
        assert second.get(job_id) == before
        assert second.get(job_id, "/rows") == rows
        assert second.client.get(f"/api/v1/jobs/{job_id}/rows?offset=3").json()["rows"] == [
            rows["rows"][3]
        ]
    assert second.judged == []


def test_a_benchmark_job_continues_too(folder, store):
    with Server(folder, store, hold_after=1) as first:
        body = {"experiment": "b", "criteria": ["Helpfulness"]}
        reply = first.client.post("/api/v1/benchmarks/code_generation/jobs", json=body)
        job_id = reply.json()["id"]
        assert first.holding.wait(20)
        first.stop_now()
    with Server(folder, store) as second:
        job = second.ended(job_id)
        run = store.get_run(job["run_id"])
    assert job["status"] == "completed" and run.dataset_source == "sample:code_generation"
    assert len(first.judged) + len(second.judged) == job["total"]


@pytest.mark.parametrize("server_stops_first", [False, True])
def test_a_cancelled_job_does_not_come_back(folder, store, server_stops_first):
    with Server(folder, store, hold_after=1) as first:
        job_id, waiting = first.submit(), first.submit("second")
        assert first.holding.wait(20)
        assert first.client.delete(f"/api/v1/jobs/{waiting}").json()["status"] == "cancelled"
        first.client.delete(f"/api/v1/jobs/{job_id}")
        # Already before the row in progress is done, in case the server dies meanwhile.
        assert _texts_in(folder) == []
        if server_stops_first:
            first.stop_now()
        else:
            first.release.set()
            first.ended(job_id)
    with Server(folder, store) as second:
        assert second.get(waiting)["status"] == "cancelled"
        job = second.get(job_id)
        assert (job["status"], second.get(job_id, "/rows")["total"]) == ("cancelled", 2)
    assert second.judged == []


def test_a_crash_during_a_cancellation_keeps_the_judged_rows(folder, store, tmp_path):
    copy = tmp_path / "after-the-crash"
    with Server(folder, store, hold_after=2) as first:
        job_id = first.submit()
        assert first.holding.wait(20)
        first.client.delete(f"/api/v1/jobs/{job_id}")
        shutil.copytree(folder, copy, ignore=shutil.ignore_patterns("*.lock*"))
    with Server(copy, ExperimentStore(":memory:")) as second:
        assert second.get(job_id)["status"] == "cancelled"
        # Judged at the same time, and the crash left no note of the order they were asked in.
        assert sorted(row["id"] for row in second.get(job_id, "/rows")["rows"]) == ["r0", "r1"]


def test_a_job_killed_while_it_was_cancelled_counts_the_rows_it_has(
    folder, store, tmp_path, monkeypatch
):
    copy = tmp_path / "after-the-crash"
    notes, copied = [], threading.Event()
    end = JobFolder.end

    def end_or_die(self, job):
        notes.append(job.id)
        if len(notes) == 2:  # the end of the job: the server dies just before it is noted
            shutil.copytree(folder, copy, ignore=shutil.ignore_patterns("*.lock*"))
            copied.set()
        end(self, job)

    monkeypatch.setattr(JobFolder, "end", end_or_die)
    with Server(folder, store, hold_after=2) as first:
        job_id = first.submit()
        assert first.holding.wait(20)
        # Noted with the two rows judged so far. The third, in progress, is judged after it.
        assert first.client.delete(f"/api/v1/jobs/{job_id}").json()["done"] == 2
        first.release.set()
        assert copied.wait(20)
        first.ended(job_id)
    with Server(copy, ExperimentStore(":memory:")) as second:
        job = second.get(job_id)
        assert (job["status"], job["done"]) == ("cancelled", 3)
        assert second.get(job_id, "/rows")["total"] == 3


def test_a_file_that_cannot_be_deleted_goes_at_the_next_start(folder, store, monkeypatch):
    """Windows refuses to delete a file that is being read."""
    with Server(folder, store) as first:
        job_id = first.submit()
        first.ended(job_id)
        jobs = first.app.state.llm_judge.jobs
        jobs.max_retained = 1
        real = type(folder).unlink

        def busy(path, missing_ok=False):
            if path.suffix == ".jsonl":
                raise PermissionError("in use")
            real(path, missing_ok=missing_ok)

        monkeypatch.setattr(type(folder), "unlink", busy)
        assert first.ended(first.submit("second"))["status"] == "completed"
        monkeypatch.undo()
        assert (folder / f"{job_id}.jsonl").exists()
    with Server(folder, store):
        assert not (folder / f"{job_id}.jsonl").exists()


def test_a_job_is_not_continued_by_another_judge(folder, store):
    with Server(folder, store, hold_after=1) as first:
        started, untouched = first.submit(), first.submit("second")
        assert first.holding.wait(20)
        first.stop_now()
    with Server(folder, store, model="another-model") as second:
        job = second.ended(started)
        assert job["status"] == "failed" and "Submit the job again" in job["error"]
        assert str(folder) not in job["error"]
        assert second.ended(untouched)["status"] == "completed"  # no row was judged yet


def test_a_job_that_another_judge_ends_keeps_the_rows_of_the_first(folder, store):
    """It showed none of them and counted none, and the next server showed them uncounted."""
    with Server(folder, store, hold_after=2) as first:
        job_id = first.submit()
        assert first.holding.wait(20)
        first.stop_now()
    for restart in range(2):
        with Server(folder, store, model="another-model") as later:
            job = later.ended(job_id)
            assert (job["status"], job["done"], job["total"]) == ("failed", 3, 4), restart
            rows = later.get(job_id, "/rows")
            assert [row["id"] for row in rows["rows"]] == ["r0", "r1", "r2"], restart
            assert rows["total"] == 3 and all(row["ok"] for row in rows["rows"])
        assert later.judged == []
    assert _texts_in(folder) == []


def test_a_job_whose_judged_rows_cannot_be_read_still_ends(folder, store):
    with Server(folder, store, hold_after=1) as first:
        job_id = first.submit()
        assert first.holding.wait(20)
        first.stop_now()
    (folder / f"{job_id}.jsonl").write_text("nothing that a run wrote\n{}\n", "utf-8")
    with Server(folder, store) as second:
        job = second.ended(job_id)
        assert (job["status"], job["done"]) == ("failed", 0)
        assert second.get(job_id, "/rows")["total"] == 0
        assert second.ended(second.submit("another"))["status"] == "completed"
    assert json.loads((folder / f"{job_id}.json").read_text("utf-8"))["payload"] is None


def test_a_job_that_fails_before_a_row_was_judged_has_none(folder):
    def broken(records, stop, progress):
        raise ConfigurationError("no judge today")

    queue = JobManager(folder=JobFolder(folder))
    record = PairwiseRecord(id="1", task_description="t", output_a="a", output_b="b")
    job, _ = queue.submit([record], "pairwise", broken, payload={})
    assert job.wait(20)
    assert (job.status, job.error, job.done, list(job.rows())) == (
        "failed",
        "no judge today",
        0,
        [],
    )
    queue.shutdown()
    assert json.loads((folder / f"{job.id}.json").read_text("utf-8"))["info"]["status"] == "failed"


def test_a_server_that_cannot_judge_leaves_the_job_for_the_next_start(folder, store):
    with Server(folder, store, hold_after=1) as first:
        job_id = first.submit()
        assert first.holding.wait(20)
        first.stop_now()
    broken = Settings(_env_file=None, provider="groq", api_jobs_dir=str(folder))
    with TestClient(create_app(broken, store=store)) as client:
        job = client.get(f"/api/v1/jobs/{job_id}").json()
        assert job["status"] == "failed" and "GROQ_API_KEY" in job["error"]
        # The row in progress was finished when the first server stopped.
        assert job["done"] == client.get(f"/api/v1/jobs/{job_id}/rows").json()["total"] == 2
    with Server(folder, store) as second:
        assert second.ended(job_id)["status"] == "completed"


def test_a_job_deleted_while_it_waits_for_the_next_start_does_not_come_back(folder, store):
    """It was shown as failed, the client deleted it, and the next server judged its rows
    and recorded the run all the same."""
    with Server(folder, store, hold_after=1) as first:
        job_id = first.submit()
        assert first.holding.wait(20)
        first.stop_now()
    broken = Settings(_env_file=None, provider="groq", api_jobs_dir=str(folder))
    with TestClient(create_app(broken, store=store)) as client:
        job = client.get(f"/api/v1/jobs/{job_id}").json()
        assert job["status"] == "failed" and "tried again" in job["error"]
        assert client.delete(f"/api/v1/jobs/{job_id}").json()["status"] == "cancelled"
        assert client.get(f"/api/v1/jobs/{job_id}").json()["error"] is None
        assert client.get(f"/api/v1/jobs/{job_id}/rows").json()["total"] == 2
        assert _texts_in(folder) == []
    with Server(folder, store) as second:
        job = second.ended(job_id)
        # The row in progress was finished when the first server stopped.
        assert (job["status"], second.get(job_id, "/rows")["total"]) == ("cancelled", 2)
    assert second.judged == [] and store.count_runs() == 0


def test_jobs_added_in_one_tick_of_the_clock_keep_their_order(folder, monkeypatch):
    """The clock of Windows can stand still for 16 ms. Two jobs of one tick had the same
    number, and a restarted server continued them in the order of their file names."""
    ids = ["f", "e", "d", "c", "b", "a"]
    kept = JobFolder(folder)
    with monkeypatch.context() as clock:
        clock.setattr("llm_judge.job_files.time.time_ns", lambda: 1_000)
        for job_id in ids:
            kept.add(Job(id=job_id, kind="pairwise", total=1, payload_hash="h"), {})
    assert [stored.info.id for stored in kept.load()] == ids
    kept.close()

    # Nor does a clock that was set back put the jobs of the next server in front of them.
    later = JobFolder(folder)
    later.load()
    with monkeypatch.context() as clock:
        clock.setattr("llm_judge.job_files.time.time_ns", lambda: 5)
        later.add(Job(id="0", kind="pairwise", total=1, payload_hash="h"), {})
    assert [stored.info.id for stored in later.load()] == [*ids, "0"]
    later.close()


def test_two_servers_cannot_share_a_folder(folder, store):
    with Server(folder, store):
        with pytest.raises(ConfigurationError, match="JUDGE_API_JOBS_DIR"):
            JobFolder(folder)
    JobFolder(folder).close()  # free again


def test_old_and_unreadable_files(folder, store):
    with Server(folder, store) as first:
        old, kept = first.submit(), first.submit("second")
        first.ended(old), first.ended(kept)
    path = folder / f"{old}.json"
    data = json.loads(path.read_text("utf-8"))
    data["info"]["created_at"] = (datetime.now(UTC) - timedelta(days=KEEP_DAYS + 1)).isoformat()
    path.write_text(json.dumps(data), "utf-8")
    (folder / "broken.json").write_text("{", "utf-8")
    with Server(folder, store) as second:
        assert second.client.get(f"/api/v1/jobs/{old}").status_code == 404
        assert second.get(kept)["status"] == "completed"
    assert not list(folder.glob(f"{old}.*"))
    assert (folder / "broken.json").exists()  # it may be from a newer version


def test_a_forgotten_job_leaves_no_files(folder, store):
    with Server(folder, store) as server:
        server.app.state.llm_judge.jobs.max_retained = 1
        gone = server.submit()
        server.ended(gone)
        server.submit("second")
        assert server.client.get(f"/api/v1/jobs/{gone}").status_code == 404
        assert not list(folder.glob(f"{gone}.*"))


def test_without_a_folder_nothing_is_written(tmp_path, store, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with Server("", store) as server:
        assert server.ended(server.submit())["status"] == "completed"
    assert list(tmp_path.iterdir()) == []


def test_rows_that_cannot_be_read_are_a_500_without_the_servers_folder(folder, store, caplog):
    """It was a 422, as if the request were wrong, and its message gave the folder away."""
    with Server(folder, store) as first:
        job_id = first.submit()
        assert first.ended(job_id)["status"] == "completed"
    checkpoint = folder / f"{job_id}.jsonl"
    lines = checkpoint.read_bytes().split(b"\n")
    lines[1] = lines[1][:20]  # no row any more, and not the last line of the file
    checkpoint.write_bytes(b"\n".join(lines))
    with Server(folder, store) as second, caplog.at_level("ERROR"):
        assert second.get(job_id)["status"] == "completed"  # the job itself is still shown
        reply = second.client.get(f"/api/v1/jobs/{job_id}/rows")
    error = reply.json()["error"]
    assert (reply.status_code, error["code"]) == (500, "job_rows_unreadable")
    assert str(folder) not in error["message"] and ".jsonl" not in error["message"]
    assert str(checkpoint) in caplog.text  # the person who runs the server reads it there


def test_a_run_that_cannot_be_recorded_keeps_the_stores_address_to_the_log(
    folder, store, monkeypatch, caplog
):
    """The job's error is read by whoever knows its id; the address names the server's database."""

    def fail(*args, **kwargs):
        raise StoreUnavailableError(f"The PostgreSQL store at {ADDRESS} can't be used.")

    monkeypatch.setattr("llm_judge.api.routes.jobs.record_dataset_run", fail)
    with Server(folder, store) as server, caplog.at_level("ERROR"):
        job = server.ended(server.submit())
        rows = server.get(job["id"], "/rows")
    assert job["status"] == "failed" and "store" in job["error"]
    assert "db.internal" not in job["error"]
    assert rows["total"] == 4  # the verdicts are not lost with the run
    assert "db.internal" in caplog.text


@pytest.mark.parametrize("date", ["yesterday", "2026-12-30T10:00:00"])
def test_a_job_whose_date_cannot_be_read_is_left_alone(folder, store, date, caplog):
    """The server did not start: the date was compared with now without a check."""
    with Server(folder, store) as first:
        odd, kept = first.submit(), first.submit("second")
        first.ended(odd), first.ended(kept)
    path = folder / f"{odd}.json"
    data = json.loads(path.read_text("utf-8"))
    data["info"]["created_at"] = date
    path.write_text(json.dumps(data), "utf-8")
    with caplog.at_level("WARNING"), Server(folder, store) as second:
        assert second.client.get(f"/api/v1/jobs/{odd}").status_code == 404
        assert second.get(kept)["status"] == "completed"
    assert path.exists()
    assert f"{odd}.json (its date)" in caplog.text


def test_other_files_in_the_folder_are_left_alone(folder, store):
    """A start deleted every .jsonl file without a job, so also a dataset that was kept there."""
    folder.mkdir()
    others = ["draft.tmp", "my_dataset.jsonl", "notes.json", "results.checkpoint.jsonl"]
    for name in others:
        (folder / name).write_text('{"task_description": "t"}\n', "utf-8")
    left_behind = folder / f"{'0' * 32}.jsonl"  # the checkpoint of a job whose file is gone
    left_behind.write_text("{}\n", "utf-8")
    with Server(folder, store) as server:
        server.ended(server.submit())
    assert not left_behind.exists()
    assert (
        sorted(
            path.name
            for path in folder.iterdir()
            if path.stem in {"draft", "my_dataset", "notes", "results.checkpoint"}
        )
        == others
    )


def test_the_copy_that_a_dying_server_was_writing_goes_at_the_next_start(folder, store):
    """A server that died while it wrote a new job left its texts in a file for good."""
    with Server(folder, store, hold_after=1) as first:
        job_id = first.submit()
        assert first.holding.wait(20)
        first.stop_now()
    never_added = folder / f"{'1' * 32}.tmp"
    shutil.copy(folder / f"{job_id}.json", never_added)
    assert TEXT in never_added.read_text("utf-8")
    with Server(folder, store) as second:
        assert second.ended(job_id)["status"] == "completed"
    assert not never_added.exists()
