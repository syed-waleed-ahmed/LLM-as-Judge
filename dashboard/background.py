"""Dataset runs that go on in the background: start, watch, cancel, continue and record them.

A run used to belong to the page's script, so leaving the page threw away judgments that had
been paid for. Here a run is a job in a queue (``llm_judge.jobs``) that writes a checkpoint, so
it survives other pages, and what was judged survives a cancelled run, a spent quota and a
restart of the server.
"""

from __future__ import annotations

import contextlib
import shutil
import tempfile
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import streamlit as st

from llm_judge import Criterion, Judge
from llm_judge.datasets import DatasetRunner, Record, RunReport
from llm_judge.datasets.records import kind_of
from llm_judge.datasets.runner import read_checkpoint
from llm_judge.exceptions import LLMJudgeError
from llm_judge.experiments import ExperimentStore, RunInfo, record_dataset_run
from llm_judge.jobs import Job, JobManager, QueueFullError, payload_hash

from .judge_bar import run_button
from .results import (
    forget_results,
    last_result,
    record_safely,
    save_result,
    saved_result,
    show_not_recorded,
    show_stop_reason,
)
from .runs import RUN_PAGE
from .session import app_settings, current_judge, experiment_store
from .text import plain

#: The pages that run datasets, by the prefix of their widget keys.
RUN_PAGES = {"ds": "dashboard/views/datasets.py", "bm": "dashboard/views/benchmarks.py"}
#: A run that is done within this time shows its results without a progress bar in between.
_QUICK_SECONDS = 1.0
_CHECKPOINT_DAYS = 30
#: Temporary folders of visits. Those of a killed server go after this many days.
_VISIT_PREFIX = "llm-judge-visit-"
_VISIT_DAYS = 1
_starting = threading.Lock()


@dataclass
class DatasetRun:
    """A dataset run of this session, from its start until another one replaces it."""

    job: Job
    judge: Judge
    #: What the checkpoint is named after: the rows and how they are judged.
    fingerprint: str
    checkpoint: Path
    #: What to call the run, and where its rows came from.
    name: str
    source: str
    experiment: str
    store: ExperimentStore = field(repr=False)
    #: Rows that an earlier run had judged already.
    restored: int = 0
    #: A temporary folder must exist for as long as the run writes to it.
    folder: object = field(default=None, repr=False)
    #: Whether the visitor has seen the results.
    seen: bool = False

    @property
    def report(self) -> RunReport | None:
        return self.job.report

    @property
    def whole(self) -> bool:
        """Every row has a verdict, so there is nothing left to judge."""
        report = self.report
        return report is not None and report.complete and not report.failed

    def record(self, experiment: str) -> RunInfo:
        """Record the run. A complete one no longer needs its checkpoint."""
        assert self.report is not None
        info = record_dataset_run(
            self.store,
            self.report,
            self.judge,
            experiment=experiment,
            name=self.name,
            dataset_source=self.source,
        )
        self.experiment = experiment
        if self.whole:
            self.checkpoint.unlink(missing_ok=True)
        return info


# --- the queue and the checkpoints ------------------------------------------------------------


@st.cache_resource(show_spinner=False)
def _server_queue() -> JobManager:
    return JobManager(max_running=4, max_queued=50)


@st.cache_resource(
    show_spinner=False, scope="session", on_release=lambda queue: queue.shutdown(wait=False)
)
def _session_queue() -> JobManager:
    return JobManager(max_running=1, max_queued=2, max_retained=4)


def _queue() -> JobManager:
    """One queue for the server, or a visitor's own in the public demo.

    There, a run must not outlive its visitor: it would spend the shared quota for nobody,
    and keep what they typed.
    """
    return _session_queue() if app_settings().demo_mode else _server_queue()


@st.cache_resource(show_spinner=False, ttl=24 * 3600)
def _checkpoints_beside(folder: str) -> Path | None:
    """The folder for checkpoints, without those that nobody came back to. None if read-only."""
    path = Path(folder) / "checkpoints"
    try:
        path.mkdir(parents=True, exist_ok=True)
        for old in path.glob("*.jsonl"):
            if old.stat().st_mtime < time.time() - _CHECKPOINT_DAYS * 24 * 3600:
                old.unlink()
    except OSError:
        return None
    return path


@st.cache_resource(show_spinner=False)
def _delete_abandoned_visits() -> None:
    """Delete the folders of visits whose server was killed, once when a server starts.

    A visit's own folder goes with the visit, but a killed process deletes nothing.
    """
    for folder in Path(tempfile.gettempdir()).glob(f"{_VISIT_PREFIX}*"):
        with contextlib.suppress(OSError):  # another user's, or gone already
            used = max(path.stat().st_mtime for path in (folder, *folder.iterdir()))
            if used < time.time() - _VISIT_DAYS * 24 * 3600:
                shutil.rmtree(folder)


def _checkpoint_folder() -> tuple[Path, object]:
    """Next to the database, or a temporary folder where nothing may outlive the session.

    A temporary folder comes with the object that deletes it once nobody holds it any more.
    """
    store = experiment_store()
    if not app_settings().demo_mode and store.location != ":memory:":
        beside = Path(store.location).parent if store.backend == "sqlite" else Path(".llm_judge")
        if folder := _checkpoints_beside(str(beside.absolute())):
            return folder, None
    if "checkpoints" not in st.session_state:
        _delete_abandoned_visits()
        st.session_state["checkpoints"] = tempfile.TemporaryDirectory(
            prefix=_VISIT_PREFIX, ignore_cleanup_errors=True
        )
    temporary = st.session_state["checkpoints"]
    return Path(temporary.name), temporary


def _rows_judged(checkpoint: Path, records: Sequence[Record]) -> tuple[int, int]:
    """How many rows an earlier run judged, and how many it tried without a verdict."""
    if not checkpoint.exists():
        return 0, 0
    try:
        entries = read_checkpoint(checkpoint, kind_of(records[0]))
    except (LLMJudgeError, OSError):  # unreadable: judge everything
        return 0, 0
    judged = sum(entry.ok for entry in entries.values())
    return judged, len(entries) - judged


# --- the controls -----------------------------------------------------------------------------


def dataset_run(
    slot: str,
    inputs: object,
    records: Sequence[Record],
    criteria: Sequence[Criterion | str],
    *,
    label: str,
    name: str,
    source: str,
    experiment: str = "",
    instructions: str | None = None,
    problem: str = "",
) -> DatasetRun | None:
    """The button that judges ``records``, or the progress of the run that does.

    Returns the finished run for these ``inputs``, whose report has at least one row. With an
    ``experiment``, the run is recorded there when it ends, even if nobody is watching. A
    ``problem`` is what to say instead of judging.
    """
    last: DatasetRun | None = last_result(slot)
    if last is not None and last.job.active:
        _progress(slot, last)
        return None

    shown: DatasetRun | None = saved_result(slot, inputs)
    pairs = kind_of(records[0]) == "pairwise"
    judge = current_judge()
    runner = DatasetRunner(judge, criteria, instructions=instructions)
    try:
        fingerprint = runner.fingerprint(records) if not problem else ""
    except LLMJudgeError as exc:
        fingerprint, problem = "", str(exc)
    if problem:
        if run_button(label, key=f"{slot}:run", calls=len(records), pairs=pairs):
            forget_results(slot)
            st.error(plain(problem))
        return None

    path, folder = _checkpoint_folder()
    checkpoint = path / f"{fingerprint}.jsonl"
    judged, failed = _rows_judged(checkpoint, records)
    seen = shown is not None and shown.fingerprint == fingerprint and shown.whole
    left = len(records) - judged
    fresh = not judged or seen
    if not fresh:
        label = f"Judge the remaining {left} row(s)"
        if not left:
            label = f"Show the {judged} judged row(s)"
        elif left == failed:
            label = f"Try the {left} failed row(s) again"
        if shown is None:
            st.info(
                f"An earlier run judged {judged} of these {len(records)} rows with this judge, "
                "so they don't have to be judged again.",
                icon=":material/history:",
            )
    restart = False
    with st.container(horizontal=True, vertical_alignment="center"):
        with st.container(width="content"):
            start = run_button(
                label,
                key=f"{slot}:run",
                calls=len(records) if fresh else left,
                pairs=pairs,
            )
        if not fresh:
            restart = st.button(
                "Start over", key=f"{slot}:restart", help=f"Judges all {len(records)} rows again."
            )
    if start or restart:
        forget_results(slot)
        described = partial(
            DatasetRun,
            judge=judge,
            fingerprint=fingerprint,
            checkpoint=checkpoint,
            name=name,
            source=source,
            experiment=experiment,
            store=experiment_store(),
            restored=0 if fresh or restart else judged,
            folder=folder,
        )
        try:
            run = _start(described, records, criteria, instructions, over=fresh or restart)
        except QueueFullError:
            st.error("Too many runs are waiting on this server. Try again in a few minutes.")
            return None
        save_result(slot, inputs, run)
        run.job.wait(_QUICK_SECONDS)
        st.rerun()

    if shown is None:
        if last is not None and not last.seen:
            _elsewhere(last)
        return None
    if not shown.seen:
        shown.seen = True
        if shown.report is not None:
            st.session_state["evaluations"] = int(st.session_state.get("evaluations", 0)) + 1
    _outcome(shown)
    return shown if shown.report is not None and shown.report.outcomes else None


def _start(
    described: Callable[..., DatasetRun],
    records: Sequence[Record],
    criteria: Sequence[Criterion | str],
    instructions: str | None,
    *,
    over: bool,
) -> DatasetRun:
    """Queue a run, or join the one that judges the same rows in the same way already.

    That one may have been started before the page was reloaded, or by somebody else. Two runs
    must never write to one checkpoint.
    """

    def judge_rows(
        rows: list[Record], stop: threading.Event, progress: Callable[[int, int], None]
    ) -> RunReport:
        return DatasetRunner(
            run.judge,
            criteria,
            instructions=instructions,
            checkpoint=run.checkpoint,
            resume=True,
            progress=progress,
            stop_event=stop,
        ).run(rows)

    def record(report: RunReport, job: Job) -> str | None:
        """Keep the run even if its page was closed, unless somebody cancelled it."""
        cancelled = job.stop.is_set() and not report.stop_reason and not report.complete
        if not run.experiment or not report.succeeded or cancelled:
            return None
        return described(job=job).record(run.experiment).id

    queue = _queue()
    with _starting:
        run = described(job=None)
        same = payload_hash(run.fingerprint)
        for job in queue.list():
            if job.active and job.payload_hash == same:
                run.job = job
                return run
        if over:
            run.checkpoint.unlink(missing_ok=True)
        run.job, _ = queue.submit(
            list(records),
            kind_of(records[0]),
            judge_rows,
            payload=run.fingerprint,
            experiment=run.experiment or None,
            run_name=run.name,
            record=record,
        )
    return run


@st.fragment(run_every=1.0)
def _progress(slot: str, run: DatasetRun) -> None:
    """How far a run is. It draws itself again each second, without the rest of the page."""
    job = run.job
    if not job.active:
        st.rerun()  # the whole page: there are results to show
    text = f"{plain(run.name)}: waiting for another run to finish"
    if job.started_at:
        text = f"{plain(run.name)}: {job.done} of {job.total} rows"
        if job.stop.is_set():
            text += ", stopping after the rows in progress"
        elif pause := round(run.judge.pause_remaining()):
            text += f", waiting {pause} s for the provider's rate limit"
        elif left := _time_left(run):
            text += f", {left}"
    st.progress(min(job.done / max(job.total, 1), 1.0), text=text)
    with st.container(horizontal=True, vertical_alignment="center"):
        st.button(
            "Cancel",
            key=f"{slot}:cancel",
            icon=":material/stop_circle:",
            on_click=job.cancel,
            disabled=job.stop.is_set(),
        )
        st.caption(
            "You can use other pages meanwhile. Rows that are judged are kept, even if you cancel.",
            width="content",
        )


def _time_left(run: DatasetRun) -> str:
    """An estimate from the rows so far, once there are enough of them."""
    done = run.job.done - run.restored
    if done < 3 or not run.job.started_at:
        return ""
    started = datetime.fromisoformat(run.job.started_at)
    seconds = (datetime.now(UTC) - started).total_seconds() / done * (run.job.total - run.job.done)
    if seconds < 60:
        return "less than a minute left"
    return f"about {round(seconds / 60)} min left"


def _outcome(run: DatasetRun) -> None:
    """Why a run has fewer results than rows, if it does."""
    job, report = run.job, run.report
    if report is None:
        if job.status == "cancelled":
            st.info("The run was cancelled before it judged anything.")
        else:
            st.error(f"Evaluation failed: {plain(job.error)}")
        return
    show_stop_reason(report.stop_reason)
    if job.status == "cancelled":
        st.info(
            f"Cancelled. {len(report.outcomes)} of {report.total} rows were judged, and only "
            "they count below.",
            icon=":material/stop_circle:",
        )
    elif job.status == "failed" and not report.stop_reason and not job.run_id:
        show_not_recorded(job.error)


def _elsewhere(run: DatasetRun) -> None:
    """A run ended while the visitor was looking at other rows or settings."""
    with st.container(horizontal=True, vertical_alignment="center"):
        st.markdown(f"The run of {plain(run.name)} has ended.", width="content")
        if run.job.run_id:
            _run_link(run.job.run_id)
        else:
            st.caption("Choose the same rows and criteria to see its results.", width="content")


def _run_link(run_id: str) -> None:
    st.page_link(
        RUN_PAGE,
        label="Open the run",
        icon=":material/open_in_new:",
        query_params={"id": run_id},
    )


def record_controls(slot: str, run: DatasetRun, experiment: str) -> None:
    """Where a finished run was recorded, or the button that records it in ``experiment``."""

    def record() -> None:
        info = record_safely(lambda: run.record(experiment))
        run.job.run_id = info.id if info else None

    if run.job.run_id:
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown(
                f":material/check: Recorded in the '{plain(run.experiment)}' experiment.",
                width="content",
            )
            _run_link(run.job.run_id)
    elif run.report is not None and run.report.succeeded:
        st.button(
            "Record this run",
            key=f"{slot}:record",
            on_click=record,
            disabled=not experiment,
            help="Nothing is judged again."
            if experiment
            else "Name the experiment above first. Nothing is judged again.",
        )


def running_note() -> None:
    """A link back to the run in progress, for the sidebar of every page."""
    for slot, page in RUN_PAGES.items():
        run: DatasetRun | None = last_result(slot)
        elsewhere = st.session_state.get("open_page") != Path(page).stem
        if run is not None and run.job.active and elsewhere:
            _running_link(page, run.job)


@st.fragment(run_every=2.0)
def _running_link(page: str, job: Job) -> None:
    rows = f"{job.done} of {job.total} rows"
    if job.active:
        st.page_link(page, label=f"Judging: {rows}", icon=":material/hourglass_top:")
    else:
        st.page_link(page, label=f"Judged {rows}", icon=":material/task_alt:")


def forget_runs() -> None:
    """Stop the runs of a visitor of the public demo and drop what they judged."""
    running = any((run := last_result(slot)) and run.job.active for slot in RUN_PAGES)
    _session_queue.clear()  # this session's only; it cancels what runs
    folder = st.session_state.pop("checkpoints", None)
    if folder is not None and not running:  # else the run deletes it when it has stopped
        folder.cleanup()
