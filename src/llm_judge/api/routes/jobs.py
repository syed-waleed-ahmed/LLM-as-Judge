"""Background dataset jobs."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Sequence
from functools import partial
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Header, Request, Response

from ...datasets import (
    SAMPLE_DATASETS,
    DatasetError,
    DatasetRunner,
    Record,
    RunReport,
    kind_of,
    load_sample,
)
from ...experiments import StoreUnavailableError, record_dataset_run
from ...job_files import JobFolder
from ...jobs import (
    IdempotencyConflictError,
    Job,
    JobInfo,
    JobWork,
    QueueFullError,
    new_job_id,
)
from ..errors import ApiError, store_unavailable
from ..schemas import BenchmarkJobRequest, CriterionInput, JobRequest, RowsPage
from ..state import AppState, State, require_admin
from .common import clamp_page, to_criteria, to_records, to_row_result

router = APIRouter()
logger = logging.getLogger(__name__)


def _client_key(
    request: Request, key: Annotated[str | None, Header(alias="Idempotency-Key")] = None
) -> str | None:
    """The caller's Idempotency-Key, kept apart from the same key sent by another client."""
    return f"{request.state.client} {key}" if key else None


#: Route parameter: a key that makes repeating a job request safe.
IdempotencyKey = Annotated[str | None, Depends(_client_key)]


def _work(state: AppState, job_id: str, payload: dict[str, Any]) -> JobWork:
    """What a job has to do, from its request. A job goes on after a restart the same way."""
    settings = state.settings
    request: JobRequest | BenchmarkJobRequest
    criteria: Sequence[str | CriterionInput] | None
    if name := payload.get("benchmark"):
        fields = {key: value for key, value in payload.items() if key != "benchmark"}
        request, sample = BenchmarkJobRequest.model_validate(fields), SAMPLE_DATASETS[name]
        records = load_sample(name, settings=settings)
        criteria, source = request.criteria or sample.criteria, f"sample:{name}"
    else:
        request = JobRequest.model_validate(payload)
        records = to_records(state, request.rows, request.kind)
        criteria, source = request.criteria, "api:jobs"
    if len(records) > settings.api_max_job_rows:
        raise ApiError(413, "too_many_rows", f"At most {settings.api_max_job_rows} rows per job.")
    judge = state.judge(request.mitigate_position_bias)
    resolved = to_criteria(criteria)
    checkpoint = state.jobs.checkpoint(job_id)
    continued = checkpoint is not None and checkpoint.exists()

    def run(
        rows: list[Record], stop: threading.Event, progress: Callable[[int, int], None]
    ) -> RunReport:
        runner = DatasetRunner(
            judge,
            resolved,
            max_workers=min(settings.batch_max_workers, settings.api_max_concurrent),
            checkpoint=checkpoint,
            resume=True,
            stop_event=stop,
            progress=progress,
            instructions=request.instructions,
        )
        try:
            return runner.run(rows)
        except DatasetError as exc:
            if not continued:
                raise
            logger.warning("Job %s can't be continued: %s", job_id, exc)
            raise DatasetError(
                "The server was restarted with another judge or other settings, so the remaining "
                "rows can't be judged like the first ones. Submit the job again."
            ) from None

    def record(report: RunReport, job: Job) -> str | None:
        if not job.experiment:
            return None
        try:
            recorded = record_dataset_run(
                state.store(),
                report,
                judge,
                experiment=job.experiment,
                name=job.run_name,
                dataset_source=source,
            )
        except StoreUnavailableError as exc:  # it becomes the error of the job
            raise store_unavailable(exc) from None
        return recorded.id

    return JobWork(records, run, record)


def resume_jobs(state: AppState) -> None:
    """Continue the jobs of an earlier server, if ``JUDGE_API_JOBS_DIR`` kept them."""
    if state.settings.api_jobs_dir:
        state.jobs.folder = JobFolder(state.settings.api_jobs_dir)
        state.jobs.restore(partial(_work, state))


def submit_job(
    state: AppState, response: Response, payload: dict[str, Any], idempotency_key: str | None
) -> JobInfo:
    """Queue the job of a request and set the response status: 202, or 200 for a replay."""
    job_id = new_job_id()
    work = _work(state, job_id, payload)
    try:
        job, created = state.jobs.submit(
            work.records,
            kind_of(work.records[0]),
            work.run,
            payload=payload,
            idempotency_key=idempotency_key,
            experiment=payload["experiment"],
            run_name=payload["run_name"],
            record=work.record,
            job_id=job_id,
        )
    except QueueFullError:
        raise ApiError(
            429,
            "queue_full",
            "The job queue is full; retry later.",
            headers={"Retry-After": "30"},
        ) from None
    except IdempotencyConflictError:
        raise ApiError(
            409,
            "idempotency_conflict",
            "This Idempotency-Key was already used with a different payload.",
        ) from None
    response.status_code = 202 if created else 200
    return job.info()


@router.post("/jobs", response_model=JobInfo, status_code=202, tags=["jobs"])
def create_job(
    body: JobRequest, state: State, response: Response, idempotency_key: IdempotencyKey = None
) -> JobInfo:
    """Queue a dataset evaluation. Poll ``GET /jobs/{id}`` for progress and results."""
    try:
        payload = body.model_dump(mode="json")
    except ValueError:  # a cell nested deeper than a request can be written out again
        raise ApiError(
            422, "invalid_request", "A row of the request is nested too deeply."
        ) from None
    return submit_job(state, response, payload, idempotency_key)


@router.get(
    "/jobs", response_model=list[JobInfo], tags=["jobs"], dependencies=[Depends(require_admin)]
)
def list_jobs(state: State) -> list[JobInfo]:
    return [job.info() for job in state.jobs.list()]


def _require_job(state: AppState, job_id: str) -> Job:
    job = state.jobs.get(job_id)
    if job is None:
        raise ApiError(404, "not_found", f"No job with id '{job_id}'.")
    return job


@router.get("/jobs/{job_id}", response_model=JobInfo, tags=["jobs"])
def get_job(job_id: str, state: State) -> JobInfo:
    return _require_job(state, job_id).info()


@router.get("/jobs/{job_id}/rows", response_model=RowsPage, tags=["jobs"])
def get_job_rows(job_id: str, state: State, offset: int = 0, limit: int = 50) -> RowsPage:
    job = _require_job(state, job_id)
    offset, limit = clamp_page(offset, limit)
    try:
        judged = job.rows()
    except (DatasetError, OSError) as exc:
        # The rows of a job from before a restart are read from the server's folder. The reason
        # names a file there, and no request caused it.
        logger.error("The rows of job %s can't be read: %s", job_id, exc)
        raise ApiError(
            500,
            "job_rows_unreadable",
            "The rows of this job can't be read. The server's log says why.",
        ) from None
    rows = [to_row_result(row).model_dump(mode="json") for row in judged[offset : offset + limit]]
    return RowsPage(offset=offset, limit=limit, total=len(judged), rows=rows)


@router.delete("/jobs/{job_id}", response_model=JobInfo, tags=["jobs"])
def cancel_job(job_id: str, state: State) -> JobInfo:
    job = _require_job(state, job_id)
    state.jobs.cancel(job.id)
    return job.info()
