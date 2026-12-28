"""Background dataset jobs."""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Header, Request, Response

from ...datasets import DatasetRunner, Record, RunReport, kind_of
from ...experiments import record_dataset_run
from ...jobs import IdempotencyConflictError, Job, JobInfo, QueueFullError
from ..errors import ApiError
from ..schemas import BenchmarkJobRequest, CriterionInput, JobRequest, RowsPage
from ..state import AppState, State, require_admin
from .common import clamp_page, to_criteria, to_records, to_row_result

router = APIRouter()


def _client_key(
    request: Request, key: Annotated[str | None, Header(alias="Idempotency-Key")] = None
) -> str | None:
    """The caller's Idempotency-Key, kept apart from the same key sent by another client."""
    return f"{request.state.client} {key}" if key else None


#: Route parameter: a key that makes repeating a job request safe.
IdempotencyKey = Annotated[str | None, Depends(_client_key)]


def submit_job(
    state: AppState,
    response: Response,
    records: list[Record],
    request: JobRequest | BenchmarkJobRequest,
    *,
    criteria: Sequence[str | CriterionInput] | None,
    source: str,
    payload: dict[str, Any],
    idempotency_key: str | None,
) -> JobInfo:
    """Queue ``records`` as a job and set the response status: 202, or 200 for a replay."""
    settings = state.settings
    if len(records) > settings.api_max_job_rows:
        raise ApiError(413, "too_many_rows", f"At most {settings.api_max_job_rows} rows per job.")
    judge = state.judge(request.mitigate_position_bias)
    resolved = to_criteria(criteria)

    def run(
        rows: list[Record], stop: threading.Event, progress: Callable[[int, int], None]
    ) -> RunReport:
        return DatasetRunner(
            judge,
            resolved,
            max_workers=min(settings.batch_max_workers, settings.api_max_concurrent),
            stop_event=stop,
            progress=progress,
            instructions=request.instructions,
        ).run(rows)

    def record(report: RunReport, job: Job) -> str | None:
        if not job.experiment:
            return None
        recorded = record_dataset_run(
            state.store(),
            report,
            judge,
            experiment=job.experiment,
            name=job.run_name,
            dataset_source=source,
        )
        return recorded.id

    try:
        job, created = state.jobs.submit(
            records,
            kind_of(records[0]),
            run,
            payload=payload,
            idempotency_key=idempotency_key,
            experiment=request.experiment,
            run_name=request.run_name,
            record=record,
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
    return submit_job(
        state,
        response,
        to_records(state, body.rows, body.kind),
        body,
        criteria=body.criteria,
        source="api:jobs",
        payload=body.model_dump(mode="json"),
        idempotency_key=idempotency_key,
    )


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
    outcomes = job.report.outcomes if job.report else []
    rows = [to_row_result(o).model_dump(mode="json") for o in outcomes[offset : offset + limit]]
    return RowsPage(offset=offset, limit=limit, total=len(outcomes), rows=rows)


@router.delete("/jobs/{job_id}", response_model=JobInfo, tags=["jobs"])
def cancel_job(job_id: str, state: State) -> JobInfo:
    job = _require_job(state, job_id)
    state.jobs.cancel(job.id)
    return job.info()
