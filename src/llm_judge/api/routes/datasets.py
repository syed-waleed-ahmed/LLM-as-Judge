"""Dataset validation and the bundled sample benchmarks."""

from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi import APIRouter, Response

from ...datasets import SAMPLE_DATASETS, DatasetReport, load_dataset, load_rows, load_sample
from ...jobs import JobInfo
from ..errors import ApiError
from ..schemas import BenchmarkJobRequest, SampleOut, ValidateRequest
from ..state import State
from .jobs import IdempotencyKey, submit_job

router = APIRouter(tags=["datasets"])

# File suffixes for /datasets/validate uploads, keyed by the request's "format".
_UPLOAD_SUFFIXES = {"csv": ".csv", "jsonl": ".jsonl", "json": ".json", "yaml": ".yaml"}


@router.post("/datasets/validate", response_model=DatasetReport)
def validate(body: ValidateRequest, state: State) -> DatasetReport:
    if (body.rows is None) == (body.content is None):
        raise ApiError(422, "invalid_request", "Provide exactly one of 'rows' or 'content'.")
    if body.rows is not None:
        return load_rows(body.rows, kind=body.kind, settings=state.settings)[1]
    if not body.format:
        raise ApiError(422, "invalid_request", "'format' is required with 'content'.")
    # The schema only allows these formats; the file name still comes from this
    # fixed table, so no client-supplied text ever reaches a filesystem path.
    suffix = _UPLOAD_SUFFIXES.get(body.format)
    if suffix is None:  # pragma: no cover - rejected by the schema first
        raise ApiError(422, "invalid_request", "Unsupported 'format'.")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"upload{suffix}"
        path.write_text(body.content or "", encoding="utf-8")
        report = load_dataset(path, kind=body.kind, settings=state.settings)[1]
    report.source = f"<upload.{body.format}>"
    return report


@router.get("/benchmarks", response_model=list[SampleOut])
def benchmarks() -> list[SampleOut]:
    return [
        SampleOut(name=s.name, kind=s.kind, description=s.description, criteria=list(s.criteria))
        for s in SAMPLE_DATASETS.values()
    ]


@router.post("/benchmarks/{name}/jobs", response_model=JobInfo, status_code=202)
def run_benchmark(
    name: str,
    body: BenchmarkJobRequest,
    state: State,
    response: Response,
    idempotency_key: IdempotencyKey = None,
) -> JobInfo:
    sample = SAMPLE_DATASETS.get(name)
    if sample is None:
        raise ApiError(404, "not_found", f"No benchmark named '{name}'.")
    return submit_job(
        state,
        response,
        load_sample(name, settings=state.settings),
        body,
        criteria=body.criteria or sample.criteria,
        source=f"sample:{name}",
        payload={"benchmark": name, **body.model_dump(mode="json")},
        idempotency_key=idempotency_key,
    )
