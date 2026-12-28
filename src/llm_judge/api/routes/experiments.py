"""Recorded runs: history, comparison, agreement and reports."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Query, Response
from fastapi.responses import PlainTextResponse

from ...experiments import Experiment, RunComparison, RunInfo, compare_runs, run_report
from ...reliability import JudgeAgreement, judge_agreement
from ..errors import ApiError
from ..schemas import ExperimentDetail, RowsPage, StatisticsOut
from ..state import AppState, State, require_admin
from .common import clamp_page

router = APIRouter()


@router.get("/experiments", response_model=list[Experiment], tags=["experiments"])
def experiments(state: State) -> list[Experiment]:
    return state.store().list_experiments()


@router.get("/experiments/{experiment_name}", response_model=ExperimentDetail, tags=["experiments"])
def get_experiment(
    experiment_name: str, state: State, offset: int = 0, limit: int = 50
) -> ExperimentDetail:
    """One experiment and a page of its runs (newest first)."""
    store = state.store()
    found = store.get_experiment(experiment_name)
    if found is None:
        raise ApiError(404, "not_found", f"No experiment named '{experiment_name}'.")
    offset, limit = clamp_page(offset, limit)
    return ExperimentDetail(
        experiment=found,
        total_runs=store.count_runs(experiment=experiment_name),
        offset=offset,
        limit=limit,
        runs=store.list_runs(experiment=experiment_name, limit=limit, offset=offset),
    )


@router.get("/runs", response_model=RowsPage, tags=["experiments"])
def runs(state: State, experiment: str | None = None, offset: int = 0, limit: int = 50) -> RowsPage:
    offset, limit = clamp_page(offset, limit)
    store = state.store()
    items = store.list_runs(experiment=experiment, limit=limit, offset=offset)
    return RowsPage(
        offset=offset,
        limit=limit,
        total=store.count_runs(experiment=experiment),
        rows=[r.model_dump(mode="json") for r in items],
    )


@router.get("/runs/compare", response_model=RunComparison, tags=["experiments"])
def compare(
    baseline: str,
    candidate: str,
    state: State,
    min_effect: Annotated[float, Query(ge=0, le=1)] = 0.02,
) -> RunComparison:
    return compare_runs(state.store(), baseline, candidate, min_effect=min_effect)


@router.get("/runs/agreement", response_model=JudgeAgreement, tags=["analysis"])
def agreement(run_a: str, run_b: str, state: State) -> JudgeAgreement:
    """Agreement between two runs over the same rows (e.g. two different judges)."""
    return judge_agreement(state.store(), run_a, run_b)


def _require_run(state: AppState, run_id: str) -> RunInfo:
    run = state.store().get_run(run_id)
    if run is None:
        raise ApiError(404, "not_found", f"No run with id '{run_id}'.")
    return run


@router.get("/runs/{run_id}", response_model=RunInfo, tags=["experiments"])
def get_run(run_id: str, state: State) -> RunInfo:
    return _require_run(state, run_id)


@router.get(
    "/runs/{run_id}/report",
    response_class=PlainTextResponse,
    tags=["experiments"],
    responses={200: {"content": {"text/markdown": {}}}},
)
def get_run_report(
    run_id: str,
    state: State,
    baseline: str | None = None,
    min_effect: Annotated[float, Query(ge=0, le=1)] = 0.02,
) -> PlainTextResponse:
    """A shareable Markdown report of a run, optionally compared with a baseline run."""
    run = _require_run(state, run_id)
    text = run_report(state.store(), run.id, baseline_id=baseline, min_effect=min_effect)
    return PlainTextResponse(text, media_type="text/markdown; charset=utf-8")


@router.get("/runs/{run_id}/rows", response_model=RowsPage, tags=["experiments"])
def get_run_rows(run_id: str, state: State, offset: int = 0, limit: int = 50) -> RowsPage:
    run = _require_run(state, run_id)
    offset, limit = clamp_page(offset, limit)
    store = state.store()
    return RowsPage(
        offset=offset,
        limit=limit,
        total=store.count_rows(run.id),
        rows=[
            r.model_dump(mode="json") for r in store.get_rows(run.id, limit=limit, offset=offset)
        ],
    )


@router.delete(
    "/runs/{run_id}", status_code=204, tags=["admin"], dependencies=[Depends(require_admin)]
)
def delete_run(run_id: str, state: State) -> Response:
    run = _require_run(state, run_id)
    state.store().delete_run(run.id)
    return Response(status_code=204)


@router.get("/statistics", response_model=StatisticsOut, tags=["experiments"])
def statistics(state: State) -> StatisticsOut:
    return StatisticsOut(**state.store().statistics())
