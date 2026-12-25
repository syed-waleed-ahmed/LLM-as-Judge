"""Synchronous evaluations: single inputs, small batches and the consistency check."""

from __future__ import annotations

from fastapi import APIRouter

from ...agents import AgentResult
from ...datasets import DatasetRunner, summarize
from ...models import JudgeResult, PointwiseResult, RankingResult
from ...rag import RagResult
from ...reliability import ConsistencyReport, measure_consistency
from ..errors import ApiError
from ..schemas import (
    AgentRequest,
    BatchRequest,
    BatchResponse,
    ConsistencyRequest,
    PairwiseRequest,
    PointwiseRequest,
    RagRequest,
    RankRequest,
    ReferenceRequest,
)
from ..state import State
from .common import to_criteria, to_records, to_row_result

router = APIRouter()


@router.post("/evaluate/pairwise", response_model=JudgeResult, tags=["evaluate"])
def evaluate_pairwise(body: PairwiseRequest, state: State) -> JudgeResult:
    with state.evaluation_slot():
        return state.judge(body.mitigate_position_bias).evaluate(
            body.task_description,
            body.output_a,
            body.output_b,
            to_criteria(body.criteria) or ["Helpfulness"],
            candidate_a_model=body.candidate_a_model,
            candidate_b_model=body.candidate_b_model,
            instructions=body.instructions,
        )


@router.post("/evaluate/pointwise", response_model=PointwiseResult, tags=["evaluate"])
def evaluate_pointwise(body: PointwiseRequest, state: State) -> PointwiseResult:
    with state.evaluation_slot():
        return state.judge().evaluate_pointwise(
            body.task_description,
            body.output,
            to_criteria(body.criteria) or ["Helpfulness"],
            candidate_model=body.candidate_model,
            instructions=body.instructions,
        )


@router.post("/evaluate/reference", response_model=PointwiseResult, tags=["evaluate"])
def evaluate_reference(body: ReferenceRequest, state: State) -> PointwiseResult:
    with state.evaluation_slot():
        return state.judge().evaluate_reference(
            body.task_description,
            body.output,
            body.reference,
            to_criteria(body.criteria),
            candidate_model=body.candidate_model,
            instructions=body.instructions,
        )


@router.post("/evaluate/rank", response_model=RankingResult, tags=["evaluate"])
def evaluate_rank(body: RankRequest, state: State) -> RankingResult:
    with state.evaluation_slot():
        return state.judge(body.mitigate_position_bias).rank(
            body.task_description,
            body.candidates,
            to_criteria(body.criteria) or ["Helpfulness"],
            strategy=body.strategy,
            candidate_models=body.candidate_models,
            instructions=body.instructions,
        )


@router.post("/evaluate/rag", response_model=RagResult, tags=["evaluate"])
def evaluate_rag(body: RagRequest, state: State) -> RagResult:
    with state.evaluation_slot():
        return state.judge().evaluate_rag(
            body.question, body.contexts, body.answer, reference=body.reference
        )


@router.post("/evaluate/agent", response_model=AgentResult, tags=["evaluate"])
def evaluate_agent(body: AgentRequest, state: State) -> AgentResult:
    with state.evaluation_slot():
        return state.judge().evaluate_agent(
            body.trace, to_criteria(body.criteria), candidate_model=body.candidate_model
        )


@router.post("/analysis/consistency", response_model=ConsistencyReport, tags=["analysis"])
def consistency(body: ConsistencyRequest, state: State) -> ConsistencyReport:
    with state.evaluation_slot():
        return measure_consistency(
            state.judge(),
            body.task_description,
            output_a=body.output_a,
            output_b=body.output_b,
            output=body.output,
            criteria=to_criteria(body.criteria) or ["Helpfulness"],
            samples=body.samples,
            max_workers=min(state.settings.batch_max_workers, 2),
        )


@router.post("/evaluate/batch", response_model=BatchResponse, tags=["evaluate"])
def evaluate_batch(body: BatchRequest, state: State) -> BatchResponse:
    settings = state.settings
    if len(body.rows) > settings.api_max_batch_rows:
        raise ApiError(
            413,
            "too_many_rows",
            f"At most {settings.api_max_batch_rows} rows per synchronous batch; "
            "use /api/v1/jobs for larger datasets.",
        )
    records = to_records(state, body.rows, body.kind)
    with state.evaluation_slot():
        runner = DatasetRunner(
            state.judge(body.mitigate_position_bias),
            to_criteria(body.criteria),
            max_workers=min(settings.batch_max_workers, settings.api_max_concurrent),
            instructions=body.instructions,
        )
        report = runner.run(records)
    return BatchResponse(
        kind=report.kind,
        summary=summarize(report),
        rows=[to_row_result(o) for o in report.outcomes],
        stop_reason=report.stop_reason,
    )
