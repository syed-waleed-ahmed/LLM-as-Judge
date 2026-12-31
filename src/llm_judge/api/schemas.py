"""Request and response schemas for the REST API (all strictly validated)."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    model_validator,
)

from ..agents import AgentTrace
from ..datasets import DatasetKind, DatasetSummary
from ..experiments import Experiment, RunInfo
from ..jobs import JobInfo as JobInfo
from ..jobs import JobStatus as JobStatus
from ..models import Criterion, JudgeResult, PointwiseResult
from ..observe import Activity
from ..parsing import whole_text


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def _whole_text(cls, data: Any) -> Any:
        # A client that cuts a text inside an emoji sends half a surrogate pair.
        return whole_text(data)


class CriterionInput(_Strict):
    """A criterion given inline. Preset names fill in the description automatically."""

    name: str = Field(..., min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=1000)
    scale_min: int = Field(default=1, ge=0)
    scale_max: int = Field(default=10, le=100)
    weight: float = Field(default=1.0, gt=0, le=100)
    levels: dict[int, str] = Field(
        default_factory=dict,
        max_length=11,
        description="What scores mean, by score. A few are enough.",
        examples=[{"1": "Wrong or off topic", "5": "Right but incomplete", "10": "Complete"}],
    )


CriterionName = Annotated[str, StringConstraints(min_length=1, max_length=120)]
CriteriaField = Annotated[list[CriterionName | CriterionInput], Field(max_length=100)]


def _default_criteria() -> CriteriaField:
    return ["Helpfulness"]


InstructionsField = Annotated[
    str | None,
    Field(
        default=None,
        max_length=20_000,
        description=(
            "Optional guidance for the judge, such as how strictly to score or what to "
            "penalise. Longer than the server limit (JUDGE_MAX_INSTRUCTIONS_CHARS) is "
            "truncated with a warning."
        ),
    ),
]


class PairwiseRequest(_Strict):
    task_description: str
    output_a: str
    output_b: str
    criteria: CriteriaField = Field(default_factory=_default_criteria, min_length=1)
    candidate_a_model: str | None = None
    candidate_b_model: str | None = None
    mitigate_position_bias: bool | None = Field(
        default=None, description="Override the server default for this request."
    )
    instructions: InstructionsField = None


class PointwiseRequest(_Strict):
    task_description: str
    output: str
    criteria: CriteriaField = Field(default_factory=_default_criteria, min_length=1)
    candidate_model: str | None = None
    instructions: InstructionsField = None


class ReferenceRequest(_Strict):
    task_description: str
    output: str
    reference: str
    criteria: CriteriaField | None = Field(
        default=None, description="Defaults to Correctness and Completeness."
    )
    candidate_model: str | None = None
    instructions: InstructionsField = None


class RankRequest(_Strict):
    task_description: str
    candidates: dict[str, str] = Field(..., min_length=2)
    criteria: CriteriaField = Field(default_factory=_default_criteria, min_length=1)
    strategy: Literal["round_robin", "pointwise"] = "round_robin"
    candidate_models: dict[str, str] | None = None
    mitigate_position_bias: bool | None = None
    instructions: InstructionsField = None


class RagRequest(_Strict):
    question: str
    contexts: list[str] = Field(..., min_length=1, max_length=20, description="In rank order.")
    answer: str
    reference: str | None = Field(default=None, description="Enables context recall.")


class AgentRequest(_Strict):
    trace: AgentTrace
    criteria: CriteriaField | None = Field(default=None, description="Defaults to the agent set.")
    candidate_model: str | None = None


class ConsistencyRequest(_Strict):
    """Give output_a and output_b (pairwise) or output (pointwise)."""

    task_description: str
    output_a: str | None = None
    output_b: str | None = None
    output: str | None = None
    criteria: CriteriaField = Field(default_factory=_default_criteria, min_length=1)
    samples: int = Field(default=5, ge=2, le=10, description="Capped to protect provider quotas.")


class BatchRequest(_Strict):
    rows: list[dict[str, Any]] = Field(..., min_length=1)
    kind: DatasetKind | None = Field(default=None, description="Inferred from the columns.")
    criteria: CriteriaField | None = None
    mitigate_position_bias: bool | None = None
    instructions: InstructionsField = None


def _a_name_or_none(value: str | None) -> str | None:
    # The store refuses such a name, but only when the rows are judged and the run is recorded.
    if value and not value.strip():
        raise ValueError("An experiment name can't be blank. Leave it out to record no run.")
    return value


#: A name is kept for good and comes back in every list of runs, so it is short.
_Name = Annotated[str, StringConstraints(max_length=200)]

ExperimentField = Annotated[
    _Name | None,
    AfterValidator(_a_name_or_none),
    Field(default=None, description="Record the run in this experiment."),
]
RunNameField = Annotated[
    _Name | None, Field(default=None, description="A name for the recorded run.")
]


class JobRequest(BatchRequest):
    experiment: ExperimentField = None
    run_name: RunNameField = None


class BenchmarkJobRequest(_Strict):
    criteria: CriteriaField | None = Field(default=None, description="Defaults to the sample's.")
    mitigate_position_bias: bool | None = None
    instructions: InstructionsField = None
    experiment: ExperimentField = None
    run_name: RunNameField = None


class ValidateRequest(_Strict):
    """Provide either ``rows`` (JSON objects) or ``content`` plus its ``format``."""

    rows: list[dict[str, Any]] | None = None
    content: str | None = None
    format: Literal["csv", "jsonl", "json", "yaml"] | None = None
    kind: DatasetKind | None = None


class RowResult(BaseModel):
    id: str
    ok: bool
    error: str | None = None
    result: JudgeResult | PointwiseResult | None = None


class BatchResponse(BaseModel):
    kind: DatasetKind
    summary: DatasetSummary
    rows: list[RowResult]
    #: Why the batch stopped before the last row (a spent call budget or provider quota).
    stop_reason: str | None = None


class RowsPage(BaseModel):
    offset: int
    limit: int
    total: int
    rows: list[Any]


class ProviderOut(BaseModel):
    name: str
    description: str
    requires_api_key: bool
    local: bool
    cost: str
    configured: bool
    detail: str
    active: bool


class CriteriaOut(BaseModel):
    presets: list[Criterion]
    reference_presets: list[Criterion]


class SampleOut(BaseModel):
    name: str
    kind: DatasetKind
    description: str
    criteria: list[str]


class ProviderHealthOut(BaseModel):
    ok: bool
    detail: str


class StatusOut(BaseModel):
    version: str
    provider: str
    model: str | None
    provider_health: ProviderHealthOut
    auth_required: bool
    limits: dict[str, int]
    #: Since the server started. None when no judge can be built.
    activity: Activity | None = None
    #: How many of the jobs that the server remembers are queued, running, completed and so on.
    jobs: dict[JobStatus, int] = Field(default_factory=dict)


class ExperimentDetail(BaseModel):
    """An experiment with a page of its runs, newest first."""

    experiment: Experiment
    total_runs: int
    offset: int
    limit: int
    runs: list[RunInfo]


class StatisticsOut(BaseModel):
    experiments: int
    runs: int
    rows_evaluated: int
    runs_by_kind: dict[str, int]
    runs_by_status: dict[str, int]


class ErrorBody(BaseModel):
    code: str
    message: str
    request_id: str | None = None
    details: Any = None


class ErrorResponse(BaseModel):
    error: ErrorBody
