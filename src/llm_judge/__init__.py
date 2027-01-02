"""Evaluate LLM outputs with an LLM judge.

Quick start::

    from llm_judge import Judge

    judge = Judge()
    result = judge.evaluate(
        task_description="Write a friendly tweet announcing our AI tool.",
        output_a="...",
        output_b="...",
        criteria=["Creativity", "Brand Tone Adherence"],
    )
    print(result.overall_winner, result.model_dump())
"""

from __future__ import annotations

# Single source of truth for the package version (read by setuptools). It comes before the
# imports because modules of the package import it.
__version__ = "2.10.2"

from .agents import AgentResult, AgentStep, AgentTrace, ToolSpec
from .config import Settings, get_settings
from .criteria import (
    AGENT_CRITERIA_PRESETS,
    CRITERIA_PRESETS,
    REFERENCE_CRITERIA_PRESETS,
    resolve_criterion,
)
from .exceptions import (
    ConfigurationError,
    LLMJudgeError,
    ProviderError,
    ReplyCutOffError,
    ResponseParsingError,
    ValidationError,
)
from .judge import Judge
from .models import (
    RESULT_SCHEMA_VERSION,
    Criterion,
    CriterionScore,
    EvaluationWarning,
    JudgeResult,
    PairwiseMatch,
    PointwiseResult,
    PointwiseScore,
    RankedCandidate,
    RankingResult,
    ReferenceMetrics,
    ScoreLevel,
    Usage,
    Winner,
)
from .prompts import PROMPT_VERSION
from .rag import RagResult
from .reliability import ConsistencyReport, JudgeAgreement

__all__ = [
    "Judge",
    "Criterion",
    "CriterionScore",
    "JudgeResult",
    "Winner",
    "EvaluationWarning",
    "PointwiseResult",
    "PointwiseScore",
    "ReferenceMetrics",
    "ScoreLevel",
    "RankingResult",
    "Usage",
    "RankedCandidate",
    "PairwiseMatch",
    "REFERENCE_CRITERIA_PRESETS",
    "AGENT_CRITERIA_PRESETS",
    "RagResult",
    "AgentResult",
    "AgentStep",
    "AgentTrace",
    "ToolSpec",
    "ConsistencyReport",
    "JudgeAgreement",
    "RESULT_SCHEMA_VERSION",
    "PROMPT_VERSION",
    "Settings",
    "get_settings",
    "CRITERIA_PRESETS",
    "resolve_criterion",
    "LLMJudgeError",
    "ConfigurationError",
    "ProviderError",
    "ReplyCutOffError",
    "ResponseParsingError",
    "ValidationError",
    "__version__",
]
