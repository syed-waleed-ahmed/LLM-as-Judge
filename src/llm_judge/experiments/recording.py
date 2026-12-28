"""Record a finished dataset run, with what is needed to understand and repeat it."""

from __future__ import annotations

import platform
import sys
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from .. import __version__
from ..config import Settings
from ..datasets import DatasetReport, RunReport, dataset_fingerprint
from ..models import RESULT_SCHEMA_VERSION, Criterion
from ..prompts import PROMPT_VERSION
from ..providers.base import provider_name
from .store import ExperimentStore, RunInfo

if TYPE_CHECKING:
    from ..judge import Judge


def reproducibility_config(
    settings: Settings,
    criteria: Sequence[Criterion | str | dict[str, Any]] | None,
    instructions: str | None = None,
) -> dict[str, Any]:
    """Everything needed to understand (and repeat) how a run was judged."""
    criteria_info: list[dict[str, Any]] = []
    for c in criteria or []:
        if isinstance(c, Criterion):
            criteria_info.append(c.model_dump())
        elif isinstance(c, dict):
            criteria_info.append(dict(c))
        else:
            criteria_info.append({"name": c})
    config: dict[str, Any] = {
        "llm_judge_version": __version__,
        "result_schema_version": RESULT_SCHEMA_VERSION,
        "prompt_version": PROMPT_VERSION,
        "python": platform.python_version(),
        "platform": sys.platform,
        "criteria": criteria_info,
        "instructions": instructions,
        "settings": settings.model_dump(
            include={
                "provider",
                "temperature",
                "mitigate_position_bias",
                "parallel_bias_runs",
                "tie_margin",
                "max_parse_retries",
                "max_retries",
                "max_input_chars",
                "strict_json",
                "seed",
                "reasoning_effort",
            }
        ),
    }
    if settings.prices:  # what the run's cost was worked out from
        config["prices"] = settings.prices
    return config


def record_dataset_run(
    store: ExperimentStore,
    report: RunReport,
    judge: Judge,
    *,
    experiment: str | None = None,
    name: str | None = None,
    dataset_report: DatasetReport | None = None,
    dataset_source: str | None = None,
    notes: str = "",
) -> RunInfo:
    """Store a dataset run with the judge's identity and reproducibility metadata."""
    records = [o.record for o in report.outcomes]
    config: dict[str, Any] = reproducibility_config(
        judge.settings,
        report.criteria_details or [{"name": c} for c in report.criteria],
        report.instructions,
    )
    return store.record_run(
        report,
        judge_provider=provider_name(judge.provider),
        judge_model=judge.provider.model,
        config=config,
        experiment=experiment,
        name=name,
        dataset_source=dataset_source or (dataset_report.source if dataset_report else ""),
        dataset_fingerprint=(
            dataset_report.fingerprint if dataset_report else dataset_fingerprint(records)
        ),
        notes=notes,
        store_inputs=judge.settings.store_inputs,
    )
