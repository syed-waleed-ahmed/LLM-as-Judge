"""Service information: status, providers and criteria presets."""

from __future__ import annotations

from collections import Counter

from fastapi import APIRouter

from ... import __version__
from ...criteria import CRITERIA_PRESETS, REFERENCE_CRITERIA_PRESETS
from ...exceptions import LLMJudgeError
from ...observe import Activity
from ...providers import registry
from ..schemas import CriteriaOut, ProviderOut, StatusOut
from ..state import State

router = APIRouter(tags=["service"])


@router.get("/system/status", response_model=StatusOut)
def system_status(state: State) -> StatusOut:
    settings = state.settings
    model: str | None = None
    activity: Activity | None = None
    try:
        judge = state.judge()
        model, activity = judge.provider.model, judge.activity()
    except LLMJudgeError:
        pass  # the health check below says why
    return StatusOut(
        version=__version__,
        provider=settings.provider,
        model=model,
        provider_health=state.provider_health(),
        auth_required=bool(state.api_keys),
        limits={
            "rate_limit_per_minute": settings.api_rate_limit_per_minute,
            "max_body_bytes": settings.api_max_body_bytes,
            "max_concurrent_evaluations": settings.api_max_concurrent,
            "max_batch_rows": settings.api_max_batch_rows,
            "max_job_rows": settings.api_max_job_rows,
            "max_queued_jobs": settings.api_max_queued_jobs,
            "max_criteria": settings.max_criteria,
            "max_candidates": settings.max_candidates,
            "max_input_chars": settings.max_input_chars,
        },
        activity=activity,
        jobs=dict(Counter(job.status for job in state.jobs.list())),
    )


@router.get("/providers", response_model=list[ProviderOut])
def providers(state: State) -> list[ProviderOut]:
    out = []
    for name in registry.provider_names():
        info = registry.provider_info(name)
        configured, detail = registry.configuration_status(name, state.settings)
        out.append(
            ProviderOut(
                name=name,
                description=info.description,
                requires_api_key=info.requires_api_key,
                local=info.local,
                cost=info.cost,
                configured=configured,
                detail=detail,
                active=name == state.settings.provider,
            )
        )
    return out


@router.get("/criteria", response_model=CriteriaOut)
def criteria() -> CriteriaOut:
    return CriteriaOut(
        presets=list(CRITERIA_PRESETS.values()),
        reference_presets=list(REFERENCE_CRITERIA_PRESETS.values()),
    )
