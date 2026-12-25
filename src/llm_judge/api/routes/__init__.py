"""The routes below ``/api/v1``, one module per topic."""

from __future__ import annotations

from fastapi import APIRouter

from . import datasets, evaluate, experiments, jobs, service

# Authentication and rate limiting for this prefix run in the middleware.
router = APIRouter(prefix="/api/v1")
router.include_router(service.router)
router.include_router(evaluate.router)
router.include_router(jobs.router)
router.include_router(datasets.router)
router.include_router(experiments.router)

__all__ = ["router"]
