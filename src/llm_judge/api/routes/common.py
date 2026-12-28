"""Conversions between the request and response schemas and the library's types."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from pydantic import ValidationError as PydanticValidationError

from ...criteria import resolve_criterion
from ...datasets import DatasetKind, Record, load_rows
from ...jobs import JobRow
from ...models import Criterion, ScoreLevel
from ..errors import ApiError
from ..schemas import CriterionInput, RowResult
from ..state import AppState

_MAX_PAGE = 200
_MAX_OFFSET = 10**12  # far beyond any store, and still a number that every database takes


def to_criteria(items: Sequence[str | CriterionInput] | None) -> list[Criterion | str] | None:
    """The library's criteria for those of a request; None stays None."""
    if items is None:
        return None
    return [item if isinstance(item, str) else _to_criterion(item) for item in items]


def _to_criterion(item: CriterionInput) -> Criterion:
    base = resolve_criterion(item.name, item.description)
    try:
        return Criterion(
            name=item.name,
            description=item.description or base.description,
            scale_min=item.scale_min,
            scale_max=item.scale_max,
            weight=item.weight,
            levels=tuple(ScoreLevel(score=s, description=d) for s, d in item.levels.items()),
        )
    except PydanticValidationError as exc:
        raise ApiError(
            422,
            "invalid_input",
            f"Invalid criterion '{item.name}'.",
            details=json.loads(exc.json()),
        ) from None


def to_records(
    state: AppState, rows: list[dict[str, Any]], kind: DatasetKind | None
) -> list[Record]:
    """Validate the rows of a request, all or nothing."""
    # In-memory rows only: no request value can reach the file readers.
    records, report = load_rows(rows, kind=kind, settings=state.settings)
    if not report.ok:
        raise ApiError(
            422,
            "invalid_dataset",
            f"{report.error_count} row error(s); see details.",
            details=[i.model_dump() for i in report.issues],
        )
    return records


def to_row_result(outcome: JobRow) -> RowResult:
    """The response form of one evaluated row."""
    return RowResult(id=outcome.id, ok=outcome.ok, error=outcome.error, result=outcome.result)


def clamp_page(offset: int, limit: int) -> tuple[int, int]:
    """Bring the paging parameters of a request into their valid range."""
    return min(max(0, offset), _MAX_OFFSET), max(1, min(limit, _MAX_PAGE))
