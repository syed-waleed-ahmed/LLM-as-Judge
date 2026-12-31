"""Dataset loading with a full validation report.

:func:`load_dataset` never stops at the first problem. It reads every row and
reports missing fields, duplicate ids, duplicate content, unknown columns and
oversized fields, and it returns the valid records alongside the report.
Callers decide whether to proceed (``report.ok``) or to skip invalid rows.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field
from pydantic import ValidationError as PydanticValidationError

from ..config import Settings, get_settings
from .io import DatasetError, detect_format, iter_rows
from .records import (
    KINDS,
    OPTIONAL_FIELDS,
    RECORD_TYPES,
    REQUIRED_FIELDS,
    DatasetKind,
    PairwiseRecord,
    PointwiseRecord,
    Record,
    ReferenceRecord,
    canonical_columns,
    dataset_fingerprint,
    infer_kind,
    kind_of,
    read_human_score,
    record_fingerprint,
)

_MAX_ISSUES = 100
_PREVIEW_CHARS = 200


class RowIssue(BaseModel):
    """One problem found in one row (``row`` is 1-based)."""

    row: int
    id: str | None = None
    field: str | None = None
    severity: Literal["error", "warning"]
    message: str


class DatasetReport(BaseModel):
    """Everything :func:`load_dataset` learned about a dataset."""

    source: str
    format: str
    kind: DatasetKind | None
    rows: int
    valid_rows: int
    columns: list[str] = Field(default_factory=list)
    aliases: dict[str, str] = Field(default_factory=dict)
    unknown_columns: list[str] = Field(default_factory=list)
    duplicate_ids: list[str] = Field(default_factory=list)
    duplicate_content: list[list[str]] = Field(default_factory=list)
    issues: list[RowIssue] = Field(default_factory=list)
    issues_truncated: int = 0
    error_count: int = 0
    warning_count: int = 0
    #: Content-derived version id of the valid records (None if there are none).
    fingerprint: str | None = None
    preview: list[dict[str, Any]] = Field(default_factory=list)

    @property
    def ok(self) -> bool:
        """True when every row is valid and the kind is known."""
        return self.kind is not None and self.valid_rows == self.rows and self.rows > 0


class _NonScalarError(ValueError):
    pass


def _is_missing(value: object) -> bool:
    """None, or the NaN that pandas has in place of an empty cell."""
    return value is None or (isinstance(value, float) and math.isnan(value))


def _stringify(value: object) -> str | None:
    """Text for a field value; nested lists or objects are rejected, not stringified."""
    if _is_missing(value):
        return None
    if isinstance(value, (dict, list, tuple, set)):
        raise _NonScalarError(type(value).__name__)
    text = value if isinstance(value, str) else str(value)
    return text if text.strip() else None


def _preview(record: Record) -> dict[str, Any]:
    return {
        k: (v[:_PREVIEW_CHARS] + "..." if isinstance(v, str) and len(v) > _PREVIEW_CHARS else v)
        for k, v in record.model_dump(exclude_none=True).items()
    }


def load_dataset(
    source: str | Path | Sequence[Mapping[str, Any] | Record],
    *,
    kind: DatasetKind | None = None,
    settings: Settings | None = None,
    preview_rows: int = 5,
    human_scale: tuple[float, float] | None = None,
) -> tuple[list[Record], DatasetReport]:
    """Load and validate a dataset from a file path or in-memory rows.

    ``source`` may be a path (CSV, JSON, JSONL, YAML), a list of dicts, or a
    list of record objects. ``kind`` is inferred from the columns if omitted.
    Rows without an ``id`` get their 0-based row index. Raises
    :class:`DatasetError` only when the source as a whole can't be read.

    ``human_scale`` holds the lowest and highest score that people could give in the
    ``human_score`` column, such as ``(1, 5)``. A score that doesn't fit it is an error. Without
    it, scores have to lie between 0 and 1. If one doesn't, the whole column is left out with a
    warning, because a 1 may then be the lowest score as well as the highest.
    """
    if not isinstance(source, (str, Path)):
        return load_rows(
            source, kind=kind, settings=settings, preview_rows=preview_rows, human_scale=human_scale
        )
    settings = settings or get_settings()
    _check_kind(kind)
    path = Path(source)
    fmt = detect_format(path).lstrip(".")
    raw = iter_rows(path, max_bytes=settings.max_dataset_bytes, max_rows=settings.max_dataset_rows)
    return _validate(raw, fmt, str(path), kind, settings, preview_rows, human_scale)


def load_rows(
    rows: Sequence[Mapping[str, Any] | Record],
    *,
    kind: DatasetKind | None = None,
    settings: Settings | None = None,
    preview_rows: int = 5,
    human_scale: tuple[float, float] | None = None,
) -> tuple[list[Record], DatasetReport]:
    """Load and validate in-memory rows (dicts or record objects); never reads a file.

    Same result as :func:`load_dataset` for in-memory rows. Use it for untrusted
    input, such as REST API request bodies: no value passed here can reach the
    file readers.
    """
    if isinstance(rows, (str, bytes)):
        raise DatasetError("Expected a list of rows, not a string.")
    settings = settings or get_settings()
    _check_kind(kind)
    if len(rows) > settings.max_dataset_rows:
        raise DatasetError(f"More than {settings.max_dataset_rows:,} rows supplied.")
    raw = [
        r.model_dump(exclude_none=True)
        if isinstance(r, (PairwiseRecord, PointwiseRecord, ReferenceRecord))
        else r
        for r in rows
    ]
    return _validate(raw, "python", "<in-memory>", kind, settings, preview_rows, human_scale)


def _check_kind(kind: DatasetKind | None) -> None:
    if kind is not None and kind not in KINDS:
        raise DatasetError(f"Unknown dataset kind '{kind}'. Use one of: {', '.join(KINDS)}.")


def _validate(
    raw: Iterable[Mapping[str, Any]],
    fmt: str,
    label: str,
    kind: DatasetKind | None,
    settings: Settings,
    preview_rows: int,
    human_scale: tuple[float, float] | None,
) -> tuple[list[Record], DatasetReport]:
    """Validate parsed rows and build the report (shared by files and in-memory rows)."""
    if human_scale is not None and not human_scale[0] < human_scale[1]:
        raise DatasetError("The human scale goes from its lowest score to its highest.")
    rows = [{str(k): v for k, v in r.items()} for r in raw]
    columns = list(dict.fromkeys(column for row in rows for column in row))
    mapping = canonical_columns(columns)
    kind = kind or infer_kind(mapping.values())
    report = DatasetReport(
        source=label,
        format=fmt,
        kind=kind,
        rows=len(rows),
        valid_rows=0,
        columns=columns,
        aliases={k: v for k, v in mapping.items() if k != v},
    )
    if kind is None:
        message = (
            "Can't infer the dataset kind: expected output_a/output_b (pairwise), "
            "output (pointwise), or output + reference (reference) columns."
            if columns
            else "The dataset has no rows."
        )
        _finish(report, [RowIssue(row=0, severity="error", message=message)], [])
        return [], report

    fields = {*REQUIRED_FIELDS[kind], *OPTIONAL_FIELDS[kind]}
    known = {column: name for column, name in mapping.items() if name in fields}
    report.unknown_columns = [c for c in columns if c not in known]

    issues: list[RowIssue] = []
    numbered: list[tuple[int, Record]] = []
    unscaled: list[str] = []  # human scores left out, for want of a scale
    for number, row in enumerate(rows, start=1):
        values = {known[c]: v for c, v in row.items() if c in known}
        given = values.pop("human_score", None)
        if not _is_missing(given) and str(given).strip():
            try:
                values["human_score"] = read_human_score(given, human_scale or (0.0, 1.0))
            except ValueError as exc:
                if human_scale is None:
                    unscaled.append(str(given))
                else:
                    issues.append(
                        RowIssue(
                            row=number, field="human_score", severity="error", message=str(exc)
                        )
                    )
                    continue
        record, found = _read_row(number, values, kind, settings.max_input_chars)
        issues += found
        if record is not None:
            numbered.append((number, record))

    if unscaled:
        # The scores between 0 and 1 go too: a 1 is the best score on this scale, but may be
        # the worst on the one that people used.
        numbered = [(n, r.model_copy(update={"human_score": None})) for n, r in numbered]
        message = (
            f"The human_score column is left out: {len(unscaled)} value(s), such as "
            f"'{unscaled[0][:40]}', are not a score between 0 and 1, pass or fail. If people "
            "graded on another scale, name its lowest and highest score."
        )
        issues.append(RowIssue(row=0, field="human_score", severity="warning", message=message))

    report.duplicate_ids, found = _duplicate_ids(numbered)
    issues += found
    repeated = set(report.duplicate_ids)
    records = [record for _, record in numbered if record.id not in repeated]
    report.duplicate_content, found = _duplicate_content(records)
    issues += found

    report.valid_rows = len(records)
    report.preview = [_preview(r) for r in records[:preview_rows]]
    _finish(report, issues, records)
    return records, report


def _read_row(
    number: int, values: Mapping[str, object], kind: DatasetKind, max_chars: int
) -> tuple[Record | None, list[RowIssue]]:
    """The record in one row, or None, and the problems found (``number`` is 1-based)."""
    try:
        fields = {name: _stringify(value) for name, value in values.items()}
    except _NonScalarError as exc:
        message = f"field values must be text or numbers, not {exc}"
        return None, [RowIssue(row=number, severity="error", message=message)]

    required = REQUIRED_FIELDS[kind]
    record_id = fields.get("id") or str(number - 1)
    missing = ", ".join(name for name in required if not fields.get(name))
    if missing:
        issue = RowIssue(
            row=number,
            id=record_id,
            field=missing,
            severity="error",
            message=f"missing required field(s): {missing}",
        )
        return None, [issue]

    given = {name: value for name, value in fields.items() if value is not None}
    try:
        record = RECORD_TYPES[kind].model_validate({**given, "id": record_id})
    except PydanticValidationError as exc:
        return None, [
            RowIssue(
                row=number,
                id=record_id,
                field=".".join(str(part) for part in error["loc"]) or None,
                severity="error",
                message=error["msg"].removeprefix("Value error, "),
            )
            for error in exc.errors()
        ]
    return record, [
        RowIssue(
            row=number,
            id=record_id,
            field=name,
            severity="warning",
            message=f"{len(given[name]):,} characters; will be truncated to "
            f"{max_chars:,} (JUDGE_MAX_INPUT_CHARS)",
        )
        for name in required
        if len(given[name]) > max_chars
    ]


def _duplicate_ids(numbered: Sequence[tuple[int, Record]]) -> tuple[list[str], list[RowIssue]]:
    """Ids that several rows share. They make a resume ambiguous, so each is an error."""
    rows_by_id: dict[str, list[int]] = defaultdict(list)
    for number, record in numbered:
        rows_by_id[record.id].append(number)
    duplicates = {rid: rows for rid, rows in sorted(rows_by_id.items()) if len(rows) > 1}
    return list(duplicates), [
        RowIssue(
            row=rows[1],
            id=rid,
            field="id",
            severity="error",
            message=f"duplicate id '{rid}' (appears {len(rows)} times)",
        )
        for rid, rows in duplicates.items()
    ]


def _duplicate_content(records: Sequence[Record]) -> tuple[list[list[str]], list[RowIssue]]:
    """Ids of rows with the same content. That is only suspicious, so it's a warning."""
    ids_by_content: dict[str, list[str]] = defaultdict(list)
    for record in records:
        ids_by_content[record_fingerprint(record)].append(record.id)
    groups = [ids for ids in ids_by_content.values() if len(ids) > 1]
    return groups, [
        RowIssue(
            row=0,
            id=ids[0],
            severity="warning",
            message=f"identical content in rows with ids {ids}",
        )
        for ids in groups
    ]


def _finish(report: DatasetReport, issues: list[RowIssue], records: list[Record]) -> None:
    # Errors first so truncation never hides them behind warnings.
    issues.sort(key=lambda i: (i.severity != "error", i.row))
    report.error_count = sum(1 for i in issues if i.severity == "error")
    report.warning_count = len(issues) - report.error_count
    report.issues = issues[:_MAX_ISSUES]
    report.issues_truncated = max(0, len(issues) - _MAX_ISSUES)
    report.fingerprint = dataset_fingerprint(records) if records else None


def validate_dataset(
    source: str | Path | Sequence[Mapping[str, Any] | Record],
    *,
    kind: DatasetKind | None = None,
    settings: Settings | None = None,
    human_scale: tuple[float, float] | None = None,
) -> DatasetReport:
    """Validate a dataset and return only the report."""
    return load_dataset(source, kind=kind, settings=settings, human_scale=human_scale)[1]


def ensure_single_kind(records: Sequence[Record]) -> DatasetKind:
    """Return the shared kind of ``records``, or raise if they're mixed or empty."""
    if not records:
        raise DatasetError("The dataset has no valid records.")
    kinds = {kind_of(r) for r in records}
    if len(kinds) > 1:
        raise DatasetError(f"Records of mixed kinds can't run together: {sorted(kinds)}.")
    return kinds.pop()
