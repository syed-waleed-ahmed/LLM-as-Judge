"""Bounded, incremental readers for CSV, JSON, JSONL and YAML datasets.

Rows are parsed one at a time where the format allows it (CSV, JSONL). Every
read is bounded by a byte limit and a row limit, so a huge or hostile file
fails fast with a clear error instead of exhausting memory. A JSON or YAML
document is parsed whole before its rows are counted, and YAML has a limit of
its own on the values in it (:data:`MAX_YAML_VALUES`), because its parser is
slow. Nothing in a dataset is ever executed: YAML is read with ``safe_load``.

The parsers raise a plain ``ValueError`` for well-formed values that Python can't
hold, such as an integer with 5,000 digits or the date 2024-13-45.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ..exceptions import ValidationError

SUPPORTED_FORMATS = (".csv", ".jsonl", ".ndjson", ".json", ".yaml", ".yml")

#: The most values a YAML dataset may hold: its keys, cells and list items, and the rows and
#: lists that hold them. PyYAML reads YAML in Python, and a value costs it about 50
#: microseconds and 700 bytes however short it is: one megabyte of short values took 20
#: seconds and 350 MB. The limit is about 9,000 rows of five columns.
MAX_YAML_VALUES = 100_000

# The csv module refuses fields over 131,072 characters by default. Long outputs
# are legitimate (they are truncated later, with a warning), and the per-file byte
# limit already bounds memory, so allow fields up to 16 MiB.
_CSV_FIELD_LIMIT = 16 * 1024 * 1024
csv.field_size_limit(max(csv.field_size_limit(), _CSV_FIELD_LIMIT))


class DatasetError(ValidationError):
    """A dataset file can't be read, or a resume checkpoint doesn't match it."""


def detect_format(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_FORMATS:
        raise DatasetError(
            f"Unsupported dataset format '{suffix}'. Use one of: {', '.join(SUPPORTED_FORMATS)}."
        )
    return suffix


def iter_rows(
    path: str | Path, *, max_bytes: int | None = None, max_rows: int | None = None
) -> Iterator[dict[str, Any]]:
    """Yield the rows of a dataset file as dictionaries.

    Raises :class:`DatasetError` for missing or oversized files, malformed
    content, or more than ``max_rows`` rows.
    """
    path = Path(path)
    if not path.is_file():
        raise DatasetError(f"Dataset file not found: {path}")
    suffix = detect_format(path)
    size = path.stat().st_size
    if max_bytes is not None and size > max_bytes:
        raise DatasetError(
            f"{path.name} is {size:,} bytes; the limit is {max_bytes:,} (JUDGE_MAX_DATASET_BYTES)."
        )

    count = 0
    try:
        for row in _rows(path, suffix):
            count += 1
            if max_rows is not None and count > max_rows:
                raise DatasetError(
                    f"{path.name} has more than {max_rows:,} rows (JUDGE_MAX_DATASET_ROWS)."
                )
            yield row
    except UnicodeDecodeError:
        raise DatasetError(f"{path.name} is not valid UTF-8 text; save it as UTF-8.") from None
    except csv.Error as exc:
        raise DatasetError(f"{path.name}: malformed CSV ({exc}).") from None


def _rows(path: Path, suffix: str) -> Iterator[dict[str, Any]]:
    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None:
                return
            for row in reader:
                if None in row:  # more values than header columns
                    raise DatasetError(f"{path.name} line {reader.line_num}: too many values.")
                yield dict(row)
    elif suffix in (".jsonl", ".ndjson"):
        with path.open("r", encoding="utf-8-sig") as fh:
            for line_no, line in enumerate(fh, start=1):
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except (ValueError, RecursionError) as exc:
                    raise DatasetError(
                        f"{path.name} line {line_no}: invalid JSON ({exc})."
                    ) from None
                if not isinstance(obj, dict):
                    raise DatasetError(f"{path.name} line {line_no}: expected a JSON object.")
                yield obj
    else:
        yield from _document_rows(path, suffix)


class _TooManyValues(Exception):
    """A YAML document holds more values than :data:`MAX_YAML_VALUES`."""


def _dataset_loader(yaml: Any) -> Any:
    """A SafeLoader for datasets: no aliases, a limit on the values, no number too long to print."""

    class _DatasetLoader(yaml.SafeLoader):
        values = 0

        def compose_node(self, parent: Any, index: Any) -> Any:
            # Anchors and aliases let a tiny file expand into gigabytes ("billion laughs").
            if self.check_event(yaml.events.AliasEvent):
                event = self.peek_event()
                raise yaml.composer.ComposerError(
                    None, None, "YAML aliases are not allowed in datasets", event.start_mark
                )
            self.values += 1
            if self.values > MAX_YAML_VALUES:
                raise _TooManyValues
            return super().compose_node(parent, index)

    def whole_number(loader: Any, node: Any) -> int:
        # 0x..., 0b... and 1:2:3 are read without a limit on their digits, but Python refuses
        # to write a number of several thousand digits as text, which every cell becomes.
        number: int = yaml.SafeLoader.construct_yaml_int(loader, node)
        try:
            str(number)
        except ValueError:
            raise yaml.constructor.ConstructorError(
                None, None, "a number has too many digits", node.start_mark
            ) from None
        return number

    _DatasetLoader.add_constructor("tag:yaml.org,2002:int", whole_number)
    return _DatasetLoader


def _document_rows(path: Path, suffix: str) -> Iterator[dict[str, Any]]:
    """Rows from a whole-document format (JSON or YAML): a list, or {"records": [...]}."""
    text = path.read_text(encoding="utf-8-sig")
    if suffix == ".json":
        try:
            data = json.loads(text)
        except (ValueError, RecursionError) as exc:
            raise DatasetError(f"{path.name}: invalid JSON ({exc}).") from None
    else:
        try:
            import yaml
        except ImportError:  # pragma: no cover - depends on the environment
            raise DatasetError(
                "Reading YAML datasets needs PyYAML: pip install 'llm-as-judge-platform[yaml]'."
            ) from None
        try:
            data = yaml.load(text, Loader=_dataset_loader(yaml))  # nosec B506 - SafeLoader subclass
        except _TooManyValues:
            raise DatasetError(
                f"{path.name} holds more than {MAX_YAML_VALUES:,} values (keys, cells and list "
                "items). YAML is slow to read: save a dataset of this size as CSV or JSON Lines."
            ) from None
        except (yaml.YAMLError, ValueError, RecursionError) as exc:
            raise DatasetError(f"{path.name}: invalid YAML ({exc}).") from None

    if isinstance(data, dict) and isinstance(data.get("records"), list):
        data = data["records"]
    if not isinstance(data, list):
        raise DatasetError(f"{path.name}: expected a list of records or {{'records': [...]}}.")
    for i, item in enumerate(data, start=1):
        if not isinstance(item, dict):
            raise DatasetError(f"{path.name}: record {i} is not an object.")
        yield item
