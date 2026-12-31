"""Defences for CSV files that people open in spreadsheet software.

Result files contain text the library doesn't control: judge explanations and
candidate outputs. A cell that starts with ``=``, ``+``, ``-``, ``@`` (or a tab
or carriage return) can be executed as a formula by Excel, LibreOffice or Google
Sheets ("CSV injection"). Following OWASP's guidance, such text cells are
prefixed with a single quote. Numbers are left untouched.

A spreadsheet set to another separator starts a cell at every ``;`` or tab of
the file, also inside a cell of ours, so one of these characters after a ``;``
or a tab gets the quote too, also when double quotes stand between them. A line
break inside a cell is left as it is: the lines of a judge's feedback often
start with ``-``. Such a cell is safe only where the file is read as the
comma-separated one it is.
"""

from __future__ import annotations

import csv
import io
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

_TRIGGERS = ("=", "+", "-", "@", "\t", "\r")
#: The place behind ";" or a tab where a formula would start. Quotes may stand before its first
#: character: a file that is read with that separator has them doubled, which reads as an
#: empty quoted text and then the formula.
_BEHIND_A_SEPARATOR = re.compile(r"""(?<=[;\t])(?="*[=+\-@])""")


def safe_cell(value: Any) -> Any:
    """Neutralise a text value that a spreadsheet could interpret as a formula."""
    if not isinstance(value, str):
        return value
    value = _BEHIND_A_SEPARATOR.sub("'", value)
    return "'" + value if value.startswith(_TRIGGERS) else value


def safe_rows(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Apply :func:`safe_cell` to every value of every row."""
    return [{key: safe_cell(value) for key, value in row.items()} for row in rows]


def csv_text(rows: Sequence[Mapping[str, Any]]) -> str:
    """:func:`safe_rows` as CSV. The header has every column that any row uses."""
    columns = list(dict.fromkeys(column for row in rows for column in row))
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=columns)
    # Columns are named after criteria, and anybody can name one.
    writer.writerow({column: safe_cell(column) for column in columns})
    writer.writerows(safe_rows(rows))
    return out.getvalue()


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Write :func:`csv_text` to a file."""
    path.write_text(csv_text(rows), encoding="utf-8", newline="")
