"""Lightweight, opt-in logging configuration.

Libraries should not configure the root logger on import, so we expose a helper
that applications (the CLI, the Streamlit app) call explicitly. Library modules
just use ``logging.getLogger(__name__)`` and emit records; if the host app never
configures logging, Python prints the warnings and errors and drops the rest.
"""

from __future__ import annotations

import json
import logging
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any, TextIO

#: What the running work is, such as the id of a request, for every line that it logs.
_CONTEXT: ContextVar[dict[str, str]] = ContextVar("llm_judge_log_context")


class _StderrHandler(logging.StreamHandler[TextIO]):
    """Writes to whatever ``sys.stderr`` is at the time of each record.

    A plain ``StreamHandler`` keeps the stream it was created with. If that
    stream is later replaced and closed (as test runners and some hosts do),
    every log call would fail with "I/O operation on closed file".
    """

    @property
    def stream(self) -> TextIO:
        return sys.stderr

    @stream.setter
    def stream(self, _value: TextIO) -> None:
        pass  # always follow sys.stderr


class JsonFormatter(logging.Formatter):
    """One JSON object per line. The fields of :func:`log_event` become fields of the object."""

    def format(self, record: logging.LogRecord) -> str:
        line: dict[str, object] = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            **_CONTEXT.get({}),
        }
        fields = getattr(record, "fields", None)
        line |= fields if isinstance(fields, dict) else {"message": record.getMessage()}
        if record.exc_info:
            line["exception"] = self.formatException(record.exc_info)
        return json.dumps(line, ensure_ascii=False, default=str)


#: Characters that start a new line or steer a terminal, and how a line of text shows them:
#: the control characters but the tab, and the two line separators of Unicode.
CONTROL_ESCAPES = {code: f"\\x{code:02x}" for code in (*range(32), *range(0x7F, 0xA0))} | {
    ord("\t"): "\t",
    ord("\n"): "\\n",
    ord("\r"): "\\r",
    0x2028: "\\u2028",
    0x2029: "\\u2029",
}


class TextFormatter(logging.Formatter):
    """One entry per record: only its first line starts at the left edge.

    Texts from outside reach the log, such as the id of a row or the error of a judge's
    server. A line break in one would start what looks like another entry, so a message is
    written on one line with its control characters spelled out, and the lines of a
    traceback are indented.
    """

    def formatMessage(self, record: logging.LogRecord) -> str:
        return super().formatMessage(record).translate(CONTROL_ESCAPES)

    def formatException(self, ei: Any) -> str:
        return _indented(super().formatException(ei))

    def formatStack(self, stack_info: str) -> str:
        return _indented(super().formatStack(stack_info))


def _indented(text: str) -> str:
    lines = (line.translate(CONTROL_ESCAPES) for line in text.split("\n"))
    return "\n".join("    " + line if line else line for line in lines)


_TEXT = TextFormatter("%(asctime)s %(levelname)-8s %(name)s: %(message)s")
_HANDLER = _StderrHandler()


def level_number(level: str) -> int:
    """The number of a level name in any case, and that of INFO for a name that is no level."""
    return logging.getLevelNamesMapping().get(level.strip().upper(), logging.INFO)


def configure_logging(level: str = "INFO", log_format: str = "text") -> None:
    """Log to the console, as text or as ``"json"`` with one object per line.

    That covers the ``llm_judge`` namespace and, for JSON, the web server of
    ``llm-judge serve``. As text, the line that every evaluation logs is left out. Calling this
    again replaces the earlier settings.
    """
    as_json = log_format == "json"
    _HANDLER.setFormatter(JsonFormatter() if as_json else _TEXT)
    for name in ("llm_judge", "uvicorn"):
        logger = logging.getLogger(name)
        if name == "uvicorn" and not as_json:  # it sets itself up
            logger.removeHandler(_HANDLER)
            continue
        if _HANDLER not in logger.handlers:
            logger.addHandler(_HANDLER)
        logger.setLevel(level_number(level))
        logger.propagate = False
    logging.getLogger("llm_judge.evaluations").setLevel(
        logging.NOTSET if as_json else logging.WARNING
    )


@contextmanager
def log_context(**ids: str) -> Iterator[None]:
    """Add ``ids`` to every JSON log line written inside this block."""
    token = _CONTEXT.set({**_CONTEXT.get({}), **ids})
    try:
        yield
    finally:
        _CONTEXT.reset(token)


def log_event(logger: logging.Logger, event: str, **fields: object) -> None:
    """Log something that happened as data: a JSON object, also in a text log."""
    data = {"event": event, **fields}
    logger.info("%s", json.dumps(data, default=str), extra={"fields": data})
