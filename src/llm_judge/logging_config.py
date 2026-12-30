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
from typing import TextIO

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


_TEXT = logging.Formatter("%(asctime)s %(levelname)-8s %(name)s: %(message)s")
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
