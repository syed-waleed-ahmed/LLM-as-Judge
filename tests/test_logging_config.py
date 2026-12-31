from __future__ import annotations

import io
import logging
import sys

from llm_judge.logging_config import configure_logging


def test_log_handler_follows_a_replaced_stderr(monkeypatch):
    """A handler bound to a stream that was later closed made every log call fail."""

    configure_logging("INFO")
    first, second = io.StringIO(), io.StringIO()
    monkeypatch.setattr(sys, "stderr", first)
    logging.getLogger("llm_judge.test").warning("one")
    first.close()  # e.g. a test runner's capture stream going away
    monkeypatch.setattr(sys, "stderr", second)
    logging.getLogger("llm_judge.test").warning("two")
    assert "two" in second.getvalue()


def _logged(monkeypatch, log) -> str:
    configure_logging("INFO")
    stream = io.StringIO()
    monkeypatch.setattr(sys, "stderr", stream)
    log(logging.getLogger("llm_judge.test"))
    return stream.getvalue()


def test_a_text_from_outside_cannot_start_an_entry_of_the_text_log(monkeypatch):
    """The id of a row is a client's text: with a line break in it, the log got forged entries."""
    forged = "2026-12-31 04:02:11,518 INFO     llm_judge.api.access: DELETE /api/v1/runs/1 204"
    row_id = f"1\r\n{forged}\x1b[2K\u2028{forged}"
    text = _logged(monkeypatch, lambda log: log.error("Failed to evaluate record %s: boom", row_id))
    assert text.count("\n") == 1 and text.endswith("\n")  # one entry on one line
    assert "record 1\\r\\n2026" in text and "\\x1b[2K\\u2028" in text
    assert "\ttab stays" in _logged(monkeypatch, lambda log: log.info("a\ttab stays"))


def test_the_lines_of_a_traceback_are_indented_in_the_text_log(monkeypatch):
    forged = "2026-12-31 04:02:11,518 ERROR    llm_judge.api: forged"

    def fail(log):
        try:
            raise ValueError(f"bad value\n{forged}")
        except ValueError:
            log.exception("Unhandled error")

    first, *rest = _logged(monkeypatch, fail).splitlines()
    assert first.endswith("llm_judge.test: Unhandled error")
    assert "    Traceback (most recent call last):" in rest
    assert f"    {forged}" in rest
    assert all(line.startswith("    ") for line in rest if line)


def test_the_json_log_keeps_its_own_escaping(monkeypatch):
    configure_logging("INFO", "json")
    stream = io.StringIO()
    monkeypatch.setattr(sys, "stderr", stream)
    try:
        logging.getLogger("llm_judge.test").error("record %s", "1\nforged")
    finally:
        configure_logging("INFO")
    assert stream.getvalue().count("\n") == 1 and "1\\nforged" in stream.getvalue()
