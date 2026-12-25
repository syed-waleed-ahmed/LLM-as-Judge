"""Shared pytest fixtures and test doubles.

No test in this suite makes a network call: the judge is always driven by an
in-memory fake provider, so the whole suite runs offline and deterministically.
"""

from __future__ import annotations

import json
import os
import re
import threading
from collections.abc import Callable

import pytest

import llm_judge.config as config_module
from llm_judge.config import Settings
from llm_judge.datasets import PairwiseRecord
from llm_judge.exceptions import ProviderError

_SLOT_RE = {
    label: re.compile(rf"<<<OUTPUT {label} (\w+)>>>\n(.*?)\n<<<END OUTPUT {label} \1>>>", re.S)
    for label in ("A", "B")
}


# An answer with one supported and one unsupported claim, and one context that is off the topic.
RAG_CONTEXTS = ["The Aurora 3 e-bike has a range of up to 80 km.", "Office hours are 9 to 5."]
RAG_ANSWER = "The Aurora 3 has a range of up to 80 km. It ships with a free helmet."

AGENT_TRACE = {
    "task": "What is the weather in Paris?",
    "tools": [{"name": "weather", "required_args": ["city"]}],
    "steps": [
        {"type": "tool_call", "tool": "weather", "arguments": {"city": "Paris"}},
        {"type": "tool_result", "tool": "weather", "content": "Sunny"},
    ],
    "final_answer": "It is sunny in Paris.",
}


def pairwise_records(n: int) -> list[PairwiseRecord]:
    """``n`` rows with the ids r0, r1, ... and a different Output A in each."""
    return [
        PairwiseRecord(id=f"r{i}", task_description="Explain DNS", output_a=f"a{i}", output_b="b")
        for i in range(n)
    ]


def make_entry(
    criterion: str,
    a: float,
    b: float,
    expl_a: str = "a",
    expl_b: str = "b",
    winner: str = "A",
) -> dict:
    return {
        "criterion": criterion,
        "output_a_score": a,
        "output_b_score": b,
        "output_a_explanation": expl_a,
        "output_b_explanation": expl_b,
        "winner": winner,
    }


def make_payload(*entries: dict, overall: str = "A", comment: str = "") -> dict:
    return {"criteria": list(entries), "overall_winner": overall, "overall_comment": comment}


# Outputs by name for tests that rank them; "broken" makes the judge fail.
QUALITY = {"best": 9, "good": 7, "fine": 7, "weak": 3}


def by_quality(slot_a: str, slot_b: str) -> dict:
    if "broken" in (slot_a, slot_b):
        raise ProviderError("judge unavailable", retryable=False)
    return make_payload(make_entry("Helpfulness", QUALITY[slot_a], QUALITY[slot_b]))


def slots(messages: list[dict[str, str]]) -> tuple[str, str]:
    """Extract the (Output A, Output B) texts from the judge's user message."""
    user = messages[1]["content"]
    found = []
    for label in ("A", "B"):
        match = _SLOT_RE[label].search(user)
        assert match, f"Output {label} block not found in prompt"
        found.append(match.group(2))
    return found[0], found[1]


class _Recorder:
    """Thread-safe call counter that also keeps every message list it was sent."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.calls = 0
        self.messages: list[list[dict[str, str]]] = []

    def _record(self, messages: list[dict[str, str]]) -> None:
        with self._lock:
            self.calls += 1
            self.messages.append([dict(m) for m in messages])


class FakeProvider(_Recorder):
    """A provider that returns a canned JSON payload for every call."""

    name = "fake"

    def __init__(self, payload: dict | str, model: str = "fake-model") -> None:
        super().__init__()
        self._payload = payload if isinstance(payload, str) else json.dumps(payload)
        self.model = model

    def complete_json(self, messages: list[dict[str, str]]) -> str:
        self._record(messages)
        return self._payload


class ScriptedProvider(_Recorder):
    """Returns the scripted replies in order, repeating the last one when exhausted."""

    model = "scripted-model"

    def __init__(self, replies: list[dict | str]) -> None:
        super().__init__()
        self._replies = [r if isinstance(r, str) else json.dumps(r) for r in replies]

    def complete_json(self, messages: list[dict[str, str]]) -> str:
        self._record(messages)
        return self._replies[min(self.calls, len(self._replies)) - 1]


class SlotAwareProvider(_Recorder):
    """Builds its reply from whichever texts sit in slots A and B of the prompt."""

    model = "slot-aware-model"

    def __init__(self, judge_fn: Callable[[str, str], dict]) -> None:
        super().__init__()
        self._judge_fn = judge_fn

    def complete_json(self, messages: list[dict[str, str]]) -> str:
        self._record(messages)
        return json.dumps(self._judge_fn(*slots(messages)))


class PositionBiasedProvider(_Recorder):
    """Always scores whatever is in position A higher: a pure position bias."""

    model = "biased-model"

    def __init__(self, criterion: str = "Helpfulness", slot_a: int = 9, slot_b: int = 5) -> None:
        super().__init__()
        self.criterion = criterion
        self.slot_a = slot_a
        self.slot_b = slot_b

    def complete_json(self, messages: list[dict[str, str]]) -> str:
        self._record(messages)
        return json.dumps(
            make_payload(
                make_entry(
                    self.criterion,
                    self.slot_a,
                    self.slot_b,
                    "Output A sits in the first slot.",
                    "Output B sits in the second slot.",
                ),
                comment="Output A wins.",
            )
        )


class BarrierProvider(_Recorder):
    """Blocks until two calls are in flight at once; fails if calls are sequential."""

    model = "barrier-model"

    def __init__(self, payload: dict, parties: int = 2) -> None:
        super().__init__()
        self._payload = json.dumps(payload)
        self._barrier = threading.Barrier(parties, timeout=5)
        self.threads: set[int] = set()

    def complete_json(self, messages: list[dict[str, str]]) -> str:
        self._record(messages)
        self.threads.add(threading.get_ident())
        self._barrier.wait()
        return self._payload


class FlakyProvider(_Recorder):
    """Raises a retryable ProviderError ``fail_times`` times, then succeeds."""

    model = "flaky-model"

    def __init__(self, payload: dict, fail_times: int, retryable: bool = True) -> None:
        super().__init__()
        self._payload = json.dumps(payload)
        self.fail_times = fail_times
        self.retryable = retryable

    def complete_json(self, messages: list[dict[str, str]]) -> str:
        self._record(messages)
        if self.calls <= self.fail_times:
            raise ProviderError("transient boom", retryable=self.retryable)
        return self._payload


@pytest.fixture
def hermetic_settings() -> Settings:
    """Settings that ignore the developer's real ``.env`` file."""
    return Settings(_env_file=None, groq_api_key="test-key", max_retries=2)


@pytest.fixture
def mock_settings(monkeypatch, tmp_path) -> Settings:
    """Settings with the offline mock judge and a database of the test's own, for the CLI."""
    settings = Settings(_env_file=None, provider="mock", db_path=str(tmp_path / "exp.db"))
    monkeypatch.setattr(config_module, "get_settings", lambda: settings)
    return settings


@pytest.fixture
def single_criterion_payload() -> dict:
    return make_payload(
        make_entry("Helpfulness", 8, 4, "A answers the task.", "B is vague."),
        comment="A is more helpful.",
    )


class FnProvider(_Recorder):
    """Builds each reply by calling ``fn(messages)``; the most flexible fake."""

    model = "fn-model"

    def __init__(self, fn: Callable[[list[dict[str, str]]], dict]) -> None:
        super().__init__()
        self._fn = fn

    def complete_json(self, messages: list[dict[str, str]]) -> str:
        self._record(messages)
        return json.dumps(self._fn(messages))


_SINGLE_OUTPUT_RE = re.compile(r"<<<OUTPUT (\w+)>>>\n(.*?)\n<<<END OUTPUT \1>>>", re.S)


def single_output(messages: list[dict[str, str]]) -> str:
    """Extract the output text from a pointwise (single-output) user message."""
    match = _SINGLE_OUTPUT_RE.search(messages[1]["content"])
    assert match, "OUTPUT block not found in pointwise prompt"
    return match.group(2)


def make_pointwise_payload(
    *entries: tuple[str, float],
    feedback: str = "",
    missing: list | None = None,
    unsupported: list | None = None,
) -> dict:
    payload: dict = {
        "criteria": [
            {"criterion": c, "score": s, "explanation": f"{c} reason"} for c, s in entries
        ],
        "feedback": feedback,
    }
    if missing is not None:
        payload["missing_information"] = missing
    if unsupported is not None:
        payload["unsupported_claims"] = unsupported
    return payload


@pytest.fixture(autouse=True)
def _hermetic_environment(monkeypatch):
    """Ignore the developer's shell configuration (API keys, JUDGE_* overrides)."""
    for name in list(os.environ):
        if name.startswith(("JUDGE_", "GROQ_")):
            monkeypatch.delenv(name, raising=False)
