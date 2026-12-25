"""CLI: `rag`, `agent`, `consistency` and `experiments agreement`, with the mock judge."""

from __future__ import annotations

import json

import pytest

from llm_judge.cli import main
from llm_judge.exceptions import ProviderError
from llm_judge.providers import mock_provider

from .conftest import AGENT_TRACE, RAG_ANSWER, RAG_CONTEXTS


def test_cli_rag(mock_settings, capsys, tmp_path):
    args = ["rag", "--question", "What is the range of the Aurora 3?", "--answer", RAG_ANSWER]
    assert (
        main([*args, *sum((["--context", c] for c in RAG_CONTEXTS), []), "--reference", "80 km"])
        == 0
    )
    out = capsys.readouterr().out
    assert "Faithfulness:      50%" in out and "unsupported: It ships with a free helmet." in out

    as_json = tmp_path / "contexts.json"
    as_json.write_text(json.dumps(RAG_CONTEXTS), encoding="utf-8")
    assert main([*args, "--contexts-file", str(as_json), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["faithfulness"] == 0.5

    as_text = tmp_path / "contexts.txt"
    as_text.write_text("\n\n".join(RAG_CONTEXTS), encoding="utf-8")
    assert main([*args, "--contexts-file", str(as_text)]) == 0
    assert "context 2: not relevant" in capsys.readouterr().out


def test_cli_rag_input_errors(mock_settings, tmp_path, capsys):
    assert main(["rag", "--question", "q", "--answer", "a"]) == 2
    assert "--context" in capsys.readouterr().err
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"not": "a list"}), encoding="utf-8")
    assert main(["rag", "--question", "q", "--answer", "a", "--contexts-file", str(bad)]) == 2
    assert "list of strings" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["contexts.json", "contexts.txt"])
def test_cli_rag_reads_contexts_saved_with_a_byte_order_mark(mock_settings, capsys, tmp_path, name):
    path = tmp_path / name
    text = json.dumps(RAG_CONTEXTS) if name.endswith(".json") else "\n\n".join(RAG_CONTEXTS)
    args = ["rag", "--question", "What is the range of the Aurora 3?", "--answer", RAG_ANSWER]
    results = []
    for encoding in ("utf-8", "utf-8-sig"):
        path.write_text(text, encoding=encoding)
        assert main([*args, "--contexts-file", str(path), "--json"]) == 0
        results.append(json.loads(capsys.readouterr().out))
    assert results[1]["metadata"]["contexts"] == 2
    assert results[1]["contexts"] == results[0]["contexts"]


@pytest.mark.parametrize(
    "name,text",
    [
        ("contexts.json", '["first passage", "second passage"'),  # cut off
        ("contexts.json", "first passage\n\nsecond passage"),
        ("contexts.json", ""),
        ("contexts.txt", '\n[\n  "first passage",\n  "second passage",\n]\n'),
        ("contexts.txt", "['first passage', 'second passage']"),
        ("contexts", '[{"text": "first passage"}, {"text": "second'),
        ("contexts.json", "[" * 200_000),  # too deep for the parser
    ],
)
@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
def test_cli_rag_refuses_a_broken_json_list(mock_settings, capsys, tmp_path, name, text, encoding):
    path = tmp_path / name
    path.write_text(text, encoding=encoding)
    args = ["rag", "--question", "q", "--answer", "a", "--context", "c"]
    assert main([*args, "--contexts-file", str(path)]) == 2
    assert f"{path} is not valid JSON" in capsys.readouterr().err


@pytest.mark.parametrize(
    "first",
    ["[1] The range is 80 km.", "[Manual](https://example.com) says 80 km.", '"80 km", it says.'],
)
def test_cli_rag_still_reads_plain_text_that_starts_like_json(
    mock_settings, capsys, tmp_path, first
):
    path = tmp_path / "contexts.txt"
    path.write_text(f"{first}\n\nOffice hours are 9 to 5.", encoding="utf-8")
    args = ["rag", "--question", "q", "--answer", "a", "--contexts-file", str(path), "--json"]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["metadata"]["contexts"] == 2


def test_cli_agent(mock_settings, capsys, tmp_path):
    trace = tmp_path / "trace.json"
    trace.write_text(json.dumps({**AGENT_TRACE, "expected_tools": ["weather", "geocode"]}), "utf-8")
    assert main(["agent", "--trace-file", str(trace)]) == 0
    out = capsys.readouterr().out
    assert "Steps 2, tool calls 1" in out and "Expected tool 'geocode' was never called" in out
    assert (
        main(["agent", "--trace-file", str(trace), "--criteria", "Task Completion", "--json"]) == 0
    )
    assert json.loads(capsys.readouterr().out)["metrics"]["tool_calls"] == 1

    trace.write_text(json.dumps({"task": ""}), encoding="utf-8")
    assert main(["agent", "--trace-file", str(trace)]) == 2
    assert "invalid trace" in capsys.readouterr().err


def test_cli_agent_reads_a_trace_saved_with_a_byte_order_mark(mock_settings, capsys, tmp_path):
    trace = tmp_path / "trace.json"
    trace.write_text(json.dumps(AGENT_TRACE), encoding="utf-8-sig")
    assert main(["agent", "--trace-file", str(trace)]) == 0
    assert "Steps 2, tool calls 1" in capsys.readouterr().out


def test_cli_consistency_and_agreement(mock_settings, capsys):
    base = ["consistency", "--task", "Explain DNS", "--samples", "3"]
    detailed = (
        "DNS translates human-readable domain names into the numeric IP addresses that "
        "computers use to find each other, a bit like a phone book for the internet."
    )
    assert main([*base, "--output-a", detailed, "--output-b", "It is a thing."]) == 0
    out = capsys.readouterr().out
    assert "modal verdict A in 100% of samples" in out and "Temperature is 0" in out
    assert main([*base, "--output", "DNS maps names.", "--temperature", "0.5", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["mode"] == "pointwise" and report["temperature"] == 0.5

    for _ in range(2):
        main(["benchmark", "summarization", "--experiment", "agree"])
    capsys.readouterr()
    main(["experiments", "runs"])
    ids = [line.split()[0] for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert main(["experiments", "agreement", ids[0], ids[1]]) == 0
    out = capsys.readouterr().out
    assert "Cohen's kappa +1.000" in out and "same judge" in out
    assert main(["experiments", "agreement", ids[0], ids[1], "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["cohen_kappa"] == 1.0


def test_consistency_exit_codes_and_temperature_range(mock_settings, monkeypatch, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["consistency", "--task", "t", "--output", "o", "--temperature", "9"])
    assert exc.value.code == 2

    def down(self, messages):
        raise ProviderError("unreachable", retryable=False)

    monkeypatch.setattr(mock_provider.MockProvider, "complete_json", down)
    assert main(["consistency", "--task", "t", "--output", "o", "--samples", "2"]) == 1
