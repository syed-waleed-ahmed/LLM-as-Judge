"""CLI: `llm-judge validate` scores the judge against human labels, offline."""

from __future__ import annotations

import json

import pytest

import llm_judge.config as config_module
import llm_judge.providers.mock_provider as mock_module
from llm_judge.cli import main
from llm_judge.config import Settings
from llm_judge.exceptions import ProviderError

LONG = "A complete answer that covers the question about photosynthesis in plants step by step."


pytestmark = pytest.mark.usefixtures("mock_settings")


def _row(i: int, label: str | None = "A") -> dict:
    row = {
        "id": f"q{i}",
        "task_description": f"Explain photosynthesis in plants, part {i}.",
        "output_a": LONG,
        "output_b": "No idea.",
    }
    return row | ({"human_winner": label} if label else {})


def _write(tmp_path, rows: list[dict]):
    path = tmp_path / "labelled.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _validate(tmp_path, rows: list[dict], *extra: str) -> int:
    source, out = _write(tmp_path, rows), tmp_path / "out.jsonl"
    return main(["validate", "--input", str(source), "--output", str(out), *extra])


def test_validate_prints_the_agreement_and_writes_every_verdict(tmp_path, capsys):
    assert _validate(tmp_path, [_row(i, "A" if i else "B|B") for i in range(4)]) == 0
    printed = capsys.readouterr().out
    assert "mock/" in printed
    assert "not an LLM" in printed
    assert "Agreement with human votes" in printed
    assert "60.0%" in printed  # 3 of 5 votes
    rows = [json.loads(line) for line in (tmp_path / "out.jsonl").read_text("utf-8").splitlines()]
    assert [r["human_winner"] for r in rows] == ["B|B", "A", "A", "A"]
    assert not (tmp_path / "out.jsonl.checkpoint.jsonl").exists()


def test_validate_judges_both_orders_unless_told_otherwise(tmp_path, capsys):
    assert _validate(tmp_path, [_row(1)], "--json") == 0
    both = json.loads(capsys.readouterr().out)
    assert both["position"]["items"] == 1
    assert _validate(tmp_path, [_row(1)], "--json", "--single-order") == 0
    assert json.loads(capsys.readouterr().out)["position"] is None


def test_single_order_wins_over_the_environment_setting(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(
        config_module,
        "get_settings",
        lambda: Settings(_env_file=None, provider="mock", mitigate_position_bias=True),
    )
    assert _validate(tmp_path, [_row(1)], "--json", "--single-order") == 0
    assert json.loads(capsys.readouterr().out)["position"] is None


def test_unlabelled_rows_are_never_sent_to_the_judge(tmp_path, capsys):
    rows = [_row(0, None), _row(1), _row(2, None), _row(3)]
    assert _validate(tmp_path, rows, "--sample", "2") == 0
    captured = capsys.readouterr()
    assert "Skipping 2 row(s) without a human label" in captured.out
    written = (tmp_path / "out.jsonl").read_text("utf-8").splitlines()
    assert [json.loads(line)["id"] for line in written] == ["q1", "q3"]


def test_a_dataset_without_labels_is_refused_before_judging(tmp_path, capsys):
    assert _validate(tmp_path, [_row(0, None)]) == 2
    assert "human_winner" in capsys.readouterr().err
    assert not (tmp_path / "out.jsonl").exists()


def _graded(i: int, label: object = None) -> dict:
    row = {
        "id": f"g{i}",
        "task_description": f"Explain photosynthesis in plants, part {i}.",
        "output": LONG if i % 2 else "No idea.",
    }
    return row | ({"human_score": label} if label is not None else {})


def test_validate_grades_against_human_scores(tmp_path, capsys):
    rows = [_graded(i, 5 if i % 2 else 1) for i in range(6)] + [_graded(6)]
    report = tmp_path / "scores.md"
    assert _validate(tmp_path, rows, "--human-scale", "1-5", "--report", str(report)) == 0
    printed = capsys.readouterr().out
    assert "Rank correlation with people" in printed
    assert "not an LLM" in printed
    assert "Skipping 1 row(s) without a human label" in printed
    assert report.read_text("utf-8").startswith("# Judge agreement with human scores")
    written = [json.loads(x) for x in (tmp_path / "out.jsonl").read_text("utf-8").splitlines()]
    assert [r["human_score"] for r in written] == ["0", "1", "0", "1", "0", "1"]


def test_a_pass_threshold_judges_the_unlabelled_rows_too(tmp_path, capsys):
    rows = [_graded(i, "pass" if i % 2 else "fail") for i in range(24)]
    rows += [_graded(i) for i in range(24, 40)]
    assert _validate(tmp_path, rows, "--pass-threshold", "0.3", "--json") == 0
    passes = json.loads(capsys.readouterr().out)["pass_rate"]
    assert (passes["human_passes"], passes["human_fails"], passes["unlabelled"]) == (12, 12, 16)
    assert passes["judge_rate"]["value"] == 0.5
    assert passes["corrected_rate"]["value"] == 0.5


@pytest.mark.parametrize(
    "rows,options,reason",
    [
        ([_graded(1)], (), "human_score column"),
        ([_graded(1, 1), _graded(2, 4)], (), "--human-scale"),
        ([_graded(1, 1)], ("--single-order",), "pairwise data"),
        ([_row(1)], ("--pass-threshold", "0.5"), "graded data"),
        ([_row(1)], ("--human-scale", "1-5"), "graded data"),
        ([_graded(1, 9)], ("--human-scale", "1-5"), "--skip-invalid"),
    ],
)
def test_labels_that_cannot_be_used_are_refused_before_judging(
    tmp_path, capsys, rows, options, reason
):
    assert _validate(tmp_path, rows, *options) == 2
    assert reason in capsys.readouterr().err
    assert not (tmp_path / "out.jsonl").exists()


@pytest.mark.parametrize("choice", [("--limit", "2"), ("--sample", "1", "--seed", "3")])
def test_chosen_rows_without_a_label_are_refused_before_judging(tmp_path, capsys, choice):
    """They were judged first, and then the report asked for a human_score column."""
    rows = [_graded(1), _graded(2), _graded(3, 0.7), _graded(4, 0.2)]
    assert _validate(tmp_path, rows, "--pass-threshold", "0.5", *choice) == 2
    printed = capsys.readouterr()
    assert "has a human label" in printed.err
    assert "Evaluating" not in printed.err
    assert not (tmp_path / "out.jsonl").exists()


@pytest.mark.parametrize("scale", ["5", "5-1", "1-1", "a-b", "1 to 5"])
def test_an_unreadable_scale_is_a_usage_error(tmp_path, capsys, scale):
    with pytest.raises(SystemExit):
        _validate(tmp_path, [_graded(1, 1)], "--human-scale", scale)
    assert "such as 1-5" in capsys.readouterr().err


def test_batch_says_when_it_leaves_the_human_scores_out(tmp_path, capsys):
    source, out = _write(tmp_path, [_graded(1, 1), _graded(2, 4)]), tmp_path / "out.jsonl"
    command = ["batch", "--input", str(source), "--output", str(out)]
    assert main(command) == 0
    assert "human_score column is left out" in capsys.readouterr().err
    assert main([*command, "--human-scale", "1-5"]) == 0
    assert "human_score" not in capsys.readouterr().err
    written = [json.loads(line) for line in out.read_text("utf-8").splitlines()]
    assert [r["human_score"] for r in written] == ["0", "0.75"]


def test_validate_writes_a_markdown_report(tmp_path, capsys):
    report = tmp_path / "reports" / "judge.md"
    assert _validate(tmp_path, [_row(1), _row(2, "tie")], "--report", str(report)) == 0
    assert report.read_text("utf-8").startswith("# Judge agreement with human labels")
    assert str(report) in capsys.readouterr().out


def test_validate_keeps_the_checkpoint_on_failure_and_resumes(tmp_path, capsys, monkeypatch):
    original = mock_module.MockProvider.complete_json

    def flaky(self, messages):
        if "part 2" in messages[1]["content"]:
            raise ProviderError("temporarily down", retryable=False)
        return original(self, messages)

    rows = [_row(i) for i in range(4)]
    with monkeypatch.context() as patch:
        patch.setattr(mock_module.MockProvider, "complete_json", flaky)
        assert _validate(tmp_path, rows) == 1
    captured = capsys.readouterr()
    assert "1 labelled row(s) failed" in captured.out
    assert "--resume" in captured.err
    # A corrected label does not invalidate the verdicts already paid for.
    rows[1]["human_winner"] = "B"
    assert _validate(tmp_path, rows, "--resume", "--json") == 0
    resumed = json.loads(capsys.readouterr().out)
    assert (resumed["items"], resumed["failed"]) == (4, 0)
    assert resumed["agreement"]["value"] == 0.75


def test_when_every_row_fails_the_reason_is_shown(tmp_path, capsys, monkeypatch):
    def down(self, messages):
        raise ProviderError("temporarily down", retryable=False)

    monkeypatch.setattr(mock_module.MockProvider, "complete_json", down)
    assert _validate(tmp_path, [_row(1)]) == 2
    assert "temporarily down" in capsys.readouterr().err
    assert (tmp_path / "out.jsonl.checkpoint.jsonl").exists()
