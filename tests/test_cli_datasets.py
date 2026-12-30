"""CLI: dataset-aware `batch`, `datasets` and `benchmark`, run with the offline mock judge."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import llm_judge.cli.datasets as cli_datasets
import llm_judge.providers.mock_provider as mock_module
from llm_judge.cli import main
from llm_judge.datasets import DatasetRunner
from llm_judge.exceptions import ProviderError
from llm_judge.providers.quota import QuotaExceededError

pytestmark = pytest.mark.usefixtures("mock_settings")


def _export(tmp_path, name: str):
    path = tmp_path / f"{name}.jsonl"
    assert main(["datasets", "export", name, "--output", str(path)]) == 0
    return path


def test_batch_runs_a_reference_dataset_and_cleans_up_its_checkpoint(tmp_path, capsys):
    data = _export(tmp_path, "general_qa")
    out = tmp_path / "out.csv"
    assert main(["batch", "--input", str(data), "--output", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "reference run: 6/6 succeeded" in printed
    assert "mean token F1" in printed
    assert out.exists()
    assert not (tmp_path / "out.csv.checkpoint.jsonl").exists()


def test_batch_keeps_the_checkpoint_on_failure_and_resumes(tmp_path, capsys, monkeypatch):
    data = _export(tmp_path, "summarization")
    out = tmp_path / "out.jsonl"
    original = mock_module.MockProvider.complete_json

    def flaky(self, messages):
        if "library" in messages[1]["content"]:
            raise ProviderError("temporarily down", retryable=False)
        return original(self, messages)

    monkeypatch.setattr(mock_module.MockProvider, "complete_json", flaky)
    assert main(["batch", "--input", str(data), "--output", str(out)]) == 1
    checkpoint = tmp_path / "out.jsonl.checkpoint.jsonl"
    assert checkpoint.exists()
    assert "--resume" in capsys.readouterr().err

    # Re-running without --resume refuses to mix runs.
    assert main(["batch", "--input", str(data), "--output", str(out)]) == 2
    assert "already exists" in capsys.readouterr().err

    monkeypatch.setattr(mock_module.MockProvider, "complete_json", original)
    assert main(["batch", "--input", str(data), "--output", str(out), "--resume"]) == 0
    assert "4 resumed" in capsys.readouterr().out
    assert not checkpoint.exists()
    assert len(out.read_text(encoding="utf-8").splitlines()) == 5


def test_batch_rejects_invalid_data_unless_skipping(tmp_path, capsys):
    data = tmp_path / "bad.jsonl"
    data.write_text(
        json.dumps({"task_description": "t", "output_a": "a", "output_b": "b"})
        + "\n"
        + json.dumps({"task_description": "t", "output_a": "a"})
        + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "out.csv"
    assert main(["batch", "--input", str(data), "--output", str(out), "--no-checkpoint"]) == 2
    captured = capsys.readouterr()
    assert "--skip-invalid" in captured.err
    assert "missing required field(s): output_b" in captured.out
    assert (
        main(
            [
                "batch",
                "--input",
                str(data),
                "--output",
                str(out),
                "--no-checkpoint",
                "--skip-invalid",
            ]
        )
        == 0
    )


def test_batch_sample_limit_criteria_and_json_summary(tmp_path, capsys):
    data = _export(tmp_path, "code_generation")
    out = tmp_path / "out.csv"
    code = main(
        [
            "batch",
            "--input",
            str(data),
            "--output",
            str(out),
            "--sample",
            "4",
            "--limit",
            "2",
            "--criteria",
            "Code Readability",
            "--json",
        ]
    )
    assert code == 0
    printed = capsys.readouterr().out
    summary = json.loads(printed[printed.index("{") : printed.rindex("}") + 1])
    assert summary["total"] == 2 and summary["criteria"] == ["Code Readability"]


def test_batch_with_no_rows_errors(tmp_path, capsys):
    data = _export(tmp_path, "rag")
    assert (
        main(["batch", "--input", str(data), "--output", str(tmp_path / "o.csv"), "--limit", "0"])
        == 2
    )
    assert "no rows" in capsys.readouterr().err


def test_datasets_validate_and_samples(tmp_path, capsys):
    data = _export(tmp_path, "safety")
    assert main(["datasets", "validate", str(data)]) == 0
    assert "kind pairwise, 5 row(s)" in capsys.readouterr().out
    assert main(["datasets", "validate", str(data), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["valid_rows"] == 5

    bad = tmp_path / "bad.csv"
    bad.write_text("text\nhello\n", encoding="utf-8")
    assert main(["datasets", "validate", str(bad)]) == 1
    assert "INVALID" in capsys.readouterr().out

    assert main(["datasets", "samples"]) == 0
    listing = capsys.readouterr().out
    assert all(name in listing for name in ("general_qa", "rag", "safety"))


def test_benchmark_a_sample_and_a_file(tmp_path, capsys):
    out = tmp_path / "rows.csv"
    assert main(["benchmark", "safety", "--output", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "Benchmark 'safety' with provider mock" in printed
    assert "system-alpha" in printed and "win rate" in printed
    assert out.exists()

    assert main(["benchmark", "general_qa", "--limit", "2", "--json"]) == 0
    printed = capsys.readouterr().out
    assert json.loads(printed[printed.index("{") : printed.rindex("}") + 1])["total"] == 2

    data = _export(tmp_path, "instruction_following")
    assert main(["benchmark", str(data), "--sample", "3", "--seed", "7"]) == 0
    assert "pointwise run: 3/3 succeeded" in capsys.readouterr().out


def _pairs(tmp_path, *outputs_a: str):
    path = tmp_path / "pairs.jsonl"
    rows = [
        {"id": str(i), "task_description": "t", "output_a": a, "output_b": "b", "human_winner": "A"}
        for i, a in enumerate(outputs_a)
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


@pytest.mark.parametrize("command", ["batch", "validate"])
def test_json_output_stays_valid_when_rows_are_skipped(command, tmp_path, capsys):
    data = _pairs(tmp_path, "a", "")
    argv = [command, "--input", str(data), "--output", str(tmp_path / "o.csv")]
    assert main([*argv, "--skip-invalid", "--json"]) == 0
    captured = capsys.readouterr()
    json.loads(captured.out)
    assert "missing required field(s): output_a" in captured.err


@pytest.mark.parametrize("command", ["batch", "validate"])
def test_a_spent_call_budget_is_named_when_a_run_stops(command, tmp_path, capsys, monkeypatch):
    def spent(self, messages):
        raise QuotaExceededError("The daily budget of 5 calls is used up.")

    monkeypatch.setattr(mock_module.MockProvider, "complete_json", spent)
    data = _pairs(tmp_path, "a")
    argv = [command, "--input", str(data), "--output", str(tmp_path / "o.csv")]
    assert main(argv) == 130
    err = capsys.readouterr().err
    assert "The daily budget of 5 calls is used up." in err
    assert "--resume" in err


@pytest.fixture
def two_calls_left(monkeypatch):
    """The provider answers two calls. Then its daily quota is used up."""
    original, calls = mock_module.MockProvider.complete_json, iter(range(2))

    def limited(self, messages):
        if next(calls, None) is None:
            raise QuotaExceededError("The daily quota is used up.")
        return original(self, messages)

    monkeypatch.setattr(mock_module.MockProvider, "complete_json", limited)


@pytest.mark.parametrize("options", [[], ["--json"]])
def test_benchmark_says_why_it_stopped_and_what_its_numbers_cover(options, two_calls_left, capsys):
    assert main(["benchmark", "general_qa", "--workers", "1", *options]) == 130
    captured = capsys.readouterr()
    assert "Stopped early: The daily quota is used up." in captured.err
    assert "2 of 6 row(s)" in captured.err
    assert "--resume" not in captured.err  # `benchmark` keeps no checkpoint
    if options:
        assert json.loads(captured.out)["interrupted"] is True
    else:
        assert "2/6 succeeded" in captured.out


def test_a_stopped_batch_without_a_checkpoint_does_not_offer_to_resume(
    two_calls_left, tmp_path, capsys
):
    data = _pairs(tmp_path, "a", "aa", "aaa")
    argv = ["batch", "--input", str(data), "--output", str(tmp_path / "o.csv"), "--workers", "1"]
    assert main([*argv, "--no-checkpoint"]) == 130
    err = capsys.readouterr().err
    assert "Stopped early: The daily quota is used up." in err
    assert "2 of 3 row(s)" in err
    assert "--resume" not in err


def test_an_interrupted_benchmark_says_what_its_numbers_cover(capsys, monkeypatch):
    original = DatasetRunner.run

    def interrupted(self, records):  # as after Ctrl+C: there is no reason to name
        report = original(self, records[:1])
        report.total, report.interrupted = len(records), True
        return report

    monkeypatch.setattr(DatasetRunner, "run", interrupted)
    assert main(["benchmark", "general_qa"]) == 130
    err = capsys.readouterr().err
    assert "1 of 6 row(s)" in err
    assert "Stopped early" not in err


def test_benchmark_exits_1_when_rows_failed(capsys, monkeypatch):
    def down(self, messages):
        raise ProviderError("down", retryable=False)

    monkeypatch.setattr(mock_module.MockProvider, "complete_json", down)
    assert main(["benchmark", "general_qa", "--limit", "2"]) == 1
    captured = capsys.readouterr()
    assert "0/2 succeeded, 2 failed" in captured.out
    assert "--resume" not in captured.err


@pytest.mark.parametrize("command,calls", [("batch", 2), ("validate", 4)])
def test_max_calls_stops_a_run_that_resume_then_finishes(command, calls, tmp_path, capsys):
    data, out = _pairs(tmp_path, "a", "aa", "aaa"), tmp_path / "o.jsonl"
    argv = [command, "--input", str(data), "--output", str(out), "--max-calls", str(calls)]
    assert main(argv) == 130  # validate spends two calls per pair
    captured = capsys.readouterr()
    assert f"--max-calls budget of {calls}" in captured.err
    assert "2 ok, 0 failed" in captured.out or "Wrote 2 verdict(s)" in captured.out
    assert main([*argv, "--resume"]) == 0
    assert len(out.read_text("utf-8").splitlines()) == 3


def test_max_calls_must_be_positive(tmp_path, capsys):
    argv = ["batch", "--input", "x.csv", "--output", "y.csv", "--max-calls", "0"]
    with pytest.raises(SystemExit):
        main(argv)
    assert "at least 1" in capsys.readouterr().err


@pytest.mark.parametrize("command", ["batch", "validate"])
def test_a_blank_experiment_name_is_refused_before_judging(command, tmp_path, capsys):
    """The rows were judged first, and then the run could not be recorded."""
    data = _pairs(tmp_path, "one", "two")
    out = tmp_path / "out.csv"
    argv = [command, "--input", str(data), "--output", str(out), "--experiment", "  "]
    assert main([*argv, "--db", str(tmp_path / "runs.db")]) == 2
    assert "--experiment" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize("value", ["0", "-1", "two"])
@pytest.mark.parametrize(
    "command",
    [
        ["batch", "--input", "x.csv", "--output", "y.csv"],
        ["rank", "--task", "t", "--candidates-file", "c.json"],
    ],
    ids=["batch", "rank"],
)
def test_workers_must_be_a_number_from_one_up(command, value, capsys):
    """-1 ended in a traceback from the thread pool, and 0 was read as the default."""
    with pytest.raises(SystemExit) as stopped:
        main([*command, "--workers", value])
    assert stopped.value.code == 2
    assert "--workers: must be a whole number, at least 1" in capsys.readouterr().err


@pytest.mark.parametrize(
    "options",
    [["--no-checkpoint", "--resume"], ["--checkpoint", "run.ck", "--no-checkpoint"]],
    ids=["resume", "checkpoint"],
)
@pytest.mark.parametrize("command", ["batch", "validate", "stress"])
def test_checkpoint_options_that_rule_each_other_out_are_refused(
    command, options, tmp_path, capsys
):
    """Both were taken before, and every row was judged again without a word."""
    data = _pairs(tmp_path, "one", "two")
    out = tmp_path / "out.csv"
    assert main([command, "--input", str(data), "--output", str(out), *options]) == 2
    assert f"use either {options[0]} or {options[-1]}" in capsys.readouterr().err
    assert not out.exists()


def test_results_that_cannot_be_written_are_refused_before_any_evaluation(
    tmp_path, capsys, monkeypatch
):
    """The file was first tried when every row was judged."""

    def never(*args, **kwargs):
        raise AssertionError("no evaluation should run")

    monkeypatch.setattr(mock_module.MockProvider, "complete_json", never)
    folder = tmp_path / "results.csv"
    folder.mkdir()
    assert main(["benchmark", "summarization", "--output", str(folder)]) == 2
    last_line = capsys.readouterr().err.splitlines()[-1]
    assert last_line.startswith("error: can't write") and "results.csv" in last_line
    # The check leaves no file behind, and an existing one as it is.
    new, old = tmp_path / "new" / "r.csv", tmp_path / "old.csv"
    old.write_text("kept", encoding="utf-8")
    for out in (new, old):
        assert main(["batch", "--input", str(tmp_path / "none.csv"), "--output", str(out)]) == 2
    assert not new.exists() and old.read_text(encoding="utf-8") == "kept"


@pytest.mark.parametrize("command", ["benchmark", "batch", "validate"])
def test_results_go_to_a_file_beside_theirs_when_it_is_taken_meanwhile(
    command, tmp_path, capsys, monkeypatch
):
    """Somebody opens the results in a spreadsheet while the rows are judged. Without a
    checkpoint, every judged row was lost then."""
    real = cli_datasets.write_outcomes

    def taken(outcomes, path):
        if Path(path).name == "out.csv":
            raise PermissionError(13, "Permission denied", str(path))
        real(outcomes, path)

    monkeypatch.setattr(cli_datasets, "write_outcomes", taken)
    out = tmp_path / "out.csv"
    data = tmp_path / "pairs.jsonl"
    rows = [
        {"task_description": "t", "output_a": f"a{i}", "output_b": "b", "human_winner": "A"}
        for i in range(3)
    ]
    data.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    argv = {
        "benchmark": ["benchmark", str(data), "--output", str(out)],
        "batch": ["batch", "--input", str(data), "--output", str(out), "--no-checkpoint"],
        "validate": ["validate", "--input", str(data), "--output", str(out), "--no-checkpoint"],
    }[command]
    assert main(argv) == 1  # judged, but not where it was asked for
    spare = tmp_path / "out.rescued.csv"
    assert len(spare.read_text(encoding="utf-8").splitlines()) == 4
    err = capsys.readouterr().err
    assert "Permission denied" in err and str(spare) in err


def test_unsupported_output_is_rejected_before_any_evaluation(tmp_path, capsys, monkeypatch):
    def never(*args, **kwargs):
        raise AssertionError("no evaluation should run")

    monkeypatch.setattr(mock_module.MockProvider, "complete_json", never)
    data = tmp_path / "qa.jsonl"
    main(["datasets", "export", "general_qa", "--output", str(data)])
    assert main(["batch", "--input", str(data), "--output", str(tmp_path / "r.txt")]) == 2
    assert "unsupported output format" in capsys.readouterr().err
    assert main(["benchmark", "safety", "--output", str(tmp_path / "r.txt")]) == 2


def test_batch_json_output_is_pure_json(tmp_path, capsys):
    data = tmp_path / "qa.jsonl"
    main(["datasets", "export", "general_qa", "--output", str(data)])
    capsys.readouterr()
    out = tmp_path / "r.csv"
    assert (
        main(["batch", "--input", str(data), "--output", str(out), "--json", "--experiment", "x"])
        == 0
    )
    captured = capsys.readouterr()
    assert json.loads(captured.out)["total"] == 6  # the whole of stdout parses
    assert "Recorded run" in captured.err and "Evaluating" in captured.err
