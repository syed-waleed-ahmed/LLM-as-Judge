from __future__ import annotations

import io
import json
import logging
import sys
from types import SimpleNamespace

import pytest

import llm_judge.config as config_module
import llm_judge.judge as judge_module
import llm_judge.providers.registry as registry
from llm_judge import __version__
from llm_judge.cli import main
from llm_judge.cli.common import CliError
from llm_judge.cli.output import (
    for_a_terminal,
    json_text,
    make_console_safe,
    over_the_line,
    print_judgment,
)
from llm_judge.config import Settings
from llm_judge.criteria import resolve_criterion
from llm_judge.models import Criterion, CriterionScore, EvaluationWarning, JudgeResult, Winner
from llm_judge.providers.base import ProviderHealth

from .conftest import FakeProvider, SlotAwareProvider, by_quality, make_pointwise_payload


class _FakeJudge:
    """Stand-in for Judge that records inputs and returns a fixed result."""

    last_kwargs = None
    last_settings = None

    provider = SimpleNamespace(name="fake", model="fake")

    def __init__(self, *args, settings=None, **kwargs):
        self.settings = settings
        _FakeJudge.last_settings = settings

    def resolve_criteria(self, criteria):
        items = [criteria] if isinstance(criteria, (str, Criterion)) else criteria
        return [c if isinstance(c, Criterion) else resolve_criterion(c) for c in items]

    def evaluate(self, task_description, output_a, output_b, criteria, **kwargs):
        _FakeJudge.last_kwargs = {
            "task": task_description,
            "output_a": output_a,
            "output_b": output_b,
            "criteria": criteria,
            **kwargs,
        }
        return JudgeResult(
            criteria=[
                CriterionScore(
                    criterion="Helpfulness",
                    output_a_score=8,
                    output_b_score=3,
                    winner=Winner.A,
                )
            ],
            overall_winner=Winner.A,
            overall_comment="A wins.",
            metadata={"model": "fake", "latency_seconds": 0.01},
        )


@pytest.fixture
def patched_judge(monkeypatch):
    monkeypatch.setattr(judge_module, "Judge", _FakeJudge)
    monkeypatch.setattr(
        config_module, "get_settings", lambda: Settings(_env_file=None, groq_api_key="k")
    )
    return _FakeJudge


def test_list_criteria(capsys):
    assert main(["list-criteria"]) == 0
    out = capsys.readouterr().out
    assert "Creativity" in out
    assert "Helpfulness" in out


def test_evaluate_summary(patched_judge, capsys):
    code = main(
        [
            "evaluate",
            "--task",
            "t",
            "--output-a",
            "a",
            "--output-b",
            "b",
            "--criteria",
            "Helpfulness",
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "Overall winner: A" in out
    assert "Helpfulness" in out


def test_evaluate_json_output(patched_judge, capsys):
    code = main(["evaluate", "--task", "t", "--output-a", "a", "--output-b", "b", "--json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["overall_winner"] == "A"


def test_evaluate_reads_from_files(patched_judge, tmp_path):
    a = tmp_path / "a.txt"
    b = tmp_path / "b.txt"
    a.write_text("from file a", encoding="utf-8")
    b.write_text("from file b", encoding="utf-8")
    code = main(["evaluate", "--task", "t", "--output-a-file", str(a), "--output-b-file", str(b)])
    assert code == 0
    assert patched_judge.last_kwargs["output_a"] == "from file a"


def test_evaluate_missing_input_errors(patched_judge):
    assert main(["evaluate", "--output-a", "a", "--output-b", "b"]) == 2


def test_mitigate_bias_flag_propagates(patched_judge):
    main(["evaluate", "--task", "t", "--output-a", "a", "--output-b", "b"])
    assert patched_judge.last_settings.mitigate_position_bias is False
    main(["evaluate", "--task", "t", "--output-a", "a", "--output-b", "b", "--mitigate-bias"])
    assert patched_judge.last_settings.mitigate_position_bias is True


def test_weights_and_candidate_models_are_passed_through(patched_judge):
    base = ["evaluate", "--task", "t", "--output-a", "a", "--output-b", "b"]
    code = main(
        [
            *base,
            "--criteria",
            "Helpfulness,Conciseness",
            "--weights",
            "Conciseness=3",
            "--model-a",
            "gpt-4o",
            "--model-b",
            "llama3.2",
        ]
    )
    assert code == 0
    kwargs = patched_judge.last_kwargs
    assert [c.weight for c in kwargs["criteria"]] == [1.0, 3.0]
    assert kwargs["candidate_a_model"] == "gpt-4o"
    assert kwargs["candidate_b_model"] == "llama3.2"


@pytest.mark.parametrize(
    "weights",
    ["Conciseness", "Conciseness=heavy", "=2", "Creativity=2", "Helpfulness=0"],
)
def test_invalid_weights_exit_with_an_error(patched_judge, weights):
    base = ["evaluate", "--task", "t", "--output-a", "a", "--output-b", "b"]
    assert main([*base, "--criteria", "Helpfulness,Conciseness", "--weights", weights]) == 2


def test_summary_shows_overall_scores_and_warnings(capsys):
    result = JudgeResult(
        criteria=[CriterionScore(criterion="C", output_a_score=8, output_b_score=3, winner="A")],
        overall_winner=Winner.A,
        overall_score_a=0.78,
        overall_score_b=0.22,
        warnings=[EvaluationWarning(code="possible_verbosity_bias", message="long")],
    )
    print_judgment(result)
    out = capsys.readouterr().out
    assert "A=0.780 B=0.220" in out
    assert "possible_verbosity_bias: long" in out


def test_batch_command(patched_judge, tmp_path, capsys):
    inp = tmp_path / "in.csv"
    inp.write_text("id,task_description,output_a,output_b\n1,t,a,b\n2,t,a,b\n", encoding="utf-8")
    out = tmp_path / "out.csv"
    code = main(["batch", "--input", str(inp), "--output", str(out), "--criteria", "Helpfulness"])
    assert code == 0
    assert out.exists()
    assert "overall_winner" in out.read_text(encoding="utf-8")


# --- grade and rank (real Judge, fake provider) -----------------------------------


@pytest.fixture
def real_judge_with(monkeypatch):
    """Run the CLI against the real Judge, with ``provider`` injected as the backend."""

    def install(provider):
        monkeypatch.setattr(
            config_module, "get_settings", lambda: Settings(_env_file=None, groq_api_key="k")
        )
        monkeypatch.setattr(
            judge_module.Judge, "_build_default_provider", staticmethod(lambda _s: provider)
        )
        return provider

    return install


def test_list_criteria_includes_reference_presets(capsys):
    main(["list-criteria"])
    out = capsys.readouterr().out
    assert "Reference criteria" in out
    assert "Correctness" in out


def test_grade_command_pointwise(real_judge_with, capsys):
    real_judge_with(FakeProvider(make_pointwise_payload(("Helpfulness", 8), feedback="Shorter.")))
    code = main(["grade", "--task", "t", "--output", "o"])
    assert code == 0
    out = capsys.readouterr().out
    assert "Pointwise grading: overall score 0.778" in out
    assert "Feedback: Shorter." in out


def test_grade_command_with_reference_uses_reference_criteria(real_judge_with, capsys, tmp_path):
    provider = real_judge_with(
        FakeProvider(
            make_pointwise_payload(
                ("Correctness", 9), ("Completeness", 4), missing=["the year"], unsupported=[]
            )
        )
    )
    ref = tmp_path / "ref.txt"
    ref.write_text("It happened in 1969.", encoding="utf-8")
    code = main(["grade", "--task", "t", "--output", "It happened.", "--reference-file", str(ref)])
    assert code == 0
    out = capsys.readouterr().out
    assert "Reference grading" in out
    assert "Missing information:\n  - the year" in out
    assert "token F1" in out
    assert "Correctness" in provider.messages[0][0]["content"]


def test_grade_command_json(real_judge_with, capsys):
    real_judge_with(FakeProvider(make_pointwise_payload(("Helpfulness", 8))))
    main(["grade", "--task", "t", "--output", "o", "--json"])
    assert json.loads(capsys.readouterr().out)["mode"] == "pointwise"


def test_rank_command(real_judge_with, capsys, tmp_path):
    real_judge_with(SlotAwareProvider(by_quality))
    candidates = tmp_path / "c.json"
    candidates.write_text(
        json.dumps(
            [
                {"id": "small", "output": "weak", "model": "llama3.2:1b"},
                {"id": "large", "output": "best"},
                {"id": "mid", "output": "good"},
            ]
        ),
        encoding="utf-8",
    )
    code = main(["rank", "--task", "t", "--candidates-file", str(candidates)])
    assert code == 0
    out = capsys.readouterr().out
    assert out.index("1. large") < out.index("2. mid") < out.index("3. small")
    assert "W-L-T 2-0-0" in out


def test_rank_command_accepts_a_mapping_and_json_output(real_judge_with, capsys, tmp_path):
    real_judge_with(SlotAwareProvider(by_quality))
    candidates = tmp_path / "c.json"
    candidates.write_text(json.dumps({"a": "best", "b": "weak"}), encoding="utf-8")
    main(["rank", "--task", "t", "--candidates-file", str(candidates), "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["leaderboard"][0]["candidate"] == "a"


def test_rank_command_refuses_a_candidate_without_an_output(real_judge_with, capsys, tmp_path):
    provider = SlotAwareProvider(by_quality)
    real_judge_with(provider)
    candidates = tmp_path / "c.json"
    items = [{"id": "a", "output": "best"}, {"id": "b", "output": None}]
    candidates.write_text(json.dumps(items), encoding="utf-8")
    assert main(["rank", "--task", "t", "--candidates-file", str(candidates)]) == 2
    assert "candidate 'b'" in capsys.readouterr().err
    assert provider.calls == 0


def test_rank_command_reads_candidates_saved_with_a_byte_order_mark(
    real_judge_with, capsys, tmp_path
):
    real_judge_with(SlotAwareProvider(by_quality))
    candidates = tmp_path / "c.json"
    candidates.write_text(json.dumps({"a": "best", "b": "weak"}), encoding="utf-8-sig")
    assert main(["rank", "--task", "t", "--candidates-file", str(candidates), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["leaderboard"][0]["candidate"] == "a"


def test_text_files_are_read_without_their_byte_order_mark(real_judge_with, tmp_path):
    provider = FakeProvider(make_pointwise_payload(("Correctness", 8), ("Completeness", 8)))
    real_judge_with(provider)
    args = ["grade"]
    for name in ("task", "output", "reference", "instructions"):
        path = tmp_path / f"{name}.txt"
        path.write_text(f"The {name}.", encoding="utf-8-sig")
        args += [f"--{name}-file", str(path)]
    assert main(args) == 0
    prompt = "".join(message["content"] for message in provider.messages[0])
    assert "The instructions." in prompt and "The reference." in prompt
    assert "\ufeff" not in prompt


def test_text_files_that_cannot_be_read_exit_with_an_error(tmp_path, capsys):
    latin = tmp_path / "answer.txt"
    latin.write_bytes("café".encode("cp1252"))
    for path, reason in ((latin, "not UTF-8 text"), (tmp_path, "can't read")):
        assert main(["grade", "--task", "t", "--output-file", str(path)]) == 2
        error = capsys.readouterr().err
        assert error.startswith("error: ") and str(path) in error and reason in error


@pytest.mark.parametrize(
    "content",
    [
        "not json",
        json.dumps([1, 2]),
        json.dumps([{"id": "x"}, {"id": "x"}]),
        pytest.param('{"x": %s}' % ("1" * 5000), id="number too long to read"),
    ],
)
def test_rank_command_rejects_bad_candidate_files(real_judge_with, tmp_path, content):
    real_judge_with(FakeProvider("{}"))
    path = tmp_path / "c.json"
    path.write_text(content, encoding="utf-8")
    assert main(["rank", "--task", "t", "--candidates-file", str(path)]) == 2


# --- providers, health, version, --provider ---------------------------------------


@pytest.fixture
def keyless_settings(monkeypatch):
    monkeypatch.setattr(config_module, "get_settings", lambda: Settings(_env_file=None))


def test_mock_provider_runs_end_to_end_without_a_key(keyless_settings, capsys):
    code = main(
        [
            "--provider",
            "mock",
            "evaluate",
            "--task",
            "Explain what an API is",
            "--output-a",
            "An API lets two programs talk to each other through a defined contract.",
            "--output-b",
            "Interface.",
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "Overall winner: A" in out
    assert "not an LLM" in out


def test_missing_key_error_suggests_the_mock_provider(keyless_settings, capsys):
    code = main(["evaluate", "--task", "t", "--output-a", "a", "--output-b", "b"])
    assert code == 2
    assert "--provider mock" in capsys.readouterr().err


def test_providers_command_lists_status(keyless_settings, capsys):
    assert main(["providers"]) == 0
    out = capsys.readouterr().out
    assert "* groq" in out and "not configured" in out
    assert "mock" in out and "NOT an LLM" in out


def test_health_command(keyless_settings, capsys, monkeypatch):
    assert main(["--provider", "mock", "health"]) == 0
    assert "OK" in capsys.readouterr().out

    class Unhealthy:
        model = "m"

        def health(self):
            return ProviderHealth(False, "x", "m", "down")

    class NoHealth:
        model = "m"

    monkeypatch.setattr(registry, "build_provider", lambda s: Unhealthy())
    assert main(["health"]) == 1
    monkeypatch.setattr(registry, "build_provider", lambda s: NoHealth())
    assert main(["health"]) == 0
    assert "no health check" in capsys.readouterr().out


def test_a_health_check_that_raises_is_a_failed_check(keyless_settings, capsys, monkeypatch):
    """It ended the command with a traceback."""

    class Broken:
        name, model = "plugin", "m"

        def health(self):
            raise TypeError("'NoneType' object is not iterable")

    monkeypatch.setattr(registry, "build_provider", lambda s: Broken())
    assert main(["health"]) == 1
    assert "plugin (m): FAILED" in capsys.readouterr().out


def test_unknown_provider_exits_with_an_error(keyless_settings, capsys):
    assert main(["--provider", "nope", "health"]) == 2
    assert "Unknown provider" in capsys.readouterr().err


def test_an_invalid_setting_exits_with_an_error_that_names_it(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)  # no developer .env
    monkeypatch.setattr(config_module, "get_settings", Settings)
    monkeypatch.setenv("JUDGE_TEMPERATURE", "5")
    monkeypatch.setenv("JUDGE_MAX_RETRIES", "sk-secret")
    assert main(["evaluate", "--task", "t", "--output-a", "a", "--output-b", "b"]) == 2
    error = capsys.readouterr().err
    assert error.startswith("error: invalid settings: ")
    assert "JUDGE_TEMPERATURE: Input should be less than or equal to 2" in error
    assert "JUDGE_MAX_RETRIES: " in error
    assert "sk-secret" not in error  # the value could be a key put in the wrong place


def test_version_command(capsys):
    assert main(["version"]) == 0
    assert __version__ in capsys.readouterr().out


def test_cli_usage_errors_exit_2_and_respect_log_level(mock_settings, capsys, monkeypatch):
    long_name = "x" * 200
    args = ["evaluate", "--task", "t", "--output-a", "a", "--output-b", "b"]
    assert main([*args, "--criteria", long_name]) == 2
    assert "Invalid criterion" in capsys.readouterr().err

    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    main(["version"])
    assert logging.getLogger("llm_judge").level == logging.DEBUG


# --- console encoding (cp1252 is a common one on Windows) --------------------------


def _cp1252_stream():
    return io.TextIOWrapper(io.BytesIO(), encoding="cp1252")


def test_console_safe_stream_survives_unencodable_characters():
    stream = _cp1252_stream()
    make_console_safe(stream)
    print("narrow\u202fno-break space", file=stream)  # would raise UnicodeEncodeError
    stream.flush()
    assert stream.buffer.getvalue().rstrip() == b"narrow?no-break space"


def test_json_output_is_lossless_on_non_utf8_consoles(monkeypatch):
    monkeypatch.setattr("sys.stdout", _cp1252_stream())
    escaped = json_text({"t": "a\u202fb"})
    assert r"a\u202fb" in escaped and "\u202f" not in escaped
    monkeypatch.setattr("sys.stdout", io.TextIOWrapper(io.BytesIO(), encoding="utf-8"))
    assert "a\u202fb" in json_text({"t": "a\u202fb"})


# --- control characters on a terminal ---------------------------------------------

ESC, BEL = "\x1b", "\x07"


class _Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


def _dataset_with_escape_sequences(tmp_path):
    clear_screen, window_title = f"{ESC}[2J{ESC}[H", f"{ESC}]0;x{BEL}"
    row = {"task_description": "t", "output": "o", "id": "r1" + clear_screen}
    row["note" + window_title] = 1
    path = tmp_path / "d.jsonl"
    path.write_text(f"{json.dumps(row)}\n{json.dumps(row)}\n", encoding="utf-8")
    return path


def test_a_terminal_shows_the_control_characters_of_a_dataset_instead_of_obeying_them(
    tmp_path, monkeypatch
):
    out, err = _Terminal(), _Terminal()
    monkeypatch.setattr("sys.stdout", out)
    monkeypatch.setattr("sys.stderr", err)
    assert main(["datasets", "validate", str(_dataset_with_escape_sequences(tmp_path))]) == 1
    shown = out.getvalue() + err.getvalue()
    assert ESC not in shown and BEL not in shown
    assert r"r1\x1b[2J\x1b[H" in shown and r"note\x1b]0;x\x07" in shown
    assert sys.stdout is out and sys.stderr is err  # put back when the command ends


def test_output_for_a_file_or_another_program_stays_as_it_is(tmp_path, capsys):
    assert main(["datasets", "validate", str(_dataset_with_escape_sequences(tmp_path))]) == 1
    captured = capsys.readouterr()
    assert f"r1{ESC}[2J{ESC}[H" in captured.out + captured.err


@pytest.mark.parametrize(
    ("text", "shown"),
    [
        ("a\x1b[2Jb", r"a\x1b[2Jb"),
        ("bell\x07", r"bell\x07"),
        ("over\rdrawn", r"over\rdrawn"),
        ("\rfrom the start", r"\rfrom the start"),
        ("back\x08space", r"back\x08space"),
        ("del\x7f", r"del\x7f"),
        ("one byte csi\x9b2J", r"one byte csi\x9b2J"),
        ("line\u2028separator", r"line\u2028separator"),
        ("two\nlines", "two\nlines"),
        ("windows\r\nlines", "windows\r\nlines"),
        ("a\ttab", "a\ttab"),
        ("na\u00efve caf\u00e9 \u2713 \u65e5\u672c", "na\u00efve caf\u00e9 \u2713 \u65e5\u672c"),
    ],
)
def test_what_a_terminal_shows(text, shown):
    terminal = _Terminal()
    print(text, end="", file=for_a_terminal(terminal))
    assert terminal.getvalue() == shown


def test_lines_written_together_are_spelled_out_too():
    terminal = _Terminal()
    for_a_terminal(terminal).writelines([f"a{ESC}[2J\n", "b\n"])
    assert terminal.getvalue() == "a\\x1b[2J\nb\n"


def test_only_a_terminal_gets_a_stand_in():
    stream, closed = io.StringIO(), io.StringIO()
    closed.close()
    assert for_a_terminal(stream) is stream
    assert for_a_terminal(closed) is closed
    assert for_a_terminal(_Terminal()).encoding is None  # everything else is the terminal's


def test_the_progress_line_is_still_drawn_over_the_last_one():
    terminal, piped = _Terminal(), io.StringIO()
    for stream in (for_a_terminal(terminal), piped):
        over_the_line("  1/2 done", stream)
        over_the_line("  2/2 done", stream)
    assert terminal.getvalue() == piped.getvalue() == "\r  1/2 done\r  2/2 done"


def test_an_error_on_a_terminal_is_spelled_out_and_the_web_server_keeps_its_colours(monkeypatch):
    seen = {}

    def serve(args):
        seen["serve"] = sys.stdout
        return 0

    def version(args):
        seen["version"] = sys.stdout
        raise CliError(f"no such file: a{ESC}[2Jb")

    monkeypatch.setattr("llm_judge.cli.service._serve", serve)
    monkeypatch.setattr("llm_judge.cli.service._version", version)
    out, err = _Terminal(), _Terminal()
    monkeypatch.setattr("sys.stdout", out)
    monkeypatch.setattr("sys.stderr", err)
    assert main(["serve"]) == 0 and main(["version"]) == 2
    assert seen["serve"] is out and seen["version"] is not out
    assert err.getvalue() == "error: no such file: a\\x1b[2Jb\n"
    assert sys.stdout is out and sys.stderr is err
