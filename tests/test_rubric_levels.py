"""Criteria that say what their scores mean, and that those without are what they always were."""

from __future__ import annotations

import hashlib
import json

import pytest
from pydantic import ValidationError as PydanticValidationError

from llm_judge import Criterion, Judge, ScoreLevel
from llm_judge.cli import main
from llm_judge.config import Settings
from llm_judge.datasets import DatasetRunner, PointwiseRecord
from llm_judge.experiments import ExperimentStore, record_dataset_run, run_report
from llm_judge.pointwise import build_pointwise_system_prompt
from llm_judge.prompts import PROMPT_VERSION, build_system_prompt

from .conftest import FnProvider, make_pointwise_payload

LEVELS = {10: "Right and complete", 1: "Wrong or\n  off topic", 5: "Right but incomplete"}
RUBRIC = Criterion(name="Correctness", description="Is it right?", levels=LEVELS)
PLAIN = (
    Criterion(name="Clarity", description="Is it clear?"),
    Criterion(name="Depth", description="How deep?", scale_min=0, scale_max=5, weight=2),
)


def _prompts(*criteria: Criterion) -> list[str]:
    return [
        build_system_prompt(criteria, boundary="T", instructions="Be strict."),
        build_pointwise_system_prompt(criteria, boundary="T", with_reference=False),
        build_pointwise_system_prompt(criteria, boundary="T", with_reference=True),
    ]


def test_the_prompts_of_this_version_have_not_changed():
    """Results are compared by prompt version. If this fails, raise PROMPT_VERSION."""
    digests = [hashlib.sha256(prompt.encode()).hexdigest()[:16] for prompt in _prompts(*PLAIN)]
    assert (PROMPT_VERSION, digests) == (
        "2.1",
        ["c32d1e2aee3dce8e", "a85368ad9b5dc84e", "abd3b40f2f1f059a"],
    )


def test_a_criterion_without_levels_is_stored_as_before():
    """Checkpoints and run comparisons go by these fields."""
    assert PLAIN[0].model_dump() == {
        "name": "Clarity",
        "description": "Is it clear?",
        "scale_min": 1,
        "scale_max": 10,
        "weight": 1.0,
    }
    assert "levels" not in json.loads(PLAIN[0].model_dump_json())


def test_the_schema_of_a_written_criterion_still_names_its_fields():
    """A client generated from the OpenAPI document gets its types from this."""
    schema = Criterion.model_json_schema(mode="serialization")
    assert set(schema["properties"]) == {
        "name",
        "description",
        "scale_min",
        "scale_max",
        "weight",
        "levels",
    }
    assert schema["required"] == ["name", "description"]
    assert set(Criterion.model_json_schema()["properties"]) == set(schema["properties"])


@pytest.mark.parametrize("prompt", _prompts(RUBRIC))
def test_the_judge_reads_what_the_scores_mean(prompt):
    assert (
        "- Correctness: Is it right? Scale: integer from 1 (worst) to 10 (best).\n"
        "  What the scores mean:\n"
        "  1: Wrong or off topic\n"
        "  5: Right but incomplete\n"
        "  10: Right and complete\n"
        "  Use the other scores for outputs that fall in between.\n"
    ) in prompt


def test_nothing_falls_in_between_when_every_score_is_described():
    both = Criterion(
        name="C", description="d", scale_min=0, scale_max=1, levels={0: "Fails", 1: "Passes"}
    )
    assert "fall in between" not in _prompts(both)[0]


def test_levels_survive_storage_and_keep_a_criterion_hashable():
    stored = json.loads(RUBRIC.model_dump_json())
    assert stored["levels"][0] == {"score": 10, "description": "Right and complete"}
    assert Criterion.model_validate(stored) == RUBRIC
    assert hash(RUBRIC) != hash(RUBRIC.model_copy(update={"levels": ()}))
    assert Criterion(name="C", description="d", levels=[ScoreLevel(score=1, description="x")])


@pytest.mark.parametrize(
    "levels,problem",
    [
        ({0: "Below the scale"}, "between 1 and 10"),
        ({11: "Above it"}, "between 1 and 10"),
        ({5: "  "}, "at least 1 character"),
        ([{"score": 5, "description": "a"}, {"score": 5, "description": "b"}], "twice"),
        ({"good": "Not a number"}, "valid integer"),
    ],
)
def test_levels_that_make_no_sense_are_refused(levels, problem):
    with pytest.raises(PydanticValidationError, match=problem):
        Criterion(name="C", description="d", levels=levels)


def test_a_run_with_another_rubric_is_another_run():
    provider = FnProvider(lambda _: make_pointwise_payload(("Correctness", 5)))
    judge = Judge(provider, Settings(_env_file=None))
    records = [PointwiseRecord(id="1", task_description="t", output="o")]
    plain = RUBRIC.model_copy(update={"levels": ()})
    prints = [DatasetRunner(judge, [c]).fingerprint(records) for c in (RUBRIC, plain)]
    assert prints[0] != prints[1]


def test_the_report_of_a_run_says_what_the_scores_mean():
    provider = FnProvider(lambda _: make_pointwise_payload(("Correctness", 5)))
    judge = Judge(provider, Settings(_env_file=None))
    records = [PointwiseRecord(id="1", task_description="t", output="o")]
    with ExperimentStore(":memory:") as store:
        run = record_dataset_run(store, DatasetRunner(judge, [RUBRIC]).run(records), judge)
        assert "Scores of Correctness:" in (text := run_report(store, run.id))
    assert "5: Right but incomplete" in text


# --- criteria from a file -----------------------------------------------------------------


@pytest.fixture
def grade(mock_settings, tmp_path, capsys):
    def run(content: object, *options: str) -> tuple[int, str]:
        path = tmp_path / "criteria.json"
        path.write_text(json.dumps(content), encoding="utf-8")
        command = ["grade", "--task", "Explain DNS", "--output", "DNS maps names to addresses."]
        code = main([*command, "--criteria-file", str(path), "--json", *options])
        captured = capsys.readouterr()
        return code, captured.out if code == 0 else captured.err

    return run


def test_the_cli_reads_criteria_from_a_file(grade):
    rubric = {"name": "Rigour", "description": "Is it exact?", "levels": {"1": "No", "10": "Yes"}}
    code, out = grade([rubric, {"name": "helpfulness", "weight": 3}], "--weights", "Rigour=2")
    assert code == 0
    assert [c["criterion"] for c in json.loads(out)["criteria"]] == ["Rigour", "helpfulness"]


def test_yaml_criteria_take_their_scores_as_numbers(tmp_path, mock_settings, capsys):
    pytest.importorskip("yaml")
    path = tmp_path / "criteria.yaml"
    path.write_text("- name: Rigour\n  levels:\n    1: Not exact\n    10: Exact\n", "utf-8")
    command = ["grade", "--task", "t", "--output", "o", "--criteria-file", str(path), "--json"]
    assert main(command) == 0
    assert json.loads(capsys.readouterr().out)["criteria"][0]["criterion"] == "Rigour"


@pytest.mark.parametrize(
    "content,options,problem",
    [
        ([], (), "holds no criteria"),
        ([{"description": "nameless"}], (), "criterion 1: name"),
        ([{"name": "X"}, {"name": "Y", "scale_max": 0}], (), "criterion 2"),
        ([{"name": "X", "level": {"1": "typo"}}], (), "unknown fields: ['level']"),
        ([{"name": "X"}], ("--criteria", "Y"), "either --criteria or --criteria-file"),
        ([{"name": "X"}], ("--weights", "Y=2"), "not used: ['Y']"),
        ([{"name": "X"}, {"name": "X", "weight": 2}], (), "names a criterion more than once"),
    ],
)
def test_a_criteria_file_with_a_mistake_says_where(grade, content, options, problem):
    code, message = grade(content, *options)
    assert code == 2
    assert problem in message


def test_weights_without_criteria_are_not_ignored(mock_settings, tmp_path, capsys):
    source = tmp_path / "data.jsonl"
    source.write_text('{"task_description": "t", "output": "o"}\n', "utf-8")
    command = ["batch", "--input", str(source), "--output", str(tmp_path / "out.csv")]
    assert main([*command, "--weights", "Helpfulness=2"]) == 2
    assert "--weights needs --criteria" in capsys.readouterr().err
