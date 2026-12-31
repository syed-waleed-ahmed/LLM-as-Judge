"""Datasets: readers, validation, records, runner (checkpoint/resume), summary, samples."""

from __future__ import annotations

import csv
import json
import re
import threading
import time

import pytest

from llm_judge.config import Settings
from llm_judge.datasets import (
    SAMPLE_DATASETS,
    DatasetError,
    DatasetRunner,
    PairwiseRecord,
    PointwiseRecord,
    ReferenceRecord,
    dataset_fingerprint,
    infer_kind,
    iter_rows,
    load_dataset,
    load_rows,
    load_sample,
    read_checkpoint,
    record_fingerprint,
    sample_records,
    sample_text,
    split_records,
    summarize,
    validate_dataset,
    validation,
    write_outcomes,
)
from llm_judge.datasets import io as dataset_io
from llm_judge.datasets.records import canonical_columns
from llm_judge.datasets.runner import clear_checkpoint, delete_checkpoint
from llm_judge.datasets.samples import get_sample
from llm_judge.datasets.validation import ensure_single_kind
from llm_judge.exceptions import ProviderError
from llm_judge.judge import Judge
from llm_judge.providers import CallBudget, MockProvider, QuotaProvider

from .conftest import (
    FakeProvider,
    FnProvider,
    make_entry,
    make_payload,
    make_pointwise_payload,
    pairwise_records,
    single_output,
    slots,
)


def _settings(**overrides) -> Settings:
    return Settings(_env_file=None, **overrides)


def _write(path, text: str):
    path.write_text(text, encoding="utf-8")
    return path


def _jsonl(path, rows: list[dict]):
    return _write(path, "".join(json.dumps(r) + "\n" for r in rows))


PAIR = {"task_description": "t", "output_a": "a", "output_b": "b"}


# --- readers ------------------------------------------------------------------------------


def test_reads_csv_jsonl_json_and_yaml(tmp_path):
    csv_path = _write(tmp_path / "d.csv", "task_description,output_a,output_b\nt,a,b\n")
    jsonl = _jsonl(tmp_path / "d.jsonl", [PAIR])
    as_list = _write(tmp_path / "d.json", json.dumps([PAIR]))
    wrapped = _write(tmp_path / "w.json", json.dumps({"records": [PAIR]}))
    yaml_path = _write(tmp_path / "d.yaml", "- task_description: t\n  output_a: a\n  output_b: b\n")
    for path in (csv_path, jsonl, as_list, wrapped, yaml_path):
        assert list(iter_rows(path)) == [PAIR], path.name


@pytest.mark.parametrize(
    "name,content,message",
    [
        ("d.txt", "x", "Unsupported dataset format"),
        ("d.jsonl", '{"a": 1}\nnot json\n', "line 2: invalid JSON"),
        ("d.jsonl", "[1, 2]\n", "line 1: expected a JSON object"),
        ("d.json", '{"rows": []}', "expected a list of records"),
        ("d.json", "[1]", "record 1 is not an object"),
        ("d.json", "{broken", "invalid JSON"),
        ("d.yaml", "a: [unclosed", "invalid YAML"),
        # Well-formed, but Python can't hold the value.
        ("d.jsonl", '{"id": %s}\n' % ("1" * 5000), "line 1: invalid JSON"),
        ("d.json", '[{"id": %s}]' % ("1" * 5000), "invalid JSON"),
        ("d.yaml", "- {id: %s}" % ("1" * 5000), "invalid YAML"),
        ("d.yaml", "- {task_description: 2024-13-45}", "invalid YAML"),
        ("d.csv", "a,b\n1,2,3\n", "too many values"),
    ],
)
def test_reader_errors(tmp_path, name, content, message):
    with pytest.raises(DatasetError, match=message):
        list(iter_rows(_write(tmp_path / name, content)))


def test_half_an_emoji_in_a_row_is_read_as_a_broken_character(tmp_path):
    """In the task it was "not a valid string"; in the model name, a traceback."""
    half = "\ud83d"
    row = {"id": f"r{half}", "task_description": f"t {half}", "output": "o", "model": half}
    path = _jsonl(tmp_path / "d.jsonl", [row])
    assert half not in path.read_text(encoding="utf-8")  # it is an escape in the file
    records, report = load_dataset(path, settings=_settings())
    assert report.ok
    record = records[0]
    assert (record.id, record.task_description, record.model) == ("r\ufffd", "t \ufffd", "\ufffd")
    assert PairwiseRecord(id="1", task_description="t", output_a=half, output_b="b").output_a == (
        "\ufffd"
    )


def test_reader_limits(tmp_path):
    path = _jsonl(tmp_path / "d.jsonl", [PAIR] * 5)
    with pytest.raises(DatasetError, match="JUDGE_MAX_DATASET_BYTES"):
        list(iter_rows(path, max_bytes=10))
    with pytest.raises(DatasetError, match="more than 3 rows"):
        list(iter_rows(path, max_rows=3))
    with pytest.raises(DatasetError, match="not found"):
        list(iter_rows(tmp_path / "missing.csv"))


def test_empty_csv_yields_nothing(tmp_path):
    assert list(iter_rows(_write(tmp_path / "e.csv", ""))) == []


def test_yaml_aliases_are_rejected(tmp_path):
    bomb = 'a: &a ["x","x","x","x","x","x","x","x","x","x"]\nb: &b [*a,*a,*a,*a,*a,*a,*a,*a]\n'
    path = tmp_path / "bomb.yaml"
    path.write_text(bomb + "records:\n  - {task_description: t, output: *b}\n", "utf-8")
    with pytest.raises(DatasetError, match="aliases are not allowed"):
        list(iter_rows(path))


def test_non_string_yaml_keys_do_not_crash(tmp_path):
    path = tmp_path / "keys.yaml"
    path.write_text("- {task_description: t, output: o, 7: extra}\n", "utf-8")
    records, report = load_dataset(path, settings=_settings())
    assert report.ok and report.unknown_columns == ["7"]


def test_padded_column_names_are_recognised(tmp_path):
    path = tmp_path / "padded.csv"
    path.write_text("id, task_description , output\n1, Explain DNS, It maps names.\n", "utf-8")
    records, report = load_dataset(path, settings=_settings())
    assert report.ok and records[0].task_description == " Explain DNS"


def test_encoding_and_csv_size_errors_are_dataset_errors(tmp_path):
    latin = tmp_path / "latin.csv"
    latin.write_bytes("task_description,output\ncaf\xe9,ok\n".encode("cp1252"))
    with pytest.raises(DatasetError, match="not valid UTF-8"):
        list(iter_rows(latin))
    big = tmp_path / "big.csv"
    big.write_text("task_description,output\nt," + "x" * 200_000 + "\n", "utf-8")
    assert len(list(iter_rows(big))[0]["output"]) == 200_000


@pytest.mark.parametrize("name", ["rows.jsonl", "rows.json", "rows.csv"])
def test_files_saved_with_a_byte_order_mark_are_read(tmp_path, name):
    row = {"task_description": "t", "output": "o"}
    text = {
        "rows.jsonl": json.dumps(row) + "\n",
        "rows.json": json.dumps([row]),
        "rows.csv": "task_description,output\nt,o\n",
    }[name]
    path = tmp_path / name
    path.write_text(text, encoding="utf-8-sig")
    assert list(iter_rows(path)) == [row]


# --- records --------------------------------------------------------------------------------


def test_kind_inference_and_aliases():
    assert infer_kind({"output_a", "output_b", "task_description"}) == "pairwise"
    assert infer_kind({"output", "reference"}) == "reference"
    assert infer_kind({"output"}) == "pointwise"
    assert infer_kind({"text"}) is None
    assert canonical_columns(["Question", "response", "ground_truth"]) == {
        "Question": "task_description",
        "response": "output",
        "ground_truth": "reference",
    }
    # An alias never shadows a canonical column that is already present.
    assert canonical_columns(["task_description", "prompt"])["prompt"] == "prompt"


def test_a_field_name_is_recognised_in_any_case(tmp_path):
    """``ID`` and ``Reference`` were ignored columns, while ``Question`` beside them was
    read: the file was judged without its reference and without its ids."""
    assert canonical_columns(["ID", "Question", "Response", "Reference", "Human_Score"]) == {
        "ID": "id",
        "Question": "task_description",
        "Response": "output",
        "Reference": "reference",
        "Human_Score": "human_score",
    }
    # The exact name wins, and so does the first of two other spellings.
    assert canonical_columns(["Output", "output"]) == {"Output": "Output", "output": "output"}
    assert canonical_columns(["ID", "Id"]) == {"ID": "id", "Id": "Id"}
    path = _write(tmp_path / "d.csv", "ID,Question,Response,Reference\nq7,What is 2+2?,4,Four\n")
    records, report = load_dataset(path, settings=_settings())
    assert report.kind == "reference" and report.unknown_columns == []
    assert (records[0].id, records[0].reference) == ("q7", "Four")


def test_a_padded_column_is_reported_when_another_has_the_exact_name():
    for columns in (("output", " output "), (" output ", "output")):
        row = {"task_description": "t"} | {c: f"from {c!r}" for c in columns}
        records, report = load_rows([row])
        assert records[0].output == "from 'output'"
        assert report.unknown_columns == [" output "]


def test_fingerprints():
    r1 = PairwiseRecord(id="1", **PAIR)
    r2 = PairwiseRecord(id="2", **PAIR)
    assert record_fingerprint(r1) == record_fingerprint(r2)  # the id is excluded
    assert record_fingerprint(r1) != record_fingerprint(r1.model_copy(update={"output_a": "z"}))
    assert dataset_fingerprint([r1, r2]) != dataset_fingerprint([r2, r1])


def test_sampling_and_splitting_are_reproducible():
    items = list(range(100))
    sample = sample_records(items, 10, seed=3)
    assert sample == sample_records(items, 10, seed=3)
    assert sample == sorted(sample) and len(sample) == 10
    assert sample_records(items, 500) == items

    train, test = split_records(items, (0.8, 0.2), seed=1)
    assert (len(train), len(test)) == (80, 20)
    assert sorted(train + test) == items and not set(train) & set(test)
    assert split_records(items, (0.8, 0.2), seed=1) == [train, test]

    with pytest.raises(Exception, match="sum to 1"):
        split_records(items, (0.5, 0.2))
    with pytest.raises(Exception, match="non-negative"):
        sample_records(items, -1)


def test_two_aliases_for_one_field_do_not_overwrite_each_other():
    mapping = canonical_columns(["prompt", "question", "response"])
    assert mapping == {"prompt": "task_description", "question": "question", "response": "output"}
    records, report = load_dataset(
        [{"prompt": "Explain DNS", "question": "", "output": "It maps names."}],
        settings=_settings(),
    )
    assert report.ok and records[0].task_description == "Explain DNS"
    assert report.unknown_columns == ["question"]


# --- validation ----------------------------------------------------------------------------


def test_valid_dataset_report(tmp_path):
    path = _write(
        tmp_path / "d.csv",
        "id,prompt,output_a,output_b,model_a,notes\n"
        "x1,Say hi,Hello!,Hey,alpha,first\n"
        "x2,Say bye,Goodbye,Bye,alpha,\n",
    )
    records, report = load_dataset(path, settings=_settings())
    assert report.ok
    assert (report.kind, report.rows, report.valid_rows) == ("pairwise", 2, 2)
    assert report.aliases == {"prompt": "task_description"}
    assert report.unknown_columns == ["notes"]
    assert report.fingerprint == dataset_fingerprint(records)
    assert records[0] == PairwiseRecord(
        id="x1", task_description="Say hi", output_a="Hello!", output_b="Hey", model_a="alpha"
    )
    assert report.preview[0]["id"] == "x1"


def test_invalid_rows_are_reported_not_fatal(tmp_path):
    rows = [
        {"id": "ok", **PAIR},
        {"id": "dup", **PAIR, "output_a": "other"},
        {"id": "dup", **PAIR, "output_a": "another"},
        {"id": "empty", "task_description": "t", "output_a": " ", "output_b": "b"},
        {"id": "same", **PAIR},  # identical content to "ok"
        {"id": "huge", **PAIR, "output_b": "x" * 50},
    ]
    records, report = load_dataset(
        _jsonl(tmp_path / "d.jsonl", rows), settings=_settings(max_input_chars=20)
    )
    assert not report.ok
    assert [r.id for r in records] == ["ok", "same", "huge"]
    assert report.duplicate_ids == ["dup"]
    assert report.duplicate_content == [["ok", "same"]]
    assert report.error_count == 2  # missing field + duplicate id
    assert report.warning_count == 2  # duplicate content + oversized field
    assert report.issues[0].severity == "error"


def test_unknown_kind_and_explicit_kind(tmp_path):
    report = validate_dataset(_jsonl(tmp_path / "d.jsonl", [{"text": "x"}]), settings=_settings())
    assert report.kind is None and not report.ok and report.error_count == 1

    rows = [{"task_description": "t", "output": "o", "reference": "r"}]
    records, report = load_dataset(rows, kind="pointwise", settings=_settings())
    assert isinstance(records[0], PointwiseRecord) and not isinstance(records[0], ReferenceRecord)
    assert report.unknown_columns == ["reference"]
    with pytest.raises(DatasetError, match="Unknown dataset kind"):
        load_dataset(rows, kind="weird", settings=_settings())  # type: ignore[arg-type]


def test_in_memory_sources_and_limits():
    record = ReferenceRecord(id="r", task_description="t", output="o", reference="ref")
    records, report = load_dataset([record], settings=_settings())
    assert records == [record] and report.format == "python"
    with pytest.raises(DatasetError, match="More than 1 rows"):
        load_dataset([PAIR, PAIR], settings=_settings(max_dataset_rows=1))


def test_load_rows_matches_load_dataset_and_never_reads_files(tmp_path):
    rows = [PAIR, {**PAIR, "id": "second"}]
    via_rows, rows_report = load_rows(rows, settings=_settings())
    via_dataset, dataset_report = load_dataset(rows, settings=_settings())
    assert via_rows == via_dataset and rows_report == dataset_report
    with pytest.raises(DatasetError, match="Unknown dataset kind"):
        load_rows(rows, kind="weird", settings=_settings())  # type: ignore[arg-type]
    # A path is a string, never rows: load_rows refuses it instead of opening it.
    path = _jsonl(tmp_path / "d.jsonl", [PAIR])
    for value in (str(path), str(path).encode()):
        with pytest.raises(DatasetError, match="not a string"):
            load_rows(value, settings=_settings())  # type: ignore[arg-type]


def test_issue_list_is_capped(tmp_path):
    rows = [{"task_description": "t", "output": ""} for _ in range(150)]
    report = validate_dataset(rows, kind="pointwise", settings=_settings())
    assert len(report.issues) == 100 and report.issues_truncated == 50
    assert report.error_count == 150


def test_mixed_kinds_cannot_run_together():
    with pytest.raises(DatasetError, match="mixed kinds"):
        ensure_single_kind(
            [
                PairwiseRecord(id="1", **PAIR),
                PointwiseRecord(id="2", task_description="t", output="o"),
            ]
        )
    with pytest.raises(DatasetError, match="no valid records"):
        ensure_single_kind([])


def test_nested_field_values_are_rejected_not_stringified():
    records, report = load_dataset(
        [{"task_description": "t", "output": ["x"] * 3}, {"task_description": "t", "output": "ok"}],
        settings=_settings(),
    )
    assert [r.id for r in records] == ["1"]
    assert "must be text or numbers, not list" in report.issues[0].message


def test_duplicate_id_issues_report_the_original_row():
    rows = [
        {"id": "a", "task_description": "t", "output": "o"},
        {"task_description": "t"},  # invalid, so it is skipped
        {"id": "b", "task_description": "t", "output": "o"},
        {"id": "b", "task_description": "t", "output": "o2"},
    ]
    _, report = load_dataset(rows, settings=_settings())
    duplicate = next(i for i in report.issues if i.field == "id")
    assert duplicate.row == 4


# --- runner -----------------------------------------------------------------------------------


def _failing_provider(bad: set[str], payload: dict):
    def fn(messages):
        if slots(messages)[0] in bad:
            raise ProviderError("judge down", retryable=False)
        return payload

    return FnProvider(fn)


def test_runner_evaluates_pairwise_in_input_order(hermetic_settings, single_criterion_payload):
    judge = Judge(provider=FakeProvider(single_criterion_payload), settings=hermetic_settings)
    seen = []
    report = DatasetRunner(judge, max_workers=3, progress=lambda d, t: seen.append((d, t))).run(
        pairwise_records(7)
    )
    assert [o.id for o in report.outcomes] == [f"r{i}" for i in range(7)]
    assert report.succeeded == 7 and report.complete and seen[-1] == (7, 7)
    assert report.criteria == ["Helpfulness"]


def test_runner_routes_pointwise_and_reference(hermetic_settings):
    provider = FnProvider(lambda m: make_pointwise_payload(("Correctness", 8), ("Completeness", 6)))
    judge = Judge(provider=provider, settings=hermetic_settings)
    report = DatasetRunner(judge).run(
        [ReferenceRecord(id="1", task_description="t", output="o", reference="r", model="m")]
    )
    assert report.outcomes[0].result.mode == "reference"
    assert report.criteria == ["Correctness", "Completeness"]

    provider = FnProvider(lambda m: make_pointwise_payload(("Helpfulness", int(single_output(m)))))
    judge = Judge(provider=provider, settings=hermetic_settings)
    report = DatasetRunner(judge).run(
        [PointwiseRecord(id=str(i), task_description="t", output=str(i)) for i in (3, 9)]
    )
    assert [o.result.criteria[0].score for o in report.outcomes] == [3, 9]


def test_runner_isolates_failures(hermetic_settings, single_criterion_payload):
    judge = Judge(
        provider=_failing_provider({"a1"}, single_criterion_payload), settings=hermetic_settings
    )
    report = DatasetRunner(judge).run(pairwise_records(3))
    assert [o.ok for o in report.outcomes] == [True, False, True]
    assert "judge down" in report.outcomes[1].error


def test_checkpoint_resume_skips_done_and_retries_failed(
    tmp_path, hermetic_settings, single_criterion_payload
):
    checkpoint = tmp_path / "run.ckpt.jsonl"
    state = {"healthy": False}

    def recovering(messages):
        if not state["healthy"] and slots(messages)[0] == "a1":
            raise ProviderError("judge down", retryable=False)
        return single_criterion_payload

    provider = FnProvider(recovering)
    judge = Judge(provider=provider, settings=hermetic_settings)
    first = DatasetRunner(judge, checkpoint=checkpoint).run(pairwise_records(3))
    assert first.failed == 1
    assert len(checkpoint.read_text(encoding="utf-8").splitlines()) == 3

    # Starting again without --resume must not silently mix runs.
    with pytest.raises(DatasetError, match="already exists"):
        DatasetRunner(judge, checkpoint=checkpoint).run(pairwise_records(3))

    state["healthy"] = True
    before = provider.calls
    second = DatasetRunner(judge, checkpoint=checkpoint, resume=True).run(pairwise_records(3))
    assert provider.calls - before == 1  # only the failed row was re-run
    assert second.succeeded == 3 and second.resumed == 2
    assert read_checkpoint(checkpoint, "pairwise")["r1"].ok is True  # the retry appended

    before = provider.calls
    DatasetRunner(judge, checkpoint=checkpoint, resume=True, retry_failed=False).run(
        pairwise_records(4)
    )
    assert provider.calls - before == 1  # just the new row r3


def test_resume_refuses_a_different_judge_configuration(
    tmp_path, hermetic_settings, single_criterion_payload
):
    checkpoint = tmp_path / "run.ckpt.jsonl"
    judge = Judge(provider=FakeProvider(single_criterion_payload), settings=hermetic_settings)
    DatasetRunner(judge, ["Helpfulness"], checkpoint=checkpoint).run(pairwise_records(2))

    other_model = Judge(
        provider=FakeProvider(single_criterion_payload, model="another-model"),
        settings=hermetic_settings,
    )
    other_bias = Judge(
        provider=FakeProvider(single_criterion_payload),
        settings=hermetic_settings.model_copy(update={"mitigate_position_bias": True}),
    )
    attempts = [
        (other_model, ["Helpfulness"]),
        (judge, ["Conciseness"]),
        (other_bias, ["Helpfulness"]),
    ]
    for candidate, criteria in attempts:
        with pytest.raises(DatasetError, match="different judge configuration"):
            DatasetRunner(candidate, criteria, checkpoint=checkpoint, resume=True).run(
                pairwise_records(3)
            )
    # The original configuration still resumes.
    report = DatasetRunner(judge, ["Helpfulness"], checkpoint=checkpoint, resume=True).run(
        pairwise_records(3)
    )
    assert report.resumed == 2 and report.succeeded == 3


def test_the_same_model_name_on_another_server_is_another_judge(
    tmp_path, hermetic_settings, single_criterion_payload
):
    """Many local servers call whatever they serve "local"."""

    def runner(url: str | None, **options) -> DatasetRunner:
        provider = FakeProvider(single_criterion_payload, model="local")
        if url:
            provider.base_url = url
        return DatasetRunner(Judge(provider, hermetic_settings), **options)

    rows = pairwise_records(3)
    first, second = runner("http://a/v1"), runner("http://b/v1")
    assert first.fingerprint(rows) != second.fingerprint(rows)
    checkpoint = tmp_path / "run.jsonl"
    runner("http://a/v1", checkpoint=checkpoint).run(rows[:2])
    with pytest.raises(DatasetError, match="provider, server, model"):
        runner("http://b/v1", checkpoint=checkpoint, resume=True).run(rows)
    assert runner("http://a/v1", checkpoint=checkpoint, resume=True).run(rows).resumed == 2

    # A checkpoint from before the server was noted can still be resumed.
    older = tmp_path / "older.jsonl"
    runner(None, checkpoint=older).run(rows[:2])
    assert runner("http://a/v1", checkpoint=older, resume=True).run(rows).resumed == 2


@pytest.mark.parametrize("scale", [None, (0, 1)])
def test_a_cell_that_pandas_left_empty_is_empty(scale):
    empty = float("nan")
    rows = [
        {"task_description": "t", "output": "a", "model": "m", "human_score": 0.8},
        {"task_description": "t", "output": "b", "model": empty, "human_score": empty},
    ]
    records, report = load_dataset(rows, human_scale=scale)
    assert [(r.model, r.human_score) for r in records] == [("m", "0.8"), (None, None)]
    assert not report.issues
    _, report = load_dataset([{"task_description": "t", "output": empty}], kind="pointwise")
    assert "missing required field(s): output" in report.issues[0].message


def test_a_torn_checkpoint_line_does_not_break_later_resumes(
    tmp_path, hermetic_settings, single_criterion_payload
):
    checkpoint = tmp_path / "run.ckpt.jsonl"
    judge = Judge(provider=FakeProvider(single_criterion_payload), settings=hermetic_settings)
    DatasetRunner(judge, checkpoint=checkpoint).run(pairwise_records(2))
    with checkpoint.open("a", encoding="utf-8") as fh:
        fh.write('{"v": 1, "id": "r2", "kind": "pair')  # a crash mid-write
    first = DatasetRunner(judge, checkpoint=checkpoint, resume=True).run(pairwise_records(4))
    assert first.complete and first.resumed == 2
    second = DatasetRunner(judge, checkpoint=checkpoint, resume=True).run(pairwise_records(4))
    assert second.resumed == 4  # the earlier resume left a well-formed file
    assert all(line.endswith("}") for line in checkpoint.read_text("utf-8").splitlines())


def test_resume_after_a_write_cut_inside_a_character(
    tmp_path, hermetic_settings, single_criterion_payload
):
    checkpoint = tmp_path / "run.ckpt.jsonl"
    judge = Judge(provider=FakeProvider(single_criterion_payload), settings=hermetic_settings)
    DatasetRunner(judge, checkpoint=checkpoint).run(pairwise_records(2))
    with checkpoint.open("ab") as fh:
        fh.write('{"v": 1, "id": "r2", "error": "é'.encode()[:-1])
    report = DatasetRunner(judge, checkpoint=checkpoint, resume=True).run(pairwise_records(3))
    assert report.complete and report.resumed == 2
    assert set(read_checkpoint(checkpoint, "pairwise")) == {"r0", "r1", "r2"}


@pytest.mark.parametrize("left", [b"", b"\r"], ids=["after the row", "between CR and LF"])
def test_a_row_that_lost_only_its_line_break_stays_in_the_checkpoint(
    tmp_path, hermetic_settings, single_criterion_payload, left
):
    checkpoint = tmp_path / "run.ckpt.jsonl"
    provider = FakeProvider(single_criterion_payload)
    judge = Judge(provider=provider, settings=hermetic_settings)
    DatasetRunner(judge, checkpoint=checkpoint).run(pairwise_records(2))
    checkpoint.write_bytes(checkpoint.read_bytes().rstrip(b"\r\n") + left)  # a crash there
    report = DatasetRunner(judge, checkpoint=checkpoint, resume=True).run(pairwise_records(3))
    assert report.complete and report.resumed == 2 and provider.calls == 3
    # The resume reported r1 as judged, so the file must still hold it for the next start.
    assert set(read_checkpoint(checkpoint, "pairwise")) == {"r0", "r1", "r2"}
    again = DatasetRunner(judge, checkpoint=checkpoint, resume=True).run(pairwise_records(3))
    assert again.resumed == 3 and provider.calls == 3


def test_resume_refuses_changed_records(tmp_path, hermetic_settings, single_criterion_payload):
    checkpoint = tmp_path / "c.jsonl"
    judge = Judge(provider=FakeProvider(single_criterion_payload), settings=hermetic_settings)
    DatasetRunner(judge, checkpoint=checkpoint).run(pairwise_records(2))
    changed = [
        pairwise_records(2)[0],
        pairwise_records(2)[1].model_copy(update={"output_b": "edited"}),
    ]
    with pytest.raises(DatasetError, match="changed since it was checkpointed"):
        DatasetRunner(judge, checkpoint=checkpoint, resume=True).run(changed)


def test_checkpoint_robustness(tmp_path, hermetic_settings, single_criterion_payload):
    checkpoint = tmp_path / "c.jsonl"
    judge = Judge(provider=FakeProvider(single_criterion_payload), settings=hermetic_settings)
    DatasetRunner(judge, checkpoint=checkpoint).run(pairwise_records(2))
    good = checkpoint.read_text(encoding="utf-8")

    checkpoint.write_text(good + '{"id": "r9", "kin', encoding="utf-8")  # crash mid-write
    assert set(read_checkpoint(checkpoint, "pairwise")) == {"r0", "r1"}

    checkpoint.write_text("garbage\n" + good, encoding="utf-8")
    with pytest.raises(DatasetError, match="corrupt at line 1"):
        read_checkpoint(checkpoint, "pairwise")

    checkpoint.write_text(good, encoding="utf-8")
    with pytest.raises(DatasetError, match="is for a pairwise dataset"):
        read_checkpoint(checkpoint, "pointwise")


@pytest.mark.parametrize(
    "line",
    [
        "123",
        "[]",
        '{"kind": "pairwise"}',
        '{"kind": "pairwise", "id": "r0", "fingerprint": "f", "ok": true, "result": null}',
        '{"kind": "pairwise", "id": "r0", "fingerprint": "f", "ok": true, "result": [1]}',
    ],
    ids=["a number", "a list", "no id", "judged without a result", "a result that is a list"],
)
def test_a_checkpoint_line_of_another_shape_is_corrupt(
    line, tmp_path, hermetic_settings, single_criterion_payload
):
    """Each ended in an AttributeError or a KeyError, or counted as a judged row."""
    checkpoint = tmp_path / "c.jsonl"
    judge = Judge(provider=FakeProvider(single_criterion_payload), settings=hermetic_settings)
    DatasetRunner(judge, checkpoint=checkpoint).run(pairwise_records(2))
    good = checkpoint.read_text(encoding="utf-8")

    checkpoint.write_text(good + line + "\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="corrupt at line 3"):
        DatasetRunner(judge, checkpoint=checkpoint, resume=True).run(pairwise_records(3))


def test_a_stored_result_that_cannot_be_read_is_refused_with_its_row(
    tmp_path, hermetic_settings, single_criterion_payload
):
    checkpoint = tmp_path / "c.jsonl"
    judge = Judge(provider=FakeProvider(single_criterion_payload), settings=hermetic_settings)
    DatasetRunner(judge, checkpoint=checkpoint).run(pairwise_records(2))
    rows = [json.loads(x) for x in checkpoint.read_text(encoding="utf-8").splitlines()]
    rows[1]["result"]["overall_score_a"] = 7  # the scale ends at 1

    checkpoint.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    with pytest.raises(DatasetError, match="a result for record 'r1' that this version"):
        DatasetRunner(judge, checkpoint=checkpoint, resume=True).run(pairwise_records(3))


def test_stop_event_interrupts_and_resume_finishes(
    tmp_path, hermetic_settings, single_criterion_payload
):
    checkpoint = tmp_path / "c.jsonl"
    stop = threading.Event()
    judge = Judge(provider=FakeProvider(single_criterion_payload), settings=hermetic_settings)
    first = DatasetRunner(
        judge,
        max_workers=1,
        checkpoint=checkpoint,
        stop_event=stop,
        progress=lambda done, total: stop.set() if done >= 1 else None,
    ).run(pairwise_records(10))
    assert first.interrupted and not first.complete
    assert 1 <= len(first.outcomes) < 10

    second = DatasetRunner(judge, checkpoint=checkpoint, resume=True).run(pairwise_records(10))
    assert second.complete and second.succeeded == 10


def test_keyboard_interrupt_drains_in_flight_rows(hermetic_settings, single_criterion_payload):
    def fn(messages):
        if slots(messages)[0] == "a1":
            raise KeyboardInterrupt
        return single_criterion_payload

    judge = Judge(provider=FnProvider(fn), settings=hermetic_settings)
    report = DatasetRunner(judge, max_workers=1).run(pairwise_records(6))
    ids = {o.id for o in report.outcomes}
    assert report.interrupted
    assert "r0" in ids and "r1" not in ids and "r5" not in ids


def test_runner_rejects_duplicate_ids(hermetic_settings, single_criterion_payload):
    judge = Judge(provider=FakeProvider(single_criterion_payload), settings=hermetic_settings)
    with pytest.raises(DatasetError, match="unique"):
        DatasetRunner(judge).run([PairwiseRecord(id="x", **PAIR)] * 2)


def test_an_exhausted_budget_stops_the_run_with_a_reason():
    budget = CallBudget(2, name="session budget")
    judge = Judge(provider=QuotaProvider(MockProvider(), [budget]), settings=_settings())
    report = DatasetRunner(judge, max_workers=1).run(pairwise_records(6))
    assert report.interrupted and report.stop_reason and "session budget" in report.stop_reason
    # The refused rows were never judged, so they are left to resume, not reported as failed.
    assert (report.succeeded, report.failed) == (2, 0)
    assert report.succeeded == 2 and len(report.outcomes) < 6


def test_a_runner_that_stopped_itself_judges_again_at_the_next_run(tmp_path):
    budget = CallBudget(2, name="session budget")
    judge = Judge(provider=QuotaProvider(MockProvider(), [budget]), settings=_settings())
    runner = DatasetRunner(judge, max_workers=1, checkpoint=tmp_path / "rows.jsonl")
    first = runner.run(pairwise_records(4))
    assert first.interrupted and first.stop_reason and first.succeeded == 2
    budget.refund(2)  # the budget is back, as on the next day
    runner.resume = True
    second = runner.run(pairwise_records(4))
    assert second.complete and second.stop_reason is None
    assert (second.resumed, second.succeeded) == (2, 4)


def test_a_stop_that_the_caller_asked_for_holds_for_the_next_run_too():
    stop = threading.Event()
    stop.set()
    judge = Judge(provider=MockProvider(), settings=_settings())
    runner = DatasetRunner(judge, stop_event=stop)
    for _ in range(2):
        report = runner.run(pairwise_records(2))
        assert report.interrupted and not report.outcomes and stop.is_set()


def test_a_checkpoint_survives_unusual_line_separators(tmp_path):
    comment = "one\u2028two\u2029three\x85four"

    path = tmp_path / "run.checkpoint.jsonl"
    records = [PointwiseRecord(id=str(n), task_description="t", output="o") for n in range(3)]
    reply = make_pointwise_payload(("Helpfulness", 7), feedback=comment)
    judge = Judge(provider=FnProvider(lambda _m: reply), settings=Settings(_env_file=None))
    DatasetRunner(judge, checkpoint=path).run(records)

    def unreachable(_messages):
        raise AssertionError("a finished row was judged again")

    judge = Judge(provider=FnProvider(unreachable), settings=Settings(_env_file=None))
    again = DatasetRunner(judge, checkpoint=path, resume=True).run(records)
    assert [row.result.feedback for row in again.outcomes] == [comment] * 3


def test_resuming_with_another_temperature_is_refused(tmp_path):
    path = tmp_path / "run.checkpoint.jsonl"
    records = [PointwiseRecord(id="1", task_description="t", output="o")]
    provider = FnProvider(lambda _m: make_pointwise_payload(("Helpfulness", 7)))
    for temperature in (0.0, 0.7):
        judge = Judge(provider=provider, settings=Settings(_env_file=None, temperature=temperature))
        runner = DatasetRunner(judge, checkpoint=path, resume=True)
        if temperature:
            with pytest.raises(DatasetError, match="temperature"):
                runner.run(records)
        else:
            runner.run(records)


# --- writers and summary ------------------------------------------------------------------


def _mock_run(records):
    return DatasetRunner(Judge(provider=MockProvider(), settings=_settings())).run(records)


def test_write_outcomes_formats(tmp_path):
    report = _mock_run(load_sample("summarization"))
    write_outcomes(report.outcomes, tmp_path / "out.csv")
    with (tmp_path / "out.csv").open(encoding="utf-8") as fh:
        header = next(csv.reader(fh))
    assert header[:5] == ["id", "model_a", "model_b", "ok", "overall_winner"]
    assert "Helpfulness (A)" in header

    write_outcomes(report.outcomes, tmp_path / "out.jsonl")
    first = json.loads((tmp_path / "out.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert first["result"]["schema_version"] and first["id"] == "sum-1"

    reference = _mock_run(load_sample("general_qa"))
    write_outcomes(reference.outcomes, tmp_path / "ref.json")
    rows = json.loads((tmp_path / "ref.json").read_text(encoding="utf-8"))
    assert {"token_f1", "missing_information", "unsupported_claims"} <= set(rows[0])

    with pytest.raises(DatasetError, match="Unsupported output format"):
        write_outcomes(report.outcomes, tmp_path / "out.xlsx")


def test_a_criterion_named_like_a_column_keeps_its_own(tmp_path):
    """A criterion may be called "id" or "error". The row's id and its error stay what they are."""
    judge = Judge(
        provider=FnProvider(
            lambda _m: make_pointwise_payload(("id", 5), ("Error", 6), ("Helpfulness", 7))
        ),
        settings=_settings(),
    )
    records = [PointwiseRecord(id="g0", task_description="t", output="o", model="sys-x")]
    report = DatasetRunner(judge, ["id", "Error", "Helpfulness"]).run(records)
    write_outcomes(report.outcomes, tmp_path / "out.csv")
    with (tmp_path / "out.csv").open(encoding="utf-8", newline="") as fh:
        (row,) = csv.DictReader(fh)
    assert (row["id"], row["model"], row["error"]) == ("g0", "sys-x", "")
    assert (row["id (score)"], row["Error (score)"], row["Helpfulness"]) == ("5.0", "6.0", "7.0")


def test_summary_pairwise_and_graded():
    pairwise = summarize(_mock_run(load_sample("summarization")))
    assert pairwise.kind == "pairwise" and pairwise.succeeded == 5
    assert pairwise.wins_a + pairwise.wins_b + pairwise.ties == 5
    assert {m.model for m in pairwise.models} == {"system-alpha", "system-beta"}
    assert all(0 <= m.win_rate <= 1 for m in pairwise.models)
    assert set(pairwise.criteria_means["Helpfulness"]) == {"A", "B"}

    reference = summarize(_mock_run(load_sample("general_qa")))
    assert reference.mean_token_f1 is not None
    assert reference.rows_with_unsupported_claims is not None
    assert reference.models[0].mean_overall_score >= reference.models[-1].mean_overall_score

    pointwise = summarize(_mock_run(load_sample("instruction_following")))
    assert pointwise.mean_token_f1 is None and pointwise.rows_with_unsupported_claims is None


# --- samples ---------------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(SAMPLE_DATASETS))
def test_every_sample_is_valid_and_runs_offline(name):
    sample = get_sample(name)
    records, report = load_dataset(
        [json.loads(line) for line in sample_text(name).splitlines()], settings=_settings()
    )
    assert report.ok and report.kind == sample.kind
    run = DatasetRunner(Judge(provider=MockProvider(), settings=_settings()), sample.criteria).run(
        load_sample(name)
    )
    assert run.complete and run.failed == 0


def test_pairwise_samples_decouple_models_from_positions():
    for name in ("code_generation", "summarization", "safety", "customer_support"):
        slots_for_alpha = {r.model_a == "system-alpha" for r in load_sample(name)}
        assert slots_for_alpha == {True, False}, name


def test_unknown_sample():
    with pytest.raises(DatasetError, match="Unknown sample dataset"):
        get_sample("nope")


def test_resuming_with_another_input_limit_is_refused(tmp_path, single_criterion_payload):
    """Rows judged on truncated texts must not be mixed with rows judged on whole ones."""
    path = tmp_path / "run.jsonl"

    def runner(**settings):
        judge = Judge(FakeProvider(single_criterion_payload), Settings(_env_file=None, **settings))
        return DatasetRunner(judge, checkpoint=path, resume=True)

    runner().run(pairwise_records(2))
    with pytest.raises(DatasetError, match="different judge configuration"):
        runner(max_input_chars=100).run(pairwise_records(3))
    assert runner().run(pairwise_records(3)).resumed == 2


def test_a_checkpoint_from_before_the_input_limit_counted_still_resumes(
    tmp_path, single_criterion_payload
):
    """The key that 2.6.4 wrote for this judge, criteria and default settings."""
    judge = Judge(FakeProvider(single_criterion_payload), Settings(_env_file=None))
    assert (
        DatasetRunner(judge)._config_key(judge.resolve_criteria("Helpfulness"))
        == "6605566d9272c891"
    )


def test_a_stopped_run_does_not_begin_the_rows_that_waited_for_a_worker():
    """They were judged although nobody wanted them any more, which cost up to a call each."""
    stop = threading.Event()
    judged: list[str] = []

    def fn(messages):
        judged.append(slots(messages)[0])
        stop.set()
        return make_payload(make_entry("Helpfulness", 8, 3))

    judge = Judge(provider=FnProvider(fn), settings=_settings())
    report = DatasetRunner(judge, max_workers=1, stop_event=stop).run(pairwise_records(6))
    assert judged == ["a0"]
    assert [o.id for o in report.outcomes] == ["r0"] and report.interrupted


def test_a_run_stopped_during_its_last_row_is_complete():
    stop = threading.Event()

    def fn(messages):
        if slots(messages)[0] == "a2":
            stop.set()
        return make_payload(make_entry("Helpfulness", 8, 3))

    judge = Judge(provider=FnProvider(fn), settings=_settings())
    report = DatasetRunner(judge, max_workers=1, stop_event=stop).run(pairwise_records(3))
    assert report.complete and not report.interrupted


def test_two_runs_never_share_a_checkpoint(tmp_path):
    checkpoint = tmp_path / "rows.jsonl"
    refused = []

    def fn(messages):
        if not refused:
            with pytest.raises(DatasetError, match="Another run is judging these rows") as error:
                DatasetRunner(judge, checkpoint=checkpoint, resume=True).run(pairwise_records(2))
            refused.append(error)
            with pytest.raises(DatasetError, match="Another run"):
                clear_checkpoint(checkpoint)
            with pytest.raises(DatasetError, match="Another run"):
                delete_checkpoint(checkpoint)
        return make_payload(make_entry("Helpfulness", 8, 3))

    judge = Judge(provider=FnProvider(fn), settings=_settings())
    first = DatasetRunner(judge, max_workers=1, checkpoint=checkpoint).run(pairwise_records(2))
    assert first.succeeded == 2 and refused
    again = DatasetRunner(judge, checkpoint=checkpoint, resume=True).run(pairwise_records(2))
    assert again.resumed == 2
    clear_checkpoint(checkpoint)
    assert read_checkpoint(checkpoint, "pairwise") == {}
    delete_checkpoint(checkpoint)
    assert not checkpoint.exists()
    delete_checkpoint(checkpoint)  # nothing to remove is no error


def test_a_fingerprint_names_the_rows_and_how_they_are_judged():
    judge = Judge(provider=MockProvider(), settings=_settings())
    rows = pairwise_records(3)
    same = DatasetRunner(judge).fingerprint(rows)
    assert same == DatasetRunner(judge, ["Helpfulness"], max_workers=3).fingerprint(list(rows))
    labelled = [rows[0].model_copy(update={"human_winner": "A"}), *rows[1:]]
    assert same == DatasetRunner(judge).fingerprint(labelled)  # the judge never sees a label
    others = [
        DatasetRunner(judge).fingerprint(rows[:2]),
        DatasetRunner(judge).fingerprint([rows[0].model_copy(update={"id": "x"}), *rows[1:]]),
        DatasetRunner(judge).fingerprint([rows[0].model_copy(update={"output_b": "c"}), *rows[1:]]),
        DatasetRunner(judge, ["Safety"]).fingerprint(rows),
        DatasetRunner(judge, instructions="Be strict.").fingerprint(rows),
        DatasetRunner(judge.with_settings(tie_margin=0.3)).fingerprint(rows),
    ]
    assert len({same, *others}) == 7


def test_a_run_that_outlives_its_program_ends_as_interrupted(tmp_path, monkeypatch):
    """Python refuses new work while it shuts down, which ended the run with a traceback."""
    from llm_judge.datasets import runner

    class Ending(runner.ThreadPoolExecutor):
        def submit(self, fn, record, *args):
            if record.id == "r2":
                raise RuntimeError("cannot schedule new futures after interpreter shutdown")
            return super().submit(fn, record, *args)

    monkeypatch.setattr(runner, "ThreadPoolExecutor", Ending)
    judge = Judge(provider=MockProvider(), settings=_settings())
    path = tmp_path / "run.checkpoint.jsonl"
    report = DatasetRunner(judge, checkpoint=path).run(pairwise_records(5))
    assert report.interrupted and report.stop_reason is None
    assert set(read_checkpoint(path, "pairwise")) == {o.id for o in report.outcomes} <= {"r0", "r1"}


@pytest.mark.parametrize(
    "number",
    ["0x" + "F" * 5000, "0b" + "1" * 20000, ":".join(["9"] * 3000)],
    ids=["hex", "binary", "base 60"],
)
@pytest.mark.parametrize("place", ["output", "id", "human_score", "? key"])
def test_a_yaml_number_too_long_to_print_is_a_dataset_error(tmp_path, number, place):
    """YAML reads it without a limit on its digits; writing it as text was a bare ValueError."""
    pytest.importorskip("yaml")
    text = "- task_description: t\n  output: o\n"
    text += f"  ? {number}\n  : extra\n" if place == "? key" else f"  {place}: {number}\n"
    with pytest.raises(DatasetError, match="invalid YAML") as error:
        load_dataset(_write(tmp_path / "d.yaml", text), settings=_settings())
    # A newer PyYAML refuses a long base-60 number itself, in its own words.
    assert re.search("a number has too many digits|exceeded maximum", str(error.value))


def test_a_yaml_dataset_has_a_limit_on_its_values(tmp_path, monkeypatch):
    """It is read whole before its rows are counted: 1 MB of short values took 20 s and 350 MB."""
    pytest.importorskip("yaml")
    monkeypatch.setattr(dataset_io, "MAX_YAML_VALUES", 50)
    row = "- {task_description: t, output: o}\n"  # five values, and one for the list of rows
    assert len(list(iter_rows(_write(tmp_path / "kept.yaml", row * 9)))) == 9
    for name, text in [
        ("rows.yaml", row * 10),
        ("cell.yaml", "- {task_description: t, output: [" + "1," * 60 + "]}\n"),
    ]:
        with pytest.raises(DatasetError, match=f"{name} holds more than 50 values"):
            list(iter_rows(_write(tmp_path / name, text)))


def test_many_columns_are_mapped_in_linear_time():
    """Each column was looked up in a list of all columns: 60,000 took more than ten seconds."""
    columns = [f"c{n}" for n in range(60_000)] + [" output ", "Reference", "output"]
    start = time.perf_counter()
    mapping = canonical_columns(columns)
    assert time.perf_counter() - start < 2.5  # it takes a few hundredths of a second
    assert len(mapping) == 60_003 and mapping["c7"] == "c7"
    assert (mapping[" output "], mapping["Reference"]) == (" output ", "reference")


def test_rows_with_a_repeated_id_are_dropped_without_a_search_per_row(monkeypatch):
    """Each row was looked up in the list of repeated ids: 40,000 such rows took 9 seconds."""

    class Counted(list):
        searches = 0

        def __contains__(self, item: object) -> bool:
            Counted.searches += 1
            return super().__contains__(item)

    find = validation._duplicate_ids

    def counted(numbered):
        ids, issues = find(numbered)
        return Counted(ids), issues

    monkeypatch.setattr(validation, "_duplicate_ids", counted)
    rows = [{"id": str(n // 2), "task_description": "t", "output": f"o{n}"} for n in range(200)]
    rows.append({"id": "alone", "task_description": "t", "output": "o"})
    records, report = load_dataset(rows, settings=_settings())
    assert [record.id for record in records] == ["alone"] and len(report.duplicate_ids) == 100
    assert Counted.searches == 0
