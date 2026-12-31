from __future__ import annotations

import json
import time

import pytest

from llm_judge.exceptions import ResponseParsingError
from llm_judge.parsing import extract_json_object, parse_judge_result, whole_text

from .conftest import make_entry, make_payload

VALID = {
    "criteria": [
        {
            "criterion": "Helpfulness",
            "output_a_score": 7,
            "output_b_score": 3,
            "output_a_explanation": "a",
            "output_b_explanation": "b",
            "winner": "A",
        }
    ],
    "overall_winner": "A",
    "overall_comment": "ok",
}


def test_parses_plain_json():
    result = parse_judge_result(json.dumps(VALID))
    assert result.overall_winner.value == "A"
    assert result.criteria[0].output_a_score == 7


def test_parses_json_wrapped_in_code_fence():
    fenced = "```json\n" + json.dumps(VALID) + "\n```"
    result = parse_judge_result(fenced)
    assert result.criteria[0].criterion == "Helpfulness"


def test_parses_json_with_leading_prose():
    noisy = "Sure, here is the judgment:\n" + json.dumps(VALID)
    result = parse_judge_result(noisy)
    assert result.overall_winner.value == "A"


def test_raises_on_non_json():
    with pytest.raises(ResponseParsingError):
        parse_judge_result("this is not json at all")


def test_raises_on_a_number_too_long_to_read():
    with pytest.raises(ResponseParsingError, match="valid JSON object"):
        parse_judge_result('{"criteria": %s}' % ("9" * 5000))


def test_raises_on_schema_mismatch():
    bad = json.dumps({"criteria": [], "overall_winner": "A"})
    with pytest.raises(ResponseParsingError) as exc:
        parse_judge_result(bad)
    assert exc.value.raw_response == bad


def test_recovers_object_despite_stray_braces_and_braces_in_strings():
    # v1 sliced from the first "{" to the last "}", which breaks on input like this.
    obj = dict(VALID, overall_comment="uses } and { inside")
    noisy = "Prefix {not json} then " + json.dumps(obj) + " trailing }"
    result = parse_judge_result(noisy)
    assert result.overall_comment == "uses } and { inside"


def test_rejects_non_finite_scores():
    bad = json.dumps(VALID).replace('"output_a_score": 7', '"output_a_score": NaN')
    with pytest.raises(ResponseParsingError):
        parse_judge_result(bad)


def test_rejects_top_level_array():
    with pytest.raises(ResponseParsingError, match="must be a JSON object"):
        parse_judge_result(json.dumps([VALID]))


def test_accepts_lenient_winner_spellings():
    data = dict(VALID, overall_winner="Tie", criteria=[dict(VALID["criteria"][0], winner=" a ")])
    result = parse_judge_result(json.dumps(data))
    assert result.overall_winner.value == "tie"
    assert result.criteria[0].winner.value == "A"


def test_missing_overall_winner_defaults_to_tie():
    data = {k: v for k, v in VALID.items() if k != "overall_winner"}
    assert parse_judge_result(json.dumps(data)).overall_winner.value == "tie"


def test_library_fields_are_never_read_from_model_output():
    data = dict(
        VALID,
        overall_score_a=0.99,
        warnings=[{"code": "x", "message": "y"}],
        metadata={"model": "spoofed"},
    )
    result = parse_judge_result(json.dumps(data))
    assert result.overall_score_a is None
    assert result.warnings == []
    assert result.metadata == {}


def _reply(score_a: int, score_b: int) -> str:
    return json.dumps(make_payload(make_entry("Helpfulness", score_a, score_b)))


@pytest.mark.parametrize(
    "wrap",
    [
        "<think>First idea: {draft} but B is right.</think>\n{final}",
        "<think>one</think> <THINKING>{draft}</THINKING> ```json\n{final}\n```",
        # Some chat templates leave out the opening tag.
        "First idea: {draft} but no.</think>\n{final}",
        "My draft was {draft}. After checking again: {final}",
        "{draft}\n\nCorrection:\n{final}\nI used {{braces}} above.",
    ],
)
def test_the_final_answer_counts_and_not_the_draft(wrap):
    raw = wrap.replace("{draft}", _reply(9, 1)).replace("{final}", _reply(2, 8))
    result = parse_judge_result(raw)
    assert (result.criteria[0].output_a_score, result.criteria[0].output_b_score) == (2, 8)


def test_a_reply_that_never_left_its_reasoning_is_no_answer():
    with pytest.raises(ResponseParsingError):
        parse_judge_result(f"<think>Perhaps {_reply(9, 1)} or")


def test_a_later_object_without_scores_does_not_replace_the_answer():
    raw = f'Result: {_reply(2, 8)} Usage: {{"tokens": 12}}'
    assert parse_judge_result(raw).criteria[0].output_b_score == 8


@pytest.mark.parametrize(
    "wrap",
    [
        "<think>B is better.</think>\n{final}",
        "Here is my judgment:\n{final}",
        "```json\n{final}\n```\nLet me know if you need more.",
        "{draft}\n\nCorrection:\n{final}",
        "<think>I first thought {draft}</think>{final} I hope this helps.",
        "I first thought {draft} but no.</think>\n{final}",
    ],
)
@pytest.mark.parametrize("tag", ["<think>", "</think>", "<THINKING>", "</thinking>"])
def test_a_tag_that_an_explanation_quotes_marks_nothing(wrap, tag):
    """The reply was cut at such a tag unless it was one bare JSON object. It was then
    refused, or the draft before it was taken for the answer."""
    final = json.loads(_reply(2, 8))
    final["criteria"][0]["output_a_explanation"] = f"Output A leaks its {tag} tag."
    raw = wrap.replace("{draft}", _reply(9, 1)).replace("{final}", json.dumps(final))
    result = parse_judge_result(raw)
    assert (result.criteria[0].output_a_score, result.criteria[0].output_b_score) == (2, 8)
    assert tag in result.criteria[0].output_a_explanation


def test_an_explanation_may_mention_the_tag():
    payload = json.loads(_reply(2, 8))
    payload["overall_comment"] = "Output A leaks its </think> tag."
    assert extract_json_object(json.dumps(payload))["overall_comment"].endswith("</think> tag.")


def test_half_a_surrogate_pair_in_a_reply_is_replaced():
    """A model can end a reply inside an emoji, or escape one half of it. The string that
    came of it is taken by no file, database or JSON response, so a judged run could not
    be recorded."""
    raw = (
        r'{"criteria": [{"criterion": "Helpfulness", "explanation": "good \ud83d"}], '
        r'"list": ["\udc00x", {"deep": ["\ud83d\ude00 ok", 7, null]}], "comment": "plain"}'
    )
    for text in (raw, f"Here is my judgment:\n{raw}\nThat is all."):
        data = extract_json_object(text)
        assert data["criteria"][0]["explanation"] == "good \ufffd"
        assert data["list"] == ["\ufffdx", {"deep": ["\U0001f600 ok", 7, None]}]
        json.dumps(data, ensure_ascii=False).encode("utf-8")


def test_whole_text_copies_only_what_it_changes_and_goes_to_any_depth():
    clean = {"a": ["x", {"b": 1.5, "c": None}], "d": "\U0001f600"}
    assert whole_text(clean) is clean
    broken = {"k\ud83d": ["x", {"b": "\udc00", "c": 7}], "z": "last"}
    assert whole_text(broken) == {"k\ufffd": ["x", {"b": "\ufffd", "c": 7}], "z": "last"}
    assert list(whole_text(broken)) == ["k\ufffd", "z"]  # the keys keep their order
    assert broken["k\ud83d"][1]["b"] == "\udc00"  # and the caller's data is as it was
    deep: list = ["\ud83d"]
    for _ in range(50_000):  # far deeper than Python recurses
        deep = [deep]
    cleaned = whole_text(deep)
    for _ in range(50_000):
        cleaned = cleaned[0]
    assert cleaned == ["\ufffd"]


@pytest.mark.parametrize(
    "reply",
    [
        "```json\n{body}\n```",
        "```JSON {body} ```",
        "```\n{body}```",
        "```json\n{body}",  # the end of the fence was cut off
        "  ```json\n\n{body}\n\n```  \n",
    ],
)
def test_a_code_fence_of_any_shape_is_removed(reply):
    result = parse_judge_result(reply.replace("{body}", json.dumps(VALID)))
    assert result.overall_winner.value == "A" and result.criteria[0].output_a_score == 7


def test_a_fenced_reply_full_of_spaces_is_read_quickly():
    """A pattern for "spaces, then the closing fence" was tried again from every space."""
    reply = "```json\n" + json.dumps(VALID)[:-1] + " " * 100_000 + "}"
    started = time.perf_counter()
    assert parse_judge_result(reply).overall_winner.value == "A"
    assert time.perf_counter() - started < 2.5  # it took 19 seconds
