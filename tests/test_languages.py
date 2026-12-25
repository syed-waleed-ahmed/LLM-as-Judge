"""Token F1 and the length checks for text that is written without spaces between words."""

from __future__ import annotations

import unicodedata

import pytest
from hypothesis import given
from hypothesis import strategies as st

from llm_judge.datasets import PairwiseRecord, RowOutcome
from llm_judge.diagnostics import verbosity_warning
from llm_judge.human_agreement import measure_human_agreement
from llm_judge.metrics import exact_match, token_f1, tokenize
from llm_judge.models import CriterionScore, JudgeResult, Winner

# --- Chinese, Japanese and Thai -----------------------------------------------------------------


@pytest.mark.parametrize(
    "answer,reference",
    [
        ("日本的首都是东京。", "东京是日本的首都。"),
        ("日本の首都は東京です。", "東京は日本の首都です。"),
        ("เมืองหลวงของญี่ปุ่นคือโตเกียว", "โตเกียวคือเมืองหลวงของญี่ปุ่น"),
    ],
)
def test_the_same_words_in_another_order_score_1(answer, reference):
    assert token_f1(answer, reference) == 1.0
    assert not exact_match(answer, reference)


def test_f1_measures_how_much_of_the_text_is_shared():
    assert token_f1("东京很大", "东京很美") == 0.75
    assert token_f1("猫", "犬") == 0.0


@pytest.mark.parametrize(
    "text,tokens",
    [
        ("GPT-4 模型", ["gpt", "4", "模", "型"]),
        ("GPT-4模型v2です", ["gpt", "4", "模", "型", "v2", "で", "す"]),
        ("ใช้ GPT-4", ["ใ", "ช้", "gpt", "4"]),
        ("서울은 首都", ["서울은", "首", "都"]),
        ("「東京」・大阪、2025年。", ["東", "京", "大", "阪", "2025", "年"]),
        ("時々コーヒー", ["時", "々", "コ", "ー", "ヒ", "ー"]),
        ("ｱｲｽ 𠮷野家", ["ｱ", "ｲ", "ｽ", "𠮷", "野", "家"]),
    ],
)
def test_every_character_is_a_token_and_other_words_stay_whole(text, tokens):
    assert tokenize(text) == tokens


def test_spaces_do_not_matter_between_such_characters():
    assert exact_match("GPT-4 模型", "GPT-4模型")


def test_vowel_signs_and_accents_stay_on_their_letter():
    assert tokenize("ที่นี่") == ["ที่", "นี่"]
    assert token_f1("กิน", "กัน") == 0.5  # "eat" and "each other" share one letter
    assert tokenize("か\u3099") == ["が"]  # stored as a letter and its accent
    assert tokenize("あ\u3099い") == ["あ\u3099", "い"]  # has no single-character form


@pytest.mark.parametrize(
    "short,long",
    [
        ("东京。", "东京是日本的首都。" * 20),
        ("東京です。", "東京は日本の首都です。" * 20),
        ("โตเกียว", "โตเกียวคือเมืองหลวงของญี่ปุ่น" * 20),
        ("用 GPT-4", "GPT-4 是一个大型语言模型。" * 20),
    ],
)
def test_a_much_longer_winner_is_flagged(short, long):
    warning = verbosity_warning(short, long, Winner.B, ratio_threshold=2.0)
    assert warning is not None and warning.candidate == "B"
    assert verbosity_warning(short, long, Winner.A, ratio_threshold=2.0) is None


def test_answers_of_a_similar_length_are_not_flagged():
    # Spaces and punctuation don't add to the length: 7 characters each.
    assert verbosity_warning("东 京 是 首 都 城 市", "东京，是首都城市！", Winner.A, 1.1) is None


def test_the_longer_answer_is_found_for_the_length_check():
    def outcome(row: int, winner: Winner, output_a: str, output_b: str) -> RowOutcome:
        record = PairwiseRecord(
            id=str(row),
            task_description="t",
            output_a=output_a,
            output_b=output_b,
            human_winner="A",
        )
        score = CriterionScore(
            criterion="Helpfulness", output_a_score=5, output_b_score=5, winner=winner
        )
        result = JudgeResult(criteria=[score], overall_winner=winner)
        return RowOutcome(id=record.id, kind="pairwise", record=record, ok=True, result=result)

    short, long = "东京。", "东京是日本的首都。"
    length = measure_human_agreement(
        [outcome(0, Winner.A, long, short), outcome(1, Winner.B, short, long)]
    ).length
    assert length is not None and length.votes == 2
    assert length.judge_longer_rate.value == 1.0
    assert length.human_longer_rate.value == 0.5


# --- every other script stays as it was ---------------------------------------------------------


@pytest.mark.parametrize(
    "text,tokens",
    [
        ("Don't re-run state_of_the_art!", ["don", "t", "re", "run", "state_of_the_art"]),
        ("Größe: 3,5 €", ["grösse", "3", "5"]),
        ("यह दिन है", ["यह", "दिन", "है"]),
        ("서울은 한국의 수도이다.", ["서울은", "한국의", "수도이다"]),
        ("القاهرة عاصمة مصر", ["القاهرة", "عاصمة", "مصر"]),
        ("Москва — столица", ["москва", "столица"]),
        ("ວຽງຈັນ ລາວ", ["ວຽງຈັນ", "ລາວ"]),
        ("ភ្នំពេញ កម្ពុជា", ["ភ្នំពេញ", "កម្ពុជា"]),
        ("ရန်ကုန် မြန်မာ", ["ရန်ကုန်", "မြန်မာ"]),
        ("฿100 👍", ["100"]),
    ],
)
def test_words_of_other_scripts(text, tokens):
    assert tokenize(text) == tokens


def _spaced_script(char: str) -> bool:
    name = unicodedata.name(char, "")
    return not any(script in name for script in ("CJK", "IDEOGRAPH", "GANA", "KATAKANA", "THAI"))


def _tokens_before(text: str) -> list[str]:
    """The rule of 2.6.1: words end at spaces and punctuation, in every script."""
    text = unicodedata.normalize("NFC", text.casefold())
    kept = "".join(
        char
        if char.isalnum()
        or char == "_"
        or (unicodedata.category(char) in ("Mn", "Mc") and not "\ufe00" <= char <= "\ufe0f")
        else " "
        for char in text
    )
    return [word for word in kept.split() if any(c.isalnum() or c == "_" for c in word)]


@given(st.text(st.characters(exclude_categories=["Cs"]).filter(_spaced_script)))
def test_tokens_of_other_scripts_are_the_same_as_before(text):
    assert tokenize(text) == _tokens_before(text)


@pytest.mark.parametrize(
    "short,ratio",
    [
        ("well-known state-of-the-art", "5.0x"),  # two words, as they are written
        ("👍", "10.0x"),
        ("서울은 수도", "5.0x"),
    ],
)
def test_the_length_of_other_text_is_still_counted_in_words(short, ratio):
    warning = verbosity_warning("one-word " * 10, short, Winner.A, ratio_threshold=2.0)
    assert warning is not None and f"is {ratio} longer" in warning.message


def test_different_hindi_words_are_different():
    assert not exact_match("दिन", "दान")
    assert tokenize("यह दिन है") == ["यह", "दिन", "है"]


def test_an_accent_counts_the_same_however_it_is_stored():
    assert exact_match("caf\u00e9", "cafe\u0301")
    assert tokenize("Cafe\u0301 ❤️ ok") == ["caf\u00e9", "ok"]
