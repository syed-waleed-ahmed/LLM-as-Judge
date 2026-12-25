"""Deterministic, LLM-free text metrics for reference-based evaluation.

These are cheap, reproducible baselines to read alongside LLM judgments. They
measure surface overlap, not meaning.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

from .models import ReferenceMetrics

_ASCII_TOKEN_RE = re.compile(r"\w+", re.ASCII)
_VARIATION_SELECTORS = range(0xFE00, 0xFE10)  # they style a symbol, as in most emoji

# Chinese, Japanese and Thai are written without spaces between words.
_UNSPACED = (
    r"\u0e00-\u0e7f"  # Thai
    r"\u3005-\u3007\u3040-\u30ff\u31f0-\u31ff\uff66-\uff9f"  # kana, and signs such as U+3005
    r"\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0003ffff"  # Chinese characters
)
_UNSPACED_RE = re.compile(rf"(?=\w)[{_UNSPACED}]")
# One of those characters with the marks on it, or a word that ends at a space or before one.
_TOKEN_RE = re.compile(rf"{_UNSPACED_RE.pattern}[^\w\s]*|[^\s{_UNSPACED}]+")


def _in_word(char: str) -> bool:
    """Letters, digits, and the vowel signs and accents that belong to a letter.

    ``\\w`` leaves out the last kind. In Hindi that makes different words equal.
    """
    if char.isalnum() or char == "_":
        return True
    return unicodedata.category(char) in ("Mn", "Mc") and ord(char) not in _VARIATION_SELECTORS


def tokenize(text: str) -> list[str]:
    """Lower-cased word tokens (punctuation dropped).

    In Chinese, Japanese and Thai text every character is a token.
    """
    if text.isascii():
        return _ASCII_TOKEN_RE.findall(text.lower())
    # One form for an accent, however the text stores it ("é" or "e" plus an accent).
    text = unicodedata.normalize("NFC", text.casefold())
    words = _TOKEN_RE.findall("".join(char if _in_word(char) else " " for char in text))
    return [word for word in words if any(char.isalnum() or char == "_" for char in word)]


def count_words(text: str) -> int:
    """The length of ``text`` in words, as they are written between spaces.

    Words in Chinese, Japanese or Thai are counted with :func:`tokenize`, because a whole
    sentence would be one word otherwise.
    """
    return sum(len(tokenize(word)) if _UNSPACED_RE.search(word) else 1 for word in text.split())


def exact_match(prediction: str, reference: str) -> bool:
    """True when both texts have identical tokens (ignoring case and punctuation)."""
    return tokenize(prediction) == tokenize(reference)


def token_f1(prediction: str, reference: str) -> float:
    """SQuAD-style bag-of-words F1 between ``prediction`` and ``reference``.

    Returns 1.0 when both are empty of tokens and 0.0 when only one is.
    """
    pred, ref = Counter(tokenize(prediction)), Counter(tokenize(reference))
    if not pred and not ref:
        return 1.0
    common = sum((pred & ref).values())
    if common == 0:
        return 0.0
    precision = common / sum(pred.values())
    recall = common / sum(ref.values())
    return 2 * precision * recall / (precision + recall)


def reference_metrics(prediction: str, reference: str) -> ReferenceMetrics:
    """Compute all reference metrics for one prediction."""
    return ReferenceMetrics(
        exact_match=exact_match(prediction, reference),
        token_f1=round(token_f1(prediction, reference), 4),
    )
