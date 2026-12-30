"""Defensive parsing of raw LLM output into validated models."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import ValidationError as PydanticValidationError

from .exceptions import ResponseParsingError, describe_problems
from .models import JudgeResult

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)

_THINK_RE = re.compile(r"<(/?)think(?:ing)?>", re.IGNORECASE)

# Half of a surrogate pair, as a character or as the escape that ``json.loads`` turns into one.
_HALF_PAIR = re.compile("[\ud800-\udfff]")
_MAY_HOLD_HALF_PAIR = re.compile(r"[\ud800-\udfff]|\\u[dD][89a-fA-F]")

# Upper bound on candidate start positions tried during recovery. Judge replies
# are short, so this only matters for pathological input full of "{".
_MAX_DECODE_ATTEMPTS = 200


def _strip_code_fences(text: str) -> str:
    """Remove a surrounding ```json ... ``` fence if the model added one."""
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = _FENCE_RE.sub("", stripped).strip()
    return stripped


def _without_reasoning(text: str) -> str:
    """Drop ``<think>`` blocks: what a model considered on the way is not its answer.

    A closing tag without an opening one ends a block too, because some chat
    templates leave the opening tag out. A block that never ends drops the rest.
    """
    kept: list[str] = []
    position = 0
    thinking = False
    for tag in _THINK_RE.finditer(text):
        if tag.group(1):
            if not thinking:
                kept.clear()
            thinking, position = False, tag.end()
        elif not thinking:
            kept.append(text[position : tag.start()])
            thinking = True
    if not thinking:
        kept.append(text[position:])
    return "".join(kept)


def _json_objects(text: str) -> list[dict[str, Any]]:
    """Every complete JSON object embedded in ``text``, in order, without nested ones.

    Each ``{`` is tried as a start position and decoded with
    :meth:`json.JSONDecoder.raw_decode`. That respects string literals and
    nesting, so braces inside strings or stray braces in surrounding prose
    can't produce a wrong slice.
    """
    decoder = json.JSONDecoder()
    found: list[dict[str, Any]] = []
    start = text.find("{")
    attempts = 0
    while start != -1 and attempts < _MAX_DECODE_ATTEMPTS:
        attempts += 1
        end = start + 1
        try:
            obj, end = decoder.raw_decode(text, start)
        except (ValueError, RecursionError):
            pass
        else:
            found.append(obj)
        start = text.find("{", end)
    return found


def _without_half_pairs(data: dict[str, Any]) -> None:
    """Replace half surrogate pairs in the strings of a parsed reply, in place.

    A model can end a reply inside an emoji or escape one half of it. No file, database or
    JSON response takes such a string, so the row would be judged and then lost. Without
    recursion, because a reply may be nested as deep as ``json.loads`` goes.
    """
    pending: list[Any] = [data]
    while pending:
        node = pending.pop()
        for key, value in list(node.items()) if isinstance(node, dict) else enumerate(node):
            if isinstance(value, str):
                if _HALF_PAIR.search(value):
                    node[key] = _HALF_PAIR.sub("\ufffd", value)
            elif isinstance(value, (dict, list)):
                pending.append(value)


def extract_json_object(raw: str, *, expect: str | None = None) -> dict[str, Any]:
    """Parse ``raw`` model output into a JSON object (a ``dict``).

    Fast path: the whole reply (minus an optional code fence) is the object.
    Recovery path: look for objects in the text outside ``<think>`` blocks. When
    there are several, the last one with the key ``expect`` is the answer: a
    model that corrects itself writes the draft first. Without such an object
    the first one is returned.
    Raises :class:`ResponseParsingError` if neither works.
    """
    candidate = _strip_code_fences(raw)
    try:
        data: Any = json.loads(candidate)
    except (ValueError, RecursionError):  # not only JSONDecodeError: a number can be too long
        found = _json_objects(_without_reasoning(candidate))
        if not found:
            raise ResponseParsingError(
                "Judge response did not contain a valid JSON object.", raw_response=raw
            ) from None
        data = next((obj for obj in reversed(found) if expect in obj), found[0])
    if not isinstance(data, dict):
        raise ResponseParsingError(
            f"Judge response must be a JSON object, got {type(data).__name__}.",
            raw_response=raw,
        )
    if _MAY_HOLD_HALF_PAIR.search(raw):
        _without_half_pairs(data)
    return data


def parse_judge_result(raw: str) -> JudgeResult:
    """Parse and validate raw pairwise-judge output into a :class:`JudgeResult`.

    Only the fields the judge is asked to produce are read. Library-computed
    fields (``overall_score_a``, ``warnings``, ``metadata``, ...) are never
    taken from model output. ``overall_winner`` defaults to ``"tie"`` when it
    is missing, because the judge recomputes it from the scores anyway.

    Raises :class:`ResponseParsingError` if the text is not a JSON object or
    doesn't satisfy the schema.
    """
    data = extract_json_object(raw, expect="criteria")
    payload = {
        "criteria": data.get("criteria"),
        "overall_winner": data.get("overall_winner", "tie"),
        "overall_comment": data.get("overall_comment", ""),
    }
    try:
        return JudgeResult.model_validate(payload)
    except PydanticValidationError as exc:
        raise ResponseParsingError(
            f"Judge response did not match the expected schema: {describe_problems(exc)}",
            raw_response=raw,
        ) from exc
