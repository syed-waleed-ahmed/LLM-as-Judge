"""Defensive parsing of raw LLM output into validated models."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import ValidationError as PydanticValidationError

from .exceptions import ResponseParsingError, describe_problems
from .models import JudgeResult

_FENCE_OPEN = re.compile(r"```(?:json)?\s*", re.IGNORECASE)

# A reasoning tag, or the start of what may be a JSON object.
_MARK_RE = re.compile(r"<(/?)think(?:ing)?>|\{", re.IGNORECASE)

# Half of a surrogate pair, as a character or as the escape that ``json.loads`` turns into one.
_HALF_PAIR = re.compile("[\ud800-\udfff]")
_MAY_HOLD_HALF_PAIR = re.compile(r"[\ud800-\udfff]|\\u[dD][89a-fA-F]")

# Upper bound on candidate start positions tried during recovery. Judge replies
# are short, so this only matters for pathological input full of "{".
_MAX_DECODE_ATTEMPTS = 200


def _strip_code_fences(text: str) -> str:
    """Remove a surrounding ```json ... ``` fence if the model added one."""
    stripped = text.strip()
    opening = _FENCE_OPEN.match(stripped)
    if opening:
        # The end by hand: a pattern for "spaces, then the fence" is tried again from every
        # space of the reply, and a model that fills its reply with spaces is a known failure.
        stripped = stripped[opening.end() :].removesuffix("```").strip()
    return stripped


def _answers(text: str) -> list[dict[str, Any]]:
    """Every complete JSON object in ``text`` outside a ``<think>`` block, in order.

    What a model considered on the way is not its answer, so the objects inside a block are
    left out. A closing tag without an opening one ends a block too, because some chat
    templates leave the opening tag out, and a block that never ends drops the rest. A tag
    inside an object marks nothing: it is part of a string there, such as an explanation that
    quotes what an output says.

    Each ``{`` outside a block is tried as a start position and decoded with
    :meth:`json.JSONDecoder.raw_decode`. That respects string literals and nesting, so braces
    inside strings or stray braces in surrounding prose can't produce a wrong slice. An object
    inside another one is part of that one.
    """
    decoder = json.JSONDecoder()
    found: list[dict[str, Any]] = []
    thinking = False
    attempts = 0
    position = 0
    while attempts < _MAX_DECODE_ATTEMPTS:
        mark = _MARK_RE.search(text, position)
        if mark is None:
            break
        position = mark.end()
        if mark.group() != "{":
            if mark.group(1) and not thinking:
                found.clear()  # all that came before it was reasoning
            thinking = not mark.group(1)
        elif not thinking:
            attempts += 1
            try:
                obj, position = decoder.raw_decode(text, mark.start())
            except (ValueError, RecursionError):
                continue
            found.append(obj)
    return found


def _holds_half_pair(value: Any) -> bool:
    pending = [value]
    while pending:
        node = pending.pop()
        if isinstance(node, str):
            if _HALF_PAIR.search(node):
                return True
        elif isinstance(node, list):
            pending.extend(node)
        elif isinstance(node, dict):
            pending.extend(node.keys())
            pending.extend(node.values())
    return False


def whole_text(value: Any) -> Any:
    """``value`` with half surrogate pairs in its strings replaced by U+FFFD.

    Half a pair is what is left of an emoji when a program that counts in UTF-16, such as a
    browser, cuts a text inside one, or when a model stops there. It can't be written to a
    file, a database or a request, so every text that comes in passes through here; browsers
    replace it the same way. Lists and dicts are searched to any depth, without recursion,
    and come back as they are if nothing in them changes. They are never changed in place.
    """
    if not _holds_half_pair(value):
        return value
    result: list[Any] = [None]
    pending: list[tuple[Any, Any, Any]] = [(result, 0, value)]
    while pending:
        target, key, node = pending.pop()
        if isinstance(node, str):
            target[key] = _HALF_PAIR.sub("\ufffd", node)
        elif isinstance(node, list):
            target[key] = copy = [None] * len(node)
            pending.extend((copy, index, item) for index, item in enumerate(node))
        elif isinstance(node, dict):
            fresh: dict[Any, Any] = {}
            target[key] = fresh
            for name, item in node.items():
                name = _HALF_PAIR.sub("\ufffd", name) if isinstance(name, str) else name
                fresh[name] = None  # now, so that the keys keep their order
                pending.append((fresh, name, item))
        else:
            target[key] = node
    return result[0]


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
        found = _answers(candidate)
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
        data = whole_text(data)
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
