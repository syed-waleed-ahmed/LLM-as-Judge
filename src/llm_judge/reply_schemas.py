"""JSON Schemas of the replies the judge is asked for, one per evaluation mode.

Servers that support it hold the model to the schema while it writes, so a reply can't miss a
field or misspell a criterion. The prompts describe the same shape in words, for servers that
don't. Neither replaces the checks on the reply: a schema can't say that every criterion comes
exactly once, and whether a server enforces score ranges differs, so they aren't in it.

Lists have a limit wherever the checks have one. Without it, a small model held to the schema can
add entries until its context window is full. Every field is required, and no others are allowed,
as strict modes want it.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .models import MAX_LIST_ITEMS, Criterion

Schema = dict[str, Any]

_TEXT: Schema = {"type": "string"}
_INTEGER: Schema = {"type": "integer"}
_BOOLEAN: Schema = {"type": "boolean"}
_WINNER: Schema = {"type": "string", "enum": ["A", "B", "tie"]}


def _object(**fields: Schema) -> Schema:
    return {
        "type": "object",
        "properties": fields,
        "required": list(fields),
        "additionalProperties": False,
    }


def _list(items: Schema, *, exactly: int | None = None, at_most: int | None = None) -> Schema:
    schema: Schema = {"type": "array", "items": items}
    if exactly is not None:
        schema |= {"minItems": exactly, "maxItems": exactly}
    elif at_most is not None:
        schema["maxItems"] = at_most
    return schema


def _name_of(criteria: Sequence[Criterion]) -> Schema:
    return {"type": "string", "enum": [c.name for c in criteria]}


def pairwise_schema(criteria: Sequence[Criterion]) -> Schema:
    """The reply to :func:`~llm_judge.prompts.build_system_prompt`."""
    return _object(
        criteria=_list(
            _object(
                criterion=_name_of(criteria),
                output_a_score=_INTEGER,
                output_b_score=_INTEGER,
                output_a_explanation=_TEXT,
                output_b_explanation=_TEXT,
                winner=_WINNER,
            ),
            exactly=len(criteria),
        ),
        overall_winner=_WINNER,
        overall_comment=_TEXT,
    )


def pointwise_schema(criteria: Sequence[Criterion], *, with_reference: bool) -> Schema:
    """The reply to :func:`~llm_judge.pointwise.build_pointwise_system_prompt`."""
    fields = {
        "criteria": _list(
            _object(criterion=_name_of(criteria), score=_INTEGER, explanation=_TEXT),
            exactly=len(criteria),
        ),
        "feedback": _TEXT,
    }
    if with_reference:
        texts = _list(_TEXT, at_most=MAX_LIST_ITEMS)
        fields |= {"missing_information": texts, "unsupported_claims": texts}
    return _object(**fields)


def rag_schema(n_contexts: int, *, max_claims: int, with_reference: bool) -> Schema:
    """The reply to :func:`~llm_judge.rag.build_rag_system_prompt`."""
    fields = {
        "claims": _list(
            _object(
                claim=_TEXT,
                supported=_BOOLEAN,
                context_ids=_list(_INTEGER, at_most=n_contexts),
            ),
            at_most=max_claims,
        ),
        "contexts": _list(
            _object(context_id=_INTEGER, relevant=_BOOLEAN, reason=_TEXT), exactly=n_contexts
        ),
        "answer_relevance": _object(score=_INTEGER, explanation=_TEXT),
    }
    if with_reference:
        fields["reference_statements"] = _list(
            _object(statement=_TEXT, supported_by_context=_BOOLEAN)
        )
    return _object(**fields)
