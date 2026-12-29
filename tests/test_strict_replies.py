"""Replies held to a JSON Schema: the schemas themselves, and what happens without support."""

from __future__ import annotations

import json
import re
from types import SimpleNamespace

import httpx
import pytest

from llm_judge.config import Settings
from llm_judge.criteria import resolve_criterion
from llm_judge.exceptions import ProviderError, ReplyCutOffError, ResponseParsingError
from llm_judge.judge import Judge
from llm_judge.models import MAX_LIST_ITEMS, Criterion
from llm_judge.pointwise import build_pointwise_system_prompt, parse_pointwise_reply
from llm_judge.prompts import build_system_prompt
from llm_judge.providers import (
    CallBudget,
    FallbackProvider,
    GroqProvider,
    JudgeReply,
    JudgeRequest,
    OllamaProvider,
    OpenAICompatibleProvider,
    QuotaProvider,
    RequestProvider,
    build_provider,
)
from llm_judge.rag import build_rag_system_prompt, parse_rag_reply
from llm_judge.reply_schemas import pairwise_schema, pointwise_schema, rag_schema

from .conftest import make_entry, make_payload

CRITERIA = [resolve_criterion("Helpfulness"), Criterion(name='Say "hi"', description="d")]
MESSAGES = [{"role": "user", "content": "judge this"}]
SCHEMA = {"type": "object", "properties": {}, "required": [], "additionalProperties": False}
JSON_MODE = {"type": "json_object"}
PAIRWISE = make_payload(make_entry("Helpfulness", 8, 4))


# --- the schemas ------------------------------------------------------------------------------


def _objects(schema: dict):
    """Every object schema inside ``schema``."""
    if schema["type"] == "object":
        yield schema
        for field in schema["properties"].values():
            yield from _objects(field)
    elif schema["type"] == "array":
        yield from _objects(schema["items"])


def _example(schema: dict):
    """The smallest reply that ``schema`` allows, with one entry in every list."""
    if "enum" in schema:
        return schema["enum"][0]
    if schema["type"] == "object":
        return {name: _example(field) for name, field in schema["properties"].items()}
    if schema["type"] == "array":
        return [_example(schema["items"])]
    return {"string": "text", "integer": 1, "boolean": True}[schema["type"]]


PAIRS = {
    "pairwise": (pairwise_schema(CRITERIA), build_system_prompt(CRITERIA)),
    "pointwise": (
        pointwise_schema(CRITERIA, with_reference=False),
        build_pointwise_system_prompt(CRITERIA, boundary="X", with_reference=False),
    ),
    "reference": (
        pointwise_schema(CRITERIA, with_reference=True),
        build_pointwise_system_prompt(CRITERIA, boundary="X", with_reference=True),
    ),
    "rag": (
        rag_schema(1, max_claims=30, with_reference=False),
        build_rag_system_prompt(1, boundary="X", with_reference=False),
    ),
    "rag with a reference": (
        rag_schema(1, max_claims=30, with_reference=True),
        build_rag_system_prompt(1, boundary="X", with_reference=True),
    ),
}


@pytest.mark.parametrize("kind", PAIRS)
def test_every_schema_is_strict_and_asks_for_what_its_prompt_asks_for(kind):
    schema, prompt = PAIRS[kind]
    fields = set()
    for obj in _objects(schema):
        assert obj["additionalProperties"] is False
        assert obj["required"] == list(obj["properties"])
        fields.update(obj["properties"])
    shape = prompt[prompt.index("\n{\n") :]  # the JSON that the prompt ends with
    assert fields == set(re.findall(r'"(\w+)": ', shape))


def test_a_reply_that_fits_its_schema_is_accepted():
    reference = json.dumps(_example(PAIRS["reference"][0]))
    assert parse_pointwise_reply(reference).criteria[0].criterion == "Helpfulness"
    assert parse_rag_reply(json.dumps(_example(PAIRS["rag with a reference"][0])), 1).contexts
    provider = _Strict(_example(pairwise_schema(CRITERIA[:1])))
    assert Judge(provider, _settings()).evaluate("t", "a", "b", CRITERIA[:1]).criteria


def _lists(schema: dict, name: str = ""):
    """The name and the schema of every list inside ``schema``."""
    if schema["type"] == "array":
        yield name, schema
        yield from _lists(schema["items"])
    for field, inner in schema.get("properties", {}).items():
        yield from _lists(inner, field)


def _limits(schema: dict) -> dict[str, tuple[int | None, int | None]]:
    return {name: (s.get("minItems"), s.get("maxItems")) for name, s in _lists(schema)}


def test_lists_end_where_the_checks_do():
    # A small model added the same criteria again and again until its window was full.
    both = (len(CRITERIA), len(CRITERIA))
    assert _limits(pairwise_schema(CRITERIA)) == {"criteria": both}
    assert _limits(pointwise_schema(CRITERIA, with_reference=True)) == {
        "criteria": both,
        "missing_information": (None, MAX_LIST_ITEMS),
        "unsupported_claims": (None, MAX_LIST_ITEMS),
    }
    assert _limits(rag_schema(4, max_claims=30, with_reference=True)) == {
        "claims": (None, 30),
        "context_ids": (None, 4),
        "contexts": (4, 4),
        "reference_statements": (None, None),  # no check cuts these, so no schema may
    }


# --- what is sent -------------------------------------------------------------------------------


class _Strict(RequestProvider):
    """Records the schema of every request."""

    name, model = "strict", "strict-model"

    def __init__(self, *replies: dict | Exception) -> None:
        self.replies, self.schemas = list(replies), []

    def complete_request(self, request: JudgeRequest) -> JudgeReply:
        self.schemas.append(request.schema)
        reply = self.replies[min(len(self.schemas), len(self.replies)) - 1]
        if isinstance(reply, Exception):
            raise reply
        return JudgeReply(json.dumps(reply), self.name, self.model)


def _settings(**changes) -> Settings:
    changes = {"groq_api_key": "k", "max_retries": 0, **changes}
    return Settings(_env_file=None, **changes)


def _server(kind: str, answer):
    """A provider of ``kind`` and the reply formats it asked for; ``answer(format)`` replies."""
    formats: list[object] = []

    def handle(sent: object) -> httpx.Response:
        formats.append(sent)
        return answer(sent)

    if kind == "groq":
        provider = GroqProvider(api_key="k", model="m")

        def create(**body):
            response = handle(body["response_format"])
            if response.status_code != 200:
                error = Exception(f"Error code: {response.status_code} - {response.text}")
                error.status_code = response.status_code  # type: ignore[attr-defined]
                raise error
            message = SimpleNamespace(content=response.json()["message"]["content"])
            return SimpleNamespace(choices=[SimpleNamespace(message=message)])

        provider._client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )
        return provider, formats

    key = "format" if kind == "ollama" else "response_format"

    def transport(request: httpx.Request) -> httpx.Response:
        response = handle(json.loads(request.content).get(key))
        if response.status_code != 200 or kind == "ollama":
            return response
        return httpx.Response(200, json={"choices": [response.json()]})

    mock = httpx.MockTransport(transport)
    if kind == "ollama":
        return OllamaProvider("m", transport=mock), formats
    return OpenAICompatibleProvider("http://server/v1", "m", transport=mock), formats


def _ok(text: str = '{"ok": 1}') -> httpx.Response:
    return httpx.Response(200, json={"message": {"content": text}})


def _strict(kind: str, schema: dict = SCHEMA) -> object:
    if kind == "ollama":
        return schema
    spec = {"name": "judgment", "strict": True, "schema": schema}
    return {"type": "json_schema", "json_schema": spec}


KINDS = ["groq", "ollama", "openai_compatible"]


@pytest.mark.parametrize("kind", KINDS)
def test_the_schema_is_sent_and_kept_while_the_server_takes_it(kind):
    provider, formats = _server(kind, lambda _: _ok())
    wrapped = QuotaProvider(FallbackProvider(provider, [_Strict({})]), [CallBudget(9)])
    for _ in range(2):
        assert wrapped.complete_request(JudgeRequest(MESSAGES, SCHEMA)).text == '{"ok": 1}'
    wrapped.complete_json(MESSAGES)  # no schema, so plain JSON mode
    json_mode = "json" if kind == "ollama" else JSON_MODE
    assert formats == [_strict(kind), _strict(kind), json_mode]


@pytest.mark.parametrize("kind", KINDS)
def test_only_ollama_is_sent_the_limits_of_lists(kind):
    # Other strict modes may refuse them, and would then lose the whole schema.
    provider, formats = _server(kind, lambda _: _ok())
    schema = pairwise_schema(CRITERIA)
    provider.complete_request(JudgeRequest(MESSAGES, schema))
    sent = formats[0] if kind == "ollama" else formats[0]["json_schema"]["schema"]
    limits = (2, 2) if kind == "ollama" else (None, None)
    assert _limits(sent) == {"criteria": limits}
    assert _limits(schema) == {"criteria": (2, 2)}  # the request itself is left alone


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("status", [400, 422])
def test_a_server_that_refuses_the_schema_is_asked_in_json_mode_from_then_on(kind, status):
    json_mode = "json" if kind == "ollama" else JSON_MODE
    provider, formats = _server(
        kind,
        lambda sent: _ok() if sent == json_mode else httpx.Response(status, text="no json_schema"),
    )
    for _ in range(2):
        assert provider.complete_request(JudgeRequest(MESSAGES, SCHEMA)).text == '{"ok": 1}'
    assert formats == [_strict(kind), json_mode, json_mode]  # the refusal cost one request


@pytest.mark.parametrize("kind", KINDS)
def test_an_error_that_is_not_about_the_schema_is_raised_and_forgotten(kind):
    outcomes = [
        httpx.Response(400, text="something else"),
        httpx.Response(400, text="something else"),
        httpx.Response(429, text="slow down"),
        _ok(),
    ]
    provider, formats = _server(kind, lambda _: outcomes.pop(0))
    with pytest.raises(ProviderError, match="something else") as refused:
        provider.complete_request(JudgeRequest(MESSAGES, SCHEMA))
    assert refused.value.status == 400
    with pytest.raises(ProviderError) as limited:  # a rate limit says nothing about schemas
        provider.complete_request(JudgeRequest(MESSAGES, SCHEMA))
    assert limited.value.retryable and limited.value.status == 429
    provider.complete_request(JudgeRequest(MESSAGES, SCHEMA))
    assert [f == _strict(kind) for f in formats] == [True, False, True, True]


def test_a_server_whose_json_mode_reply_was_cut_off_still_counts_as_refusing():
    cut = {"message": {"content": "{"}, "done_reason": "length"}
    answers = [httpx.Response(400, text="format"), httpx.Response(200, json=cut), _ok()]
    provider, formats = _server("ollama", lambda _: answers.pop(0))
    with pytest.raises(Exception, match="length limit"):
        provider.complete_request(JudgeRequest(MESSAGES, SCHEMA))
    provider.complete_request(JudgeRequest(MESSAGES, SCHEMA))
    assert formats == [SCHEMA, "json", "json"]


def test_strict_replies_can_be_turned_off():
    for name in KINDS:
        changes = {"provider": name, "openai_base_url": "http://s/v1", "openai_model": "m"}
        assert build_provider(_settings(**changes))._strict_json is True
        assert build_provider(_settings(strict_json=False, **changes))._strict_json is False
    # A server that takes no response_format at all gets none, schema or not.
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

    plain = OpenAICompatibleProvider(
        "http://s/v1", "m", json_mode=False, transport=httpx.MockTransport(handler)
    )
    plain.complete_request(JudgeRequest(MESSAGES, SCHEMA))
    assert "response_format" not in sent[0]


def test_when_both_ways_are_refused_the_first_reason_is_given_too():
    """A text that is too long, on a server that has no plain JSON mode."""

    def refuse(format_: object) -> httpx.Response:
        text = "no such format" if format_ == JSON_MODE else "the text is too long"
        return httpx.Response(400, json={"error": text})

    provider, formats = _server("openai_compatible", refuse)
    with pytest.raises(ProviderError, match="too long.*Without a schema.*no such format") as error:
        provider.complete_request(JudgeRequest(MESSAGES, SCHEMA))
    assert error.value.status == 400 and not error.value.retryable
    with pytest.raises(ProviderError):  # it wasn't about the schema, so that is still sent
        provider.complete_request(JudgeRequest(MESSAGES, SCHEMA))
    assert formats[2] == _strict("openai_compatible")


# --- the judge ------------------------------------------------------------------------------------


def test_the_judge_keeps_the_schema_for_a_repair_unless_the_provider_rejected_the_reply():
    expected = pairwise_schema([resolve_criterion("Helpfulness")])
    ours = _Strict({"criteria": []}, PAIRWISE)  # valid JSON that our own check rejects
    Judge(ours, _settings()).evaluate("t", "a", "b", "Helpfulness")
    assert ours.schemas == [expected, expected]
    theirs = _Strict(ResponseParsingError("rejected by the server"), PAIRWISE)
    Judge(theirs, _settings()).evaluate("t", "a", "b", "Helpfulness")
    assert theirs.schemas == [expected, None]
    # The schema isn't why a reply gets too long, and some servers have no other JSON mode.
    long = _Strict(ReplyCutOffError("cut off"), PAIRWISE)
    Judge(long, _settings()).evaluate("t", "a", "b", "Helpfulness")
    assert long.schemas == [expected, expected]
