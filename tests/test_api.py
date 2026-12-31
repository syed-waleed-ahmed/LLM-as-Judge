"""REST API: endpoints, security, error envelope, jobs and the serve command."""

from __future__ import annotations

import asyncio
import json
import threading
import time
import warnings

import pytest

pytest.importorskip("fastapi")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    from fastapi.testclient import TestClient

import httpx
import uvicorn

import llm_judge.config as config_module
from llm_judge.api import create_app
from llm_judge.api.jobs import IdempotencyConflictError, JobManager, QueueFullError
from llm_judge.api.security import RateLimiter, request_id_from
from llm_judge.cache import ResultCache
from llm_judge.cli import main
from llm_judge.config import Settings
from llm_judge.datasets import PairwiseRecord, RunReport, load_dataset
from llm_judge.exceptions import ProviderError
from llm_judge.experiments import ExperimentStore, StoreUnavailableError
from llm_judge.judge import Judge
from llm_judge.logging_config import configure_logging
from llm_judge.providers import (
    CallBudget,
    MockProvider,
    OpenAICompatibleProvider,
    QuotaProvider,
)

from .conftest import (
    AGENT_TRACE,
    RAG_ANSWER,
    RAG_CONTEXTS,
    FakeProvider,
    FnProvider,
    make_entry,
    make_payload,
)

PAIR = {
    "task_description": "Explain what an API is",
    "output_a": "An API lets two programs talk through a defined contract.",
    "output_b": "Interface.",
}


def _settings(**overrides) -> Settings:
    defaults = {"provider": "mock", "db_path": ":memory:", "api_rate_limit_per_minute": 0}
    return Settings(_env_file=None, **{**defaults, **overrides})


def _client(*, judge: Judge | None = None, store=None, **overrides) -> TestClient:
    app = create_app(
        _settings(**overrides), judge=judge, store=store or ExperimentStore(":memory:")
    )
    return TestClient(app, raise_server_exceptions=False)


@pytest.fixture
def client() -> TestClient:
    return _client()


def _wait_for_job(client: TestClient, job_id: str, timeout: float = 10.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = client.get(f"/api/v1/jobs/{job_id}").json()
        if job["status"] in ("completed", "failed", "cancelled"):
            return job
        time.sleep(0.02)
    raise AssertionError(f"job {job_id} did not finish")


# --- service endpoints --------------------------------------------------------------------


def test_health_and_openapi(client):
    assert client.get("/health").json()["status"] == "ok"
    document = client.get("/openapi.json").json()
    paths = document["paths"]
    assert "/api/v1/evaluate/pairwise" in paths and "/api/v1/jobs" in paths
    # A generated client reads the fields of a criterion from here.
    criterion = document["components"]["schemas"]["Criterion"]
    assert {"name", "description", "scale_min", "scale_max", "weight"} <= set(
        criterion["properties"]
    )


def test_status_providers_criteria_and_benchmarks(client):
    status = client.get("/api/v1/system/status").json()
    assert status["provider"] == "mock" and status["model"] == "mock-heuristic-v1"
    assert status["provider_health"]["ok"] and status["auth_required"] is False
    assert status["limits"]["max_batch_rows"] == 50

    providers = {p["name"]: p for p in client.get("/api/v1/providers").json()}
    assert providers["mock"]["active"] and not providers["groq"]["configured"]

    criteria = client.get("/api/v1/criteria").json()
    assert "Helpfulness" in [c["name"] for c in criteria["presets"]]
    assert "Correctness" in [c["name"] for c in criteria["reference_presets"]]

    names = [b["name"] for b in client.get("/api/v1/benchmarks").json()]
    assert "general_qa" in names


_HALF = "Great answer \ud83d"  # what cutting a text inside an emoji leaves in JavaScript


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/api/v1/evaluate/pairwise", {**PAIR, "output_a": _HALF}),
        ("/api/v1/evaluate/pairwise", {**PAIR, "candidate_a_model": _HALF}),
        ("/api/v1/evaluate/pairwise", {**PAIR, "instructions": _HALF}),
        ("/api/v1/evaluate/pairwise", {**PAIR, "criteria": [_HALF]}),
        (
            "/api/v1/evaluate/reference",
            {"task_description": "t", "output": "o", "reference": _HALF},
        ),
        ("/api/v1/evaluate/rag", {"question": "q", "contexts": ["c"], "answer": _HALF}),
        ("/api/v1/evaluate/batch", {"rows": [{"id": _HALF, **PAIR}]}),
        ("/api/v1/evaluate/batch", {"rows": [{**PAIR, "model_a": _HALF, "output_a": _HALF}]}),
        ("/api/v1/jobs", {"rows": [{"id": _HALF, **PAIR}], "experiment": _HALF}),
        ("/api/v1/datasets/validate", {"rows": [{"id": _HALF, **PAIR}]}),
        (
            "/api/v1/datasets/validate",
            {"content": f"task_description,output\nt,{_HALF}\n", "format": "csv"},
        ),
    ],
)
def test_half_an_emoji_in_a_request_is_read_as_a_broken_character(client, path, body):
    """Most of these were answered 500, and three 422 with a reason nobody could act on."""
    response = client.post(
        path, content=json.dumps(body), headers={"Content-Type": "application/json"}
    )
    assert response.status_code in (200, 202), response.text
    assert "\ud83d" not in response.text.lower()
    if response.status_code == 202:
        job = _wait_for_job(client, response.json()["id"])
        assert job["status"] == "completed" and job["experiment"] == "Great answer \ufffd"


def test_status_survives_a_health_check_that_raises():
    """The status route answered 500 when a server listed its models in a way the check
    did not expect."""

    class Broken(MockProvider):
        def health(self):
            raise TypeError("'NoneType' object is not iterable")

    status = _client(judge=Judge(Broken(), _settings())).get("/api/v1/system/status")
    assert status.status_code == 200
    assert status.json()["provider_health"]["ok"] is False


def test_status_reports_an_unconfigured_provider():
    status = _client(provider="groq").get("/api/v1/system/status").json()
    assert status["model"] is None and status["provider_health"]["ok"] is False
    assert "GROQ_API_KEY" in status["provider_health"]["detail"]
    assert status["activity"] is None


def test_status_counts_evaluations_failures_and_jobs():
    def judge_or_fail(messages):
        if "fail" in messages[-1]["content"]:
            raise ProviderError("down")
        return make_payload(make_entry("Helpfulness", 8, 5))

    settings = _settings(max_retries=1)
    client = _client(judge=Judge(FnProvider(judge_or_fail), settings), max_retries=1)
    client.post("/api/v1/evaluate/pairwise", json=PAIR)
    # Judging both orders uses a copy of the judge, which counts in the same place.
    client.post("/api/v1/evaluate/pairwise", json={**PAIR, "mitigate_position_bias": True})
    client.post("/api/v1/evaluate/pairwise", json={**PAIR, "output_a": "fail"})
    job = client.post("/api/v1/jobs", json={"rows": [{"id": "1", **PAIR}]}).json()
    _wait_for_job(client, job["id"])

    status = client.get("/api/v1/system/status").json()
    activity = status["activity"]
    assert (activity["evaluations"], activity["failed"]) == (4, {"ProviderError": 1})
    assert activity["usage"]["calls"] == 4  # failed calls report no reply
    assert status["jobs"] == {"completed": 1}


def test_json_log_lines_of_a_request_share_its_id(client, capsys):
    configure_logging("INFO", "json")
    try:
        headers = {"X-Request-ID": "trace-me"}
        reply = client.post("/api/v1/evaluate/pairwise", json=PAIR, headers=headers).json()
        lines = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    finally:
        configure_logging("INFO")
    evaluation, request = (
        next(line for line in lines if line.get("event") == event)
        for event in ("evaluation", "request")
    )
    assert evaluation["request_id"] == request["request_id"] == "trace-me"
    assert evaluation["evaluation_id"] == reply["metadata"]["evaluation_id"]
    assert (request["path"], request["status"]) == ("/api/v1/evaluate/pairwise", 200)
    assert PAIR["output_a"] not in json.dumps(lines)


def test_a_request_that_ends_in_an_unexpected_error_is_logged_with_its_id(capsys):
    """It had no request line, and its traceback could not be found by the id in the answer."""

    def broken(messages):
        raise RuntimeError("a bug in a library")

    settings = _settings(max_retries=0, api_cors_origins="https://app.example")
    client = _client(
        judge=Judge(FnProvider(broken), settings), api_cors_origins="https://app.example"
    )
    configure_logging("INFO", "json")
    try:
        response = client.post(
            "/api/v1/evaluate/pairwise",
            json=PAIR,
            headers={"X-Request-ID": "req-500", "Origin": "https://app.example"},
        )
    finally:
        configure_logging("INFO")
    assert response.status_code == 500
    assert response.json()["error"]["request_id"] == "req-500"
    assert response.headers["X-Request-ID"] == "req-500"
    assert response.headers["access-control-allow-origin"] == "https://app.example"
    lines = [json.loads(x) for x in capsys.readouterr().err.splitlines() if x.startswith("{")]
    requests = [x for x in lines if x.get("event") == "request"]
    assert [(x["request_id"], x["status"]) for x in requests] == [("req-500", 500)]
    assert [x["request_id"] for x in lines if "exception" in x] == ["req-500"]


def test_a_page_far_beyond_the_end_is_empty(client):
    page = client.get("/api/v1/runs", params={"offset": 2**70}).json()
    assert page["rows"] == []


# --- evaluation --------------------------------------------------------------------------------


def test_pairwise_pointwise_reference_and_rank(client):
    pairwise = client.post("/api/v1/evaluate/pairwise", json={**PAIR, "candidate_a_model": "m1"})
    assert pairwise.status_code == 200
    assert pairwise.json()["overall_winner"] == "A"
    assert pairwise.json()["metadata"]["candidates"]["A"] == {"model": "m1"}

    pointwise = client.post(
        "/api/v1/evaluate/pointwise",
        json={"task_description": "t", "output": "an answer", "criteria": ["Conciseness"]},
    )
    assert pointwise.json()["mode"] == "pointwise"

    reference = client.post(
        "/api/v1/evaluate/reference",
        json={"task_description": "Capital of France?", "output": "Paris", "reference": "Paris"},
    )
    body = reference.json()
    assert body["mode"] == "reference" and body["reference_metrics"]["exact_match"] is True

    rank = client.post(
        "/api/v1/evaluate/rank",
        json={
            "task_description": PAIR["task_description"],
            "candidates": {"good": PAIR["output_a"], "bad": PAIR["output_b"]},
            "strategy": "pointwise",
        },
    )
    assert rank.json()["leaderboard"][0]["candidate"] == "good"


def test_inline_criteria_with_scale_and_weight(client):
    response = client.post(
        "/api/v1/evaluate/pairwise",
        json={
            **PAIR,
            "criteria": [
                "Helpfulness",
                {"name": "Coverage", "description": "Covers it.", "scale_max": 100, "weight": 2},
            ],
            "mitigate_position_bias": True,
        },
    )
    body = response.json()
    assert [c["criterion"] for c in body["criteria"]] == ["Helpfulness", "Coverage"]
    assert body["metadata"]["position_bias_mitigated"] is True

    rubric = {"name": "X", "scale_max": 5, "levels": {"1": "Wrong", "5": "Right"}}
    good = client.post("/api/v1/evaluate/pairwise", json={**PAIR, "criteria": [rubric]})
    assert good.status_code == 200
    for mistake in ({"scale_min": 5, "scale_max": 5}, {"levels": {"11": "Beyond the scale"}}):
        bad = client.post(
            "/api/v1/evaluate/pairwise", json={**PAIR, "criteria": [{"name": "X", **mistake}]}
        )
        assert bad.status_code == 422 and bad.json()["error"]["code"] == "invalid_input"


def test_error_envelope_and_request_ids(client):
    missing = client.post(
        "/api/v1/evaluate/pairwise",
        json={"task_description": "t"},
        headers={"X-Request-ID": "abc-1"},
    )
    assert missing.status_code == 422
    error = missing.json()["error"]
    assert error["code"] == "invalid_request" and error["request_id"] == "abc-1"
    assert missing.headers["X-Request-ID"] == "abc-1"
    assert {tuple(d["loc"]) for d in error["details"]} >= {("body", "output_a")}

    extra = client.post("/api/v1/evaluate/pairwise", json={**PAIR, "surprise": 1})
    assert extra.status_code == 422  # unknown fields are rejected

    blank = client.post("/api/v1/evaluate/pairwise", json={**PAIR, "output_b": "   "})
    assert blank.json()["error"]["code"] == "invalid_input"

    unknown = client.get("/api/v1/nope")
    assert unknown.status_code == 404 and unknown.json()["error"]["code"] == "not_found"
    assert client.put("/health").json()["error"]["code"] == "method_not_allowed"

    assert len(request_id_from("bad id with spaces")) == 32
    assert request_id_from("ok_id.1") == "ok_id.1"


@pytest.mark.parametrize(
    "provider,status,code",
    [
        (
            FnProvider(lambda m: (_ for _ in ()).throw(ProviderError("busy", retryable=True))),
            503,
            "provider_unavailable",
        ),
        (
            FnProvider(lambda m: (_ for _ in ()).throw(ProviderError("denied", retryable=False))),
            502,
            "provider_error",
        ),
        (FakeProvider("not json"), 502, "judge_output_invalid"),
        (
            FnProvider(lambda m: (_ for _ in ()).throw(RuntimeError("secret internals"))),
            500,
            "internal_error",
        ),
    ],
)
def test_provider_failures_map_to_http_errors(provider, status, code):
    settings = _settings(max_retries=0, max_parse_retries=0)
    client = _client(judge=Judge(provider=provider, settings=settings), max_retries=0)
    response = client.post("/api/v1/evaluate/pairwise", json=PAIR)
    assert response.status_code == status
    assert response.json()["error"]["code"] == code
    assert "secret internals" not in response.text
    if status == 503:
        assert response.headers["Retry-After"] == "10"


def test_unconfigured_provider_is_503():
    response = _client(provider="groq").post("/api/v1/evaluate/pairwise", json=PAIR)
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "provider_not_configured"


def test_api_rag_agent_and_consistency(client):
    rag = client.post(
        "/api/v1/evaluate/rag",
        json={"question": "Range of the Aurora 3?", "contexts": RAG_CONTEXTS, "answer": RAG_ANSWER},
    )
    assert rag.status_code == 200 and rag.json()["faithfulness"] == 0.5

    agent = client.post("/api/v1/evaluate/agent", json={"trace": AGENT_TRACE})
    assert agent.status_code == 200 and agent.json()["checks"] == []

    consistency = client.post(
        "/api/v1/analysis/consistency",
        json={"task_description": "t", "output": "an answer", "samples": 3},
    )
    assert consistency.json()["succeeded"] == 3
    too_many = client.post(
        "/api/v1/analysis/consistency",
        json={"task_description": "t", "output": "o", "samples": 11},
    )
    assert too_many.status_code == 422
    neither = client.post("/api/v1/analysis/consistency", json={"task_description": "t"})
    assert neither.json()["error"]["code"] == "invalid_input"


# --- security ------------------------------------------------------------------------------------


def test_api_keys_are_enforced():
    client = _client(api_keys="k1, k2")
    assert client.get("/health").status_code == 200  # liveness stays open
    denied = client.get("/api/v1/criteria")
    assert denied.status_code == 401 and denied.headers["WWW-Authenticate"] == "Bearer"
    assert client.get("/api/v1/criteria", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/api/v1/criteria", headers={"X-API-Key": "k2"}).status_code == 200
    assert client.get("/api/v1/criteria", headers={"Authorization": "Bearer k1"}).status_code == 200
    assert client.get("/api/v1/system/status", headers={"X-API-Key": "k1"}).json()["auth_required"]


def _status_below(
    app, root_path: str, headers: dict[str, str] | None = None, peer: str = "203.0.113.7"
) -> int:
    """GET /api/v1/criteria as uvicorn passes it on when started with --root-path."""
    import asyncio

    sent: list[dict] = []
    path = f"{root_path}/api/v1/criteria"
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": root_path,
        "headers": [(k.lower().encode(), v.encode()) for k, v in (headers or {}).items()],
        "client": (peer, 40000),
        "server": ("testserver", 80),
        "state": {},
    }

    async def receive() -> dict:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: dict) -> None:
        sent.append(message)

    asyncio.run(app(scope, receive, send))
    return next(m["status"] for m in sent if m["type"] == "http.response.start")


def test_api_keys_are_enforced_below_a_path_prefix():
    from starlette.applications import Starlette
    from starlette.routing import Mount

    def app():
        return create_app(
            _settings(api_keys="k1", api_rate_limit_per_minute=3),
            store=ExperimentStore(":memory:"),
        )

    mounted = TestClient(Starlette(routes=[Mount("/judge", app=app())]))
    assert mounted.get("/judge/health").status_code == 200
    assert mounted.get("/judge/api/v1/criteria").status_code == 401
    assert mounted.post("/judge/api/v1/evaluate/pairwise", json=PAIR).status_code == 401
    key = {"X-API-Key": "k1"}
    codes = [mounted.get("/judge/api/v1/criteria", headers=key).status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429]  # and the rate limit counts there too

    behind_a_proxy = app()
    assert _status_below(behind_a_proxy, "/judge") == 401
    assert _status_below(behind_a_proxy, "/judge", key) == 200
    assert _status_below(behind_a_proxy, "") == 401


def test_admin_routes_are_disabled_or_protected():
    assert _client().get("/api/v1/jobs").json()["error"]["code"] == "admin_disabled"
    client = _client(api_admin_key="root")
    assert client.get("/api/v1/jobs").status_code == 401
    assert client.get("/api/v1/jobs", headers={"X-Admin-Key": "root"}).status_code == 200


def test_rate_limiting():
    client = _client(api_rate_limit_per_minute=2)
    assert [client.get("/api/v1/criteria").status_code for _ in range(2)] == [200, 200]
    limited = client.get("/api/v1/criteria")
    assert limited.status_code == 429 and int(limited.headers["Retry-After"]) >= 1
    assert client.get("/health").status_code == 200  # never rate limited


def test_rate_limiter_refills_per_identity():
    now = [0.0]
    limiter = RateLimiter(60, clock=lambda: now[0])
    assert all(limiter.check("a") == 0 for _ in range(60))
    assert limiter.check("a") > 0 and limiter.check("b") == 0
    now[0] += 1.0  # one token per second at 60/minute
    assert limiter.check("a") == 0
    assert RateLimiter(0).check("x") == 0  # disabled


def test_body_size_limit_with_and_without_content_length():
    client = _client(api_max_body_bytes=300)
    big = {**PAIR, "output_a": "x" * 1000}
    declared = client.post("/api/v1/evaluate/pairwise", json=big)
    assert declared.status_code == 413
    assert declared.json()["error"]["code"] == "payload_too_large"

    def chunks():
        yield b'{"task_description": "t", "output_a": "'
        yield b"x" * 1000
        yield b'", "output_b": "b"}'

    streamed = client.post(
        "/api/v1/evaluate/pairwise", content=chunks(), headers={"Content-Type": "application/json"}
    )
    assert streamed.status_code == 413
    assert client.post("/api/v1/evaluate/pairwise", json=PAIR).status_code == 200


def _status_of_raw_get(app, path: str, *headers: tuple[bytes, bytes]) -> int:
    """Send these header bytes as they are. The test client would encode them again."""
    sent: list[dict] = []
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": "",
        "headers": [(b"host", b"testserver"), *headers],
        "client": ("203.0.113.9", 5000),
        "server": ("testserver", 80),
        "state": {},
    }
    asked = False

    async def receive() -> dict:
        nonlocal asked
        if asked:
            await asyncio.sleep(3600)  # a client that stays connected
        asked = True
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: dict) -> None:
        sent.append(message)

    asyncio.run(app(scope, receive, send))
    return next(m["status"] for m in sent if m["type"] == "http.response.start")


@pytest.mark.parametrize("name", [b"x-note", b"user-agent", b"referer"])
def test_a_header_that_is_not_utf8_does_not_end_in_500(name, client):
    """Latin-1 bytes are allowed in a header value. The size limit read every header as UTF-8."""
    assert _status_of_raw_get(client.app, "/health", (name, b"caf\xe9")) == 200
    assert _status_of_raw_get(client.app, "/api/v1/criteria", (name, b"caf\xe9")) == 200


def test_a_content_length_that_is_no_ascii_number_is_left_to_the_server():
    client = _client(api_max_body_bytes=300)
    odd = client.post(
        "/api/v1/evaluate/pairwise", content=b"{}", headers={b"content-length": b"\xc2\xb2"}
    )
    assert odd.status_code != 500


def test_concurrency_cap_sheds_load(client):
    slots = client.app.state.llm_judge.slots
    acquired = [slots.acquire(blocking=False) for _ in range(4)]
    try:
        busy = client.post("/api/v1/evaluate/pairwise", json=PAIR)
        assert busy.status_code == 503 and busy.headers["Retry-After"] == "5"
        assert busy.json()["error"]["code"] == "server_busy"
    finally:
        for ok in acquired:
            if ok:
                slots.release()
    assert client.post("/api/v1/evaluate/pairwise", json=PAIR).status_code == 200


def test_cors_is_opt_in():
    assert (
        "access-control-allow-origin"
        not in _client().get("/health", headers={"Origin": "https://x.example"}).headers
    )
    allowed = _client(api_cors_origins="https://x.example").get(
        "/health", headers={"Origin": "https://x.example"}
    )
    assert allowed.headers["access-control-allow-origin"] == "https://x.example"


def test_a_browser_page_can_use_an_api_that_requires_keys():
    """The browser asks for permission without the key, so that question must not get a 401."""
    client = _client(api_cors_origins="https://x.example", api_keys="secret-key-1")
    origin = {"Origin": "https://x.example"}
    asked = client.options(
        "/api/v1/evaluate/pairwise",
        headers={
            **origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "x-api-key,content-type",
        },
    )
    assert asked.status_code == 200
    assert asked.headers["access-control-allow-origin"] == "https://x.example"
    # A refusal has to be readable for the page as well, or it only sees a network error.
    refused = client.post("/api/v1/evaluate/pairwise", json=PAIR, headers=origin)
    assert refused.status_code == 401
    assert refused.headers["access-control-allow-origin"] == "https://x.example"


def test_random_api_keys_cannot_bypass_the_rate_limit():
    client = _client(api_rate_limit_per_minute=2)
    codes = [
        client.get("/api/v1/criteria", headers={"X-API-Key": f"random-{i}"}).status_code
        for i in range(4)
    ]
    assert codes == [200, 200, 429, 429]


def test_failed_authentication_is_rate_limited_and_precedes_body_parsing():
    client = _client(api_keys="secret", api_rate_limit_per_minute=3)
    bad = client.post(
        "/api/v1/evaluate/pairwise",
        content=b"{not json",
        headers={"Content-Type": "application/json"},
    )
    assert bad.status_code == 401  # not a 422 about the body
    codes = [
        client.get("/api/v1/criteria", headers={"X-API-Key": "guess"}).status_code for _ in range(3)
    ]
    assert codes[-1] == 429


def test_api_rejects_overlong_criteria_and_literal_wildcards():
    client = _client(api_rate_limit_per_minute=0)
    body = {"task_description": "t", "output_a": "a", "output_b": "b", "criteria": ["x" * 200]}
    response = client.post("/api/v1/evaluate/pairwise", json=body)
    assert response.status_code == 422 and response.json()["error"]["code"] == "invalid_request"
    assert client.get("/api/v1/runs/%25").status_code == 404
    assert client.get("/api/v1/runs/____").status_code == 404


# --- batch, datasets, jobs ---------------------------------------------------------------------


def test_synchronous_batch(client):
    rows = [{"id": str(i), **PAIR} for i in range(3)]
    body = client.post("/api/v1/evaluate/batch", json={"rows": rows}).json()
    assert body["kind"] == "pairwise" and body["summary"]["succeeded"] == 3
    assert [r["id"] for r in body["rows"]] == ["0", "1", "2"]

    invalid = client.post("/api/v1/evaluate/batch", json={"rows": [{"task_description": "t"}]})
    assert invalid.status_code == 422 and invalid.json()["error"]["code"] == "invalid_dataset"

    too_many = _client(api_max_batch_rows=1).post("/api/v1/evaluate/batch", json={"rows": rows})
    assert too_many.status_code == 413 and "jobs" in too_many.json()["error"]["message"]


def test_dataset_validation(client):
    rows = client.post("/api/v1/datasets/validate", json={"rows": [PAIR, PAIR]}).json()
    assert rows["kind"] == "pairwise" and rows["duplicate_content"] == [["0", "1"]]

    csv_text = "task_description,output\nt,o\n,missing\n"
    report = client.post(
        "/api/v1/datasets/validate", json={"content": csv_text, "format": "csv"}
    ).json()
    assert report["source"] == "<upload.csv>" and report["valid_rows"] == 1

    assert client.post("/api/v1/datasets/validate", json={}).status_code == 422
    no_format = client.post("/api/v1/datasets/validate", json={"content": "x"})
    assert "'format' is required" in no_format.json()["error"]["message"]


def test_dataset_content_is_read_as_it_was_sent(client, tmp_path):
    """A line break inside a cell stays what it is, as in the same file on disk."""
    content = 'task_description,output\r\nt,"line1\r\nline2"\r\n'
    sent = client.post(
        "/api/v1/datasets/validate", json={"content": content, "format": "csv"}
    ).json()
    path = tmp_path / "same.csv"
    path.write_bytes(content.encode())
    on_disk = load_dataset(path, settings=Settings(_env_file=None))[1]
    assert sent["preview"][0]["output"] == "line1\r\nline2"
    assert sent["fingerprint"] == on_disk.fingerprint


@pytest.mark.parametrize("fmt", ["../../evil", "csv/../../x", "csv\\..\\..\\x", "CSV", "txt"])
def test_dataset_upload_format_never_reaches_a_path(client, fmt):
    """Only the listed formats are accepted, so a format can't name a file elsewhere."""
    body = {"content": "task_description,output\nt,o\n", "format": fmt}
    assert client.post("/api/v1/datasets/validate", json=body).status_code == 422


def test_job_lifecycle_idempotency_and_experiment_recording(client):
    rows = [{"id": str(i), **PAIR} for i in range(4)]
    payload = {"rows": rows, "experiment": "api-exp", "run_name": "first"}
    created = client.post("/api/v1/jobs", json=payload, headers={"Idempotency-Key": "k1"})
    assert created.status_code == 202
    job_id = created.json()["id"]

    replay = client.post("/api/v1/jobs", json=payload, headers={"Idempotency-Key": "k1"})
    assert replay.status_code == 200 and replay.json()["id"] == job_id
    conflict = client.post(
        "/api/v1/jobs", json={**payload, "run_name": "other"}, headers={"Idempotency-Key": "k1"}
    )
    assert conflict.status_code == 409

    job = _wait_for_job(client, job_id)
    assert job["status"] == "completed" and job["done"] == 4 and job["run_id"]
    assert job["summary"]["succeeded"] == 4
    page = client.get(f"/api/v1/jobs/{job_id}/rows", params={"offset": 1, "limit": 2}).json()
    assert page["total"] == 4 and [r["id"] for r in page["rows"]] == ["1", "2"]

    runs = client.get("/api/v1/runs", params={"experiment": "api-exp"}).json()
    assert runs["total"] == 1 and runs["rows"][0]["id"] == job["run_id"]
    assert client.get("/api/v1/jobs/missing").status_code == 404


def test_an_idempotency_key_belongs_to_the_client_that_sent_it():
    """Two clients may both count "job-1", "job-2": neither may get the other's job."""
    client = _client(api_keys="alice-key,bob-key")
    payload = {"rows": [{"id": "1", **PAIR}]}

    def submit(api_key: str):
        headers = {"X-API-Key": api_key, "Idempotency-Key": "job-1"}
        return client.post("/api/v1/jobs", json=payload, headers=headers)

    alice, bob = submit("alice-key"), submit("bob-key")
    assert (alice.status_code, bob.status_code) == (202, 202)
    assert alice.json()["id"] != bob.json()["id"]
    assert submit("alice-key").json()["id"] == alice.json()["id"]


def test_run_rows_are_paged_by_the_store(client, monkeypatch):
    rows = [{"id": str(i), **PAIR} for i in range(4)]
    created = client.post("/api/v1/jobs", json={"rows": rows, "experiment": "paged"})
    run_id = _wait_for_job(client, created.json()["id"])["run_id"]
    asked = []
    real = ExperimentStore.get_rows
    monkeypatch.setattr(
        ExperimentStore,
        "get_rows",
        lambda self, run, **page: asked.append(page) or real(self, run, **page),
    )
    page = client.get(f"/api/v1/runs/{run_id}/rows", params={"offset": 1, "limit": 2}).json()
    assert page["total"] == 4 and [r["row_id"] for r in page["rows"]] == ["1", "2"]
    assert page["rows"][0]["inputs"] is None  # the texts are stored only on request
    assert asked == [{"limit": 2, "offset": 1}]


def test_an_unavailable_store_is_a_503_that_says_when_to_retry(monkeypatch):
    def fail(self):
        raise StoreUnavailableError("The PostgreSQL store at db can't be used.")

    monkeypatch.setattr(ExperimentStore, "list_experiments", fail)
    response = _client().get("/api/v1/experiments")
    assert response.status_code == 503 and response.headers["Retry-After"] == "10"
    assert response.json()["error"]["code"] == "store_unavailable"


def test_a_store_that_cannot_be_reached_keeps_its_address_to_the_log(monkeypatch, caplog):
    """The reason names the server's database: its user, its host and its name."""

    def fail(self):
        raise StoreUnavailableError(
            "The PostgreSQL store at postgresql://judge:***@db.internal:5432/runs can't be used: "
            "OperationalError"
        )

    monkeypatch.setattr(ExperimentStore, "list_experiments", fail)
    with caplog.at_level("ERROR"):
        response = _client().get("/api/v1/experiments")
    assert response.status_code == 503 and response.headers["Retry-After"] == "10"
    assert response.json()["error"]["code"] == "store_unavailable"
    assert "db.internal" not in response.text and "judge:" not in response.text
    assert "db.internal" in caplog.text  # the person who runs the server reads it there


def test_a_store_that_cannot_be_opened_is_a_503_without_the_servers_path(tmp_path, caplog):
    """It was a 400, as if the request were wrong, and its message gave the path away."""
    location = tmp_path / "private-folder" / "runs.db"
    location.parent.mkdir()
    location.write_bytes(b"these are notes, not a database " * 40)
    app = create_app(_settings(db_path=str(location)))
    client = TestClient(app, raise_server_exceptions=False)
    with caplog.at_level("ERROR", logger="llm_judge.api.state"):
        response = client.get("/api/v1/experiments")
    assert response.status_code == 503 and response.headers["Retry-After"] == "10"
    assert response.json()["error"]["code"] == "store_unavailable"
    assert "private-folder" not in response.text
    assert "private-folder" in caplog.text  # the person who runs the server reads it there
    location.unlink()
    assert client.get("/api/v1/experiments").json() == []  # and it works once that is fixed


def test_benchmark_job(client):
    created = client.post("/api/v1/benchmarks/rag/jobs", json={"experiment": "bench"})
    job = _wait_for_job(client, created.json()["id"])
    assert job["status"] == "completed" and job["kind"] == "reference" and job["total"] == 5
    run = client.get(f"/api/v1/runs/{job['run_id']}").json()
    assert run["dataset_source"] == "sample:rag" and run["criteria"] == [
        "Correctness",
        "Factual Consistency",
    ]
    assert client.post("/api/v1/benchmarks/nope/jobs", json={}).status_code == 404


def test_cancelling_a_running_job():
    release = threading.Event()

    class SlowMock(MockProvider):
        def complete_json(self, messages):
            release.wait(5)
            return super().complete_json(messages)

    client = _client(judge=Judge(provider=SlowMock(), settings=_settings()))
    rows = [{"id": str(i), **PAIR} for i in range(20)]
    job_id = client.post("/api/v1/jobs", json={"rows": rows}).json()["id"]
    cancelled = client.delete(f"/api/v1/jobs/{job_id}")
    assert cancelled.status_code == 200
    release.set()
    job = _wait_for_job(client, job_id)
    assert job["status"] == "cancelled" and job["done"] < 20


def _judge_with_calls(limit: int) -> Judge:
    provider = QuotaProvider(MockProvider(), [CallBudget(limit, name="daily budget")])
    return Judge(provider=provider, settings=_settings())


def test_a_job_stopped_by_a_spent_quota_says_why_and_keeps_its_rows():
    client = _client(judge=_judge_with_calls(1), batch_max_workers=1)
    job = client.post("/api/v1/jobs", json={"rows": [PAIR, PAIR | {"output_a": "x"}]}).json()
    done = _wait_for_job(client, job["id"])
    assert done["status"] == "failed"  # nobody cancelled it
    assert "daily budget of 1" in done["error"]
    assert done["summary"]["succeeded"] == 1
    assert client.get(f"/api/v1/jobs/{job['id']}/rows").json()["total"] == 1


def test_a_batch_stopped_by_a_spent_quota_says_why():
    client = _client(judge=_judge_with_calls(1), batch_max_workers=1)
    rows = [PAIR, PAIR | {"output_a": "x"}]
    body = client.post("/api/v1/evaluate/batch", json={"rows": rows}).json()
    assert len(body["rows"]) == 1 and body["summary"]["interrupted"]
    assert "daily budget of 1" in body["stop_reason"]
    unlimited = _client().post("/api/v1/evaluate/batch", json={"rows": rows}).json()
    assert unlimited["stop_reason"] is None


def test_job_manager_queue_failure_and_eviction():
    gate = threading.Event()
    record = PairwiseRecord(id="1", **PAIR)

    def blocking(records, stop, progress):
        gate.wait(5)
        return RunReport(kind="pairwise", outcomes=[], total=len(records))

    manager = JobManager(max_running=1, max_queued=1, max_retained=2)
    running, _ = manager.submit([record], "pairwise", blocking, payload=1)
    deadline = time.monotonic() + 5
    while running.status != "running" and time.monotonic() < deadline:
        time.sleep(0.01)
    queued, _ = manager.submit([record], "pairwise", blocking, payload=2)
    with pytest.raises(QueueFullError):
        manager.submit([record], "pairwise", blocking, payload=3)
    assert manager.cancel(queued.id).status == "cancelled"
    assert manager.cancel("nope") is None
    gate.set()

    def failing(records, stop, progress):
        raise ProviderError("boom")

    failed, _ = manager.submit([record], "pairwise", failing, payload=4, idempotency_key="x")
    with pytest.raises(IdempotencyConflictError):
        manager.submit([record], "pairwise", failing, payload=5, idempotency_key="x")
    deadline = time.monotonic() + 5
    while failed.status != "failed" and time.monotonic() < deadline:
        time.sleep(0.01)
    assert failed.status == "failed" and failed.error == "boom"
    assert running.status == "completed"

    gate.clear()
    busy, _ = manager.submit([record], "pairwise", blocking, payload=6)
    deadline = time.monotonic() + 5
    while busy.status != "running" and time.monotonic() < deadline:
        time.sleep(0.01)
    waiting, _ = manager.submit([record], "pairwise", blocking, payload=7)
    threading.Timer(0.1, gate.set).start()
    manager.shutdown()
    assert waiting.status == "cancelled"  # queued jobs don't linger as "queued"
    assert len(manager.list()) <= 4  # finished jobs are evicted past max_retained


# --- experiments ---------------------------------------------------------------------------------


def test_experiment_endpoints():
    store = ExperimentStore(":memory:")
    client = _client(store=store, api_admin_key="root")
    ids = []
    for name in ("v1", "v2"):
        job = client.post(
            "/api/v1/benchmarks/general_qa/jobs", json={"experiment": "qa", "run_name": name}
        ).json()
        ids.append(_wait_for_job(client, job["id"])["run_id"])

    assert [e["name"] for e in client.get("/api/v1/experiments").json()] == ["qa"]
    stats = client.get("/api/v1/statistics").json()
    assert stats == {
        "experiments": 1,
        "runs": 2,
        "rows_evaluated": 12,
        "runs_by_kind": {"reference": 2},
        "runs_by_status": {"completed": 2},
    }
    rows = client.get(f"/api/v1/runs/{ids[0]}/rows", params={"limit": 500}).json()
    assert rows["limit"] == 200 and rows["total"] == 6

    comparison = client.get(
        "/api/v1/runs/compare", params={"baseline": ids[0], "candidate": ids[1]}
    ).json()
    assert comparison["verdict"] == "no_significant_change"
    assert client.get("/api/v1/runs/compare", params={"baseline": ids[0]}).status_code == 422

    assert client.get("/api/v1/runs/missing").status_code == 404
    assert client.delete(f"/api/v1/runs/{ids[0]}").status_code == 401
    assert (
        client.delete(f"/api/v1/runs/{ids[0]}", headers={"X-Admin-Key": "root"}).status_code == 204
    )
    assert client.get(f"/api/v1/runs/{ids[0]}").status_code == 404


def test_api_judge_agreement(client):
    ids = []
    for _ in range(2):
        job = client.post("/api/v1/benchmarks/safety/jobs", json={"experiment": "a"}).json()
        ids.append(_wait_for_job(client, job["id"])["run_id"])
    agreement = client.get("/api/v1/runs/agreement", params={"run_a": ids[0], "run_b": ids[1]})
    assert agreement.status_code == 200 and agreement.json()["cohen_kappa"] == 1.0


@pytest.mark.parametrize(
    "path, body",
    [
        ("/api/v1/jobs", {"rows": [{"id": "1", **PAIR}]}),
        ("/api/v1/benchmarks/safety/jobs", {}),
    ],
)
@pytest.mark.parametrize("name", ["   ", "\t"])
def test_a_job_with_a_blank_experiment_name_is_refused_before_judging(path, body, name, client):
    """It was accepted and judged, and failed when the run was to be recorded."""
    response = client.post(path, json={**body, "experiment": name})
    assert response.status_code == 422
    assert "experiment" in json.dumps(response.json())
    assert client.app.state.llm_judge.jobs.list() == []  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    "path, body",
    [
        ("/api/v1/jobs", {"rows": [{"id": "1", **PAIR}]}),
        ("/api/v1/benchmarks/safety/jobs", {}),
    ],
)
@pytest.mark.parametrize("field", ["experiment", "run_name"])
def test_a_job_with_a_very_long_name_is_refused(path, body, field, client):
    """Names are kept for good and come back in every list of runs: 480 kB of name did too."""
    kept = client.post(path, json={**body, "experiment": "e", field: "n" * 200})
    assert kept.status_code == 202
    assert _wait_for_job(client, kept.json()["id"])["status"] == "completed"
    refused = client.post(path, json={**body, "experiment": "e", field: "n" * 201})
    assert refused.status_code == 422 and field in json.dumps(refused.json())


def test_a_job_with_a_row_nested_too_deeply_is_refused(client):
    """Read in, but too deep to be written out again for the queue: that was a 500."""
    row = json.dumps({"id": "deep", **PAIR}).replace('"deep"', "[" * 900 + "]" * 900)
    raw = '{"rows": [' + row + "]}"
    response = client.post(
        "/api/v1/jobs", content=raw.encode(), headers={"Content-Type": "application/json"}
    )
    assert response.status_code == 422, response.text
    assert response.json()["error"]["code"] in ("invalid_request", "validation_error")
    assert client.app.state.llm_judge.jobs.list() == []  # type: ignore[attr-defined]


@pytest.mark.parametrize("wait", ["inf", "nan", "1e308", "-5"])
def test_a_judge_server_that_asks_for_an_impossible_wait_is_a_clean_error(wait, monkeypatch):
    """'Retry-After: inf' is a number to float(): the reply that passed it on was a 500."""
    monkeypatch.setattr("llm_judge.judge._sleep", lambda seconds: None)
    provider = OpenAICompatibleProvider(
        "https://judge.example/v1",
        "m",
        transport=httpx.MockTransport(
            lambda request: httpx.Response(429, text="slow down", headers={"Retry-After": wait})
        ),
    )
    settings = _settings(provider="openai_compatible", openai_base_url="https://judge.example/v1")
    client = _client(judge=Judge(provider=provider, settings=settings))
    response = client.post(
        "/api/v1/evaluate/pointwise", json={"task_description": "t", "output": "o"}
    )
    assert response.status_code in (429, 502, 503), response.text
    assert response.json()["error"]["code"] != "internal_error"


def test_validating_yaml_counts_as_an_evaluation(client):
    """Reading it takes seconds where the other formats take milliseconds, and had no cap."""
    pytest.importorskip("yaml")
    yaml_body = {"content": "- {task_description: t, output: o}\n", "format": "yaml"}
    csv_body = {"content": "task_description,output\nt,o\n", "format": "csv"}
    slots = client.app.state.llm_judge.slots  # type: ignore[attr-defined]
    acquired = [slots.acquire(blocking=False) for _ in range(4)]
    try:
        busy = client.post("/api/v1/datasets/validate", json=yaml_body)
        assert busy.status_code == 503 and busy.json()["error"]["code"] == "server_busy"
        assert client.post("/api/v1/datasets/validate", json=csv_body).status_code == 200
    finally:
        for ok in acquired:
            if ok:
                slots.release()
    assert client.post("/api/v1/datasets/validate", json=yaml_body).json()["valid_rows"] == 1


# --- serve command -----------------------------------------------------------------------------


def test_serve_command(monkeypatch, capsys):
    calls = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: calls.update(kw, app=app))
    monkeypatch.setattr(config_module, "get_settings", lambda: _settings())
    assert main(["serve"]) == 0
    assert calls["host"] == "127.0.0.1" and calls["port"] == 8000
    assert "warning" not in capsys.readouterr().err

    assert main(["serve", "--host", "0.0.0.0", "--port", "9000"]) == 0
    assert "without JUDGE_API_KEYS" in capsys.readouterr().err


@pytest.mark.parametrize(
    "level, passed",
    [("WARN", 30), ("fatal", 50), ("verbose", 20), ("DEBUG", "debug"), ("trace", "trace")],
)
def test_serve_hands_the_web_server_a_log_level_it_knows(level, passed, monkeypatch):
    """WARN, FATAL and a name that is no level ended in a KeyError from Uvicorn."""
    calls = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: calls.update(kw))
    monkeypatch.setattr(config_module, "get_settings", lambda: _settings())
    try:
        assert main(["--log-level", level, "serve"]) == 0
    finally:
        configure_logging("INFO")
    assert calls["log_level"] == passed
    assert isinstance(passed, int) or passed in uvicorn.config.LOG_LEVELS


@pytest.mark.parametrize("keys", [" ", ",", " , ,"])
def test_serve_warns_when_the_keys_setting_holds_no_key(keys, monkeypatch, capsys):
    """Such a value leaves the API open, but it counted as "keys are set"."""
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: None)
    monkeypatch.setattr(config_module, "get_settings", lambda: _settings(api_keys=keys))
    assert main(["serve", "--host", "0.0.0.0"]) == 0
    assert "without JUDGE_API_KEYS" in capsys.readouterr().err


def _served(monkeypatch, **overrides):
    """The app of `llm-judge serve` inside the layers that Uvicorn puts around it."""
    made = {}

    def run(app, **options):
        config = uvicorn.Config(app, **{**options, "log_config": None})
        config.load()  # builds what a running server would serve, and opens no port
        made["app"] = config.loaded_app

    monkeypatch.setattr(uvicorn, "run", run)
    monkeypatch.setattr(config_module, "get_settings", lambda: _settings(**overrides))
    assert main(["serve"]) == 0
    return made["app"]


def _visits(app, peer: str, *forwarded_for: str) -> list[int]:
    return [_status_below(app, "", {"X-Forwarded-For": v}, peer=peer) for v in forwarded_for]


def test_serve_believes_a_forwarded_address_from_nobody_it_was_not_told_of(monkeypatch):
    """Uvicorn believes the header from the server's own machine. A client there had a new
    address for every request, and so a rate limit that never came."""
    monkeypatch.delenv("FORWARDED_ALLOW_IPS", raising=False)
    app = _served(monkeypatch, api_rate_limit_per_minute=3)
    visitors = [f"198.51.100.{n}" for n in range(5)]
    assert _visits(app, "127.0.0.1", *visitors) == [200, 200, 200, 429, 429]


def test_serve_believes_the_proxies_it_was_told_of(monkeypatch):
    monkeypatch.delenv("FORWARDED_ALLOW_IPS", raising=False)
    app = _served(
        monkeypatch, api_rate_limit_per_minute=2, api_trusted_proxies="10.0.0.9, 10.1.0.0/16"
    )
    one, other = "198.51.100.1", "198.51.100.2"
    # Behind the proxy, every visitor has an allowance of their own...
    assert _visits(app, "10.0.0.9", one, other, one, one) == [200, 200, 200, 429]
    # ...and keeps it whatever address they wrote in front of the one the proxy added.
    assert _visits(app, "10.1.2.3", f"203.0.113.50, {one}") == [429]
    # Anybody else is the address they connect from.
    assert _visits(app, "192.0.2.4", "198.51.100.7", "198.51.100.8", "198.51.100.9") == [
        200,
        200,
        429,
    ]


def test_serve_leaves_uvicorns_own_setting_in_force_when_ours_is_empty(monkeypatch):
    calls = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: calls.update(kw))
    monkeypatch.delenv("FORWARDED_ALLOW_IPS", raising=False)
    monkeypatch.setattr(config_module, "get_settings", lambda: _settings())
    assert main(["serve"]) == 0
    assert calls["proxy_headers"] is False and "forwarded_allow_ips" not in calls

    monkeypatch.setenv("FORWARDED_ALLOW_IPS", "10.0.0.9")
    assert main(["serve"]) == 0
    assert (calls["proxy_headers"], calls["forwarded_allow_ips"]) == (True, "10.0.0.9")

    ours = _settings(api_trusted_proxies=" 10.0.0.1 ,::1,")
    monkeypatch.setattr(config_module, "get_settings", lambda: ours)
    assert main(["serve"]) == 0
    assert (calls["proxy_headers"], calls["forwarded_allow_ips"]) == (True, "10.0.0.1,::1")


@pytest.mark.parametrize("proxies, believed", [("", False), ("10.0.0.9", True)])
def test_serve_with_json_logs_still_says_whom_to_believe(proxies, believed, monkeypatch):
    """Its two sets of options for Uvicorn go together. Without the first, Uvicorn would
    believe the server's own machine again."""
    calls = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: calls.update(kw))
    monkeypatch.delenv("FORWARDED_ALLOW_IPS", raising=False)
    settings = _settings(log_format="json", api_trusted_proxies=proxies)
    monkeypatch.setattr(config_module, "get_settings", lambda: settings)
    try:
        assert main(["serve"]) == 0
    finally:
        configure_logging("INFO")
    assert (calls["log_config"], calls["access_log"]) == (None, False)
    assert calls["proxy_headers"] is believed
    assert calls.get("forwarded_allow_ips") == (proxies or None)


@pytest.mark.parametrize(
    "value", ["127.0.0.l", "proxy.internal", "10.0.0.5/8", "*", "10.0.0.1 10.0.0.2", "10.0.0.1,x"]
)
def test_serve_refuses_a_trusted_proxy_that_is_no_address(value, monkeypatch, capsys):
    """Uvicorn takes such a value without a word, and then believes nobody."""
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: pytest.fail("the server started"))
    monkeypatch.setattr(config_module, "get_settings", lambda: _settings(api_trusted_proxies=value))
    assert main(["serve"]) == 2
    message = capsys.readouterr().err
    assert "JUDGE_API_TRUSTED_PROXIES" in message and value not in message


def test_the_mitigation_override_keeps_the_judges_cache_and_rate_limit_pause():
    """The override used to build a second judge that ignored both."""
    provider = FakeProvider(make_payload(make_entry("Helpfulness", 8, 4)))
    judge = Judge(provider, Settings(_env_file=None), cache=ResultCache(8))
    client = _client(judge=judge)
    body = {**PAIR, "mitigate_position_bias": True}
    for _ in range(2):
        response = client.post("/api/v1/evaluate/pairwise", json=body)
        assert response.json()["metadata"]["position_bias_mitigated"] is True
    assert provider.calls == 2  # both orders once; the second request came from the cache
    judge._cooldown.extend(30)
    override = client.app.state.llm_judge.judge(True)  # type: ignore[attr-defined]
    assert override._cooldown.remaining() > 0


def test_runs_can_be_filtered_and_searched():
    store = ExperimentStore(":memory:")
    client = _client(store=store)
    for name in ("general_qa", "summarization"):
        job = client.post(f"/api/v1/benchmarks/{name}/jobs", json={"experiment": name}).json()
        _wait_for_job(client, job["id"])

    def found(**params):
        body = client.get("/api/v1/runs", params=params).json()
        assert body["total"] == len(body["rows"])
        return [r["experiment"] for r in body["rows"]]

    assert found() == ["summarization", "general_qa"]
    assert found(kind="pairwise") == ["summarization"]
    assert found(q="GENERAL") == ["general_qa"]
    assert found(judge="mock/mock-heuristic-v1", status="completed", since="2026-01-01T00:00:00Z")
    assert found(since="2999-01-01T00:00:00Z") == []
    assert client.get("/api/v1/runs", params={"kind": "nope"}).status_code == 422
