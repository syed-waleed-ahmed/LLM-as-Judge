# REST API

The REST API offers the same evaluations to other languages and services. This page explains
how it behaves. The [API reference](../project/api-reference.md#rest-api) lists every route,
and a running server has interactive documentation at `/docs`.

## Start the server

```bash
pip install "llm-as-judge-platform[api]"
llm-judge serve    # http://127.0.0.1:8000
```

`serve` listens on localhost by default, and warns when it is exposed without API keys. There
is no public instance. [Deployment](../project/deployment.md#rest-api-local-or-self-hosted)
has the steps for a server of your own.

## Send a request

```bash
curl -s http://127.0.0.1:8000/api/v1/evaluate/pairwise \
  -H "Content-Type: application/json" \
  -d '{"task_description": "Explain DNS", "output_a": "...", "output_b": "...",
       "criteria": ["Helpfulness", {"name": "Accuracy", "weight": 2}]}'
```

The reply is the same [result](evaluations.md#the-result) that the Python library returns.
Every error uses one envelope with a request id:

```json
{"error": {"code": "...", "message": "...", "request_id": "...", "details": null}}
```

## Protection

| Protection | Behaviour | Setting |
|---|---|---|
| API keys | Requests to `/api/v1` need a key, sent as `X-API-Key: <key>` or `Authorization: Bearer <key>`. Without this setting the API is open. | `JUDGE_API_KEYS` |
| Admin routes | Deleting runs and listing all jobs also need `X-Admin-Key: <key>`. They are disabled without this setting. | `JUDGE_API_ADMIN_KEY` |
| Rate limit | A limit per client and minute. Beyond it, the answer is 429 with `Retry-After`. | `JUDGE_API_RATE_LIMIT` |
| Request size | Larger bodies get a 413. | `JUDGE_API_MAX_BODY_BYTES` |
| Concurrency | More evaluations at once get a 503, so a burst can't use up a quota unnoticed. | `JUDGE_API_MAX_CONCURRENT` |
| Job queue | When the queue is full, new jobs get a 429. | `JUDGE_API_MAX_QUEUED_JOBS` |

A client is its API key or, without a valid key, the address it connects from. Behind a
reverse proxy, that is the proxy's address for everybody until you name the proxy in
`JUDGE_API_TRUSTED_PROXIES`.

Keys separate rate limits, not data: every key can read every recorded run. See
[who can see what](../../SECURITY.md#who-can-see-what).

## Batches and jobs

`POST /api/v1/evaluate/batch` judges a few rows and answers when they are done. For more
rows, `POST /api/v1/jobs` queues a job and returns at once. Ask `GET /api/v1/jobs/{job_id}`
for its state, and `GET /api/v1/jobs/{job_id}/rows` for its results.

- **Repeating a request.** With an `Idempotency-Key` header, the same request returns the same
  job instead of starting another, and a different request with the same key is refused. Keys are
  kept apart per API key or client address.
- **Recording.** `experiment` and `run_name`, each up to 200 characters, record the job as a
  run. The run is recorded once, except when the server dies between recording it and noting
  that the job ended.
- **Spent quotas.** When a call budget or the provider's daily quota runs out, a batch returns
  the rows it finished and a `stop_reason`. A job ends as `failed` with the reason in `error`,
  and its finished rows stay available.

### Jobs that survive a restart

Jobs live in memory. With `JUDGE_API_JOBS_DIR`, they survive a restart, even when the server
was killed: finished jobs keep their results, and the others continue with the rows that are
left.

- The folder holds the rows of a job, texts included, until the job ends, and its results for
  up to 30 days. One server at a time can use it.
- If the server comes back with another judge or other settings, a job with judged rows fails
  instead, because its rows wouldn't compare.
- If the server comes back unable to judge, for example without its provider key, the job is
  shown as failed and is tried again at the next start. `DELETE /api/v1/jobs/{job_id}` cancels
  it for good.

## Logs and totals

With `LOG_FORMAT=json`, every log line is one JSON object, and each evaluation adds one with
its id, the judge, the calls, tokens and seconds it took, and how it ended. Lines from the same
request, job or evaluation share an id, which the result carries as `metadata.evaluation_id`.
The texts and the judge's words are never logged.

`GET /api/v1/system/status` has the totals since the server started: evaluations, failures by
type, tokens, and jobs by state.
