# Configuration

Every setting is an environment variable. A `.env` file in the working folder is read as well,
and the dashboard also reads Streamlit secrets.
[`.env.example`](../../.env.example) is a template with every setting.

Most projects need one line, `GROQ_API_KEY=...`, and the defaults for the rest.

## Judge

| Variable | Default | Description |
|---|---|---|
| `JUDGE_PROVIDER` | `groq` | `groq`, `ollama`, `openai_compatible`, `panel` or `mock`. See [Providers](providers.md). |
| `JUDGE_TEMPERATURE` | `0.0` | Sampling temperature. 0 is the most repeatable. |
| `JUDGE_SEED` | *(empty)* | Asks the server for the same sample each time. Best effort: a new model build or other hardware can still change it. |
| `JUDGE_REASONING_EFFORT` | *(empty)* | How much a reasoning model thinks first, such as `low`, `medium` or `high`. Empty leaves it to the model. A model without this setting refuses the request. |
| `JUDGE_STRICT_JSON` | `true` | Hold replies to a JSON schema where the server and model support it, and use JSON mode elsewhere. |
| `JUDGE_REQUEST_TIMEOUT` | `60` | Timeout of a request in seconds. |
| `JUDGE_MAX_RETRIES` | `3` | Retries after a temporary failure. |
| `JUDGE_MAX_PARSE_RETRIES` | `1` | Repair retries after a malformed reply or one that doesn't match the request. |

### Groq

| Variable | Default | Description |
|---|---|---|
| `GROQ_API_KEY` | — | Required for the `groq` provider. |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | The model that judges. |

### Ollama

| Variable | Default | Description |
|---|---|---|
| `JUDGE_OLLAMA_BASE_URL` | `http://localhost:11434` | Address of the server. |
| `JUDGE_OLLAMA_MODEL` | `llama3.2` | The model that judges. |
| `JUDGE_OLLAMA_NUM_CTX` | `0` | Context window in tokens. `0` leaves it to the server: 4,096 below 24 GiB of video memory. If the texts don't fit, the evaluation fails and says so. |

### OpenAI-compatible servers

| Variable | Default | Description |
|---|---|---|
| `JUDGE_OPENAI_BASE_URL` | — | Base URL of the API, usually ending in `/v1`. |
| `JUDGE_OPENAI_MODEL` | — | Name of the model on that server. |
| `JUDGE_OPENAI_API_KEY` | — | Optional bearer token. |
| `JUDGE_OPENAI_JSON_MODE` | `true` | Ask for JSON with `response_format`. Turn it off for servers that reject it. |
| `JUDGE_OPENAI_MAX_TOKENS` | `0` | Longest reply in tokens, including what a reasoning model thinks first. `0` leaves it to the server. Some stop at 256, which cuts most verdicts off: set it to `4096` there. |

A base URL may contain a login, as in `https://user:password@host`. It is sent as a header and
shown nowhere. This holds for the Ollama, OpenAI-compatible and embeddings addresses.

### Fallback and panel

| Variable | Default | Description |
|---|---|---|
| `JUDGE_FALLBACK_PROVIDERS` | *(empty)* | Providers to try in order when the primary one fails, separated by commas. Not `mock`. |
| `JUDGE_PANEL` | *(empty)* | The judges of `JUDGE_PROVIDER=panel`, separated by commas, as `provider:model` or as `provider` for its configured model. At least two, and not `mock`. |

## Judging

| Variable | Default | Description |
|---|---|---|
| `JUDGE_MITIGATE_POSITION_BIAS` | `false` | Judge each pair in both orders. |
| `JUDGE_PARALLEL_BIAS_RUNS` | `true` | Judge the two orders at the same time. |
| `JUDGE_TIE_MARGIN` | `0.06` | Score gap, from 0 to 1, that counts as a tie. The default is just over half a point on a scale from 1 to 10. |
| `JUDGE_VERBOSITY_RATIO` | `2.0` | Ratio of lengths at which a long winner is flagged. |
| `JUDGE_MAX_CRITERIA` | `20` | Most criteria per evaluation. |
| `JUDGE_MAX_CANDIDATES` | `8` | Most candidates per ranking. A round robin takes n(n-1)/2 comparisons. |
| `JUDGE_MAX_INPUT_CHARS` | `50000` | Longer inputs are cut, with a warning. |
| `JUDGE_MAX_INSTRUCTIONS_CHARS` | `2000` | Longer instructions for the judge are cut, with a warning. |

## Cost and caching

| Variable | Default | Description |
|---|---|---|
| `JUDGE_PRICES` | *(empty)* | Your prices per million tokens as `model=input/output`, separated by commas and in one currency. Results then carry a `cost`. |
| `JUDGE_CACHE_SIZE` | `0` (off) | Number of results to keep in memory and reuse for identical evaluations at temperature 0. |

## Semantic similarity

Reference grading can add an embedding-based `semantic_similarity`. CI tests both backends against
a live Ollama server. Groq has no embeddings API.

| Variable | Default | Description |
|---|---|---|
| `JUDGE_EMBEDDINGS_PROVIDER` | *(empty)* | `ollama` or `openai_compatible`. Empty turns the metric off. |
| `JUDGE_EMBEDDINGS_MODEL` | *(empty)* | The embedding model, such as `nomic-embed-text` on Ollama. |
| `JUDGE_EMBEDDINGS_BASE_URL` | *(the provider's)* | Another address for embeddings. |
| `JUDGE_EMBEDDINGS_API_KEY` | *(the provider's)* | Key for that address. `JUDGE_OPENAI_API_KEY` is used only on its own server: an address on another host or port gets the key you name here, or none. |

## Datasets and run history

| Variable | Default | Description |
|---|---|---|
| `JUDGE_BATCH_MAX_WORKERS` | `4` | Rows judged at the same time. Doubled when both orders are judged in parallel. |
| `JUDGE_MAX_DATASET_BYTES` | `50000000` | Larger files are refused before they are read. |
| `JUDGE_MAX_DATASET_ROWS` | `100000` | Most rows per dataset. |
| `JUDGE_DB_PATH` | `.llm_judge/experiments.db` | Where runs are recorded: a SQLite file, or a `postgresql://` URL (needs the `postgres` extra). Passwords are hidden wherever the location is shown. Other forms, such as `host=… password=…` or the URL of another database, are refused. |
| `JUDGE_STORE_INPUTS` | `false` | Also store the judged texts with each run. Off, only their hashes are kept. |

## REST API

[REST API](rest-api.md#protection) explains how these work together.

| Variable | Default | Description |
|---|---|---|
| `JUDGE_API_KEYS` | — | Keys that `/api/v1` accepts, separated by commas. The API is open without them. |
| `JUDGE_API_ADMIN_KEY` | — | Enables the admin routes. |
| `JUDGE_API_RATE_LIMIT` | `60` | Requests per minute and client. `0` turns the limit off. |
| `JUDGE_API_TRUSTED_PROXIES` | — | Addresses or networks of the reverse proxies in front of `llm-judge serve`, separated by commas. `X-Forwarded-For` is believed only from them. |
| `JUDGE_API_CORS_ORIGINS` | — | Allowed origins, separated by commas. CORS is off without them. |
| `JUDGE_API_MAX_BODY_BYTES` | `1000000` | Larger request bodies get a 413. |
| `JUDGE_API_MAX_CONCURRENT` | `4` | Evaluations at the same time before a 503. |
| `JUDGE_API_MAX_BATCH_ROWS` | `50` | Most rows in a synchronous batch. |
| `JUDGE_API_MAX_JOB_ROWS` | `1000` | Most rows in a job. |
| `JUDGE_API_MAX_QUEUED_JOBS` | `10` | Waiting jobs before a 429. |
| `JUDGE_API_JOBS_DIR` | — | Folder that keeps jobs across restarts, for one server at a time. It holds the texts of a job until the job ends. |

## Public demo

These settings protect a dashboard that anyone can open. See
[Deployment](../project/deployment.md#what-demo-mode-protects).

| Variable | Default | Description |
|---|---|---|
| `JUDGE_DEMO_MODE` | `false` | Turns on the limits below and keeps each visitor's data in their session. |
| `JUDGE_DEMO_SESSION_CALLS` | `25` | Live judge calls per visitor session. |
| `JUDGE_DEMO_DAILY_CALLS` | `90` | Live judge calls per day, for all visitors together. |
| `JUDGE_DEMO_MAX_INPUT_CHARS` | `4000` | Longest input in characters. |
| `JUDGE_DEMO_MAX_ROWS` | `25` | Most rows per dataset run. |
| `JUDGE_DEMO_MAX_CANDIDATES` | `5` | Most candidates per ranking. |

## Logging

| Variable | Default | Description |
|---|---|---|
| `LOG_LEVEL` | `INFO` | How much is logged. |
| `LOG_FORMAT` | `text` | `json` writes one object per line, and one line per evaluation, never with the texts. Any other value is the text format. |
