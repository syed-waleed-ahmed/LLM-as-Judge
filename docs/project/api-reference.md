# API reference

The same engine has four interfaces. This page lists every entry point; the
docstrings and the OpenAPI schema (`/docs` on a running server) hold the full
details. A test keeps this page in sync with the code, failing if a CLI
command or REST route is added without being documented here.

## Python library

```python
from llm_judge import Judge

judge = Judge()  # provider and settings from env / .env
judge = Judge(provider=..., settings=...)
```

| Method | Returns | Purpose |
|---|---|---|
| `judge.evaluate(task_description, output_a, output_b, criteria, *, candidate_a_model=None, candidate_b_model=None, instructions=None)` | `JudgeResult` | Pairwise comparison |
| `judge.evaluate_pointwise(task_description, output, criteria="Helpfulness", *, reference=None, candidate_model=None, instructions=None)` | `PointwiseResult` | Grade one output |
| `judge.evaluate_reference(task_description, output, reference, criteria=None, *, candidate_model=None, instructions=None)` | `PointwiseResult` | Grade against an expected answer |
| `judge.rank(task_description, candidates, criteria="Helpfulness", *, strategy="round_robin", candidate_models=None, max_workers=None, instructions=None)` | `RankingResult` | Leaderboard of 2+ candidates |
| `judge.evaluate_rag(question, contexts, answer, *, reference=None)` | `RagResult` | RAG faithfulness, relevance, context precision/recall |
| `judge.evaluate_agent(trace, criteria=None, *, candidate_model=None)` | `AgentResult` | Agent trajectory checks and grade |

Criteria may be preset names, custom names, or `Criterion(name, description,
scale_min=1, scale_max=10, weight=1.0, levels=())` objects. `levels` says what
scores mean, as `{1: "Wrong", 10: "Right and complete"}`: up to 11 scores, each
in at most 300 characters. Over the API it is an object with the scores as keys.

Each method has an async twin with the same arguments and result:
`aevaluate`, `aevaluate_pointwise`, `aevaluate_reference`, `arank`,
`aevaluate_rag` and `aevaluate_agent`. Each runs the method in a worker thread
(`asyncio.to_thread`), so it doesn't block the event loop.

`Judge(provider=None, settings=None, *, cache=None)`: `cache` is an optional
`llm_judge.cache.ResultCache`. With `JUDGE_CACHE_SIZE > 0`, judges share a
process-wide cache of that size. Only temperature-0 results are cached, hits
carry `metadata["cache_hit"] = True`, and `judge.without_cache()` returns an
uncached copy.

`result.metadata["usage"]` holds a `Usage`: `calls`, `prompt_tokens`,
`completion_tokens`, `calls_without_tokens` (the server didn't report any) and,
with `JUDGE_PRICES`, `cost`. It covers repair retries, both orders of a
comparison and every match of a ranking, but not calls that failed. A cached
result has zero calls. `DatasetSummary.usage` adds up the rows that succeeded.

`result.metadata["fingerprints"]` lists the ids that the server gave for its
model build (Groq's `system_fingerprint`), if it sends one. When a rerun with
the same `JUDGE_SEED` gives other scores, another id is a possible reason. A
different id doesn't mean that the model was updated: in our calls to Groq's
`gpt-oss-120b`, the id often differed between two calls seconds apart.
`measure_consistency` gives each sample its own seed, counted up from
`JUDGE_SEED`, so its samples still vary.

`result.metadata["evaluation_id"]` names the evaluation in the log, see
`LOG_FORMAT`. `Judge.activity()` returns the totals since the judge was built
(`since`, `evaluations`, `failed` by type of error, `usage`), including those of
its copies and of evaluations that failed. An answer from the cache doesn't count.

`Judge(..., embedder=None)`: an optional `llm_judge.providers.embeddings`
backend (`OllamaEmbeddings`, `OpenAICompatibleEmbeddings`, or anything with
`model` and `embed(texts)`). By default it comes from `JUDGE_EMBEDDINGS_*`. With
one, reference grading fills `reference_metrics.semantic_similarity` (cosine,
-1 to 1) and `embedding_model`. If embedding fails, the grade still succeeds
and carries a `semantic_similarity_unavailable` warning.

`instructions` is optional guidance for the judge (for example "Penalise answers
that state facts without a source"). It goes into the system prompt as evaluator
guidance, outside the untrusted-content markers, and can't change the response
format. It is recorded in `result.metadata["instructions"]`, and
`DatasetRunner(..., instructions=...)` records it in the experiment run's
configuration, so comparisons flag runs judged with different guidance. Text
longer than `JUDGE_MAX_INSTRUCTIONS_CHARS` is truncated with an
`input_truncated` warning. The mock judge, a text heuristic, ignores
instructions.

| Module | Key entry points |
|---|---|
| `llm_judge.jobs` | `JobManager` (a bounded background queue for dataset runs, with `submit`, `get`, `list`, `cancel`, `restore` and `shutdown`) and `Job` (`info`, `rows`, `wait`, `cancel`) |
| `llm_judge.job_files` | `JobFolder(path)`, for a `JobManager(folder=...)` whose jobs survive a restart |
| `llm_judge.datasets` | `load_dataset`, `load_rows` (in-memory rows only, for untrusted input), `validate_dataset`, `DatasetRunner` (its `fingerprint(records)` names the rows and how they are judged, for example for a checkpoint), `write_outcomes`, `summarize`, `load_sample`, `sample_records`, `split_records` |
| `llm_judge.experiments` | `ExperimentStore(location)` (a SQLite path, `:memory:` or a `postgresql://` URL; `.backend`, and `.location` with the password redacted; `save_review`, `list_reviews`, `save_profile`, `list_profiles`; `list_runs` and `count_runs` filter and search), `record_dataset_run`, `compare_runs`, `row_deltas`, `row_flags` (why a row deserves a look), `run_health` (flagged rows, failures by cause, time per verdict and agreement with labels, from a run's stored rows), `failure_cause` (what the failures of one cause share, to add them up over several runs), `doubtful_rows`, `random_order` and `with_review_labels` (which rows a person should review, and the reviews of the random sample as labels), `run_report`, `confidence_interval` |
| `llm_judge.calibration` | `measure_score_agreement(outcomes_or_stored_rows, pass_threshold=None)`, `agreement_with_scores(rows)` for a recorded run, `corrected_rate(passed, sensitivity=, specificity=)`, `score_agreement_markdown`, `score_agreement_rows`, `ScoreAgreementReport` |
| `llm_judge.human_agreement` | `measure_human_agreement(outcomes)`, `agreement_with_labels(rows)` for a recorded run, `human_agreement_markdown`, `human_agreement_rows`, `HumanAgreementReport` |
| `llm_judge.reliability` | `measure_consistency`, `judge_agreement`, `cohen_kappa`, `spearman` |
| `llm_judge.stress` | `stress_test(judge, records, criteria=None, changes=None, checkpoint=None)` judges each row again after changes without merit, and returns a `StressRun` (`report`, `outcomes`); `CHANGES`, `changes_for`, `stress_markdown`, `stress_rows`, `StressReport`, `StressFinding` |
| `llm_judge.providers` | `LLMProvider` (implement `complete_json`) or `RequestProvider` (`complete_request(JudgeRequest) -> JudgeReply`, which adds tokens), `GroqProvider`, `OllamaProvider`, `OpenAICompatibleProvider`, `MockProvider`, `PanelProvider` (several judges, averaged; `Judge.panel()` gives its members), `QuotaProvider`, `CallBudget`, `build_provider`, `register_provider`, `provider_names` |
| `llm_judge.agents` | `AgentTrace`, `AgentStep`, `ToolSpec`, `check_trace`, `render_trace` |
| `llm_judge.rag` | `RagResult`, `average_precision` |
| `llm_judge.metrics` | `token_f1`, `exact_match`, `reference_metrics` |
| `llm_judge.api` | `create_app` (FastAPI, `[api]` extra) |

Every library error subclasses `LLMJudgeError`:

- `ConfigurationError`
- `ProviderError`, which has a `.retryable` flag, the parent of `QuotaExceededError`
- `ResponseParsingError`, which carries `.raw_response`, the parent of `ReplyCutOffError`
  (the judge's reply hit a length limit)
- `ValidationError`, the parent of `DatasetError`
- `ExperimentError`, for experiments, runs and their database, the parent of
  `StoreUnavailableError` (the database can't be used right now)

## Command line

Global options: `--provider {groq,ollama,openai_compatible,panel,mock}` and
`--log-level`. Run `llm-judge <command> --help` for all flags.

| Command | Purpose |
|---|---|
| `llm-judge evaluate` | Pairwise comparison (`--criteria-file` for criteria with descriptions, scales and score meanings, `--weights`, `--model-a/-b`, `--mitigate-bias`, `--json`) |
| `llm-judge grade` | Pointwise grade; with `--reference`, reference grading |
| `llm-judge rank` | Rank candidates from `--candidates-file` (`--strategy round_robin\|pointwise`) |
| `llm-judge rag` | RAG evaluation (`--question`, `--context` repeated or `--contexts-file`, `--answer`, `--reference`) |
| `llm-judge agent` | Agent evaluation from `--trace-file` |
| `llm-judge consistency` | Repeated-judgment consistency (`--samples`, `--temperature`) |
| `llm-judge batch` | Dataset evaluation with checkpoints (`--resume`, `--max-calls`, `--sample`, `--limit`, `--skip-invalid`, `--experiment`) |
| `llm-judge validate` | Measure the judge against the `human_winner` labels of a pairwise dataset or the `human_score` labels of a graded one (`--report` for Markdown, `--single-order` for pairs, `--human-scale` and `--pass-threshold` for grades, and the `batch` options) |
| `llm-judge stress` | Measure how often verdicts change with an injected instruction, filler, a claim of authority, a disclaimer, the other order, or nothing at all (`--changes`, `--report` for Markdown, and the `batch` options except `--experiment`) |
| `llm-judge benchmark` | Run a bundled sample or a dataset file and print per-model statistics |
| `llm-judge datasets` | `validate`, `samples`, `export` |
| `llm-judge experiments` | `list`, `runs`, `show`, `compare` (`--fail-on-regression`), `agreement`, `report` (Markdown, optional `--baseline`), `export`, `delete` |
| `llm-judge serve` | Run the REST API (`[api]` extra; localhost by default) |
| `llm-judge providers` | List providers and whether each is configured |
| `llm-judge health` | Check that the active provider is reachable (no inference) |
| `llm-judge list-criteria` | List criteria presets |
| `llm-judge version` | Print the version |

Exit codes:

- `0`: success.
- `1`: some rows failed, a health check failed, `compare --fail-on-regression` found a regression,
  or the results had to be written beside the output file because another program held it.
- `2`: configuration or validation error.
- `130`: the run was interrupted, or a call budget or provider quota ran out (resume it with `--resume`; `benchmark` keeps no checkpoint and starts again).

## REST API (`/api/v1`)

Start it with `llm-judge serve`. Interactive OpenAPI docs are at `/docs`.
Errors use one envelope:
`{"error": {"code", "message", "request_id", "details"}}`.

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness (no auth, no rate limit) |
| GET | `/api/v1/system/status` | Version, provider health, limits in effect, and since the start: evaluations, failures by type, tokens (`activity`) and `jobs` by state |
| GET | `/api/v1/providers` | Providers and their configuration status |
| GET | `/api/v1/criteria` | Criteria presets |
| POST | `/api/v1/evaluate/pairwise` | Pairwise comparison |
| POST | `/api/v1/evaluate/pointwise` | Pointwise grade |
| POST | `/api/v1/evaluate/reference` | Reference grading |
| POST | `/api/v1/evaluate/rank` | Ranking |
| POST | `/api/v1/evaluate/rag` | RAG evaluation |
| POST | `/api/v1/evaluate/agent` | Agent trajectory evaluation |
| POST | `/api/v1/analysis/consistency` | Repeated-judgment consistency (at most 10 samples) |
| POST | `/api/v1/evaluate/batch` | Small synchronous batch |
| POST | `/api/v1/jobs` | Queue a dataset job (`Idempotency-Key` supported, per API key or client address) |
| GET | `/api/v1/jobs` | List all jobs (admin) |
| GET | `/api/v1/jobs/{job_id}` | Job status and summary |
| DELETE | `/api/v1/jobs/{job_id}` | Cancel a job |
| GET | `/api/v1/jobs/{job_id}/rows` | Paginated job results |
| POST | `/api/v1/datasets/validate` | Validate rows or file content |
| GET | `/api/v1/benchmarks` | Bundled sample benchmarks |
| POST | `/api/v1/benchmarks/{name}/jobs` | Run a sample benchmark as a job |
| GET | `/api/v1/experiments` | Experiments |
| GET | `/api/v1/experiments/{experiment_name}` | One experiment and a page of its runs |
| GET | `/api/v1/runs` | Recorded runs (paginated), filtered with `experiment`, `kind`, `status`, `judge`, `since` and the search words `q` |
| GET | `/api/v1/runs/compare` | Compare two runs (regression check) |
| GET | `/api/v1/runs/agreement` | Agreement between two runs (e.g. two judges) |
| GET | `/api/v1/runs/{run_id}` | Run details |
| DELETE | `/api/v1/runs/{run_id}` | Delete a run (admin) |
| GET | `/api/v1/runs/{run_id}/report` | Markdown report (`?baseline=` adds a comparison) |
| GET | `/api/v1/runs/{run_id}/rows` | Paginated run rows |
| GET | `/api/v1/statistics` | Store-wide counts |

When a call budget or the provider's daily quota runs out, a batch returns the
rows it finished and a `stop_reason`. A job ends as `failed` with that reason in
`error`, and its finished rows stay available.

With `JUDGE_API_JOBS_DIR`, jobs survive a restart of the server, also one that
was killed: jobs that ended are still listed with their results, and the others
go on with the rows that are left. If the server comes back with another judge
or other settings, a job that has judged rows fails instead, because its rows
wouldn't compare. If it comes back unable to judge at all, say without its
provider key, a job is shown as failed and is tried again at the next start;
`DELETE /api/v1/jobs/{id}` cancels it for good. An experiment gets a run once, except when the server dies
between recording it and noting that the job ended.

The pairwise, pointwise, reference, rank, batch, job and benchmark-job bodies
accept an optional `instructions` string: guidance for the judge, as described
for the Python API above.

Authentication: set `JUDGE_API_KEYS` and send `X-API-Key: <key>` or
`Authorization: Bearer <key>`. Admin routes additionally need `X-Admin-Key`,
and they're disabled unless `JUDGE_API_ADMIN_KEY` is set.
