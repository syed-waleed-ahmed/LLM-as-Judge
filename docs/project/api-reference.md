# API reference

This page lists the entry points of the Python library, the command line and the REST API. The
docstrings and the OpenAPI schema at `/docs` have every detail. A test fails when a command or
a route is missing here.

For explanations and examples, start with [Evaluating outputs](../guide/evaluations.md).

## Python library

```python
from llm_judge import Judge

judge = Judge()  # provider and settings from the environment and .env
judge = Judge(provider=..., settings=..., cache=..., embedder=...)
```

### Evaluations

```python
judge.evaluate(
    task_description, output_a, output_b, criteria,
    *, candidate_a_model=None, candidate_b_model=None, instructions=None,
)
judge.evaluate_pointwise(
    task_description, output, criteria="Helpfulness",
    *, reference=None, candidate_model=None, instructions=None,
)
judge.evaluate_reference(
    task_description, output, reference, criteria=None,
    *, candidate_model=None, instructions=None,
)
judge.rank(
    task_description, candidates, criteria="Helpfulness",
    *, strategy="round_robin", candidate_models=None, max_workers=None, instructions=None,
)
judge.evaluate_rag(question, contexts, answer, *, reference=None)
judge.evaluate_agent(trace, criteria=None, *, candidate_model=None)
```

| Method | Returns | Purpose |
|---|---|---|
| `evaluate` | `JudgeResult` | Compare two outputs |
| `evaluate_pointwise` | `PointwiseResult` | Grade one output |
| `evaluate_reference` | `PointwiseResult` | Grade one output against an expected answer |
| `rank` | `RankingResult` | Order two or more candidates |
| `evaluate_rag` | `RagResult` | Faithfulness, relevance, context precision and recall |
| `evaluate_agent` | `AgentResult` | Check and grade an agent's trace |

Each has an async twin with the same arguments and result: `aevaluate`, `aevaluate_pointwise`,
`aevaluate_reference`, `arank`, `aevaluate_rag` and `aevaluate_agent`. They run in a worker
thread (`asyncio.to_thread`).

### Arguments

- **`criteria`** takes the name of a preset, any other name, a list of names, or
  `Criterion(name, description, scale_min=1, scale_max=10, weight=1.0, levels=())` objects.
  `levels` says what scores mean, as `{1: "Wrong", 10: "Right and complete"}`: up to 11
  scores, each in at most 300 characters. Over the REST API it is an object with the scores as
  keys.
- **`instructions`** is guidance for the judge. It goes into the system prompt, outside the
  markers for untrusted content, and can't change the format of the reply. Text longer than
  `JUDGE_MAX_INSTRUCTIONS_CHARS` is cut with an `input_truncated` warning.
  `DatasetRunner(..., instructions=...)` records it with the run, so comparisons flag runs that
  were judged with other guidance.
- **`cache`** is an optional `llm_judge.cache.ResultCache`. With `JUDGE_CACHE_SIZE` above 0,
  judges share one cache of that size per process. `judge.without_cache()` returns a copy that
  doesn't use it.
- **`embedder`** is an optional backend from `llm_judge.providers.embeddings`
  (`OllamaEmbeddings`, `OpenAICompatibleEmbeddings`, or any object with `model` and
  `embed(texts)`). By default it comes from `JUDGE_EMBEDDINGS_*`. With one, reference grading
  fills `reference_metrics.semantic_similarity`, a cosine from -1 to 1, and
  `embedding_model`. If embedding fails, the grade still succeeds and carries a
  `semantic_similarity_unavailable` warning.

### Result metadata

| Key | Content |
|---|---|
| `judge` | The provider and model that judged |
| `usage` | `calls`, `prompt_tokens`, `completion_tokens`, `calls_without_tokens` (the server didn't report any) and, with `JUDGE_PRICES`, `cost`. It covers repair retries, both orders and every match of a ranking, but not calls that failed. A cached result has zero calls |
| `evaluation_id` | The id of the evaluation in the log |
| `fingerprints` | The ids that the server gave for its model build, if it sends any |
| `cache_hit` | `True` when the result came from the cache |
| `fallback` | The provider that failed, the one that answered, and the error |
| `panel` | What each member of a panel gave, with its tokens |
| `instructions` | The guidance that was used |

When a rerun with the same `JUDGE_SEED` gives other scores, another fingerprint is a possible
reason. It doesn't prove that the model was updated: in our calls to Groq's `gpt-oss-120b`,
the id often differed between two calls seconds apart.

`Judge.activity()` returns the totals since the judge was built: `since`, `evaluations`,
`failed` by type of error, and `usage`. They include the judge's copies and the evaluations
that failed, but not answers from the cache. `DatasetSummary.usage` adds up the rows of a run
that succeeded.

### Modules

| Module | Purpose | Main names |
|---|---|---|
| `llm_judge.datasets` | Read, check and judge datasets | `load_dataset`, `load_rows` (in-memory rows only, for untrusted input), `validate_dataset`, `DatasetRunner`, `write_outcomes`, `summarize`, `load_sample`, `sample_records`, `split_records` |
| `llm_judge.experiments` | Record and compare runs | `ExperimentStore`, `record_dataset_run`, `compare_runs`, `row_deltas`, `run_report`, `confidence_interval` |
| | Inspect and review a run | `row_flags`, `run_health`, `failure_cause`, `doubtful_rows`, `random_order`, `with_review_labels` |
| `llm_judge.human_agreement` | Measure the judge on labelled pairs | `measure_human_agreement(outcomes)`, `agreement_with_labels(rows)` for a recorded run, `human_agreement_markdown`, `human_agreement_rows`, `HumanAgreementReport` |
| `llm_judge.calibration` | Measure the judge on labelled grades | `measure_score_agreement(outcomes, pass_threshold=None)`, `agreement_with_scores(rows)` for a recorded run, `corrected_rate(passed, sensitivity=, specificity=)`, `score_agreement_markdown`, `score_agreement_rows`, `ScoreAgreementReport` |
| `llm_judge.reliability` | Consistency and agreement between judges | `measure_consistency`, `judge_agreement`, `cohen_kappa`, `spearman` |
| `llm_judge.stress` | Test whether verdicts hold | `stress_test(judge, records, criteria=None, changes=None, checkpoint=None)`, which returns a `StressRun` (`report`, `outcomes`), `CHANGES`, `changes_for`, `stress_markdown`, `stress_rows`, `StressReport`, `StressFinding` |
| `llm_judge.providers` | Judge backends | `LLMProvider`, `RequestProvider`, `GroqProvider`, `OllamaProvider`, `OpenAICompatibleProvider`, `MockProvider`, `PanelProvider`, `QuotaProvider`, `CallBudget`, `build_provider`, `register_provider`, `provider_names` |
| `llm_judge.jobs` | Background queue for dataset runs | `JobManager` (`submit`, `get`, `list`, `cancel`, `restore`, `shutdown`), `Job` (`info`, `rows`, `wait`, `cancel`) |
| `llm_judge.job_files` | Jobs that survive a restart | `JobFolder(path)`, for `JobManager(folder=...)` |
| `llm_judge.agents` | Agent traces | `AgentTrace`, `AgentStep`, `ToolSpec`, `check_trace`, `render_trace` |
| `llm_judge.rag` | RAG results | `RagResult`, `average_precision` |
| `llm_judge.metrics` | Reference metrics | `token_f1`, `exact_match`, `reference_metrics` |
| `llm_judge.api` | The FastAPI app (`api` extra) | `create_app` |

Notes on some of them:

- `DatasetRunner.fingerprint(records)` names the rows and how they are judged, for example to
  name a checkpoint.
- `ExperimentStore(location)` takes the path of a SQLite file, `:memory:` or a `postgresql://`
  URL. `.location` shows it without the password. `list_runs` and `count_runs` filter and
  search, `save_review` and `list_reviews` keep human reviews, and `save_profile` and
  `list_profiles` keep judge profiles.
- `row_flags` says why a row deserves a look. `run_health` counts flagged rows, failures by
  cause, time per verdict and agreement with labels. `failure_cause` names what the failures
  of one cause share, so that they can be added up over several runs.
- `doubtful_rows` and `random_order` pick the rows that a person should review, and
  `with_review_labels` turns the reviews of the random sample into labels.
- A provider implements `complete_json(messages)`, or derives from `RequestProvider` and
  implements `complete_request(JudgeRequest) -> JudgeReply`, which adds tokens.
  `Judge.panel()` returns the members of a panel.
- `measure_consistency` gives each sample its own seed, counted up from `JUDGE_SEED`, so its
  samples still vary.

### Errors

Every error of the library derives from `LLMJudgeError`:

| Error | Raised when |
|---|---|
| `ConfigurationError` | A setting is missing or wrong |
| `ProviderError` | The judge's server failed. `.retryable` says whether another try can help |
| `QuotaExceededError` | A call budget or the provider's quota is used up. A `ProviderError` |
| `ResponseParsingError` | The reply couldn't be used. `.raw_response` has it |
| `ReplyCutOffError` | The reply hit a length limit. A `ResponseParsingError` |
| `ValidationError` | An input is not valid |
| `DatasetError` | A dataset can't be read or is not valid. A `ValidationError` |
| `ExperimentError` | An experiment, a run or the database has a problem |
| `StoreUnavailableError` | The database can't be used right now. An `ExperimentError` |

## Command line

Options for every command, given before its name:
`--provider {groq,ollama,openai_compatible,panel,mock}` and `--log-level`. Run
`llm-judge <command> --help` for all options of a command.

**Judge one input**

| Command | Purpose | Main options |
|---|---|---|
| `llm-judge evaluate` | Compare two outputs | `--criteria`, `--criteria-file`, `--weights`, `--model-a`, `--model-b`, `--mitigate-bias`, `--json` |
| `llm-judge grade` | Grade one output, against an expected answer if there is one | `--reference`, `--reference-file` |
| `llm-judge rank` | Rank candidates from a file | `--candidates-file`, `--strategy round_robin\|pointwise` |
| `llm-judge rag` | Evaluate a RAG answer | `--question`, `--context` (repeat it) or `--contexts-file`, `--answer`, `--reference` |
| `llm-judge agent` | Evaluate an agent's trace | `--trace-file` |
| `llm-judge consistency` | Judge the same input several times | `--samples`, `--temperature` |

**Judge a dataset**

| Command | Purpose | Main options |
|---|---|---|
| `llm-judge batch` | Evaluate a dataset with checkpoints | `--resume`, `--max-calls`, `--sample`, `--limit`, `--skip-invalid`, `--experiment` |
| `llm-judge validate` | Measure the judge against `human_winner` or `human_score` labels | `--report`, `--single-order` for pairs, `--human-scale` and `--pass-threshold` for grades, and the options of `batch` |
| `llm-judge stress` | Measure how often irrelevant changes flip a verdict | `--changes`, `--report`, and the options of `batch` except `--experiment` |
| `llm-judge benchmark` | Run a bundled sample or a dataset file, with statistics per model | `--output`, `--experiment` |
| `llm-judge datasets` | Work with dataset files | `validate`, `samples`, `export` |
| `llm-judge experiments` | Work with recorded runs | `list`, `runs`, `show`, `compare` (`--fail-on-regression`), `agreement`, `report` (`--baseline`), `export`, `delete` |

**Run and inspect**

| Command | Purpose |
|---|---|
| `llm-judge serve` | Start the REST API (`api` extra), on localhost by default |
| `llm-judge providers` | List the providers and whether each is configured |
| `llm-judge health` | Check that the active provider is reachable, without inference |
| `llm-judge list-criteria` | List the built-in criteria |
| `llm-judge version` | Print the version |

**Exit codes**

| Code | Meaning |
|---|---|
| `0` | Success |
| `1` | Some rows failed, a health check failed, `compare --fail-on-regression` found a regression, or the results had to be written beside the output file because another program held it |
| `2` | A configuration or validation error |
| `130` | The run was interrupted, or a call budget or quota ran out. Continue it with `--resume`. `benchmark` keeps no checkpoint and starts again |

## REST API

Start it with `llm-judge serve`. The [REST API guide](../guide/rest-api.md) explains
authentication, limits, jobs and errors.

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness, without authentication or rate limit |
| GET | `/api/v1/system/status` | Version, provider health, limits in effect, and totals since the start: evaluations, failures, tokens and jobs |
| GET | `/api/v1/providers` | Providers and whether each is configured |
| GET | `/api/v1/criteria` | Built-in criteria |
| POST | `/api/v1/evaluate/pairwise` | Compare two outputs |
| POST | `/api/v1/evaluate/pointwise` | Grade one output |
| POST | `/api/v1/evaluate/reference` | Grade against an expected answer |
| POST | `/api/v1/evaluate/rank` | Rank candidates |
| POST | `/api/v1/evaluate/rag` | Evaluate a RAG answer |
| POST | `/api/v1/evaluate/agent` | Evaluate an agent's trace |
| POST | `/api/v1/analysis/consistency` | Judge the same input up to 10 times |
| POST | `/api/v1/evaluate/batch` | Judge a few rows and wait for them |
| POST | `/api/v1/jobs` | Queue a dataset job. Accepts an `Idempotency-Key` header |
| GET | `/api/v1/jobs` | List all jobs (admin) |
| GET | `/api/v1/jobs/{job_id}` | State and summary of a job |
| DELETE | `/api/v1/jobs/{job_id}` | Cancel a job |
| GET | `/api/v1/jobs/{job_id}/rows` | Results of a job, in pages |
| POST | `/api/v1/datasets/validate` | Check rows or the content of a file |
| GET | `/api/v1/benchmarks` | Bundled sample benchmarks |
| POST | `/api/v1/benchmarks/{name}/jobs` | Run a sample benchmark as a job |
| GET | `/api/v1/experiments` | Experiments |
| GET | `/api/v1/experiments/{experiment_name}` | One experiment and a page of its runs |
| GET | `/api/v1/runs` | Recorded runs, in pages. Filters: `experiment`, `kind`, `status`, `judge`, `since`, and the search words `q` |
| GET | `/api/v1/runs/compare` | Compare two runs |
| GET | `/api/v1/runs/agreement` | Agreement between two runs, such as those of two judges |
| GET | `/api/v1/runs/{run_id}` | Details of a run |
| DELETE | `/api/v1/runs/{run_id}` | Delete a run (admin) |
| GET | `/api/v1/runs/{run_id}/report` | Markdown report. `?baseline=` adds a comparison |
| GET | `/api/v1/runs/{run_id}/rows` | Rows of a run, in pages |
| GET | `/api/v1/statistics` | Counts over all recorded runs |

The bodies for pairwise, pointwise, reference and ranking evaluations, batches, jobs and
benchmark jobs accept an optional `instructions` string, as in Python.
