# Architecture

One evaluation core serves four interfaces: the Python library, the command line, the REST API
and the Streamlit dashboard. The core depends on no web framework, database or LLM vendor.
Those sit at the edges, behind small interfaces.

```mermaid
flowchart TB
    subgraph Interfaces
        LIB[Python library<br/>Judge]
        CLI[Command line<br/>llm-judge]
        API[REST API<br/>FastAPI · /api/v1]
        UI[Dashboard<br/>Streamlit]
    end
    subgraph Application
        DS[datasets<br/>readers · validation · runner]
        EXP[experiments<br/>SQLite or Postgres store · comparison · reports]
        REL[reliability · human_agreement · calibration · stress<br/>consistency · agreement · validation · flips]
        JOBS[jobs<br/>bounded job queue]
    end
    subgraph Core["Evaluation core"]
        J[judge.py<br/>pairwise engine]
        PW[pointwise.py · ranking.py<br/>rag.py · agents.py · panel.py]
        SAFE[prompts · parsing · scoring<br/>diagnostics · metrics]
        CACHE[cache<br/>opt-in result cache]
    end
    subgraph Providers
        REG[registry]
        G[Groq]
        O[Ollama]
        OAI[OpenAI-compatible]
        M[Mock]
        Q[QuotaProvider]
        F[FallbackProvider<br/>opt-in]
        PA[PanelProvider<br/>opt-in]
    end
    LIB --> J
    CLI --> J & DS & EXP & REL
    API --> J & JOBS & EXP & REL
    UI --> J & DS & JOBS & EXP & REL
    JOBS --> DS
    DS --> J
    EXP --> DS
    REL --> J & EXP
    J --> PW
    J --> SAFE
    PW --> SAFE
    J --> REG
    REG --> G & O & OAI & M
    Q -.wraps.-> G
    F -.tries in order.-> G & O & OAI
    PA -.asks all.-> G & O & OAI
    J --> CACHE
```

## Layers

| Layer | Modules | Responsibility |
|---|---|---|
| Interfaces | `cli/`, `api/`, `app.py` and `dashboard/` | Read input, call the core, present results. No evaluation logic |
| Application | `datasets/`, `batch.py`, `experiments/`, `reliability.py`, `human_agreement.py`, `calibration.py`, `stress.py`, `estimates.py`, `jobs.py`, `job_files.py` | Datasets, run history, statistics, background work |
| Core | `judge.py`, `pointwise.py`, `ranking.py`, `rag.py`, `agents.py`, `panel.py` | The kinds of evaluation |
| Core helpers | `criteria.py`, `prompts.py`, `reply_schemas.py`, `parsing.py`, `scoring.py`, `diagnostics.py`, `metrics.py`, `models.py`, `cache.py`, `exceptions.py`, `csv_safety.py`, `file_lock.py` | Prompts, validation, arithmetic, warnings, data models, errors |
| Observation | `calls.py`, `observe.py`, `logging_config.py` | What an evaluation used, totals, logs |
| Providers | `providers/` | Judge backends behind one protocol, and call budgets |
| Configuration | `config.py` | Typed settings from the environment, `.env` or Streamlit secrets |

## Source tree

```text
src/llm_judge/
├─ judge.py              # Core engine: retries, repair, both orders, merging
├─ pointwise.py          # Single grades and grading against a reference
├─ ranking.py            # Rankings: round robin or pointwise
├─ rag.py                # RAG verdicts, and the metrics computed from them
├─ agents.py             # Checks on an agent's trace, and its judged grade
├─ panel.py              # Several judges together: averages and splits
├─ criteria.py           # Built-in criteria and how names become criteria
├─ prompts.py            # Versioned prompts with fenced, untrusted inputs
├─ reply_schemas.py      # JSON Schemas that servers can hold replies to
├─ parsing.py            # From a reply to a validated result
├─ scoring.py            # Criteria matching, normalisation, winners
├─ diagnostics.py        # Signals for injection, length bias and self-preference
├─ metrics.py            # Exact match and token F1
├─ models.py             # Criterion, scores and results (Pydantic)
├─ exceptions.py         # Errors of the library
├─ cache.py              # Opt-in cache of identical temperature-0 results
├─ config.py             # Typed settings
├─ calls.py              # What an evaluation asked of its judges: replies, tokens, fallbacks
├─ observe.py            # One log line per evaluation, running totals
├─ logging_config.py     # Opt-in logging setup
├─ reliability.py        # Repeated judgments, agreement between judges
├─ human_agreement.py    # The judge against human votes on pairs
├─ calibration.py        # The judge against human scores, corrected pass rates
├─ stress.py             # How often verdicts change when nothing of merit does
├─ estimates.py          # Rates, means and correlations with their intervals
├─ jobs.py               # Bounded background queue for dataset runs
├─ job_files.py          # Jobs on disk, so that they survive a restart
├─ batch.py              # Batch API of version 1, kept for compatibility
├─ csv_safety.py         # Neutralises spreadsheet formulas in exported cells
├─ file_lock.py          # Keeps two runs off the same checkpoint or job folder
├─ datasets/             # Readers, validation, checkpointed runner, summaries, samples
├─ experiments/          # Run store, comparison, reports
├─ api/                  # FastAPI app: routes, schemas, security
├─ cli/                  # The llm-judge command, one module per group of commands
├─ providers/
│  ├─ base.py            # Provider protocol, health, usage
│  ├─ registry.py        # Names to providers, plugin discovery
│  ├─ groq_provider.py   # Groq, the default judge
│  ├─ ollama_provider.py # Local models
│  ├─ openai_compatible.py # Any /chat/completions server
│  ├─ mock_provider.py   # Offline heuristic, not an LLM
│  ├─ fallback.py        # Opt-in fallback chain
│  ├─ panel.py           # Several judges behind one provider name
│  ├─ quota.py           # Call budgets
│  └─ embeddings.py      # Optional embeddings for semantic similarity
└─ py.typed              # Marks the package as typed
```

Outside the package, `app.py` and `dashboard/` are the dashboard, `static/fonts/` holds its
fonts, `tests/` the offline test suite, and `scripts/` the tools for maintainers.

## A pairwise evaluation, step by step

```mermaid
sequenceDiagram
    participant C as Caller
    participant J as Judge
    participant P as Provider
    C->>J: evaluate(task, A, B, criteria)
    J->>J: resolve and validate criteria, validate and truncate inputs
    J->>J: scan outputs for injection signals
    par original order
        J->>P: system + user prompt (random-token boundaries)
        P-->>J: JSON
    and swapped order (if both orders are judged)
        J->>P: same, with A and B swapped
        P-->>J: JSON
    end
    J->>J: parse, match criteria exactly (repair retry on failure)
    J->>J: clamp, normalise, weight, compute winners
    J->>J: merge orders, keep the text that agrees with the verdict
    J->>J: length, self-preference and position warnings
    J-->>C: JudgeResult (schema_version, scores, warnings, metadata)
```

## Design principles

[Decisions](decisions.md) has the alternatives that were considered and the price of each
choice. These principles hold throughout the code:

1. **The numbers win over the words.** Winners are computed from clamped, normalised and
   weighted scores. The winner that the judge states is discarded, so a verdict can't
   contradict its scores.
2. **Verdicts first, metrics second.** For RAG, the judge labels claims and passages, and the
   metrics are computed from the labels. Every number can be traced to specific claims.
3. **Warnings never change scores.** Suspected injection, length bias, self-preference and
   order effects are reported beside the scores.
4. **A schema helps, the checks decide.** A server that can hold the model to a JSON schema is
   asked to. One that refuses is asked in JSON mode from then on. Every reply is parsed,
   matched and clamped either way.
5. **Untrusted content is fenced.** Inputs sit between markers with a random token per request,
   so text inside an input can't forge the end of its own block.
6. **Nothing falls back silently.** The configured judge runs, or the call fails with a clear
   error. Every result names its judge, and a configured fallback leaves a warning.
7. **Free tiers first.** SQLite, an in-process queue and an offline judge are the defaults, and
   every external service is optional.
8. **Schemas only grow.** Results carry `schema_version`, and prompts carry `PROMPT_VERSION`.
   The database moves from version to version in small steps that only add
   (`MIGRATIONS` in `experiments/backends.py`), in one transaction, after a SQLite file was
   copied.

## Providers

The smallest backend has a `model` and implements `complete_json(messages) -> str`. One that
derives from `RequestProvider` implements `complete_request(JudgeRequest) -> JudgeReply`
instead, and so reports the tokens, why the reply ended and which build of the model answered.
`providers.base.complete` calls either kind.

Retries, repairs, budgets and parsing live above the providers, so each gets the same policy.

A **panel** is a layer in the judge, not a kind of reply. Each member runs as a judge of its
own, with its own repairs, its own pause after a rate limit and, if both orders are judged, its
own two orders. Then `panel.py` averages the scores. `PanelProvider` gives the members one
name, so that caches, checkpoints, budgets and recorded runs need no special case.

## Datasets, runs and measurements

`datasets.load_dataset` validates a file and returns typed records with a fingerprint of their
content. `DatasetRunner` judges them with a bounded number of requests and appends each result
to a JSONL checkpoint. `experiments.record_dataset_run` stores the results, and `compare_runs`
pairs the rows of two runs by id.

`human_agreement` and `calibration` compare a run with human labels. Labels are left out of the
fingerprint of a row, because the judge never sees them, so a corrected label keeps the
checkpoint valid.

`stress.stress_test` judges a dataset as it is, then every row again unchanged and with each
fixed change. Text that should gain nothing goes to the output that lost, and the disclaimer to
the one that won, because only there can it flip a verdict the wrong way. That choice depends on
one noisy verdict, so effects are measured against the unchanged repeat, not against the first
verdict.

## Jobs

The queue runs inside the server's process. With a folder (`job_files.py`), it keeps the request
of each job and the checkpoint of its run. After a restart, a job is built from its request by
the same function that built it the first time. It is a folder and not the database, because the
runner writes checkpoints as files already, and because the texts in it must be easy to delete.

## Technology

| Area | Tools |
|---|---|
| Language and data models | Python 3.11 to 3.14, typed and checked with mypy, Pydantic v2 |
| Judge backends | The Groq SDK, and httpx for Ollama and OpenAI-compatible servers |
| Retries | tenacity, following the waiting times that providers send |
| REST API | FastAPI and Uvicorn |
| Dashboard | Streamlit and Plotly |
| Storage | SQLite from the standard library, or PostgreSQL through psycopg |
| Quality | pytest, Hypothesis, ruff, mypy, Bandit, pip-audit, CodeQL, pre-commit |
| Delivery | GitHub Actions, Docker, MkDocs Material on GitHub Pages, Streamlit Community Cloud |

## Extending

- **A provider:** implement the protocol, then call `register_provider` or use the
  `llm_judge.providers` entry-point group from a separate package.
- **A criterion:** pass a `Criterion(...)` wherever criteria are accepted.
- **A kind of evaluation:** build on `Judge.complete_and_parse` (repair retries),
  `Judge.validate_text`, `scoring.match_criteria` and the boundary helpers in `prompts.py`.
  `pointwise.py` and `rag.py` are good templates.
