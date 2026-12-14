# CLAUDE.md

Guidance for AI coding agents working in this repository. For detail read [ARCHITECTURE.md](ARCHITECTURE.md),
[CONTRIBUTING.md](CONTRIBUTING.md), [DEPLOYMENT.md](DEPLOYMENT.md), [API_REFERENCE.md](API_REFERENCE.md) and
[SECURITY.md](SECURITY.md).

## What this is

LLM-as-Judge: an open-source platform that evaluates LLM outputs with an LLM judge (pairwise, pointwise, reference,
ranking, RAG and agent evaluation, with position-bias mitigation and reliability analytics). Package `llm_judge`
(PyPI name `llm-as-judge-platform`), one core behind four interfaces: Python library, CLI (`llm-judge`), FastAPI REST
API and a Streamlit dashboard (demo at https://llm-as-judge.streamlit.app/). Docs are an MkDocs Material site. It runs
at $0: Groq free tier, local Ollama, or the offline `mock` provider.

## Environment

Python 3.12 virtualenv in `.venv/`, made with uv:

    uv venv --seed --python 3.12 .venv
    uv pip install --python .venv/Scripts/python.exe -r requirements-dev.txt

(requirements-dev.txt is an editable install with the ui and dev extras.) Run tools through the venv, not a global
Python.

The docs tooling is not in that install. To build the site, add `mkdocs>=1.6,<2` and `mkdocs-material>=9.5,<10` to the
venv first.

## Commands

```bash
.venv/Scripts/python -m pytest                                   # whole suite, offline, no API key
.venv/Scripts/python -m pytest tests/test_judge.py -k "clamped"  # one file or one test
.venv/Scripts/python -m pytest --cov=llm_judge --cov-report=term-missing   # as CI runs it
.venv/Scripts/python -m ruff check .
.venv/Scripts/python -m ruff format --check .                    # write mode is `ruff format .`
.venv/Scripts/python -m mypy                                     # files come from pyproject: src, app.py, dashboard
.venv/Scripts/python -m bandit -q -c pyproject.toml -r src app.py dashboard
.venv/Scripts/python -m mkdocs build --strict                    # only after adding the docs tooling above
.venv/Scripts/python -m streamlit run app.py                     # dashboard
.venv/Scripts/llm-judge serve                                    # REST API on 127.0.0.1:8000, docs at /docs
.venv/Scripts/llm-judge --provider mock evaluate --help          # every command works offline with the mock provider
```

CI (`.github/workflows/ci.yml`) enforces: ruff check, ruff format check, mypy and pytest with coverage on Python 3.11
to 3.14; `pip-audit`; Bandit; the PostgreSQL store tests against a postgres:16 service; a Docker build with API and
dashboard smoke tests; a strict docs build; and a wheel build with `twine check --strict` that is installed in a clean
venv. CodeQL runs separately, and `live-ollama.yml` hits a real Ollama server weekly and on PRs touching the Ollama,
OpenAI-compatible, embeddings, judge or pointwise code. The Makefile (`make check`) wraps the same tools but calls
them bare, so activate the venv first.

## Architecture in brief

- `src/llm_judge/` layers (see [ARCHITECTURE.md](ARCHITECTURE.md)): interfaces `cli.py`, `api/`, and `app.py` plus
  `dashboard/views/`, with no evaluation logic of their own; application code in `datasets/`, `experiments/`
  (SQLite or PostgreSQL store, comparison, reports), `reliability.py`, `batch.py`, `api/jobs.py`; the evaluation core
  `judge.py` (pairwise), `pointwise.py`, `ranking.py`, `rag.py`, `agents.py`; helpers `prompts.py`, `parsing.py`,
  `scoring.py`, `diagnostics.py`, `metrics.py`, `models.py`, `csv_safety.py`. The core imports no web framework,
  database or LLM vendor.
- Providers live in `providers/` behind one protocol and `providers/registry.py` (`register_provider`, or the
  `llm_judge.providers` entry-point group; a broken plugin is logged and skipped). `QuotaProvider` and the opt-in
  `FallbackProvider` wrap the real backends.
- Settings are one typed `Settings` class in `config.py`, read from the environment, `.env` and, in the dashboard,
  Streamlit secrets (`dashboard/common.py` copies them into the environment). Variable names are listed in
  `.env.example`; `JUDGE_DEMO_MODE` turns on the public-demo quotas and input caps.
- The package version has one source, `__version__` in `src/llm_judge/__init__.py`; result schemas carry
  `RESULT_SCHEMA_VERSION` in `models.py`.
- `scripts/` holds CI and release helpers (`docs_links.py` MkDocs hook, `pypi_readme.py`, `release_notes.py`,
  `coverage_badge.py`) and manual tools (`perf_baseline.py`, `live_ollama_check.py`, `e2e_dashboard.py`). There is no
  ADR folder; design history is in `docs/design/` (`phase-0-audit.md`, `delivery-report.md`).

## Conventions

- Ruff: line length 100, rules `E F I B UP W`, target py311. Mypy has `warn_unused_ignores` on. Code must run on
  Python 3.11 to 3.14.
- Tests run offline against in-memory fake providers from `tests/conftest.py`; new behaviour needs a test that needs
  no key and no network.
- Conventional Commits in the imperative, as in the history (`feat(providers): add a retry budget`,
  `fix(cli): exit 2 on usage errors`). Add a `CHANGELOG.md` entry under `[Unreleased]` for every user-visible change.
- When behaviour or configuration changes, update the docs in the same change: `README.md`, `.env.example`, and
  `API_REFERENCE.md` for every CLI command and REST route.
- Project principles from CONTRIBUTING: no feature may need a paid service; mock results are always labelled and are
  not an LLM; benchmark numbers are never invented; public API, CLI flags and result fields stay backwards compatible.
- Docs and UI text are plain, with no emojis. The dashboard uses Streamlit Material icons (`:material/...`).
- Releases: move the Unreleased entries under a new version heading and bump `__version__`; the Release workflow
  checks the tag against it.
- `graphify-out/` is generated and gitignored; pre-commit excludes it.
- Workflows pin every action to a full commit SHA with a `# vX.Y.Z` comment, which Dependabot updates, and check
  out with `persist-credentials: false`. Keep both when adding a step.

## Gotchas

- **ruff and mypy are pinned to a minor range** in `pyproject.toml` (`ruff>=0.17,<0.18`, `mypy>=2.4,<2.5`) because
  formatter output and inference differ between versions. The ruff `rev` in `.pre-commit-config.yaml` must stay in
  step with that pin.
- **`requirements.txt` is an editable install on purpose** (`-e .[ui]`): Streamlit Community Cloud only reinstalls
  when that file changes, and a regular install would leave the package at its first-deploy version while the
  dashboard code updates. `package_version_mismatch` in `dashboard/common.py` shows an error banner when they drift.
- **`docs/project/*.md` are one-line includes** of the root files (`ARCHITECTURE.md`, `CHANGELOG.md`, ...) and the
  other pages pull README sections through `<!-- --8<-- [start:x] -->` markers. Edit the root files and keep the
  markers. `mkdocs build --strict` fails on links to missing files (via `scripts/docs_links.py`).
- **`tests/test_docs_sync.py` fails** if a CLI command or REST route is missing from `API_REFERENCE.md`;
  `tests/test_release_notes.py` fails if `CHANGELOG.md` has no section for the current `__version__`.
- **Bandit runs inside pytest** (`test_bandit_reports_no_unreviewed_issues`). Skips (B101, B311, B615) are justified
  in `pyproject.toml`; a new finding needs a review, not a blanket skip.
- **Tests are hermetic**: an autouse fixture in `conftest.py` deletes every `JUDGE_*` and `GROQ_*` variable.
  `Settings` also reads `.env` from the working directory, so tests build it with `Settings(_env_file=None, ...)`.
- **Optional extras skip silently**: tests use `importorskip` for fastapi, streamlit, plotly and bandit. The
  PostgreSQL store tests skip unless `JUDGE_TEST_POSTGRES_URL` is set, and they drop and recreate the store's tables,
  so point it at an empty database. CI fails if they are skipped there.
- **Secrets come from the environment**: `GROQ_API_KEY`, `JUDGE_API_KEYS`, `JUDGE_API_ADMIN_KEY`; `.env` and
  `.streamlit/secrets.toml` are gitignored. The OpenAI-compatible provider uses `JUDGE_OPENAI_API_KEY` on purpose, so
  an unrelated `OPENAI_API_KEY` is never picked up. `mock` is not allowed in `JUDGE_FALLBACK_PROVIDERS`.
- **Result CSVs go through `safe_rows`** (`csv_safety.py`) to neutralise spreadsheet formula injection; keep new
  exports on that path.
- **MkDocs stays on 1.x** (`mkdocs>=1.6,<2`): MkDocs 2.0 drops the plugin and theme system Material relies on. The
  `privacy` plugin is enabled only when `CI` is set, because it needs symlinks that Windows restricts.

## Knowledge graph

`graphify-out/` holds a locally generated graphify knowledge graph of this repository; it is gitignored.

- For architecture questions, read `graphify-out/GRAPH_REPORT.md` (most connected nodes and communities) before
  opening many files. Leave the folder out of searches and edits.
- After changing code, refresh it with `graphify update .` (AST only, no LLM calls).
