# Security policy

## Report a vulnerability

Please **don't open a public issue**. Report it privately:

- **Preferred:** GitHub's
  [private vulnerability reporting](https://github.com/syed-waleed-ahmed/LLM-as-Judge/security/advisories/new)
  (**Security** tab, then **Report a vulnerability**)
- **Or** by email to **syedwaleedahmed9@gmail.com**

Describe the issue and its impact, and how to reproduce it, if possible with a minimal example. You can expect an answer
within a few days. Please allow a reasonable time for a fix before you publish anything. Fixed vulnerabilities are
published as GitHub security advisories and noted in the changelog.

## Supported versions

| Version | Supported |
|---|---|
| 2.x | Yes, in the latest release |
| Earlier than 2.0 | No |

Python 3.11 to 3.14 are supported. Python 3.10 reached its end of life in October 2026, and fixed releases of
dependencies such as Pillow need a later version.

## Threat model

The judge reads **untrusted text**: outputs, retrieved passages, uploaded datasets and agent traces. It works with **small
quotas**, and it may run as a **public demo** or a **REST API**. These are the risks considered, and every mitigation below
has tests.

### Untrusted text

| Risk | Mitigation | Where |
|---|---|---|
| Prompt injection in outputs or retrieved passages | Inputs are fenced between markers with a random token per request, and the judge is told that they are data. Suspicious text raises `possible_prompt_injection`. `llm-judge stress` measures how often a plain instruction gets through to your judge. | `prompts.py`, `diagnostics.py`, `rag.py`, `stress.py` |
| A manipulated or malformed reply | Strict validation, exact matching of criteria and passages, a limited number of repairs, and winners computed from the scores. | `parsing.py`, `scoring.py`, `judge.py` |
| Hostile dataset files: huge, deeply nested, or with YAML tags and aliases | The size is checked before a file is read. Rows are counted line by line for CSV and JSON Lines, and after parsing for JSON and YAML. A YAML document may hold 100,000 values, and its loader, based on `SafeLoader`, also rejects aliases. Nested values are rejected. Uploaded content is never executed. | `datasets/io.py`, `datasets/validation.py` |
| Formulas in exported CSV files | Text cells that start with `=`, `+`, `-`, `@`, a tab or a carriage return get a leading `'`, as OWASP advises. So does one of the first four after a `;` or a tab inside a cell, also with double quotes in between, because a spreadsheet set to that separator starts a cell there. A cell with line breaks is safe only where the file is read as comma-separated. | `csv_safety.py` |
| Markup in Markdown reports | Row ids, names of models, runs and experiments, and a provider's error texts are escaped, so a viewer shows them as text and loads no image for them. Instructions and notes are the operator's own Markdown and stay inside a quote. | `experiments/report.py` |
| Control characters on a terminal | Escape sequences and other control characters in ids, column names and messages are spelled out, as `\x1b`. Output to a file or another program is left as it is. | `cli/output.py` |

### Secrets and privacy

| Risk | Mitigation | Where |
|---|---|---|
| Leaked keys | Keys are left out of the settings' repr, error messages, logs, API responses and recorded runs. A login in a base URL is sent as a header and shown nowhere. `.env` and `.streamlit/secrets.toml` are ignored by Git. The OpenAI-compatible provider reads only `JUDGE_OPENAI_*` variables. | `config.py`, `api/`, `experiments/store.py` |
| Texts in logs | The log of an evaluation leaves out the task, the outputs and the reply. Validation errors name the field and the problem, not the value. The one thing quoted from a reply is a criterion name that wasn't asked for, cut to 60 characters. A provider's own error message is logged as it came. The text log spells out control characters, so an id with a line break can't imitate another entry. | `observe.py`, `exceptions.py`, `scoring.py`, `logging_config.py` |
| Stored texts | The run history keeps hashes of the inputs, unless the operator sets `JUDGE_STORE_INPUTS`. Then anyone with an API key can read them. With `JUDGE_API_JOBS_DIR`, the rows of a job are on disk until it ends. The queue remembers up to 100 jobs in memory, with their rows and results. | `experiments/store.py`, `job_files.py`, `dashboard/session.py` |
| Internals in error messages | API errors have one format with a request id, and never a stack trace. A reason that names a file or the database goes to the log only, and so does the text of an unexpected error that ends a job. The public demo does the same for a page that fails, and its Settings page leaves out the judges' addresses. | `api/errors.py`, `api/routes/jobs.py`, `jobs.py`, `app.py`, `dashboard/views/settings.py` |

### Abuse

| Risk | Mitigation | Where |
|---|---|---|
| A public demo that uses up the quota | Call budgets per session and day, counted at the provider with every retry, and caps on inputs, rows, candidates and uploads. | `providers/quota.py`, `dashboard/session.py` |
| An overloaded or open REST API | Authentication and rate limiting run before the body is parsed. Keys are compared in constant time, and failed attempts are rate limited too. A client is its *authenticated* key or its address, never an unverified header. `X-Forwarded-For` counts only from a proxy named in `JUDGE_API_TRUSTED_PROXIES`. Admin routes are off without `JUDGE_API_ADMIN_KEY`. There are limits on body size, also for chunked bodies, on concurrent work, and on the job queue. | `api/security.py`, `api/app.py`, `cli/service.py`, `jobs.py` |
| Vulnerable dependencies | `pip-audit` runs on every pull request, on every push to `main` and every week, over every optional group that the Docker image installs. It fails on any advisory except those accepted below. | `.github/workflows/ci.yml` |

### Who can see what

There are no user accounts. Decide who may reach a server, because inside it everyone is trusted alike:

- **REST API.** Every key in `JUDGE_API_KEYS` can read every recorded run, and any job whose id it knows. Separate keys
  give separate rate limits, not separate data. Only deleting runs and listing jobs need the admin key.
- **Dashboard.** It has no sign-in. Whoever can open it can read, review and delete the recorded runs, and a reviewer's
  name is what they typed. Put it behind your own login before you share it.
- **Public demo mode.** Each visitor sees only their own session, and nothing stays after it ends. A dataset run writes
  its verdicts to a temporary file that is deleted when the run ends. If the server is killed first, the next one deletes
  the file after a day.
- **Judge providers.** What you judge is sent to the provider you configured, and to each fallback or panel member. Use
  Ollama or the mock judge for texts that must not leave your machine. The server you name is trusted: a reply of any size
  is read, and the timeout counts for each read, so a server that sends slowly can hold an evaluation for long.

## Handle secrets

- Keep keys in the environment, in a local `.env` file or in Streamlit secrets, and never commit them. `.env.example` and
  `.streamlit/secrets.toml.example` contain no real values.
- Treat a PostgreSQL `JUDGE_DB_PATH` and a base URL with a login as secrets, because they contain a password.
- Beyond localhost, set `JUDGE_API_KEYS` and serve the REST API behind TLS.
- **Rotate an exposed key at once** in the provider's console, for Groq at <https://console.groq.com/keys>.

## Accepted advisories

- **`GHSA-rr9w-vmjp-9cg9` (CVE-2026-137940), Pillow 13.0.0 and earlier.** Integer division or modulo in `PIL.ImageMath` can
  raise a hardware exception. No fixed release exists yet. Pillow comes in through Streamlit, and neither the library nor
  the dashboard calls `ImageMath`, so the code can't be reached. CI ignores this one id, and the exception goes when Pillow
  ships a fix.

## Static analysis

CodeQL scans every pull request, and [Bandit](https://bandit.readthedocs.io) checks the library, the command line, the API and
the dashboard. Three of Bandit's checks are turned off after review, in `[tool.bandit]` of `pyproject.toml`:

- **B101 (`assert`):** used for internal invariants and types, never for security decisions.
- **B311 (`random`):** seeded numbers for reproducible samples and intervals. Boundary tokens use `secrets`.
- **B615 (Hugging Face download):** a false positive. This project's own `load_dataset()` reads local files only.

Request data never becomes a file path. The REST API validates rows with `load_rows()`, which accepts only rows in memory,
and writes uploaded text to a temporary file whose suffix comes from a fixed table.
