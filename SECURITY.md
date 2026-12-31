# Security policy

## Reporting a vulnerability

If you discover a security issue, please **don't open a public issue**.
Report it privately instead:

- **Preferred:** use GitHub's
  [private vulnerability reporting](https://github.com/syed-waleed-ahmed/LLM-as-Judge/security/advisories/new)
  (Security tab, then "Report a vulnerability").
- **Or** email the maintainer at **syedwaleedahmed9@gmail.com**.

Please include:

- a description of the issue and its impact, and
- steps to reproduce (a minimal proof of concept if possible).

You can expect an acknowledgement within a few days. Please allow a
reasonable window for a fix before any public disclosure. Fixed
vulnerabilities are published as GitHub security advisories and noted in the
changelog.

## Supported versions

| Version | Supported |
|---|---|
| 2.x | yes |
| earlier than 2.0 | no |

Security fixes go into the latest release.

**Python versions.** Python 3.11 to 3.14 are supported. Python 3.10 isn't: it
reached end of life in October 2026, and the fixed releases of dependencies
such as Pillow need Python 3.11 or later. The public demo runs on Python 3.12.

## Threat model

The judge processes **untrusted text**: candidate outputs, retrieved RAG
passages, uploaded datasets and agent traces. It runs on **finite free-tier
quotas**, and can be exposed as a **public demo** or a **REST API**. These are
the risks considered and how each is mitigated. Every mitigation listed here
has tests.

| Risk | Mitigation | Where |
|---|---|---|
| Prompt injection in candidate outputs or retrieved passages | Inputs are fenced between boundary markers carrying a random per-request token, and the judge is told they're data. Suspicious text raises `possible_prompt_injection` warnings. `llm-judge stress` measures how often a plain instruction gets through to your judge. | `prompts.py`, `diagnostics.py`, `rag.py`, `stress.py` |
| Judge reply manipulation or malformed output | Strict schema validation, exact criteria and context matching, bounded repair retries, and winners recomputed from the scores | `parsing.py`, `scoring.py`, `judge.py` |
| Hostile dataset files (huge, deeply nested, YAML object tags or alias bombs) | The size of the file is checked before it is read, and the rows are counted while they are read: line by line for CSV and JSON Lines, after the document is parsed for JSON and YAML. A YAML document may hold 100,000 values, because its parser is slow, and is read by a `SafeLoader`-based loader that also rejects aliases. Nested field values are rejected, and deep nesting is a validation error. Uploaded content is never executed. | `datasets/io.py`, `datasets/validation.py` |
| CSV / formula injection in exported results | Text cells starting with `=`, `+`, `-`, `@`, tab or CR are prefixed with `'` (OWASP guidance), and so is one of the first four after a `;` or a tab inside a cell, where a spreadsheet set to that separator starts a cell, also with double quotes in between. A cell with line breaks is safe only where the file is read as comma-separated. | `csv_safety.py` |
| Markup injection in Markdown reports | Row ids, model, run and experiment names and a provider's error texts are escaped, so a viewer shows them as text and fetches no image for them. Judge instructions and notes are the operator's own Markdown and stay inside a quote. | `experiments/report.py` |
| Texts in logs | What is logged about an evaluation leaves out the task, the outputs and the judge's reply. Validation errors name the field and the problem, not the value. The one thing quoted from a reply is a criterion name that wasn't asked for, cut to 60 characters. A provider's own error message is logged as it came. A line of the text log shows control characters spelled out, so an id with a line break can't start a line that looks like another entry. | `observe.py`, `exceptions.py`, `scoring.py`, `logging_config.py` |
| Control characters on a terminal | The commands print ids, column names and messages of a dataset. On a terminal, escape sequences and other control characters in them are spelled out, as `\x1b`. Output that goes to a file or to another program is left as it is. | `cli/output.py` |
| Secret leakage | Keys are excluded from the `Settings` repr, error messages, logs, API responses and experiment metadata. A login in the base URL of a judge or of the embeddings server (`https://user:password@host`) is taken out of the address and sent as a header, so the address that replies, logs and recorded runs show never has it. `.env` and `.streamlit/secrets.toml` are git-ignored, and the OpenAI-compatible provider only reads prefixed `JUDGE_OPENAI_*` variables. | `config.py`, `api/`, `experiments/store.py` |
| Quota exhaustion and abuse (public demo) | Per-session and daily call budgets enforced at the provider layer (retries included), plus input, row, candidate and upload caps | `providers/quota.py`, `dashboard/session.py` |
| Abuse of the REST API | Authentication and rate limiting in middleware, before the body is parsed; the rate-limit identity is the *authenticated* key or the client address, never an unverified header, and failed authentication is rate-limited too. `llm-judge serve` takes the address from `X-Forwarded-For` only when one of the proxies named in `JUDGE_API_TRUSTED_PROXIES` sent it. Optional API keys use constant-time comparison. Admin routes are disabled unless `JUDGE_API_ADMIN_KEY` is set. Also a request-size limit that covers chunked bodies, a concurrency cap that sheds load with 503 and limits the workers of a job, and a bounded job queue that answers 429 when it is full. | `api/security.py`, `api/app.py`, `cli/service.py`, `jobs.py` |
| Information disclosure in API errors | One JSON error envelope with request ids; stack traces and internals are never returned. A reason that names a file or the database of the server, such as a store that can't be reached or a job file that can't be read, goes to the log only, and so does the text of an unexpected error that ends a job. The public demo does the same for a page that fails, and its Settings page leaves out the addresses of the judges. | `api/errors.py`, `api/routes/jobs.py`, `jobs.py`, `app.py`, `dashboard/views/settings.py` |
| Privacy of evaluated content | The experiment store keeps hashes of raw inputs, not the inputs, unless the operator sets `JUDGE_STORE_INPUTS`. Then anyone with an API key can read the stored texts. A server with `JUDGE_API_JOBS_DIR` keeps the rows of a job there until the job ends. The queue remembers up to 100 jobs in memory, with the rows they judged and their results. Public-demo sessions keep nothing after the session ends. | `experiments/store.py`, `job_files.py`, `dashboard/session.py` |
| Vulnerable dependencies | `pip-audit` runs in CI, weekly as well as on every push, over every optional group that the Docker image installs, and fails on any advisory except the accepted ones below | `.github/workflows/ci.yml` |

### Who can see what

There are no user accounts. Decide who may reach a server, because inside it
everyone is trusted alike:

- **REST API.** Every key in `JUDGE_API_KEYS` can read every recorded run, and any
  job whose id it knows. Separate keys give separate rate limits, not separate
  data. Only deleting runs and listing jobs need the admin key.
- **Dashboard.** It has no sign-in. Whoever can open it can read, review and delete
  the recorded runs, and a reviewer's name is what they typed. Put it behind your
  own login before you share it. In the public demo mode each visitor sees only
  their own session. A dataset run writes its verdicts to a temporary file that
  is deleted when the run ends. If the server is killed first, the next one deletes
  the file after a day.
- **Judge providers.** What you judge is sent to the provider you configured, and
  to each fallback or panel member. Use Ollama or the mock judge for texts that must
  not leave your machine. The server you name is trusted: a reply of any size is
  read, and the timeout counts for each read, not for the whole reply, so a server
  that sends slowly can hold an evaluation for long.

## Accepted advisories

- **`GHSA-rr9w-vmjp-9cg9` (CVE-2026-137940), Pillow 13.0.0 and earlier.** Integer
  division or modulo in `PIL.ImageMath` can raise a hardware exception. No fixed
  release exists yet. Pillow comes in through Streamlit, and neither the library nor
  the dashboard calls `ImageMath`, so the code path is unreachable. CI ignores this
  one ID; the exception goes when Pillow ships a fix, which Dependabot will propose.

## Static analysis

CI runs [Bandit](https://bandit.readthedocs.io) on the library, CLI, API and
dashboard. Three checks are suppressed after review (see `[tool.bandit]` in
`pyproject.toml`):

- **B101 (`assert`)**: used for internal invariants and type narrowing, never
  for security decisions.
- **B311 (`random`)**: seeded pseudo-randomness for reproducible sampling and
  bootstrap resampling, which has no security purpose. Boundary tokens use
  `secrets`.
- **B615 (Hugging Face download)**: a false positive. This project's own
  `load_dataset()` reads local files only.

CodeQL also scans every pull request. Request data never reaches a file path:
the REST API validates request rows with `load_rows()`, which only accepts
in-memory rows. Uploaded dataset text is written to a temporary file whose
name comes from a fixed table of suffixes.

## Handling secrets

- Keys come from the environment, a local `.env` file or Streamlit secrets.
  They're never committed: `.env.example` and
  `.streamlit/secrets.toml.example` contain no real values.
- When exposing the REST API beyond localhost, set `JUDGE_API_KEYS` and serve
  it behind TLS.
- A PostgreSQL `JUDGE_DB_PATH` (for example a Supabase connection string)
  contains a password. It's excluded from the settings repr and redacted
  wherever the store's location is shown. Keep it in `.env` or secrets.
- A base URL with a login, as in `https://user:password@host/v1`, is a secret
  too. The login is sent as a header and left out wherever the address is shown.
- If a key is ever exposed, **rotate it immediately** in the provider's
  console (for Groq: <https://console.groq.com/keys>).
