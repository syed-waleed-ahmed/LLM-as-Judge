# Deployment

Every option on this page works without a paid service or a credit card.

| What | Where | Section |
|---|---|---|
| Public dashboard | Streamlit Community Cloud | [Public dashboard](#public-dashboard-on-streamlit-community-cloud) |
| Private dashboard | Your machine or server | [Local dashboard](#local-dashboard) |
| REST API | Your machine or server | [REST API](#rest-api-local-or-self-hosted) |
| Dashboard or API in a container | Anywhere Docker runs | [Docker](#docker) |
| Shared run history | Supabase or any PostgreSQL | [Persistent runs](#persistent-runs-on-supabase-optional-free) |
| Documentation site | GitHub Pages | [Documentation site](#documentation-site-github-pages) |
| Releases | GitHub and PyPI | [Releases](#releases-github-and-pypi) |

## Public dashboard on Streamlit Community Cloud

The [live demo](https://llm-as-judge.streamlit.app/) runs this way. You need the repository on
your GitHub account and a free account at <https://share.streamlit.io>.

1. Choose **Create app**, then **Deploy a public app from GitHub**.
2. Pick the repository, the branch `main` and the main file `app.py`. Under **Advanced
   settings**, choose Python 3.12.
3. Under **Advanced settings**, paste your secrets. The repository has a
   [template](../../.streamlit/secrets.toml.example):

    ```toml
    GROQ_API_KEY = "gsk_..."
    JUDGE_DEMO_MODE = "true"
    JUDGE_DEMO_SESSION_CALLS = "25"
    JUDGE_DEMO_DAILY_CALLS = "90"
    ```

    Without `GROQ_API_KEY`, the demo runs with the offline mock judge only.

4. Choose **Deploy**.

Every setting in [`.env.example`](../../.env.example) can be a secret here, because the
dashboard copies `JUDGE_*` and `GROQ_*` secrets into its environment.

### What demo mode protects

`JUDGE_DEMO_MODE=true` is meant for anonymous visitors:

| Safeguard | Setting | Default |
|---|---|---|
| Live judge calls per visitor session | `JUDGE_DEMO_SESSION_CALLS` | 25 |
| Live judge calls per day, all visitors | `JUDGE_DEMO_DAILY_CALLS` | 90 |
| Characters per input | `JUDGE_DEMO_MAX_INPUT_CHARS` | 4,000 |
| Rows per dataset run | `JUDGE_DEMO_MAX_ROWS` | 25 |
| Candidates per ranking | `JUDGE_DEMO_MAX_CANDIDATES` | 5 |
| Upload size | `maxUploadSize` in `.streamlit/config.toml` | 5 MB |
| Storage | In memory, per session | Nothing is kept or shared |

Every request counts towards the budgets, including retries, repairs and the second order of a
comparison. When a budget runs out, visitors are offered the mock judge.

Keep the daily budget below the limits of your Groq plan, which vary by model and change over
time: see <https://console.groq.com/settings/limits>. The default of 90 fits the 100 requests a
day per model of the free plan (checked on 2026-12-22). The counter lives in the app's process
and starts again when the app restarts or loads a new version, so it protects against abuse but
isn't exact accounting.

### What to expect from the free tier

- **Sleep.** Idle apps are put to sleep. The next visitor wakes the app, which takes a little
  while.
- **No lasting storage.** Without demo mode, the SQLite database lives on the container's disk
  and is lost on a restart. Use [PostgreSQL](#persistent-runs-on-supabase-optional-free) to
  keep runs.
- **Retired models.** Groq retires models over time. When live judging fails with "model not
  found", set `GROQ_MODEL` to a current one, and check it with `llm-judge health`.

### Updates

A push to `main` deploys by itself. `requirements.txt` installs the package in editable mode
(`-e .[ui]`) on purpose: Community Cloud reinstalls requirements only when that file changes, so
a regular install would keep the old package next to new dashboard code.

When an update arrives while nobody has the app open, `dashboard/reload.py` loads the new code on
the next visit. If a page still fails with an `ImportError`, or the app says that the installed
package doesn't match its code, choose **Reboot app** in the app's menu.

### Check a deployment

1. **Overview** opens. On the **Playground**, *Judge* at the top offers *Live LLM (groq)* when a
   key is configured, and only *Mock* otherwise.
2. On the **Playground**, load the *Summary* example and compare. A red badge names the judge,
   and the quota in the sidebar goes down by one, or by two with both orders.
3. Switch the judge to **Mock** and compare again. A yellow badge says that it isn't an LLM.
4. On **Benchmarks**, run `safety` twice, then open **Compare runs**. The verdict is usually "No
   significant change".
5. **Settings** lists the limits in effect.

`scripts/e2e_dashboard.py` automates this. It drives every page in a real browser (Playwright
with Microsoft Edge), uses up the demo quota, and fails on any exception or browser console
error. Its docstring has the setup.

## Local dashboard

```bash
pip install -e ".[ui]"
streamlit run app.py
```

Without `JUDGE_DEMO_MODE` there are no quotas or input caps, and runs are kept in
`JUDGE_DB_PATH`, by default `.llm_judge/experiments.db`. The dashboard has no sign-in, so put it
behind your own before you share it.

The theme and the fonts need no setup. `.streamlit/config.toml` turns on static file serving, and
`static/fonts/` is served from the app. Without `static/`, the app uses the browser's own font.

For local models, start [Ollama](https://ollama.com) and select it:

```bash
ollama pull llama3.2
JUDGE_PROVIDER=ollama llm-judge health
JUDGE_PROVIDER=ollama streamlit run app.py
```

## REST API (local or self-hosted)

```bash
pip install "llm-as-judge-platform[api]"
llm-judge serve                                                  # http://127.0.0.1:8000/docs
JUDGE_API_KEYS=change-me llm-judge serve --host 0.0.0.0 --port 8000
```

Before you expose it beyond localhost:

- Set `JUDGE_API_KEYS`, and serve it behind TLS.
- Leave `JUDGE_API_ADMIN_KEY` unset unless you need the admin routes.
- Adjust the [limits](../guide/configuration.md#rest-api) for rate, body size, concurrency, rows
  and queue.
- Behind a reverse proxy, set `JUDGE_API_TRUSTED_PROXIES`.
- Set `JUDGE_API_JOBS_DIR` if jobs have to survive a restart.

### Behind a reverse proxy

A request without a valid key is rate limited by the address it comes from. Behind a proxy, that
is the same address for every visitor, so they share one allowance.

Set `JUDGE_API_TRUSTED_PROXIES` to the address or network that the proxy connects from, such as
`127.0.0.1` on the same machine. `llm-judge serve` then reads the visitor's address and the scheme
from the proxy's `X-Forwarded-For` and `X-Forwarded-Proto`, and believes those headers from nobody
else. The proxy has to write `X-Forwarded-For` itself, by adding the address it sees or by
replacing the header. If it passes on what the client sent, clients can pick an address.

While the setting is empty, Uvicorn's own `FORWARDED_ALLOW_IPS` applies if it is set. If you start
a server around `create_app` yourself, `JUDGE_API_TRUSTED_PROXIES` has no effect. Use that server's
own option, which for Uvicorn is `--forwarded-allow-ips`. By default, Uvicorn believes the machine
it runs on.

## Docker

The [`Dockerfile`](../../Dockerfile) builds one image for the dashboard and the REST API. It runs
as a user without root rights.

```bash
docker build -t llm-judge .

# Dashboard at http://localhost:8501
docker run -p 8501:8501 -e JUDGE_PROVIDER=mock llm-judge

# REST API at http://localhost:8000
docker run -p 8000:8000 -e GROQ_API_KEY=... -e JUDGE_API_KEYS=... llm-judge \
    llm-judge serve --host 0.0.0.0 --port 8000
```

Pass secrets when you start the container, with `-e` or `--env-file`, and never build them into the
image. Recorded runs live inside the container and go with it. To keep them, point `JUDGE_DB_PATH`
at PostgreSQL.

## Persistent runs on Supabase (optional, free)

PostgreSQL lets the command line, the REST API and a dashboard share recorded runs, also across
machines. Supabase's free plan provides a database:

1. Create a project at <https://supabase.com>. The store connects to PostgreSQL directly, so you can
   untick **Enable Data API**. That keeps the tables out of Supabase's public REST API.
2. Open **Connect**, then **Direct**, and copy the connection string of a pooler:
    - **Transaction pooler** (port 6543) for short-lived processes, such as the command line, CI
      jobs and a Streamlit app
    - **Session pooler** (port 5432) for a REST API server that runs for long
3. Install the extra: `pip install "llm-as-judge-platform[postgres]"`. It is part of `all`.
4. Set `JUDGE_DB_PATH` to the connection string with your database password filled in. Write special
   characters in the password as percent codes, such as `%40` for `@`:

    ```bash
    JUDGE_DB_PATH=postgresql://postgres.<ref>:<password>@<host>:6543/postgres
    ```

The string is a secret, so treat it like an API key. The store shows its location without the
password.

Good to know:

- Tables are created on first use.
- Both poolers work over IPv4. The "Direct connection" host is IPv6-only on the free plan.
- Free projects pause after a week without activity. Resume yours in the Supabase dashboard when
  connections start failing.
- CI tests the store against PostgreSQL 16, and the same tests have passed against a free Supabase
  project through both poolers. To run them yourself, set `JUDGE_TEST_POSTGRES_URL` and run
  `pytest tests/test_store_backends.py`. They drop and recreate the store's tables, so use a
  database that holds nothing else.

## Documentation site (GitHub Pages)

`mkdocs.yml` builds the [documentation site](https://syed-waleed-ahmed.github.io/LLM-as-Judge/) from
`docs/`. CI builds it strictly, and the `Docs` workflow publishes it on every push to `main`. In a
fork, choose **GitHub Actions** once under **Settings → Pages → Build and deployment → Source**.

Preview it with:

```bash
pip install -e ".[docs]"
mkdocs serve
```

## Releases (GitHub and PyPI)

For maintainers. PyPI trusts the release workflow, so no API token is stored.

**Once, on PyPI:** under *Publishing*, add a trusted publisher for the repository with the workflow
`release.yml` and the environment `pypi`. Before the first upload, use a *pending* publisher.

**For each release:**

1. Set `__version__` in `src/llm_judge/__init__.py` and `version` in `CITATION.cff`. Move the
   **Unreleased** entries of the changelog under a heading for the new version, and merge to `main`.
2. Open **Actions → Release → Run workflow**, enter the version, such as `2.3.0`, and keep "Publish to
   PyPI" ticked. To release an earlier commit, enter its SHA as the target.

The workflow checks that the version and the changelog match, builds and checks the distribution,
creates the tag and the GitHub Release with the changelog section as its notes, and publishes to PyPI.
Running it again updates a release.

Pushing a tag such as `v2.3.0` releases too. That path publishes to PyPI only when the repository
variable `PUBLISH_TO_PYPI` is `true`.
