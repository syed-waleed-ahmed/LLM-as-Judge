# Contributing

Thank you for helping to improve LLM-as-Judge. Bug reports, features, documentation, tests and benchmark
samples are all welcome. Everyone taking part follows the
[Code of Conduct](https://github.com/syed-waleed-ahmed/LLM-as-Judge/blob/main/CODE_OF_CONDUCT.md).

## Ways to contribute

- **Report a bug or suggest a feature** with the
  [issue forms](https://github.com/syed-waleed-ahmed/LLM-as-Judge/issues/new/choose). If you can, reproduce a bug
  with `--provider mock`, so that nobody needs a key to see it.
- **Pick up an open item** from the issues or the
  [roadmap](https://github.com/syed-waleed-ahmed/LLM-as-Judge/blob/main/docs/project/roadmap.md). Comment before you
  begin larger work, so that nobody does it twice.
- **Improve the documentation.** The guides are in `docs/`.
- **Report a vulnerability** privately, as
  [SECURITY.md](https://github.com/syed-waleed-ahmed/LLM-as-Judge/blob/main/SECURITY.md) describes, never in a public
  issue.

## Set up

You need Python 3.11 to 3.14. You don't need an API key, because the tests use fake providers and every command works
with `--provider mock`.

```bash
git clone https://github.com/syed-waleed-ahmed/LLM-as-Judge.git
cd LLM-as-Judge

python -m venv .venv
# Windows:  .venv\Scripts\activate
# Unix:     source .venv/bin/activate

pip install -e ".[all,dev,docs]"    # or: make install
pre-commit install                  # or: make hooks
```

The pre-commit hooks run `ruff`, fix whitespace and line endings, check YAML and TOML, and block merge-conflict
markers and private keys.

## Run the checks

CI runs these on every pull request:

| Check | Command | With `make` |
|---|---|---|
| Lint | `ruff check .` | `make lint` |
| Format | `ruff format --check .` | `make format-check` |
| Types | `mypy` | `make type` |
| Security lint | `bandit -q -c pyproject.toml -r src app.py dashboard` | `make security` |
| Tests and coverage | `pytest --cov=llm_judge` | `make test` |
| Documentation | `mkdocs build --strict` | `make docs` |

`make check` runs all of them except the documentation.

CI also tests Python 3.11 to 3.14, tests the run history against PostgreSQL 16, audits the dependencies with
`pip-audit`, builds the Docker image and the wheel, and runs CodeQL. It repeats everything once a week, so a new
security advisory shows up without a push.

`ruff` and `mypy` are pinned to minor versions in `pyproject.toml`, because other versions format and infer
differently.

## Open a pull request

1. Fork the repository and create a branch from `main`.
2. Make one logical change. Small pull requests are reviewed sooner.
3. Add tests for new behaviour. They must run offline, without a key.
4. Update the documentation where behaviour changes:

    | You changed | Update |
    |---|---|
    | A setting | `docs/guide/configuration.md` and `.env.example` |
    | A command or a REST route | `docs/project/api-reference.md` |
    | A warning | `docs/guide/safeguards.md` |
    | A module | `docs/project/architecture.md` |
    | Anything else that users see | The guide that describes it |

    Tests check the first four.

5. Add an entry under **Unreleased** in `CHANGELOG.md`.
6. Open the pull request and fill in the template. CI must pass before it is merged.

Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/) in the imperative mood:

```text
feat(providers): add a retry budget to the Ollama provider
fix(cli): exit 2 on usage errors
```

## Principles

- **Free to run.** No feature may need a paid service or a credit card. Cloud integrations stay optional, and
  everything works offline with the mock judge.
- **Nothing is faked.** A feature is done when it is tested. Mock results are labelled, and benchmark numbers are
  measured.
- **Compatible.** The public Python API, the options of the commands and the result fields keep working across minor
  versions.
- **Secrets stay secret.** Never put a key into a commit, an issue, a log, a test or a screenshot.

## Style

- Prefer small functions with clear docstrings, as in the rest of `src/llm_judge/`.
- Write documentation and interface texts plainly and without emojis. The dashboard uses Streamlit's Material icons
  (`:material/...`) where an icon helps.
- A new provider belongs in `src/llm_judge/providers/` or in a package of its own. The judging logic shouldn't need a
  change. The [architecture page](https://github.com/syed-waleed-ahmed/LLM-as-Judge/blob/main/docs/project/architecture.md)
  has the details.

Maintainers find the steps of a release in the
[deployment guide](https://github.com/syed-waleed-ahmed/LLM-as-Judge/blob/main/docs/project/deployment.md#releases-github-and-pypi).
