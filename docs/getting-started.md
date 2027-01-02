# Getting started

This page takes you from installation to a first evaluation with the command line, the
Python library, the dashboard and the REST API.

## Requirements

- Python 3.11 or later
- For live verdicts, one of these judges:
    - a free [Groq API key](https://console.groq.com/keys) (the default),
    - [Ollama](https://ollama.com) with a local model, or
    - any server with an OpenAI-compatible API

Without any of them, every command works with the offline mock judge.

## Install

The package on PyPI is
[`llm-as-judge-platform`](https://pypi.org/project/llm-as-judge-platform/). It installs the
`llm_judge` library and the `llm-judge` command.

```bash
pip install llm-as-judge-platform           # library and command line
pip install "llm-as-judge-platform[all]"    # every optional feature
```

| Extra | Adds |
|---|---|
| `api` | The REST API (FastAPI and Uvicorn) |
| `yaml` | YAML datasets and criteria files |
| `postgres` | Experiment history in PostgreSQL or Supabase |
| `ui` | The libraries of the dashboard (Streamlit and Plotly) |
| `all` | All of the above |

The dashboard's own files, `app.py` and `dashboard/`, are not part of the package. Clone
the repository to run the dashboard or to work on the code:

```bash
git clone https://github.com/syed-waleed-ahmed/LLM-as-Judge.git
cd LLM-as-Judge

python -m venv .venv
# Windows:  .venv\Scripts\activate
# Unix:     source .venv/bin/activate

pip install -e ".[all]"
```

Every [GitHub Release](https://github.com/syed-waleed-ahmed/LLM-as-Judge/releases) has the
wheel and the source distribution attached as well.

**Upgrading from a version before 2.3.0?** The distribution was called `llm-as-judge` then.
Run `pip uninstall llm-as-judge` first, or its files can shadow the new install.

## Choose a judge

Settings come from the environment or from a `.env` file in the folder you work in. In a
clone, start from the example file:

```bash
cp .env.example .env    # then set GROQ_API_KEY
```

| Judge | How to select it | Needs |
|---|---|---|
| Groq | The default | `GROQ_API_KEY` |
| Ollama | `--provider ollama` or `JUDGE_PROVIDER=ollama` | `ollama pull llama3.2` |
| OpenAI-compatible | `JUDGE_PROVIDER=openai_compatible` | `JUDGE_OPENAI_BASE_URL` and `JUDGE_OPENAI_MODEL` |
| Mock | `--provider mock` or `JUDGE_PROVIDER=mock` | Nothing. It is a heuristic, not an LLM |

Check the result:

```bash
llm-judge providers    # what is available and configured
llm-judge health       # is the active provider reachable? (no inference)
```

[Providers](guide/providers.md) describes each one in detail.

## Judge from the command line

Compare two outputs:

```bash
llm-judge evaluate \
  --task "Write a friendly tweet announcing our new AI tool" \
  --output-a "Meet our new AI assistant. It saves you hours every week. Try it free!" \
  --output-b "We have released a new artificial intelligence product." \
  --criteria "Creativity,Brand Tone Adherence"
```

Run a bundled sample benchmark:

```bash
llm-judge benchmark summarization
```

List the built-in criteria, or the options of a command:

```bash
llm-judge list-criteria
llm-judge evaluate --help
```

Add `--provider mock` right after `llm-judge` to try any of these offline.

## Judge from Python

```python
from llm_judge import Judge

judge = Judge()  # reads the environment and .env

result = judge.evaluate(
    task_description="Summarise the text in one sentence.",
    output_a="A concise, accurate one-line summary.",
    output_b="A rambling three-paragraph response.",
    criteria=["Helpfulness", "Conciseness"],
)

print(result.overall_winner)  # Winner.A
print(result.overall_score_a)  # weighted score from 0 to 1
for warning in result.warnings:
    print(warning.code, warning.message)
```

## Open the dashboard

From a clone:

```bash
streamlit run app.py
```

Begin with the **Playground**, or look at the
[live demo](https://llm-as-judge.streamlit.app/) first.

## Start the REST API

```bash
llm-judge serve    # http://127.0.0.1:8000, interactive docs at /docs
```

```bash
curl -s http://127.0.0.1:8000/api/v1/evaluate/pairwise \
  -H "Content-Type: application/json" \
  -d '{"task_description": "Explain DNS", "output_a": "...", "output_b": "...",
       "criteria": ["Helpfulness", {"name": "Accuracy", "weight": 2}]}'
```

## Next steps

- [Evaluating outputs](guide/evaluations.md): grades, references, rankings and your own
  criteria
- [Datasets and experiments](guide/datasets-experiments.md): many rows, run history and
  regression checks
- [Validating the judge](guide/judge-validation.md): how far to trust it on your data
- [Deployment](project/deployment.md): a public dashboard, a server or a container
