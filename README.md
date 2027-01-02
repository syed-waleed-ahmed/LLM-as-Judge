# LLM-as-Judge

**Evaluate LLM outputs with an LLM judge, and find out how far to trust it.**

LLM-as-Judge compares, grades and ranks model outputs, evaluates RAG answers and
agent runs, and measures its own judge against human labels. One evaluation engine
powers a Python library, a command line, a REST API and a Streamlit dashboard. It
runs on free tiers, on local models or fully offline.

[![CI](https://github.com/syed-waleed-ahmed/LLM-as-Judge/actions/workflows/ci.yml/badge.svg)](https://github.com/syed-waleed-ahmed/LLM-as-Judge/actions/workflows/ci.yml)
[![Coverage](https://img.shields.io/endpoint?url=https%3A%2F%2Fsyed-waleed-ahmed.github.io%2FLLM-as-Judge%2Fbadges%2Fcoverage.json)](https://github.com/syed-waleed-ahmed/LLM-as-Judge/actions/workflows/docs.yml)
[![CodeQL](https://github.com/syed-waleed-ahmed/LLM-as-Judge/actions/workflows/codeql.yml/badge.svg)](https://github.com/syed-waleed-ahmed/LLM-as-Judge/actions/workflows/codeql.yml)
[![Live Ollama](https://github.com/syed-waleed-ahmed/LLM-as-Judge/actions/workflows/live-ollama.yml/badge.svg)](https://github.com/syed-waleed-ahmed/LLM-as-Judge/actions/workflows/live-ollama.yml)
[![Docs](https://github.com/syed-waleed-ahmed/LLM-as-Judge/actions/workflows/docs.yml/badge.svg)](https://syed-waleed-ahmed.github.io/LLM-as-Judge/)
[![PyPI](https://img.shields.io/pypi/v/llm-as-judge-platform)](https://pypi.org/project/llm-as-judge-platform/)
![Python 3.11 to 3.14](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

[Live demo](https://llm-as-judge.streamlit.app/) ·
[Documentation](https://syed-waleed-ahmed.github.io/LLM-as-Judge/) ·
[Getting started](docs/getting-started.md) ·
[Changelog](CHANGELOG.md) ·
[Contributing](CONTRIBUTING.md)

[![Play the demo video of LLM-as-Judge](docs/assets/screenshots/demo-video.jpg)](https://www.syedwaleedahmed.me/work/llm-as-judge/#demo)

The playground in a [silent video of 33 seconds](https://www.syedwaleedahmed.me/work/llm-as-judge/#demo):
two answers compared live, in both orders, with the reasons for the verdict.

## Contents

- [Why this project](#why-this-project)
- [Features](#features)
- [Installation](#installation)
- [Quick start](#quick-start)
- [How good is the judge?](#how-good-is-the-judge)
- [Screenshots](#screenshots)
- [Documentation](#documentation)
- [Limitations](#limitations)
- [Development](#development)
- [Contributing](#contributing)
- [Security](#security)
- [Citation](#citation)
- [License](#license)

## Why this project

Helpfulness, tone and readability have no exact-match answer, so teams ask a strong
model to judge the outputs of another. A single prompt is enough for a demo. It is not
enough for a decision, because a judge can favour the answer it reads first, follow an
instruction hidden in an output, or return scores that contradict its own verdict.

This project treats the judge as an instrument that has to be checked:

- **Its replies are validated.** The criteria must match exactly, scores are clamped to
  their scale, and winners are computed from the scores.
- **Its weak spots are visible.** Results carry warnings for suspected prompt injection,
  length bias, self-preference and verdicts that depend on the order.
- **Its accuracy is measured.** One command compares it with your own human labels and
  reports the agreement with a confidence interval.

## Features

**Evaluation**

- Pairwise comparison, single grades, grading against a reference, and ranking of
  several candidates
- RAG evaluation with a verdict for every claim, and agent evaluation from a trace
- Built-in or custom criteria with their own scale, weight and score descriptions

**Trust**

- Judging in both orders, repair of malformed replies, and reliability warnings on
  every result
- Validation against human labels, a stress test, consistency checks and agreement
  between judges
- Blind human review in the dashboard, and optional panels of several judges

**Work at scale**

- Checkpointed, resumable dataset runs over CSV, JSON, JSONL and YAML
- Experiment history in SQLite or PostgreSQL, run comparison with confidence intervals,
  Markdown reports and a regression gate for CI
- Call budgets, token counts, and costs at your own prices

**Judges**

- Groq, Ollama, any OpenAI-compatible server, or an offline mock judge that is always
  labelled as such
- New backends through a single method, in this repository or as a plugin

## Installation

Python 3.11 or later is required. The package on PyPI is
[`llm-as-judge-platform`](https://pypi.org/project/llm-as-judge-platform/). It installs
the `llm_judge` library and the `llm-judge` command.

```bash
pip install llm-as-judge-platform           # library and command line
pip install "llm-as-judge-platform[all]"    # plus REST API, YAML and PostgreSQL support
```

The dashboard runs from a clone:

```bash
git clone https://github.com/syed-waleed-ahmed/LLM-as-Judge.git
cd LLM-as-Judge
pip install -e ".[all]"
streamlit run app.py
```

## Quick start

Try it offline first. The mock judge needs no key. It is a text heuristic, not an LLM:

```bash
llm-judge --provider mock evaluate \
  --task "Write a friendly tweet announcing our new AI tool" \
  --output-a "Meet our new AI assistant. It saves you hours every week. Try it free!" \
  --output-b "We have released a new artificial intelligence product." \
  --criteria "Creativity,Brand Tone Adherence"
```

For real verdicts, set a free [Groq key](https://console.groq.com/keys) as `GROQ_API_KEY`
in the environment or in a `.env` file, and leave out `--provider mock`. To stay on your
own machine, use `--provider ollama`.

The same comparison in Python:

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

A whole dataset, recorded as an experiment and compared with an earlier run:

```bash
llm-judge batch --input data.csv --output results.csv --experiment qa --run-name v2
llm-judge experiments compare <v1-run-id> <v2-run-id> --fail-on-regression
```

The REST API:

```bash
llm-judge serve    # http://127.0.0.1:8000, interactive docs at /docs
```

[Getting started](docs/getting-started.md) covers each of these step by step.

## How good is the judge?

The default judge, `openai/gpt-oss-120b`, was measured on 200 pairs of answers from the
public [MT-Bench human judgments](https://huggingface.co/datasets/lmsys/mt_bench_human_judgments),
with 364 human votes:

| | Agrees with a human vote | Agrees when neither side said tie |
|---|---|---|
| Default judge | 66% (60% to 72%) | 86% (80% to 90%) |
| GPT-4, published verdicts | 67% (61% to 73%) | 84% (78% to 89%) |
| Two people with each other | 66% (56% to 74%) | |

The ranges are 95% confidence intervals. They overlap, so this table doesn't rank the
three. The [benchmarks](docs/project/benchmarks.md) describe the method, its limits and
how to repeat it. Agreement on general chat answers says little about your task, so
[measure the judge on your own labels](docs/guide/judge-validation.md) before you rely
on it.

## Screenshots

| | |
|---|---|
| ![Playground: a pairwise verdict](docs/assets/screenshots/playground.png) | ![RAG evaluation results](docs/assets/screenshots/rag.png) |
| **Playground.** A pairwise verdict judged in both orders, with scores, explanations, tokens and a length-bias warning. | **RAG evaluation.** Faithfulness, relevance and context metrics, with a verdict for every claim. |
| ![Compare runs: two runs of one benchmark](docs/assets/screenshots/experiments.png) | ![Analytics: trends across runs](docs/assets/screenshots/analytics.png) |
| **Compare runs.** The confidence interval of the change includes zero, so the page reports no significant change. | **Analytics.** Score trends across recorded runs. |

## Documentation

The [documentation site](https://syed-waleed-ahmed.github.io/LLM-as-Judge/) has the same
pages with search.

| Guide | What it covers |
|---|---|
| [Getting started](docs/getting-started.md) | Installation, keys and a first evaluation with each interface |
| [Evaluating outputs](docs/guide/evaluations.md) | Comparison, grading, ranking, criteria, instructions and the result format |
| [RAG and agents](docs/guide/rag-agents-reliability.md) | Claim-level RAG metrics, and agent traces |
| [Validating the judge](docs/guide/judge-validation.md) | Human labels, review, consistency and the stress test |
| [Datasets and experiments](docs/guide/datasets-experiments.md) | Batch runs, sample benchmarks, run history and regression checks |
| [Dashboard](docs/guide/dashboard.md) | Every page of the Streamlit app |
| [REST API](docs/guide/rest-api.md) | Requests, jobs, protection and logs |
| [Reliability safeguards](docs/guide/safeguards.md) | How results are protected, and what every warning means |
| [Providers](docs/guide/providers.md) | Groq, Ollama, OpenAI-compatible servers, fallbacks and panels |
| [Configuration](docs/guide/configuration.md) | Every setting and its default |

Reference: [API reference](docs/project/api-reference.md) ·
[Architecture](docs/project/architecture.md) ·
[Decisions](docs/project/decisions.md) ·
[Deployment](docs/project/deployment.md) ·
[Benchmarks](docs/project/benchmarks.md) ·
[Roadmap](docs/project/roadmap.md)

## Limitations

- **Scores are judgments, not ground truth.** Bias is reduced and flagged, not removed,
  and the warnings are heuristics.
- **Free tiers are small.** Groq's free plan limits requests per minute and per day. A run
  slows down at the first limit and stops, resumable, at the second.
- **One server.** API jobs run inside the server's process, and nothing scales
  horizontally.
- **No user accounts.** API keys keep strangers out, but they don't separate the people
  who hold one. See [who can see what](SECURITY.md#who-can-see-what).
- **Token F1 needs known word boundaries.** For languages written without spaces, only
  Chinese, Japanese and Thai are handled.

## Development

```bash
pip install -e ".[all,dev,docs]"    # or: make install
make check                          # lint, format, types, security lint and tests
make docs                           # build the documentation site
```

The test suite runs offline, without a key. CI repeats it on Python 3.11 to 3.14, and
tests the run history against PostgreSQL. A weekly run judges with live Ollama models.
[CONTRIBUTING.md](CONTRIBUTING.md) lists the same commands without `make`.

## Contributing

Bug reports, features, documentation, tests and benchmark samples are welcome.

- Open a [bug report or a feature request](https://github.com/syed-waleed-ahmed/LLM-as-Judge/issues/new/choose).
- Read [CONTRIBUTING.md](CONTRIBUTING.md) for the setup, the checks and the pull request
  process, and the [roadmap](docs/project/roadmap.md) for open items.
- Everyone taking part follows the [Code of Conduct](CODE_OF_CONDUCT.md).

## Security

Please report a vulnerability
[privately](https://github.com/syed-waleed-ahmed/LLM-as-Judge/security/advisories/new),
not in a public issue. [SECURITY.md](SECURITY.md) has the policy, the threat model and
the rules for handling keys.

## Citation

If you use this project in research, please cite it. GitHub's "Cite this repository"
button gives the APA and BibTeX formats from [CITATION.cff](CITATION.cff).

## License

[MIT](LICENSE) © Syed Waleed Ahmed
