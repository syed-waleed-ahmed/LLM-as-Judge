# LLM-as-Judge

Evaluate LLM outputs with an LLM judge, and find out how far to trust it. One evaluation
engine powers a **Python library**, a **command line**, a **REST API** and a **Streamlit
dashboard**. It runs on free tiers, on local models or fully offline.

[Get started](getting-started.md){ .md-button .md-button--primary }
[Live demo](https://llm-as-judge.streamlit.app/){ .md-button }
[Source on GitHub](https://github.com/syed-waleed-ahmed/LLM-as-Judge){ .md-button }

![Playground: a pairwise verdict](assets/screenshots/playground.png)

## Why it exists

Helpfulness, tone and readability have no exact-match answer, so teams ask a strong model to
judge the outputs of another. That judge can favour the answer it reads first, follow an
instruction hidden in an output, or return scores that contradict its own verdict.

This project treats the judge as an instrument that has to be checked. Its replies are
validated, its weak spots are reported as warnings on every result, and one command measures
it against your own human labels.

## What you can do

| Task | Guide |
|---|---|
| Compare, grade or rank outputs with built-in or custom criteria | [Evaluating outputs](guide/evaluations.md) |
| Check the claims of a RAG answer, or a run of an agent | [RAG and agents](guide/rag-agents-reliability.md) |
| Measure the judge against people, and test its stability | [Validating the judge](guide/judge-validation.md) |
| Evaluate whole datasets, keep the runs and catch regressions | [Datasets and experiments](guide/datasets-experiments.md) |
| Work without code | [Dashboard](guide/dashboard.md) |
| Call it from another service | [REST API](guide/rest-api.md) |

## Install

```bash
pip install llm-as-judge-platform
llm-judge --provider mock benchmark general_qa    # offline, no key needed
```

[Getting started](getting-started.md) continues with a live judge, the Python library, the
dashboard and the REST API.

## How good is the judge?

On 200 pairs of answers from public MT-Bench data, the default judge agreed with 66% of the
human votes (95% interval 60% to 72%). Two people agreed with each other about as often, 66%.
The [benchmarks](project/benchmarks.md) have the method, the comparison with GPT-4 and the
limits.

## Find your way

- **Using it:** [providers](guide/providers.md), [configuration](guide/configuration.md),
  [safeguards and warnings](guide/safeguards.md) and the
  [API reference](project/api-reference.md)
- **Running it:** [deployment](project/deployment.md) and the
  [security policy](project/security.md)
- **Understanding it:** [architecture](project/architecture.md) and
  [decisions](project/decisions.md)
- **Improving it:** [contributing](project/contributing.md) and the
  [roadmap](project/roadmap.md)
