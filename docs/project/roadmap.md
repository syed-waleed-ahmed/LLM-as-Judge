# Roadmap

This page lists what is open and the rules that every change has to meet. The
[changelog](../../CHANGELOG.md) has what each release added.

## Open items

Contributions are welcome. Please
[open an issue](https://github.com/syed-waleed-ahmed/LLM-as-Judge/issues/new/choose) to agree on an approach
before you start.

| Item | What is needed |
|---|---|
| **A second judge on human votes** | The [MT-Bench study](benchmarks.md#agreement-with-people-mt-bench) covers 200 of 906 pairs with one judge. The run is resumable, so anyone with a free key or a local model can add another judge or more pairs. |
| **Scores or explanations first** | The script for [this comparison](benchmarks.md#scores-or-explanations-first) exists. It needs a run on human votes. |
| **More providers** | Further free or local backends, in this repository or as plugins through the `llm_judge.providers` entry-point group. |
| **More sample benchmarks** | Nine ship today. Small, synthetic, clearly licensed datasets are welcome, such as translation or dialogue over several turns. |

## Rules for every change

- **Free to run.** Only open-source software and free tiers, without a required paid service or credit card. Every
  cloud integration is optional, and everything works offline with the mock judge.
- **Compatible.** The public Python API, the options of the commands and the result fields keep working.
- **Real.** A feature is done when it is tested. What hasn't been verified is labelled as such.

## Limits of the free tiers

These limits shape the design:

- **Groq** limits requests per model. The judge waits and retries, and dataset runs can be resumed.
- **Streamlit Community Cloud** puts idle apps to sleep and has limited resources. The demo caps live calls and
  offers the mock judge when they run out.
- **Supabase** pauses inactive projects. SQLite stays the default.
- **API hosting** has no free host that we could verify, so the REST API is documented for your own machine or
  server.
