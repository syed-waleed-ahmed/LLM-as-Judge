# Roadmap

What comes next, and the constraints that every change has to meet. The
[changelog](../../CHANGELOG.md) lists what each release added.

## Constraints

- **$0 to run.** Use only open-source software and free tiers, with no
  mandatory paid service and no credit card. Every cloud integration is
  optional, and the project works fully offline with the mock provider.
- **Evolution, not rewrite.** The existing public API stays backwards
  compatible.
- **No fake functionality.** A feature counts as done when it is tested.
  Anything not externally verified is labelled as such.

## What's next

These are open and welcome contributions. Open an issue to discuss an approach
before starting.

- **A second judge on human votes.** The MT-Bench study in the
  [benchmarks](benchmarks.md) covers 200 of 906 pairs with one judge model. The run is
  resumable, so anyone with a free key (Groq, Cloudflare Workers AI) or a local model can
  add another judge or more pairs.
- **More providers.** Further free or local backends, through the provider
  registry or the `llm_judge.providers` entry-point group.
- **More benchmark samples.** Nine ship today. More small, synthetic, clearly
  licensed datasets are welcome, for example translation or multi-turn dialogue.

## Known free-tier limits

These limits shape the design. Each is documented where it applies.

- **Groq free plan**: rate-limited per model. The judge retries 429s with
  backoff, and batch concurrency is configurable.
- **Streamlit Community Cloud**: apps sleep when idle and have limited
  resources. The demo therefore caps live judge calls per visitor and per
  day, and offers the mock judge when the quota runs out.
- **Supabase free plan**: inactive projects can be paused. SQLite is the
  default store, and Supabase stays optional.
- **Public API hosting**: no verified always-free host is assumed. The FastAPI
  service is documented for local or self-hosted use.
