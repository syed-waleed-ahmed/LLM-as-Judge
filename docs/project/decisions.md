# Decisions

The choices that shaped this project, each with its reason and its price. The
[architecture](architecture.md) shows how the parts fit together. The survey of other tools and papers
behind this page is from December 2026.

| Decision | In short |
|---|---|
| [Measure the judge, don't tune it automatically](#measure-the-judge-dont-tune-it-automatically) | Prompt optimisers need more calls than a free plan allows |
| [Only a random sample counts as agreement](#only-a-random-sample-counts-as-agreement) | Doubtful rows would make the judge look worse than it is |
| [Correct a pass rate for one run only](#correct-a-pass-rate-for-one-run-only) | A shared correction can reverse a comparison |
| [Measure flips instead of promising safety](#measure-flips-instead-of-promising-safety) | Markers and warnings don't stop a determined attacker |
| [A panel is optional](#a-panel-is-optional) | Judges repeat each other's mistakes |
| [Scores come before explanations](#scores-come-before-explanations) | The evidence is mixed, and it hasn't been measured here |
| [Judging both orders is optional](#judging-both-orders-is-optional) | Twice the calls for no measured gain in agreement |
| [No scores weighted by token probabilities](#no-scores-weighted-by-token-probabilities) | The default provider doesn't return them |
| [Streamlit, without a second frontend](#streamlit-without-a-second-frontend) | It covers the workflow |
| [No evaluation framework as a dependency](#no-evaluation-framework-as-a-dependency) | Each brings its own model layer |
| [No tracing platform](#no-tracing-platform) | Others do it well |
| [Jobs run in the server's process](#jobs-run-in-the-servers-process) | The judge's rate limit is the bottleneck |
| [No user accounts](#no-user-accounts) | One team, or a demo that keeps nothing |
| [No leaderboard of models](#no-leaderboard-of-models) | The samples are too small |

## Measuring the judge

### Measure the judge, don't tune it automatically

[MLflow](https://mlflow.org/docs/latest/genai/eval-monitor/scorers/llm-judge/alignment/) aligns judges to
human feedback with prompt optimisers, and
[LangSmith](https://docs.langchain.com/langsmith/improve-judge-evaluator-feedback) collects corrections in
an annotation queue. This project has the measuring half: labels in a dataset, a review queue, and
agreement with intervals.

- **Reason:** an optimiser needs many judge calls per attempt, and a free plan allows about a hundred a
  day. It can also overfit to a small set of labels.
- **Price:** you rewrite criteria and instructions by hand. The agreement report then says whether that
  helped.

### Only a random sample counts as agreement

The review queue offers doubtful rows, because those are worth a person's time, and a random sample. Each
review records why its row was picked, and only the sample counts.

- **Reason:** agreement on the doubtful rows alone would make a judge look worse than it is.
- **Price:** some reviews go to rows that look fine.

### Correct a pass rate for one run only

With enough labels, a judge's errors can be [taken out of its pass rate](https://arxiv.org/abs/2511.21140).
The report does that for a single run. It refuses when there are too few labels or the judge is close to
guessing.

- **Reason:** using the same correction for two systems can
  [reverse which one looks better](https://arxiv.org/abs/2605.06939).
- **Price:** comparisons show uncorrected rates.

### Measure flips instead of promising safety

Small changes of wording [can change verdicts](https://arxiv.org/abs/2609.08236), and optimised injections
succeed [often on small judges](https://arxiv.org/abs/2505.13348). Boundary markers and warnings don't
prevent that, so `llm-judge stress` measures it on your judge and your data, next to how often the judge
changes its mind when nothing changed.

- **Price:** it takes several calls per row, and its fixed changes are weaker than an attacker who tunes
  them.

## Judging

### A panel is optional

[Early results](https://arxiv.org/abs/2404.18796) favoured panels of small judges. Later ones found that nine
strong judges were worth about [two independent votes](https://arxiv.org/abs/2605.29800), and that a panel can
[trail its best member](https://arxiv.org/abs/2612.11523). So a panel is off by default, warns when its members
are related, and is always reported next to its best member.

- **Price:** one failed member fails the evaluation, because rows judged by fewer members don't compare.

### Scores come before explanations

[Some advise](https://arize.com/blog/evidence-based-prompting-strategies-for-llm-as-a-judge-explanations-and-chain-of-thought/)
asking for the explanation first, while [others](https://arxiv.org/abs/2503.03064) found that reasoning first
often hurts the scores. The order stays as it is until a measurement says otherwise. The
[benchmarks](benchmarks.md#scores-or-explanations-first) describe how to make it on human votes. It hasn't been
made yet.

### Judging both orders is optional

On [200 MT-Bench pairs](benchmarks.md#agreement-with-people-mt-bench), judging both orders raised the agreement
with people by 0.4 points, with an interval from -2.8 to 3.6. What it does show is which verdicts depend on the
order: about one in five did. It is off by default, and one switch turns it on.

- **Price:** without it, a result can't say whether its verdict would survive a swap.

### No scores weighted by token probabilities

The original method of G-Eval needs the probabilities of the score tokens. Groq, the default provider, doesn't
return them, so the feature would work only elsewhere.

## Building

### Streamlit, without a second frontend

- **Reason:** people need a workflow here: find a run, read a row, correct a verdict, continue after an
  interruption. Streamlit can do all of it. A second frontend would repeat every feature and need a build and a
  host of its own.
- **Price:** each click runs the page again, and the layout follows Streamlit's rules.
- **Reconsider** when many people need to work in it at once.

### No evaluation framework as a dependency

[DeepEval](https://github.com/confident-ai/deepeval),
[Ragas](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness/),
[Inspect](https://inspect.aisi.org.uk/scorers.html) and
[Prometheus](https://github.com/prometheus-eval/prometheus-eval) shaped features here, such as rubric levels and
the row view.

- **Reason:** each brings its own model layer, and this project's guarantees (validated replies, budgets, warnings
  that never change a score) sit in ours.
- **Price:** their other metrics have to be written here if they are wanted.

### No tracing platform

[Phoenix](https://github.com/Arize-ai/phoenix) and MLflow trace whole applications well. This project writes one
JSON log line per evaluation, which any log system can read.

### Jobs run in the server's process

- **Reason:** the judge's rate limit is the bottleneck, not the queue. Celery or Redis would add a service to run
  and speed up nothing.
- **Price:** one server. With `JUDGE_API_JOBS_DIR`, its jobs survive a restart.
- **Reconsider** when several servers must share the work.

### No user accounts

The project is built for one team, or for a public demo that keeps nothing. API keys keep strangers out, but they
don't separate the people inside: see [who can see what](../../SECURITY.md#who-can-see-what).

- **Reconsider** when teams that must not see each other's data share a server.

### No leaderboard of models

The bundled datasets are too small to rank models, and a number that looks official gets quoted. The
[benchmarks](benchmarks.md) report the judge's agreement with people instead.
