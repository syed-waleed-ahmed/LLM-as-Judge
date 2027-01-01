# Decisions

Choices between real alternatives, with the reason and the price of each. How
the parts work together is in the [architecture](architecture.md). The survey of
other tools and papers behind this page is from December 2026.

## Measuring the judge

### The judge is measured against people, and its prompt isn't tuned automatically

[MLflow](https://mlflow.org/docs/latest/genai/eval-monitor/scorers/llm-judge/alignment/)
aligns judges to human feedback with prompt optimisers, and
[LangSmith](https://docs.langchain.com/langsmith/improve-judge-evaluator-feedback)
collects corrections in an annotation queue. This project has the measuring half:
labels in a dataset, a review queue, and agreement with intervals.

- **Why:** an optimiser needs many judge calls per attempt, and a free plan
  allows about a hundred a day. It can also overfit to a small set of labels.
- **Price:** you rewrite criteria and instructions by hand. The agreement report
  then says whether that helped.

### Only a random sample of reviews counts as agreement

The review queue offers doubtful rows first, because those are worth a person's
time, and some random ones. Each review records why its row was picked.

- **Why:** agreement on the doubtful rows alone would make a judge look worse
  than it is.
- **Price:** some reviews go to rows that look fine.

### A pass rate is corrected for one run, never for a comparison

With enough labels, a judge's errors can be
[taken out of its pass rate](https://arxiv.org/abs/2511.21140). But using the same
correction for two systems can
[reverse which one looks better](https://arxiv.org/abs/2605.06939).

- **So:** the calibration report corrects a single run. It refuses when there are
  too few labels or the judge is close to guessing.
- **Price:** comparisons show uncorrected rates, with that caveat.

### Flips are measured, not promised away

Small changes of wording
[can change verdicts](https://arxiv.org/abs/2609.08236), and optimised
injections succeed [often on small judges](https://arxiv.org/abs/2505.13348).
Boundary markers and warnings don't prevent that.

- **So:** `llm-judge stress` measures it on your judge and your data, next to
  how often the judge changes its mind when nothing changed.
- **Price:** it takes several calls per row, and its fixed changes are weaker than
  an attacker who tunes them.

## Judging

### A panel is optional and is compared with its best member

[Early results](https://arxiv.org/abs/2404.18796) favoured panels of small
judges. Later ones found that nine strong judges were worth about
[two independent votes](https://arxiv.org/abs/2605.29800), and that a panel can
[trail its best member](https://arxiv.org/abs/2612.11523).

- **So:** a panel is off by default, warns when its members are related, and the
  agreement report shows every member beside it.
- **Price:** one failed member fails the evaluation, because rows judged by fewer
  members don't compare.

### Scores come before explanations until a measurement says otherwise

[Some advise](https://arize.com/blog/evidence-based-prompting-strategies-for-llm-as-a-judge-explanations-and-chain-of-thought/)
asking for the explanation first, while [others](https://arxiv.org/abs/2503.03064)
found that reasoning first often hurts the scores.

- **So:** the order stays as it is, and the
  [benchmarks](benchmarks.md#scores-or-explanations-first) say how to measure it
  on human votes. Nobody has run that yet.

### Judging both orders is optional

It doubles the calls. On [200 MT-Bench pairs](benchmarks.md#agreement-with-people-mt-bench)
it raised agreement with people by 0.4 points, with an interval from -2.8 to 3.6.
What it does show is which verdicts depend on the order: about one in five did.

- **So:** it is off by default, and one switch turns it on. The dashboard says how
  many calls each button takes.

### No scores weighted by token probabilities

G-Eval's original method needs the probabilities of the score tokens. Groq, the
default provider, doesn't return them, so the feature would work only elsewhere.

## Building

### Streamlit stays, without a separate web frontend

- **Why:** what people need here is a workflow (find a run, read a row, correct a
  verdict, go on after an interruption), and Streamlit can do all of it.
  A second frontend would repeat every feature and need a host and a build of its
  own.
- **Price:** each click runs the page again, and the layout follows Streamlit's
  rules.
- **Reconsider** when many people need to work in it at once.

### No evaluation framework as a dependency

[DeepEval](https://github.com/confident-ai/deepeval),
[Ragas](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness/),
[Inspect](https://inspect.aisi.org.uk/scorers.html) and
[Prometheus](https://github.com/prometheus-eval/prometheus-eval) shaped features
here, such as rubric levels and the row view.

- **Why:** each brings its own model layer, and the guarantees of this project
  (validated replies, budgets, warnings that never change a score) sit in ours.
- **Price:** their other metrics have to be written here if they are wanted.

### No tracing platform

[Phoenix](https://github.com/Arize-ai/phoenix) and MLflow trace whole
applications well. This project logs one JSON line per evaluation instead, which
any log system can read.

### Jobs run in the server's process

- **Why:** the judge's rate limit is the bottleneck, not the queue. Celery or Redis
  would add a service to run and speed up nothing.
- **Price:** one server. With `JUDGE_API_JOBS_DIR`, its jobs survive a restart.
- **Reconsider** when several servers must share the work.

### No accounts

The project is built for one team or for a public demo that keeps nothing. API
keys keep strangers out, but they don't separate the people inside: see
[who can see what](../../SECURITY.md#who-can-see-what).

- **Reconsider** when teams that must not see each other's data share a server.

### No leaderboard of models

The bundled datasets are too small to rank models, and a number that looks
official gets quoted. The [benchmarks](benchmarks.md) report the judge's agreement
with people instead.
