# Dashboard

The Streamlit dashboard offers the whole engine without code. Try the
[live demo](https://llm-as-judge.streamlit.app/), or run it from a clone of the repository:

```bash
pip install -e ".[all]"
streamlit run app.py
```

![Playground: a pairwise verdict](../assets/screenshots/playground.png)

## Pages

**Home and Evaluate**

| Page | What it does |
|---|---|
| Overview | Recent runs, rows that failed or still need a review, whether each experiment got better or worse since its last run, and the calls and tokens of the last 30 days. Without runs, it shows where to begin. |
| Playground | Compare two outputs, grade one, check one against a reference, or rank candidates. Describe your own criteria, name the models behind the outputs, and save a result to the history. |
| Datasets | Upload a CSV, JSON, JSONL or YAML file or pick a sample, then validate, evaluate, chart, download and record it. With a `human_winner` or `human_score` column, it shows how well the judge agrees with people. |
| Benchmarks | Run a bundled sample and see the statistics per system. |
| RAG evaluation | Faithfulness, answer relevance, context precision and recall, with a verdict for every claim. |
| Agent evaluation | Paste or upload a trace to get deterministic checks and a judged grade. |

**Analyze**

| Page | What it does |
|---|---|
| Experiments | Search and filter recorded runs. Open one to read the verdict, the reasoning and the flags of every row, or export and delete runs. |
| Compare runs | Two recorded runs of the same kind: the verdict, its confidence interval, changed rows with both judgments side by side, and a Markdown report. |
| Review | Answer the judge's question yourself before you see its verdict. A random sample measures how often it agrees with people, and the doubtful rows show its mistakes. |
| Analytics | Scores, criteria, warnings, agreement with labels, time, calls, tokens, cost and causes of failure across recorded runs. |
| Reliability | How consistent repeated judgments are, and where two judges differ. |

**App**

| Page | What it does |
|---|---|
| Judge profiles | Name a setup (judge, model, temperature, both orders, tie margin, criteria, instructions) and pick it on any evaluation page. A profile never contains an API key. |
| Settings | Temperature and tie margin for your session, the state of each provider, the limits in effect, storage, cache and privacy. |
| About | How results stay honest, what happens to your data, and how to run the project yourself. |

## The judge on each page

Every evaluation page names its judge at the top. Open it to switch between the live judge
and the mock judge, to pick a profile, or to judge pairs in both orders. The live judge needs
a configured key. The mock judge always works, and its results are labelled as not coming
from an LLM.

The button next to each form says how many judge calls it takes.

## Dataset runs

A run goes on while you use other pages. You can cancel it and continue later with the rows
that are left. [Datasets and experiments](datasets-experiments.md#where-runs-are-stored)
says where runs and unfinished verdicts are kept.

## Reading the charts

- **Two equal colours.** Output A and Output B have colours of equal weight, so neither looks
  favoured. Oxblood belongs to the judge: the main action and every verdict.
- **The ruling line.** Every verdict is drawn on a line with a band in the middle. Inside the
  band there is no verdict. It is the tie margin for a pair, and the minimum effect for a
  comparison of runs.
- **Light and dark.** Both themes have their own version of a colour palette that was checked
  for colour blindness. The fonts, Public Sans and Zilla Slab under the SIL Open Font License, are
  served by the app itself.

## Sharing it

The dashboard has no sign-in. Whoever can open it can read, review and delete the recorded
runs, so put it behind your own login before you share it.

For a public demo, set `JUDGE_DEMO_MODE=true`. It limits live calls and input sizes, and
keeps each visitor's data in their own session. [Deployment](../project/deployment.md) covers
free hosting on Streamlit Community Cloud.
