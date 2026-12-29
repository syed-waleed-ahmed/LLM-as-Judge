# Benchmarks

Three kinds of numbers live here, and they shouldn't be confused:

1. **Agreement with people**: how often the default judge's verdict matches
   human votes on public data.
2. **Framework performance**: what the library itself costs, measured offline.
3. **Sample-benchmark runs**: judgments on the small bundled synthetic
   datasets. They show the pipeline working. They are **not** evidence about
   real models: the datasets have 5-6 rows, and their "systems" are neutral
   labels.

Every number below was measured, and each table states how to reproduce it.

## Agreement with people (MT-Bench)

**This is a pilot on 30 pairs.** It shows that the judge does better than a coin
flip when neither side calls a tie. The intervals are too wide to rank it
against GPT-4 or against people.

The [MT-Bench human judgments](https://huggingface.co/datasets/lmsys/mt_bench_human_judgments)
([Zheng et al., 2023](https://arxiv.org/abs/2306.05685), CC-BY-4.0) hold expert
votes on pairs of answers from six models, and GPT-4's verdicts on the same
pairs. A fixed random sample of the first turns was judged on 2026-12-23 with
Groq `openai/gpt-oss-120b`, the Helpfulness criterion, prompt 2.1, temperature 0
and tie margin 0.06. Those are the defaults, except that each pair was judged in
both orders.

30 pairs, 57 human votes, with 95% intervals:

| Judge | Agrees with a human vote | Agrees when neither side said tie |
|---|---|---|
| `openai/gpt-oss-120b` | 71.9% (54.3% to 84.7%) | 81.6% (63.5% to 91.9%) |
| GPT-4, published verdicts | 61.4% (43.8% to 76.5%) | 78.6% (59.0% to 90.3%) |
| Always the most common label | 49.1% | |
| Two people | 65.6% (40.7% to 84.1%) | |

"Two people" is how often two voters agree with each other on the 15 pairs that
have several votes. On those same pairs the judge agrees with a voter 72.9% of
the time. A judge can beat that figure without being wiser than people: it only
has to side with the majority.

What else the run showed:

- **Order.** Swapping the answers changed the verdict on 1 of 30 pairs (3.3%,
  interval 0.6% to 17.0%), and the first answer won 51.7% of the time.
  Judging both orders added 1.8 points of agreement (0.0 to 6.4) for twice the
  calls. That is too little evidence to change the default, which judges once.
- **Length.** The judge picked the longer answer in 65.3% of the votes where
  both sides chose one, and people did in 63.3%. The difference, 2.0 points
  (-15.6 to 18.4), shows no length bias, but it can't rule out a moderate one.
- **Ties and split votes.** The judge called 1 tie, while people voted tie 8
  times out of 57. Of its 16 disagreements with a vote, 15 involve a tie or a
  pair on which the voters themselves disagreed.

For scale, these are fixed verdicts scored on all 906 usable first-turn pairs
(1,680 votes):

| Rule | Agrees with a human vote | Agrees when neither side said tie |
|---|---|---|
| GPT-4, published verdicts | 66.6% (63.8% to 69.3%) | 85.9% (83.1% to 88.2%) |
| Always pick the longer answer | 53.2% (50.2% to 56.2%) | 68.7% (65.2% to 71.9%) |

The GPT-4 row is also a check on the method: the paper reports 66% and 85% for
the same comparison (Table 5, first turn).

Limits:

- The questions and answers date from 2023 and are public, so the judge model
  may have seen them in training.
- The GPT-4 verdicts may come from a different setup. The paper describes
  showing GPT-4 a reference answer when it grades math questions, and the
  dataset doesn't say which prompt produced each verdict. This judge saw no
  reference answers.
- Agreement on general chat answers doesn't carry over to your task. Measure
  that with `llm-judge validate` on your own labels.

The verdicts behind the first table are in
[benchmarks/mtbench/gpt-oss-120b.csv](../../benchmarks/mtbench/gpt-oss-120b.csv), and a
test checks the table against them. To reproduce or extend the run (Groq's free
plan allows 100 requests a day, enough for 50 pairs):

```bash
python scripts/mtbench_study.py prepare .llm_judge/mtbench
llm-judge validate --input .llm_judge/mtbench/labelled.jsonl \
  --output .llm_judge/mtbench/results.jsonl --report .llm_judge/mtbench/report.md --max-calls 90
# on later days, repeat the validate command with --resume
python scripts/mtbench_study.py publish .llm_judge/mtbench --verdicts verdicts.csv
```

### Scores or explanations first

The judge writes its scores before its explanations. Some work recommends the
opposite, so that the score can build on the reasoning, and
[other work](https://arxiv.org/abs/2503.03064) finds that reasoning first often
makes scores worse. The script can measure it on the pairs above, with one call
per pair and way:

```bash
python scripts/mtbench_study.py order .llm_judge/mtbench --pairs 50 --max-calls 100
```

**This hasn't been run yet.** 50 pairs use up a day of Groq's free plan and give
an interval of about 5 to 8 points to either side, so they can only show a large
effect. With 200 pairs it is 3 to 4 points. The default changes only if the
interval excludes zero.

## Framework performance

Measured on 2026-12-29 with `scripts/perf_baseline.py` (llm-judge 2.7.0 plus the
unreleased changes, Python 3.12.16, Windows, 12 logical CPUs), offline, with a
simulated provider.

**Library overhead per pairwise judgment** (3 criteria). This is prompt
building, parsing, validation, scoring and diagnostics, with a provider that
answers instantly. Ten runs of 500 judgments each, the middle one and the range:

| | median | p95 |
|---|---|---|
| 2.7.0 | 0.36 ms (0.31 to 0.58) | 0.68 ms (0.58 to 1.13) |
| 2.5.2 | 0.24 ms (0.20 to 0.42) | 0.46 ms (0.37 to 0.97) |

The two versions took turns on the same machine. What 2.7.0 adds, such as reply
schemas, token counts and totals, costs about 0.1 ms per judgment. A live judge
takes about a second or longer.

**Dataset throughput** (200 rows, simulated 50 ms provider latency, the middle
one of three runs):

| workers | rows/s | speed-up |
|---|---|---|
| 1 | 19.4 | 1.0x |
| 4 | 77.3 | 4.0x |
| 8 | 153.9 | 7.9x |
| 16 | 293.8 | 15.1x |

Throughput scales almost linearly with workers until the provider's rate limit
becomes the bottleneck. The theoretical single-worker rate is 20 rows/s.

**Position-bias mitigation** (two orderings per judgment, 50 ms latency):

| execution | time per judgment |
|---|---|
| sequential | 103 ms |
| parallel (default) | 53 ms |

## Sample-benchmark runs

### Instruction following: live judge vs. mock heuristic

`llm-judge benchmark instruction_following` was run on 2026-11-10. In the
sample, `system-alpha`'s outputs follow the task's explicit format
constraints, and `system-beta`'s break them.

| judge | system-alpha (mean score, 0-1) | system-beta (mean score, 0-1) |
|---|---|---|
| Groq `openai/gpt-oss-120b` (live) | 1.000 | 0.074 |
| Mock heuristic (offline, not an LLM) | 0.185 | 0.370 |

The live judge separates constraint-following from constraint-breaking
outputs cleanly. The mock heuristic gets them backwards, because word-overlap
features can't check format constraints. That's exactly why mock results are
labelled as not coming from an LLM. Six rows is far too few for any
statistical claim. Treat this as a smoke test of the pipeline.

### Reproducing

```bash
llm-judge datasets samples                         # list the bundled datasets
llm-judge benchmark instruction_following          # configured live judge
llm-judge --provider mock benchmark safety         # offline, fully deterministic
llm-judge benchmark safety --experiment bench      # record the run for comparisons
```
