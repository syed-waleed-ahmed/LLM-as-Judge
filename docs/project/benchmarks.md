# Benchmarks

This page has three kinds of numbers that answer different questions:

| Section | Question | Data |
|---|---|---|
| [Agreement with people](#agreement-with-people-mt-bench) | How often does the default judge agree with human votes? | 200 public MT-Bench pairs |
| [Framework performance](#framework-performance) | What does the library itself cost? | A simulated provider, offline |
| [Sample benchmarks](#sample-benchmarks) | Does the pipeline work? | Small synthetic datasets, **not** evidence about real models |

Every number was measured, and each section says how to repeat it.

## Agreement with people (MT-Bench)

**On 200 pairs, the default judge agrees with human votes about as often as two people agree with
each other, and about as often as GPT-4 does.** The intervals reach 6 to 10 points to either side,
so the result doesn't rank the three.

### Results

200 pairs, 364 human votes, with 95% intervals:

| Judge | Agrees with a human vote | Agrees when neither side said tie |
|---|---|---|
| `openai/gpt-oss-120b` | 66.2% (59.9% to 72.0%) | 86.0% (80.0% to 90.5%) |
| GPT-4, published verdicts | 67.0% (60.8% to 72.8%) | 84.2% (77.9% to 88.9%) |
| Always the most common label | 37.4% | |
| Two people | 65.8% (56.2% to 74.3%) | |

"Two people" is how often two voters agree with each other on the 102 pairs that have several votes.
On those pairs the judge agrees with a voter 65.5% of the time, and GPT-4 69.0%. A judge can beat that
figure without being wiser than people: it only has to side with the majority.

### Method

The [MT-Bench human judgments](https://huggingface.co/datasets/lmsys/mt_bench_human_judgments)
([Zheng et al., 2023](https://arxiv.org/abs/2306.05685), CC-BY-4.0) hold expert votes on pairs of
answers from six models, and GPT-4's verdicts on the same pairs. A fixed random sample of the first
turns was judged from 2026-12-29 to 2027-01-01.

| Setting | Value |
|---|---|
| Judge | `openai/gpt-oss-120b` on Cloudflare Workers AI |
| Criterion | Helpfulness |
| Prompt version | 2.1 |
| Temperature, tie margin | 0, 0.06 |
| Orders | Both |

These are the defaults, except for the host, which is Groq by default, and for judging both orders.

### What else it showed

- **Order.** Swapping the answers changed the verdict on 39 of 200 pairs (19.5%, interval 14.6% to
  25.6%). On 20 of them A and B traded places, and on the other 19 one of the two orders gave a tie.
  The changes go both ways: the first answer won 50.7% of the time (45.6% to 55.8%). Judging both
  orders added 0.4 points of agreement (-2.8 to 3.6) for twice the calls, so the default judges once.
  Judge both when a single close verdict matters, because that shows whether it holds.
- **Length.** The judge picked the longer answer in 70.9% of the votes where both sides chose one, and
  people did in 68.7%. The difference, 2.2 points (-3.8 to 8.4), shows no length bias, but it can't
  rule out a small one.
- **Ties and split votes.** The judge called 42 ties, and people voted tie 97 times out of 364. Of its
  123 disagreements with a vote, 118 involve a tie or a pair on which the voters themselves disagreed.
- **Host.** Groq judged the first 30 of these pairs with the same settings on 2026-12-23. Each host
  agrees with 71.9% of their 57 votes, and both gave the same verdict on 27 of 30 pairs. The order
  changed 1 verdict on Groq and 5 on Cloudflare, which is too few to tell whether the hosts differ in
  that.

### For scale

These are fixed verdicts, scored on all 906 usable first-turn pairs with 1,680 votes:

| Rule | Agrees with a human vote | Agrees when neither side said tie |
|---|---|---|
| GPT-4, published verdicts | 66.6% (63.8% to 69.3%) | 85.9% (83.1% to 88.2%) |
| Always pick the longer answer | 53.2% (50.2% to 56.2%) | 68.7% (65.2% to 71.9%) |

The first row also checks the method: the paper reports 66% and 85% for the same comparison (Table 5,
first turn).

### Limits

- The questions and answers date from 2023 and are public, so the judge may have seen them in training.
- The GPT-4 verdicts may come from another setup. The paper describes showing GPT-4 a reference answer
  for math questions, and the dataset doesn't say which prompt produced each verdict. This judge saw no
  reference answers.
- Agreement on general chat answers doesn't carry over to your task. Measure that with
  [`llm-judge validate`](../guide/judge-validation.md) on your own labels.

### Repeat it

The verdicts are in the repository: [all 200 pairs](../../benchmarks/mtbench/gpt-oss-120b.csv), and
[the 30 pairs on Groq](../../benchmarks/mtbench/gpt-oss-120b-groq.csv). A test checks this page against
them. 200 pairs take 400 requests, and Groq's free plan allows 100 a day:

```bash
python scripts/mtbench_study.py prepare .llm_judge/mtbench
llm-judge validate --input .llm_judge/mtbench/labelled.jsonl --limit 200 \
  --output .llm_judge/mtbench/results.jsonl --report .llm_judge/mtbench/report.md --max-calls 90
# on later days, repeat the validate command with --resume
python scripts/mtbench_study.py publish .llm_judge/mtbench --verdicts verdicts.csv
```

For Cloudflare, set these first:

```bash
JUDGE_PROVIDER=openai_compatible
JUDGE_OPENAI_BASE_URL=https://api.cloudflare.com/client/v4/accounts/<account id>/ai/v1
JUDGE_OPENAI_API_KEY=...
JUDGE_OPENAI_MODEL=@cf/openai/gpt-oss-120b
JUDGE_OPENAI_MAX_TOKENS=4096    # the server's own limit cuts most replies off
```

### Scores or explanations first

The judge writes its scores before its explanations. Some work recommends the opposite, so that the
score can build on the reasoning, and [other work](https://arxiv.org/abs/2503.03064) finds that
reasoning first often makes scores worse. **This hasn't been measured here yet.** The script can do it on
the pairs above, with one call per pair and way:

```bash
python scripts/mtbench_study.py order .llm_judge/mtbench --pairs 50 --max-calls 100
```

50 pairs give an interval of about 5 to 8 points to either side and can show only a large effect. 200
pairs give 3 to 4 points. The default changes only if the interval excludes zero.

## Framework performance

Measured on 2026-12-29 with `scripts/perf_baseline.py` (version 2.7.0 at commit `fd0b0b7`, Python
3.12.16, Windows, 12 logical CPUs), offline, with a simulated provider.

**Overhead per pairwise judgment** with 3 criteria: building the prompt, parsing, validation, scoring and
diagnostics. The provider answers at once. The middle of ten runs of 500 judgments each, and their range:

| Median | 95th percentile |
|---|---|
| 0.36 ms (0.31 to 0.58) | 0.68 ms (0.58 to 1.13) |

A live judge takes about a second or longer, so almost all of the time is the model's.

**Dataset throughput** with 200 rows and a simulated latency of 50 ms, the middle of three runs:

| Workers | Rows per second | Speed-up |
|---|---|---|
| 1 | 19.4 | 1.0x |
| 4 | 77.3 | 4.0x |
| 8 | 153.9 | 7.9x |
| 16 | 293.8 | 15.1x |

One worker can reach 20 rows per second at most. Throughput grows almost linearly with the workers until
the provider's rate limit is reached.

**Judging both orders** at a latency of 50 ms:

| Execution | Time per judgment |
|---|---|
| One after the other | 103 ms |
| At the same time (default) | 53 ms |

## Sample benchmarks

The bundled datasets have five or six rows each, and their "systems" are neutral labels. They test the
pipeline and say nothing about real models.

`llm-judge benchmark instruction_following` was run on 2026-11-10. In this sample, the outputs of
`system-alpha` follow the format that the task asks for, and those of `system-beta` don't:

| Judge | `system-alpha`, mean score | `system-beta`, mean score |
|---|---|---|
| Groq `openai/gpt-oss-120b` | 1.000 | 0.074 |
| Mock heuristic, not an LLM | 0.185 | 0.370 |

The live judge separates the two clearly. The mock judge gets them backwards, because comparing words
can't check a format. That is why its results are always labelled.

```bash
llm-judge datasets samples                       # list the bundled datasets
llm-judge benchmark instruction_following        # with the configured judge
llm-judge --provider mock benchmark safety       # offline and reproducible
llm-judge benchmark safety --experiment bench    # record the run for comparisons
```
