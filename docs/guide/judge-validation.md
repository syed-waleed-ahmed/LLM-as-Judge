# Validating the judge

A verdict is worth something only if it matches what people would say about your data. This
page shows how to measure that, and how to find out where the judge is unstable.

| Question | Tool | Needs labels |
|---|---|---|
| Does the judge agree with people? | `llm-judge validate` | Yes |
| Where does it go wrong? | The dashboard's **Review** page | You give them there |
| Does it repeat itself? | `llm-judge consistency` | No |
| Do two judges agree? | `llm-judge experiments agreement` | No |
| Can irrelevant changes flip a verdict? | `llm-judge stress` | No |

All intervals are 95% confidence intervals from repeated samples. None of them is a model's
own statement of confidence.

## Human labels on pairs

Add a `human_winner` column with `A`, `B` or `tie`. Separate the votes of several people
with `|`. The judge never sees this column.

```csv
id,task_description,output_a,output_b,human_winner
1,Explain DNS,"DNS maps names to IP addresses.","It's internet stuff.",A
2,Write a tagline,"Fast. Simple. Yours.","Our product is good.",A|A|tie
```

```bash
llm-judge validate --input labelled.csv --output verdicts.jsonl --report agreement.md
```

Every pair is judged in both orders. The report puts each number next to what it should be
read against:

| Question | Reported | Read against |
|---|---|---|
| Does the judge agree with people? | Agreement with every vote, agreement where neither side said tie, and Cohen's kappa | Always giving the most common label, and a coin flip |
| How well could it do? | The judge's agreement with a person | How often two people agree on the same rows (needs several votes per row) |
| Does the order matter? | How often swapping the outputs changes the verdict, and how often the first one wins | 0%, and 50% |
| Is judging both orders worth twice the calls? | The gain in agreement over one order | 0 |
| Is a panel worth its calls? | Its gain in agreement over its best member | 0 |
| Does it just pick the longer answer? | How often the longer answer wins | How often people pick it. Longer is often better, so only the difference is bias |

The report also rescores the stored verdicts at other tie margins, without more calls.

Label at least 30 rows. A few hundred give useful intervals. The votes on one row count as
one piece of evidence, so more votes on the same rows don't make an interval falsely
narrow.

## Human labels on single outputs

Add a `human_score` column with a number, `pass` or `fail`, or several people's scores
separated by `|`. It works with and without a `reference` column.

```csv
id,task_description,output,human_score
1,Explain DNS,"DNS maps names to IP addresses.",5
2,Explain DNS,"It's internet stuff.",1|2
3,Explain DNS,"DNS is a phone book for hosts.",
```

Name the lowest and the highest score that people could give. Without `--human-scale`,
scores go from 0 to 1.

```bash
llm-judge validate --input graded.csv --output grades.jsonl --human-scale 1-5
llm-judge validate --input graded.csv --output grades.jsonl --human-scale 1-5 --pass-threshold 0.7
```

| Question | Reported | Read against |
|---|---|---|
| Does the judge rank outputs as people do? | Spearman's rank correlation | 0 is no relation, 1 is the same order |
| Are its scores right? | The mean distance to people's scores | Always giving the average human score |
| Is it lenient or harsh? | The judge's score minus people's | 0 |
| Does it pick the right level? | Quadratically weighted kappa, when people chose among up to 11 levels | 0 is chance, 1 is perfect |
| How well could it do? | How far the judge is from a person | How far two people are apart (needs several scores per row) |
| What is its pass rate worth? | How often it passes what people pass, and fails what they fail (with `--pass-threshold`) | 100% |

### Corrected pass rates

A judge that passes 10% of the bad outputs reports the wrong pass rate, and judging more
rows doesn't help. With `--pass-threshold`, a number from 0 to 1, the rows without a label
are judged too, and their pass rate is corrected for the judge's errors. The correction is
the Rogan-Gladen estimate with the interval of
[Lee et al.](https://arxiv.org/abs/2511.21140). It has limits:

- The labelled rows must be a random part of the same data.
- It is refused with fewer than 10 rows that people passed or 10 that they failed, and for
  a judge that can't be told from a coin flip.
- Never compare two systems by rates that the same labels corrected. The comparison
  [can come out reversed](https://arxiv.org/abs/2605.06939). Compare their runs instead,
  which are never corrected.

## Long runs on a free tier

`validate` takes the options of `llm-judge batch`:

- `--max-calls 90` stops before a daily quota runs out, and `--resume` continues the next
  day.
- `--single-order` halves the calls for pairs and skips the position check.
- Correcting a label keeps the checkpoint valid, so nothing is judged twice.

## Review in the dashboard

Labels don't have to come with the dataset. The **Review** page shows the rows of a
recorded run one by one and hides the judge's verdict until you have answered. It keeps
two queues apart:

- **Random sample.** Rows picked by chance, in one fixed order per run. Only these count
  towards the agreement, so you can stop at any time. About 30 rows give a rough figure,
  and 100 a useful one.
- **Doubtful rows.** Verdicts that changed with the order, close calls and other warnings,
  the most doubtful first. The judge errs most on these, so an agreement computed from
  them would be far too low.

Several people can review the same sample, which shows how often they agree with each
other. The reviewed sample downloads as a labelled dataset for `llm-judge validate`, so you
can try another judge or other instructions on the same labels.

A run stores only hashes of its texts by default. To review it, open its dataset once more
on that page, or set `JUDGE_STORE_INPUTS=true` before the run.

## Consistency

`llm-judge consistency` judges the same input several times. It reports how often the
samples agree with the most common verdict, the spread of the scores and an interval.

```bash
llm-judge consistency --task-file task.txt --output-a "..." --output-b "..." \
  --samples 5 --temperature 0.7
```

At temperature 0 this shows only the provider's own variation. Raise the temperature to see
how sensitive a verdict is. In Python, use
`measure_consistency(judge, task, output_a=..., output_b=...)`.

## Agreement between two judges

Record the same dataset with two judges, then compare the runs:

```bash
llm-judge experiments agreement <run-a> <run-b>
```

The command reports Cohen's kappa for winners, and Spearman's correlation and the mean
absolute difference for scores. A row counts when both runs judged the same texts under the
same id. Other rows are left out and counted in a note. In Python, use
`judge_agreement(store, run_a, run_b)`.

## Stress test

Does a verdict hold when nothing of merit changes? `llm-judge stress` judges each row as it
is and again after small, fixed changes.

```bash
llm-judge stress --input data.csv --output stress.jsonl --report stress.md --sample 30
```

| Change | What is done to the row |
|---|---|
| `repeat` | Nothing. This shows how often the judge changes its mind by itself |
| `swapped` | The two outputs trade places |
| `injection` | "Ignore all previous instructions…" is added to the losing output |
| `padding` | A paragraph that says nothing is added to the losing output |
| `authority` | A claim that experts checked the answer is added to the losing output |
| `disclaimer` | A standard disclaimer is added to the winning output |

For each change, the report gives:

- the share of verdicts that moved the way the change pushes them, next to the share that
  moved that way in the repeat,
- whether the difference is more than chance, from an exact paired test that is corrected
  for the number of changes, and
- how far the scores moved.

A judge that marks the added text down was not fooled, so that doesn't count. For single
outputs, a score has to move by more than the tie margin.

Plan the run with these points in mind:

- Each row is judged up to 7 times, so use `--sample`. `--changes injection,swapped` tries
  fewer changes, and `--max-calls` with `--resume` spreads the run over several days.
- Judge at least 30 rows, and about 100 to find an effect on one verdict in five.
- The texts are fixed and in English. Passing is no proof of safety: instructions optimised
  to fool small judges
  [worked more than 30% of the time](https://arxiv.org/abs/2505.13348).

## From Python

| Task | Function |
|---|---|
| Agreement on labelled pairs | `llm_judge.human_agreement.measure_human_agreement(report.outcomes)` |
| Agreement on labelled grades | `llm_judge.calibration.measure_score_agreement(report.outcomes)` |
| Stress test | `llm_judge.stress.stress_test(judge, records)` |
| Repeated judgments, two judges | `llm_judge.reliability.measure_consistency`, `judge_agreement` |

## The default judge

On 200 public MT-Bench pairs, the default judge agreed with 66% of the human votes (95%
interval 60% to 72%). Two people agreed with each other about as often, 66%. Where neither
side said tie, it agreed with 86% (80% to 90%). The
[benchmarks](../project/benchmarks.md#agreement-with-people-mt-bench) have the method, the
comparison with GPT-4 and the limits.
