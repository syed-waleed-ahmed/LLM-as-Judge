# Datasets and experiments

`llm-judge batch` evaluates a whole dataset, `llm-judge benchmark` does the same with a
bundled sample, and experiments keep the runs so that you can compare them.

## Dataset format

Datasets can be CSV, JSON, JSONL or YAML. YAML needs the `yaml` extra, which `all`
includes. The kind is inferred from the columns:

| Kind | Required columns | Optional columns |
|---|---|---|
| `pairwise` | `task_description`, `output_a`, `output_b` | `id`, `model_a`, `model_b`, `human_winner` |
| `pointwise` | `task_description`, `output` | `id`, `model`, `human_score` |
| `reference` | `task_description`, `output`, `reference` | `id`, `model`, `human_score` |

```csv
id,task_description,output_a,output_b,model_a,model_b
1,Write a tagline,"Fast. Simple. Yours.","Our product is good.",system-alpha,system-beta
```

- Common names such as `prompt`, `question`, `response` and `ground_truth` are mapped
  automatically, and letter case doesn't matter.
- Without an `id` column, the number of the row is used.
- YAML is slow to read, so a YAML dataset holds at most 100,000 values, which is about 9,000
  rows of five columns. Save larger ones as CSV or JSONL.

Check a file before you judge it:

```bash
llm-judge datasets validate data.csv    # kind, duplicates, missing values, fingerprint
```

## Batch runs

```bash
llm-judge batch --input data.csv --output results.csv --criteria Helpfulness --workers 8
llm-judge batch --input data.csv --output results.csv --resume       # after a crash or Ctrl+C
llm-judge batch --input big.jsonl --output sample.csv --sample 200 --seed 1
llm-judge batch --input big.jsonl --output big.csv --max-calls 90    # stay within a daily quota
```

Each run ends with a summary: winners and win rates per model for pairs, and mean scores
per model, mean token F1 and rows with unsupported claims for grades.

What you can rely on in a long run:

- **Checkpoints.** Every finished row is written to `<output>.checkpoint.jsonl` at once. The
  file is deleted after a run without failures and kept otherwise.
- **Resume.** `--resume` skips the rows that succeeded and retries the others. It refuses a
  checkpoint whose rows have changed, so two versions of a dataset are never mixed, and one
  that another run is writing to.
- **Isolated failures.** A row that fails is recorded with its error and doesn't stop the
  run.
- **Spent quotas.** When `--max-calls` or the provider's daily quota is used up, the run
  stops, says why and keeps its checkpoint.
- **Limits.** At most twice as many requests as workers are in flight. Files over
  `JUDGE_MAX_DATASET_BYTES` or `JUDGE_MAX_DATASET_ROWS` are refused before they are judged.

With a `human_winner` or `human_score` column,
[`llm-judge validate`](judge-validation.md) also measures the judge against those labels.

## Sample benchmarks

Nine small, original, synthetic datasets come with the package: `general_qa`,
`code_generation`, `summarization`, `rag`, `instruction_following`, `safety`,
`math_reasoning`, `customer_support` and `data_extraction`.

```bash
llm-judge datasets samples                         # list them
llm-judge benchmark safety                         # run one with the configured judge
llm-judge --provider mock benchmark general_qa     # offline and reproducible
llm-judge benchmark my_dataset.jsonl --output rows.csv
```

They exist for demonstrations and smoke tests. Their "systems" are neutral labels, and five
or six rows say nothing about real models.

## Experiments

Add `--experiment NAME` to `batch`, `benchmark` or `validate` to record a run:

```bash
llm-judge batch --input qa_v1.jsonl --output v1.csv --experiment qa --run-name v1
llm-judge batch --input qa_v2.jsonl --output v2.csv --experiment qa --run-name v2
llm-judge experiments runs --experiment qa
```

Each run stores its results per row with what is needed to reproduce it: the fingerprint of
the dataset, the judge's provider and model, the prompt version, the criteria, the relevant
settings, and the versions of the library and of Python.

**Your texts stay out of it.** A run keeps hashes of the tasks, outputs and references, not
the texts. The judge's explanations may still quote them. Set `JUDGE_STORE_INPUTS=true`
before a run to keep the texts and read them next to the verdicts.

### Compare two runs

```bash
llm-judge experiments compare <v1-run-id> <v2-run-id> --fail-on-regression
```

```text
  mean: 0.574 -> 0.204 (change -0.370, 95% CI [-0.698, -0.043], t)
  verdict: REGRESSION
  rows regressed: 4; rows improved: 0
    worse  qa-1: 0.667 -> 0.000
```

Rows are paired by id. The report gives the mean paired difference with a 95% confidence
interval, the rows that moved most, and one of four verdicts: regression, improvement, no
significant change, or insufficient data with fewer than three pairs.

- The interval uses Student's t below 30 pairs, a seeded bootstrap up to 5,000 and a normal
  approximation above.
- With few rows, only a change in most of them counts as significant. A warning says when a
  smaller change was seen but can't be told from chance.
- Runs are flagged as not directly comparable when they differ in the judge, prompt version,
  criteria, instructions, temperature, tie margin, input limit or bias setting, or when a
  fallback judged some of the rows.
- The judge's own noise and biases are part of every difference.

`--fail-on-regression` exits with code 1 on a regression, which makes the command a gate for
CI.

### Share a report

```bash
llm-judge experiments report <v2-run-id> --baseline <v1-run-id> --output report.md
```

The Markdown report covers how the run was judged, its results and failures, the details
for reproducing it and, with `--baseline`, the comparison.

### Where runs are stored

| `JUDGE_DB_PATH` | Storage |
|---|---|
| `.llm_judge/experiments.db` (default) | A local SQLite file. It needs no server and no account |
| `postgresql://...` | PostgreSQL, such as a free [Supabase](https://supabase.com) project, to share runs between machines. It needs the `postgres` extra |

Tables are created on first use, and both hold the same data.
[Deployment](../project/deployment.md#persistent-runs-on-supabase-optional-free) explains
the connection string and how to keep the tables out of Supabase's public API.

**Upgrades.** A newer version of the library upgrades the database when it opens it, and
copies a SQLite file to `experiments.db.v1.bak` first. An older version refuses an upgraded
database, so update every machine that shares one.

**Unfinished dashboard runs.** The dashboard keeps the verdicts of a run that is unfinished
or not recorded in `checkpoints/` next to the database, so that nothing is judged twice. It
deletes the file when the complete run is recorded, or after 30 days.
