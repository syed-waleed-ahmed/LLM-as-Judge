# Evaluating outputs

One `Judge` handles every kind of evaluation. Each is available from Python, the
[command line](../project/api-reference.md#command-line), the [REST API](rest-api.md) and
the [dashboard](dashboard.md).

| You want to know | Use | Command |
|---|---|---|
| Which of two outputs is better? | `judge.evaluate` | `llm-judge evaluate` |
| How good is this output? | `judge.evaluate_pointwise` | `llm-judge grade` |
| Does it match the expected answer? | `judge.evaluate_reference` | `llm-judge grade --reference` |
| Which of several outputs is best? | `judge.rank` | `llm-judge rank` |
| Is this answer grounded in its sources? | `judge.evaluate_rag` | `llm-judge rag` |
| Did the agent do its job? | `judge.evaluate_agent` | `llm-judge agent` |

[RAG and agents](rag-agents-reliability.md) have their own page.

## Compare two outputs

```python
from llm_judge import Judge

judge = Judge()

result = judge.evaluate(
    task_description="Summarise the text in one sentence.",
    output_a="A concise, accurate one-line summary.",
    output_b="A rambling three-paragraph response.",
    criteria=["Helpfulness", "Conciseness"],
    candidate_a_model="gpt-4o",  # optional, recorded with the result
)
```

```bash
llm-judge evaluate --task-file task.txt \
  --output-a-file a.txt --output-b-file b.txt \
  --criteria "Helpfulness,Conciseness" --weights "Helpfulness=2" \
  --model-a gpt-4o --model-b llama-3.1-8b-instant \
  --mitigate-bias --json
```

- `--mitigate-bias`, or `JUDGE_MITIGATE_POSITION_BIAS=true`, judges the pair in both orders
  and averages the scores. It takes two calls and shows whether the verdict depends on the
  order.
- Naming the models behind the outputs lets the judge warn about self-preference.
- A difference up to `JUDGE_TIE_MARGIN` is a tie.

## Grade one output

```python
grade = judge.evaluate_pointwise("Explain DNS.", answer, ["Helpfulness", "Conciseness"])
print(grade.overall_score, grade.feedback)
```

With an expected answer, the judge checks the output against it. The criteria default to
Correctness and Completeness:

```python
check = judge.evaluate_reference("When did Apollo 11 land?", "In 1968.", reference="20 July 1969.")
print(check.unsupported_claims)  # claims that the reference doesn't support
print(check.missing_information)  # key points that the output leaves out
print(check.reference_metrics)  # exact match, token F1, optional semantic similarity
```

```bash
llm-judge grade --task "Explain DNS" --output-file answer.txt
llm-judge grade --task "When did Apollo 11 land?" \
  --output "In 1969." --reference "Apollo 11 landed on the Moon on 20 July 1969."
```

Exact match and token F1 compare words. For a comparison of meaning, name an embedding
backend with [`JUDGE_EMBEDDINGS_PROVIDER`](configuration.md#semantic-similarity).

Words are found at spaces. Chinese, Japanese and Thai are compared by single characters
instead. Other languages written without spaces, such as Lao, Khmer and Burmese, aren't split,
so their token F1 is too low.

## Rank several outputs

```python
ranking = judge.rank("Write a tagline", {"v1": "...", "v2": "...", "v3": "..."})
for row in ranking.leaderboard:
    print(row.rank, row.candidate, row.score, (row.wins, row.losses, row.ties))
```

```bash
llm-judge rank --task "Write a tagline" --candidates-file candidates.json
```

| Strategy | How it works | Judge calls for n candidates |
|---|---|---|
| `round_robin` (default) | Every pair meets head to head | n(n-1)/2, doubled when both orders are judged |
| `pointwise` | Each candidate is graded on its own | n |

`candidates.json` is either `{"id": "text", ...}` or a list of
`{"id": ..., "output": ..., "model": ...}` objects.

## Criteria

These criteria are built in. `llm-judge list-criteria` prints them with their descriptions.

| Used for | Criteria |
|---|---|
| Any output | Creativity, Brand Tone Adherence, Code Readability, Factual Accuracy, Helpfulness, Conciseness, Instruction Following, Safety |
| Grading against a reference | Correctness, Completeness, Factual Consistency |
| Agent runs | Task Completion, Tool Selection, Step Efficiency, Final Answer Quality |

Any other name works too. A description, a scale, a weight and the meaning of some scores
make a criterion of your own precise:

```python
from llm_judge import Criterion, resolve_criterion

coverage = Criterion(
    name="Coverage",
    description="Covers every key point.",
    scale_min=0,
    scale_max=5,
    weight=2,
    levels={0: "Misses all of them", 3: "Has the main ones", 5: "Has every one"},
)
judge.evaluate("...", "...", "...", [resolve_criterion("Helpfulness"), coverage])
```

On the command line, put them in a YAML or JSON file and pass `--criteria-file rubric.yaml`:

```yaml
- name: Correctness
  description: Is every claim in the answer true?
  scale_min: 1
  scale_max: 5
  weight: 2
  levels:
    1: The main claim is wrong
    3: The main claim is right, a detail is wrong
    5: Every claim is right
- name: Helpfulness
```

Everything but the name is optional. A few described scores are enough, because the judge
uses the others for outputs that fall in between. Criteria on different scales are mapped
to 0 to 1 before they are weighted and combined.

## Instructions for the judge

Instructions tell the judge how strictly to score and what to penalise. They are recorded
in `result.metadata["instructions"]` and with every experiment run.

```python
judge.evaluate(
    "...",
    "...",
    "...",
    "Accuracy",
    instructions="Penalise answers that state facts without a source.",
)
```

```bash
llm-judge evaluate --task-file task.txt \
  --output-a-file a.txt --output-b-file b.txt \
  --instructions "Penalise answers that state facts without a source."
```

They can't change the format of the reply. The mock judge ignores them.

## Async use

Every method has an async twin: `aevaluate`, `aevaluate_pointwise`, `aevaluate_reference`,
`arank`, `aevaluate_rag` and `aevaluate_agent`. Each runs in a worker thread, so it doesn't
block the event loop:

```python
import asyncio

results = await asyncio.gather(
    judge.aevaluate(task, a, b, "Helpfulness"),
    judge.aevaluate_pointwise(task, a, "Conciseness"),
)
```

## The result

Results are validated Pydantic models with a schema version. A pairwise result as JSON:

```json
{
  "schema_version": "1.4",
  "criteria": [
    {
      "criterion": "Helpfulness",
      "output_a_score": 8.0,
      "output_b_score": 3.0,
      "output_a_explanation": "Directly and accurately answers the task.",
      "output_b_explanation": "Vague and largely off-topic.",
      "winner": "A"
    }
  ],
  "overall_winner": "A",
  "overall_comment": "Output A is clearly more helpful.",
  "overall_score_a": 0.7778,
  "overall_score_b": 0.2222,
  "warnings": [],
  "metadata": {
    "model": "openai/gpt-oss-120b",
    "judge": { "provider": "groq", "model": "openai/gpt-oss-120b" },
    "candidates": { "A": { "model": "gpt-4o" }, "B": { "model": null } },
    "prompt_version": "2.1",
    "position_bias_mitigated": false,
    "latency_seconds": 0.93,
    "evaluation_id": "9f1c2ab3d4e5f607",
    "usage": {
      "calls": 1, "prompt_tokens": 612, "completion_tokens": 148, "calls_without_tokens": 0
    }
  }
}
```

[Reliability safeguards](safeguards.md#warnings) explains every warning code.

### Tokens and cost

`metadata.usage` counts every judge call behind the result, including repair retries and
both orders, with the tokens that the server reported. Runs and rankings add up their
parts.

For a cost as well, give your own prices per million tokens, such as
`JUDGE_PRICES=openai/gpt-oss-120b=0.15/0.60`. There is no built-in price list, because it
would go out of date. A cost appears only when every call has a price and a token count.

### Reusing results

Set `JUDGE_CACHE_SIZE`, for example to `256`, to reuse the results of identical
evaluations: the same inputs, criteria, instructions, judge and settings. The cache lives
in memory and works only at temperature 0. A reused result is marked
`metadata["cache_hit"]` and costs no provider quota. Consistency checks never use it.
