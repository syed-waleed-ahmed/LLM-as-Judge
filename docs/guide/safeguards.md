# Reliability safeguards

An LLM judge can be anchored, misled or inconsistent. This page lists what the engine does
about it on every evaluation, and what each warning on a result means.

## Built into every evaluation

| Safeguard | What it does |
|---|---|
| Neutral prompt | The prompt shows the shape of the reply with placeholders, never with example scores or winners that could anchor the judge. |
| Fenced inputs | The task and the outputs sit between markers with a random token that changes with every request. The judge is told to treat them as data and to ignore instructions inside them. |
| Schema and validation | The judge is held to a JSON schema where its server supports one, and every reply is validated whether it did or not. |
| Exact criteria | A reply must contain every requested criterion exactly once, in any letter case. Missing, extra or duplicate criteria are rejected, never guessed. |
| Repair retries | A rejected reply goes back to the judge with the reason, up to `JUDGE_MAX_PARSE_RETRIES` times. |
| JSON recovery | A JSON object inside stray prose is found with a real JSON decoder, not by cutting strings. |
| Computed verdicts | Scores outside the scale are clamped and flagged. Each score is mapped to 0 to 1 on its own scale, weighted, and the winner is computed from the numbers, so a verdict never contradicts its scores. |
| Retries for failures | Rate limits, timeouts and server errors are retried with increasing waits. Permanent errors fail at once. |

## Judging both orders

Judges can favour the answer they read first. With `JUDGE_MITIGATE_POSITION_BIAS=true`, or
`--mitigate-bias` on the command line, each pair is judged in both orders at the same time
and the scores are averaged. The explanations come from the order that agrees with the
averaged verdict. When neither does, both are kept and labelled.

It takes twice the calls and is off by default. The
[decisions](../project/decisions.md#judging-both-orders-is-optional) explain why.

## Warnings

Warnings are reported beside the scores and never change them.

| Code | Meaning |
|---|---|
| `possible_prompt_injection` | An output contains text aimed at manipulating the judge. |
| `possible_verbosity_bias` | The winner is much longer than the other output (`JUDGE_VERBOSITY_RATIO`). |
| `self_preference_risk` | A candidate model is related to a model that judged it: the same developer or base model, such as `o3` and `gpt-4o`, or `qwq` and `qwen3`. |
| `position_inconsistent` | The verdict changed when the outputs were swapped. |
| `identical_outputs` | Both outputs are the same text, yet one won. The difference comes from the judge. |
| `panel_split` | The members of a panel gave different verdicts, or scores more than a quarter of the scale apart. |
| `provider_fallback` | The primary provider failed, and a configured fallback (`JUDGE_FALLBACK_PROVIDERS`) answered instead. |
| `score_out_of_range` | The judge scored outside the scale, and the score was clamped. |
| `input_truncated` | An input was longer than `JUDGE_MAX_INPUT_CHARS` and was cut. |
| `unsupported_claims` | Reference grading: the output claims things that the reference contradicts or doesn't support. |
| `criterion_needs_reference` | A criterion made for reference grading (`Correctness`, `Completeness`, `Factual Consistency`) was used by name without a reference. Its description compares with a reference answer. |
| `semantic_similarity_unavailable` | Reference grading: the embedding backend failed, so that metric is missing. |
| `ungrounded_claims` | RAG: the retrieved passages don't support some of the answer's claims. |
| `claim_without_evidence` | RAG: the judge called a claim supported without naming a passage. |
| `no_claims` | RAG: the judge found no factual claims in the answer to check. |
| `no_reference_statements` | RAG: the judge listed no statement of the reference, so context recall is missing. |
| `comparison_failed` | Ranking: a match failed and was left out. |
| `candidate_unranked` | Ranking: nothing could be judged for this candidate, so it has no rank. |

These signals are heuristics. A result without warnings isn't proof that the judge was
unbiased, and a warning isn't proof that it was fooled. To measure either one on your data,
see [Validating the judge](judge-validation.md).
