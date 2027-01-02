# RAG and agents

Retrieval-augmented answers and agent runs need more than one overall score. For RAG, the
judge labels claims and passages, and the metrics are computed from those labels. For
agents, fixed checks and a judged grade are reported side by side.

## RAG evaluation

```python
result = judge.evaluate_rag(
    "What is the range of the Aurora 3?",
    contexts=["The Aurora 3 has a range of up to 80 km.", "Showroom hours: 10-18."],
    answer="Up to 80 km, and it comes with a free helmet.",
    reference="Up to 80 km.",  # optional, enables context recall
)
```

```bash
llm-judge rag --question "What is the range of the Aurora 3?" \
  --context "The Aurora 3 has a range of up to 80 km." \
  --context "Showroom hours: 10-18." \
  --answer "Up to 80 km, and it comes with a free helmet."
```

| Field | Meaning | In this example |
|---|---|---|
| `faithfulness` | Share of the answer's claims that the passages support | 0.5 |
| `unsupported_claims` | Claims without support, which may be hallucinations | "It comes with a free helmet." |
| `answer_relevance` | How directly the answer addresses the question | |
| `context_precision` | Average precision of the relevant passages, in rank order | |
| `context_recall` | Share of the reference that the passages cover (needs `reference`) | |

Every number can be traced to specific claims and passages. Retrieved passages are treated
as untrusted data: they are fenced in the prompt and scanned for prompt injection.

A claim that the judge calls supported without naming a passage raises
`claim_without_evidence`. The [list of warnings](safeguards.md#warnings) has the others.

## Agent evaluation

`judge.evaluate_agent(trace)` takes a trace that doesn't depend on any framework. It holds
the task, the available tools, the ordered steps (`thought`, `tool_call`, `tool_result`,
`message`) and the final answer.

```json
{
  "task": "What is the weather in Turin?",
  "tools": [{"name": "get_weather", "required_args": ["city"]}],
  "steps": [
    {"type": "thought", "content": "I need the current weather."},
    {"type": "tool_call", "tool": "get_weather", "arguments": {"city": "Turin"}},
    {"type": "tool_result", "tool": "get_weather", "content": "18 degrees, sunny"}
  ],
  "final_answer": "It is 18 degrees and sunny in Turin.",
  "expected_tools": ["get_weather"],
  "max_steps": 5
}
```

```bash
llm-judge agent --trace-file trace.json
```

The result has two separate parts:

- **Deterministic checks.** They need no judge, and find unknown tools, missing required
  arguments, malformed calls, failed tool results, repeated identical calls, too many
  steps, expected tools that were never used, and a missing final answer.
- **A judged grade** for Task Completion, Tool Selection and Step Efficiency. You can
  choose other criteria and add a reference answer.

## Measuring the judge itself

[Validating the judge](judge-validation.md) covers agreement with human labels, repeated
judgments, agreement between judges and the stress test.
