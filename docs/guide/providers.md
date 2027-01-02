# Providers

A provider is the backend that runs the judge. Select one with `JUDGE_PROVIDER` or the
`--provider` option. None of them requires a paid service.

| Provider | API key | Runs | Notes |
|---|---|---|---|
| `groq` (default) | Yes, [free](https://console.groq.com/keys) | In the cloud | Limited per model on the free plan. The default judge is `openai/gpt-oss-120b`. |
| `ollama` | No | On your machine | Local models through [Ollama](https://ollama.com). CI judges with `qwen2.5:1.5b` every week. |
| `openai_compatible` | Optional | Either | Any server with `/chat/completions`, such as LM Studio, vLLM, llama.cpp or a hosted service. |
| `panel` | As its members | As its members | Several of the judges above together. |
| `mock` | No | Offline | A deterministic heuristic, **not an LLM**, for demos, tests and trying the tool without a key. |

```bash
llm-judge providers                   # what is available and configured
llm-judge --provider ollama health    # is it reachable? (no inference)
```

Every result names the provider and model that produced it in `metadata.judge`. The library
never switches to another one silently.

## Groq

```bash
GROQ_API_KEY=gsk_...
GROQ_MODEL=openai/gpt-oss-120b    # the default
```

Retries follow the waiting times that Groq sends. When the daily limit of a model is used up,
a dataset run stops and can be resumed.

## Ollama

```bash
ollama pull llama3.2
llm-judge --provider ollama evaluate --task "..." --output-a "..." --output-b "..."
```

Set the model with `JUDGE_OLLAMA_MODEL`. Ollama's context window is 4,096 tokens on machines
with less than 24 GiB of video memory. If the texts don't fit, the evaluation fails and says
so. Raise `JUDGE_OLLAMA_NUM_CTX` for long inputs.

Small local models are weaker judges than large hosted ones. Expect noisier scores and more
repair retries.

## OpenAI-compatible servers

```bash
JUDGE_PROVIDER=openai_compatible
JUDGE_OPENAI_BASE_URL=http://localhost:1234/v1
JUDGE_OPENAI_MODEL=local-model
JUDGE_OPENAI_API_KEY=...    # only if the server needs one
```

Two hosted services have been tested with live calls:

| Service | Base URL | Also set |
|---|---|---|
| Groq | `https://api.groq.com/openai/v1` | |
| Cloudflare Workers AI | `https://api.cloudflare.com/client/v4/accounts/<account id>/ai/v1` | `JUDGE_OPENAI_MAX_TOKENS=4096`. Its own limit of 256 tokens cuts most verdicts off |

Set `JUDGE_OPENAI_JSON_MODE=false` for a server that rejects `response_format`.

## Mock

```bash
llm-judge --provider mock benchmark general_qa
```

The mock judge compares features of the text. It always gives the same result, ignores
instructions, and says in every explanation that it isn't an LLM.

## Choose a provider in Python

```python
from llm_judge import Judge
from llm_judge.providers import OllamaProvider, OpenAICompatibleProvider

judge = Judge(provider=OllamaProvider("qwen2.5:7b"))
judge = Judge(provider=OpenAICompatibleProvider("http://localhost:1234/v1", "local-model"))
```

## Fallback

`JUDGE_FALLBACK_PROVIDERS`, for example `ollama`, names providers to try in order when a call
to the primary one fails. It is off by default and always visible:

- The result carries a `provider_fallback` warning.
- `metadata.fallback` names the provider that failed, the one that answered, and the error.
- `metadata.judge` keeps naming the configured judge.

A used-up call budget never triggers a fallback, and neither does a reply that fails
validation, which the repair retry handles. The mock judge can't be a fallback, because its
scores aren't judgments of an LLM.

## Panel

A panel lets several judges score everything together:

```bash
JUDGE_PANEL=groq:openai/gpt-oss-120b,ollama:qwen3:8b
llm-judge --provider panel validate --input labelled.csv --output verdicts.jsonl
```

- The scores are averaged. `metadata.panel` keeps what each member gave, with its tokens, and
  `panel_split` marks results on which the members disagree.
- Every member judges every row, in both orders if that is on. Three members take three times
  the calls.
- If one member fails, the evaluation fails, because an average over fewer judges doesn't
  compare with the other rows. A panel has no fallback.
- RAG verdicts are given per claim and can't be averaged. Only the first member judges them,
  and the result names it.

**A panel isn't better by default.** Language models repeat each other's mistakes. In one
study, nine strong judges gave about as much information as
[two independent votes](https://arxiv.org/abs/2605.29800), and a panel can
[do worse than its best member](https://arxiv.org/abs/2612.11523). Use models of different
families, and run [`llm-judge validate`](judge-validation.md) on your own labels first. It
reports the panel next to each of its members.

## Choosing a judge

Prefer a judge from a different model family than the outputs it scores. When they are related,
results carry a `self_preference_risk` warning.

## Add a provider

A backend needs a `model` and one method, `complete_json(messages) -> str`. One that can report
its tokens derives from `RequestProvider` instead. Register it with `register_provider`, or from
a separate package through the `llm_judge.providers` entry-point group. The
[architecture page](../project/architecture.md#extending) has more.
