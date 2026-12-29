"""Temporary: the schema without and with limits on lists, through the real judge."""

import sys
import time

from llm_judge.config import Settings
from llm_judge.exceptions import LLMJudgeError
from llm_judge.judge import Judge
from llm_judge.providers import OllamaProvider
from llm_judge.providers.base import _without_list_limits

BASE, MODEL = sys.argv[1], sys.argv[2]


class Ollama(OllamaProvider):
    limits = True

    def _send(self, request):
        if not self.limits:
            object.__setattr__(request, "schema", _without_list_limits(request.schema))
        reply = super()._send(request)
        self.tokens = reply.completion_tokens
        return reply


settings = Settings(_env_file=None, provider="ollama", max_parse_retries=0, max_retries=0)
provider = Ollama(MODEL, base_url=BASE, timeout=600)
provider._options["num_predict"] = 900
judge = Judge(provider, settings)
BOTH = ["Helpfulness", "Conciseness"]
DNS = "DNS turns names into IP addresses. It was invented in 1999 and runs on port 80."
CASES = {
    "reference apollo": lambda: judge.evaluate_reference(
        "When did Apollo 11 land on the Moon?",
        "Apollo 11 touched down on the Moon in July 1969.",
        "Apollo 11 landed on the Moon on 20 July 1969.",
    ),
    "reference dns": lambda: judge.evaluate_reference(
        "Explain what DNS does.",
        DNS,
        "DNS translates domain names into IP addresses, caches the answers and uses port 53.",
    ),
    "pairwise": lambda: judge.evaluate("Explain what DNS does.", DNS, "It is a phone book.", BOTH),
    "pointwise": lambda: judge.evaluate_pointwise("Explain what DNS does.", DNS, BOTH),
    "rag": lambda: judge.evaluate_rag(
        "What is the range of the Aurora 3?",
        ["The Aurora 3 has a range of up to 80 km.", "Showroom hours: 10-18.", "Charging: 5 h."],
        "Up to 80 km, it charges in 5 hours, and it comes with a free helmet.",
        reference="Up to 80 km; a full charge takes about 5 hours.",
    ),
}
for i in range(3):
    for case, run in CASES.items():
        for limits in (False, True):
            provider.limits, provider.tokens = limits, None
            start = time.perf_counter()
            try:
                run()
                outcome = "ok"
            except LLMJudgeError as exc:
                outcome = f"{type(exc).__name__}: {str(exc)[:110]}"
            name = "limits" if limits else "before"
            print(f"RESULT | {name} | {case} | {outcome} | {time.perf_counter() - start:.0f}s", flush=True)
