"""Temporary: what does the small model write when it never ends its reply?"""

import copy
import json
import sys
import time

import httpx

from llm_judge.config import Settings
from llm_judge.judge import Judge
from llm_judge.providers import JudgeReply, JudgeRequest, RequestProvider

BASE, MODEL = sys.argv[1], sys.argv[2]
CASES = {
    "apollo": (
        "When did Apollo 11 land on the Moon?",
        "Apollo 11 touched down on the Moon in July 1969.",
        "Apollo 11 landed on the Moon on 20 July 1969.",
    ),
    "dns": (
        "Explain what DNS does.",
        "DNS turns names into IP addresses. It was invented in 1999 and runs on port 80.",
        "DNS translates domain names into IP addresses, caches the answers and uses port 53.",
    ),
}


class Recorder(RequestProvider):
    name = "recorder"
    model = MODEL

    def complete_request(self, request: JudgeRequest) -> JudgeReply:
        self.request = request
        raise KeyboardInterrupt


def request_for(case: str) -> JudgeRequest:
    recorder = Recorder()
    try:
        Judge(recorder, Settings(_env_file=None, provider="mock")).evaluate_reference(*CASES[case])
    except KeyboardInterrupt:
        pass
    return recorder.request


def bounded(schema, items=None, chars=None):
    schema = copy.deepcopy(schema)

    def walk(node):
        if isinstance(node, dict):
            if items and node.get("type") == "array":
                node["maxItems"] = items
            if chars and node.get("type") == "string" and "enum" not in node:
                node["maxLength"] = chars
            for value in node.values():
                walk(value)

    walk(schema)
    return schema


VARIANTS = {
    "now": lambda s: (s, {}),
    "maxItems 20": lambda s: (bounded(s, items=20), {}),
    "maxItems 20, maxLength 1000": lambda s: (bounded(s, items=20, chars=1000), {}),
    "repeat_penalty 1.1": lambda s: (s, {"repeat_penalty": 1.1}),
}
cpu = next(line.split(":")[1].strip() for line in open("/proc/cpuinfo") if "model name" in line)
print(f"CPU {cpu}", flush=True)
for case, rounds in (("apollo", 2), ("dns", 1)):
    for i in range(rounds):
        request = request_for(case)
        for name, change in VARIANTS.items():
            schema, options = change(request.schema)
            start = time.perf_counter()
            r = httpx.post(
                f"{BASE}/api/chat",
                json={
                    "model": MODEL,
                    "messages": request.messages,
                    "stream": False,
                    "format": schema,
                    "options": {"temperature": 0.0, "num_predict": 700, **options},
                },
                timeout=600,
            )
            data = r.json()
            text = data.get("message", {}).get("content", r.text)
            print(
                f"RESULT | {cpu} | {case} {i + 1} | {name} | {r.status_code} | "
                f"{data.get('done_reason')} | {data.get('eval_count')} tokens | "
                f"{time.perf_counter() - start:.0f}s",
                flush=True,
            )
            if data.get("done_reason") != "stop" or name == "now":
                print("TEXT | " + json.dumps(text[:500]) + " ... " + json.dumps(text[-250:]))
