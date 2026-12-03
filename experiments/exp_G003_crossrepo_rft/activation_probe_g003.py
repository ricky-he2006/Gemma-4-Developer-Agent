"""Raw-logit activation probe for exp_G003_crossrepo_rft (port 8010)."""
from pathlib import Path
import json
import time
import urllib.request
import sys

O = Path.cwd() / "experiments/exp_G003_crossrepo_rft"
base = "gemma-4-e4b-it-qat-w4a16-ct"
adapter = sys.argv[1] if len(sys.argv) > 1 else "exp_G003_crossrepo_rft"
url = "http://127.0.0.1:8010/v1/completions"


def logits(model, prompt):
    payload = {
        "model": model,
        "prompt": prompt,
        "temperature": 0,
        "seed": 314159,
        "max_tokens": 1,
        "logprobs": 128,
        "return_tokens_as_token_ids": True,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
    )
    start = time.monotonic()
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.load(r)
    return d["choices"][0]["logprobs"]["top_logprobs"][0], round(time.monotonic() - start, 3)


def difference(a, b):
    common = set(a) & set(b)
    assert common
    return max(abs(a[t] - b[t]) for t in common), len(common)


probes = [
    "def add(a, b):\n    return",
    "A Python unit test fails with AssertionError. The smallest correct fix is",
    "class Cache:\n    def get(self, key):\n        ",
]
rows = []
max_delta = 0.0
for prompt in probes:
    a, _ = logits(base, prompt)
    again, _ = logits(base, prompt)
    noise, _ = difference(a, again)
    b, t3 = logits(adapter, prompt)
    delta, n = difference(a, b)
    max_delta = max(max_delta, delta)
    rows.append(
        {
            "adapter": adapter,
            "raw_logit_max_abs_delta_on_common_top_tokens": delta,
            "tokens_compared": n,
            "base_repeat_noise": noise,
            "active_above_repeat_noise": delta > noise + 1e-6,
            "latency_seconds": t3,
        }
    )

report = {
    "mode": "raw_logits via vLLM --logprobs-mode raw_logits",
    "adapter": adapter,
    "rows": rows,
    "max_abs_delta_logit": max_delta,
    "activation_passed": max_delta > 0 and any(r["active_above_repeat_noise"] for r in rows),
}
(O / f"activation_{adapter}.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2), flush=True)
assert report["activation_passed"] and max_delta > 0, report
print("ACTIVATION_OK max|Δlogit|=", max_delta, flush=True)
