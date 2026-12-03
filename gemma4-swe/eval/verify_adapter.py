#!/usr/bin/env python3
"""Adapter-effect verification gate (spec §9). Runs on the DGX Spark.

Two independent checks; BOTH must pass before any eval budget is spent:

  1. STATIC — the adapter weights are not zero.
     Loads the PEFT adapter (safetensors) and asserts the sum of |W|
     over all LoRA matrices is > 0. Catches a failed save / empty file.

  2. LIVE — serving the base model with and without the adapter produces
     measurably different greedy outputs on fixed SWE-style prompts.
     Catches the vLLM zeroed-LoRA bug (a once-real failure mode where a
     loaded LoRA silently produced base-model logits) and wrong adapter
     names/paths at serve time.

Exit code 0 = adapter confirmed effective. Exit code 1 = LOUD FAIL.

Usage:
  # static only (no server needed):
  python eval/verify_adapter.py --adapter-path adapters/swe_lora
  # full gate (vLLM serving base + adapter, same flags as the notebook):
  python eval/verify_adapter.py --adapter-path adapters/swe_lora \
      --base-url http://127.0.0.1:8000/v1 \
      --base-model gemma-4-31b-it-qat-w4a16-ct --adapter-model swe_lora
"""
import argparse
import json
import sys
import urllib.request

PROMPTS = [
    "You are a Python debugging agent. The function `parse_version("
    "version: str)` raises ValueError for input '1.2.3'. What is the most "
    "likely bug and the minimal fix? Answer in one sentence, then give the "
    "one-line corrected function.",
    "A FastAPI endpoint returns 500 when the request body omits an optional "
    "query parameter that has a default. Name the file in fastapi/ most "
    "likely responsible, then write the 5-line diagnostic you would run first.",
    "Given `class Text` with a `render()` that drops trailing whitespace, "
    "write a pytest assertion proving 'a  ' renders as 'a'. Two lines total.",
    "You have 90 seconds and 3 tool calls left. A targeted test "
    "tests/test_urls.py::test_join fails with AttributeError. What is your "
    "next tool call and what do you expect it to return?",
    "Write the exact bash command that lists the 5 Python files in /workspace "
    "containing the symbol `EventSourceResponse`, most matches first.",
]


def static_check(adapter_path):
    import glob as _g
    cands = _g.glob(adapter_path + "/adapter_model.*")
    if not cands:
        sys.exit(f"FATAL: no adapter weights in {adapter_path} "
                 "(expected adapter_model.safetensors)")
    from safetensors import safe_open
    total, n_tensors = 0.0, 0
    with safe_open(cands[0], framework="pt") as f:
        for k in f.keys():
            if "lora" not in k.lower():
                continue
            # get_tensor (not get_slice): newer safetensors PySafeSlice
            # has no get_flattened_data().
            t = f.get_tensor(k)
            total += float(t.detach().abs().sum().item())
            n_tensors += 1
    if n_tensors == 0:
        sys.exit("FATAL: no LoRA tensors found in adapter "
                 f"({adapter_path}/adapter_model.safetensors)")
    if total < 1e-6:
        sys.exit(f"FATAL: adapter tensors are effectively zero "
                 f"(sum|W|={total:.3e}) — training did not update the "
                 "adapter or the save is corrupted. DO NOT EVAL THIS.")
    print(f"STATIC OK: {n_tensors} LoRA tensors, sum|W| = {total:.4f}")
    return True


def _post(base_url, model, prompt, n=256):
    body = json.dumps({
        "model": model, "prompt": prompt, "temperature": 0, "top_p": 1.0,
        "max_tokens": n, "logprobs": 5, "n": 1,
    }).encode()
    req = urllib.request.Request(
        base_url.rstrip("/") + "/completions", data=body,
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)


def live_check(base_url, base_model, adapter_model):
    identical = 0
    total_logprob_delta = 0.0
    for i, p in enumerate(PROMPTS, 1):
        try:
            a = _post(base_url, base_model, p)
            b = _post(base_url, adapter_model, p)
        except Exception as e:  # noqa: BLE001
            sys.exit(f"FATAL: serving call failed ({e}) — is vLLM up with "
                     "both models? adapter must be registered (e.g. "
                     "served_model_name 'swe_lora').")
        ta = a["choices"][0]["text"].strip()
        tb = b["choices"][0]["text"].strip()
        def _token_lps(choice):
            raw = (choice.get("logprobs") or {}).get("token_logprobs") or []
            out = []
            for d in raw:
                if d is None:
                    continue
                if isinstance(d, (int, float)):
                    out.append(float(d))
                elif isinstance(d, dict):
                    out.append(float(d.get("token_logprob", d.get("logprob", 0.0))))
            return out

        la = _token_lps(a["choices"][0])
        lb = _token_lps(b["choices"][0])
        m = min(len(la), len(lb))
        delta = sum(abs(la[i] - lb[i]) for i in range(m)) / max(1, m)
        total_logprob_delta += delta
        same = ta == tb
        identical += same
        print(f"prompt {i}/{len(PROMPTS)}: identical={same} "
              f"mean_logprob_delta={delta:.4f}")
        print(f"  base   : {ta[:110]!r}")
        print(f"  adapter: {tb[:110]!r}")
    n = len(PROMPTS)
    avg = total_logprob_delta / n
    if identical == n and avg < 1e-6:
        sys.exit(f"FATAL: adapter changed NOTHING (identical outputs, "
                 f"mean logprob delta {avg:.2e}). This is the zeroed-LoRA "
                 "signature. Fix serving (adapter registered? correct "
                 "path?) before spending any eval budget.")
    if identical == n:
        print(f"WARN: outputs identical but logprobs moved "
              f"(avg delta {avg:.4f}) — adapter is effective, "
              "greedy tie at these prompts only. PASSING.")
    print(f"LIVE OK: {n - identical}/{n} outputs differ, "
          f"avg logprob delta {avg:.4f} — adapter measurably effective")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter-path", required=True)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--base-model", default=None)
    ap.add_argument("--adapter-model", default=None)
    args = ap.parse_args()

    static_check(args.adapter_path)
    if not args.base_url:
        print("no --base-url: static check only (run the live check before "
              "any L2 eval)")
        return
    if not (args.base_model and args.adapter_model):
        sys.exit("--base-url requires --base-model and --adapter-model")
    live_check(args.base_url, args.base_model, args.adapter_model)
    print("\nGATE PASSED: adapter is real and measurably effective.")


if __name__ == "__main__":
    main()
