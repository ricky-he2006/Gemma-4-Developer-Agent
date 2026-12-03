#!/usr/bin/env python3
"""Minimal GLM-5.3 / NVIDIA NIM API verification.

Verifies, in order:
  1. authentication + model presence (GET /v1/models)
  2. normal generation (chat completion)
  3. OpenAI-compatible tool calling (single round + follow-up round)
  4. SWE-sized parameters: reasoning_effort, temperature, large max_tokens,
     and which response fields carry reasoning / usage.

The API key is read ONLY from the NVIDIA_API_KEY environment variable (the
script loads .env from the project root if it is not already set). It is
never printed, logged, or written anywhere.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE_URL = "https://integrate.api.nvidia.com/v1"
MODEL = "z-ai/glm-5.3"

if not os.environ.get("NVIDIA_API_KEY"):
    env_file = ROOT / ".env"
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, _, v = line.partition("=")
                os.environ.setdefault(k.strip(), v.strip())
key = os.environ.get("NVIDIA_API_KEY", "")
if not key:
    sys.exit("NVIDIA_API_KEY not set (env var or project .env)")

from openai import OpenAI  # noqa: E402

client = OpenAI(base_url=BASE_URL, api_key=key, timeout=600.0)
ok, fail = 0, 0


def report(name, passed, detail):
    global ok, fail
    ok += int(passed)
    fail += int(not passed)
    print(f"{'PASS' if passed else 'FAIL'}  {name}: {detail}", flush=True)


def usage_str(u):
    if not u:
        return "no usage"
    d = u.model_dump() if hasattr(u, "model_dump") else dict(u)
    details = d.get("completion_tokens_details") or {}
    reasoning = details.get("reasoning_tokens") if isinstance(details, dict) else None
    return (f"in={d.get('prompt_tokens')} out={d.get('completion_tokens')} "
            f"total={d.get('total_tokens')} reasoning={reasoning}")


# --- 1. auth + model presence ---------------------------------------------
try:
    models = client.models.list()
    ids = [m.id for m in models.data]
    has = MODEL in ids
    report("1a auth+models", True, f"{len(ids)} models listed")
    report("1b model present", has,
           f"{MODEL} " + ("found" if has else "NOT in list; closest: " +
           str([i for i in ids if 'glm' in i.lower()][:8])))
except Exception as e:  # noqa: BLE001
    report("1a auth+models", False, f"exception {type(e).__name__}: {str(e)[:300]}")
    sys.exit(1)

# --- 2. normal generation ---------------------------------------------------
t0 = time.time()
try:
    r = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": "Reply with exactly: PONG"}],
        temperature=0.2,
        max_completion_tokens=512,
    )
    content = r.choices[0].message.content or ""
    extra = {k: v for k, v in dict(r.choices[0].message).items()
             if k not in ("content", "role", "tool_calls") and v not in (None, [], "")}
    report("2 generation", "PONG" in content.upper(),
           f"{time.time() - t0:.1f}s content={content[:80]!r} extra={list(extra)} "
           f"{usage_str(r.usage)}")
    if extra:
        print("   nonstandard message fields:", {k: str(v)[:200] for k, v in extra.items()},
              flush=True)
except Exception as e:  # noqa: BLE001
    report("2 generation", False, f"exception {type(e).__name__}: {str(e)[:400]}")
    sys.exit(1)

# --- 3. tool calling ---------------------------------------------------------
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file from the repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "file path"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run a shell command in the repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "shell command"},
                },
                "required": ["command"],
            },
        },
    },
]

t0 = time.time()
try:
    r = client.chat.completions.create(
        model=MODEL,
        messages=[{
            "role": "user",
            "content": ("The repo file src/app.py probably has a bug where "
                        "add(a, b) returns a*b. Read src/app.py, then run "
                        "the command 'python3 -m pytest tests/test_app.py -x -q' "
                        "to check. Use your tools."),
        }],
        tools=TOOLS,
        tool_choice="auto",
        temperature=0.2,
        max_completion_tokens=2048,
    )
    msg = r.choices[0].message
    tcs = msg.tool_calls or []
    ok_tc = len(tcs) >= 1 and tcs[0].function.name in {"read_file", "run_command"}
    report("3a tool call emitted", ok_tc,
           f"{time.time() - t0:.1f}s n_calls={len(tcs)} "
           + (f"name={tcs[0].function.name} args={tcs[0].function.arguments[:120]}"
              if tcs else f"content={msg.content[:120]!r}"))
    if tcs:
        # 3b. follow-up: feed the tool result back and expect a final answer.
        conv = []
        conv.append({"role": "user",
                     "content": "Read src/app.py and then run the pytest command."})
        conv.append({"role": "assistant", "content": msg.content,
                     "tool_calls": [
                         {"id": tc.id, "type": "function",
                          "function": {"name": tc.function.name,
                                       "arguments": tc.function.arguments}}
                         for tc in tcs
                     ]})
        conv.append({"role": "tool", "tool_call_id": tcs[0].id,
                     "content": json.dumps({"stdout": "def add(a, b):\n    return a * b\n",
                                            "exit_code": 0})})
        t1 = time.time()
        r2 = client.chat.completions.create(
            model=MODEL, messages=conv, tools=TOOLS, tool_choice="auto",
            temperature=0.2, max_completion_tokens=2048,
        )
        m2 = r2.choices[0].message
        report("3b follow-up after tool result",
               True,
               f"{time.time() - t1:.1f}s content={str(m2.content)[:120]!r} "
               f"calls={len(m2.tool_calls or [])} {usage_str(r2.usage)}")
except Exception as e:  # noqa: BLE001
    report("3a tool call emitted", False, f"exception {type(e).__name__}: {str(e)[:400]}")

# --- 4. SWE-sized parameters -------------------------------------------------
for effort in ("max", "high"):
    try:
        t0 = time.time()
        r = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content":
                       "In one sentence, what is the difference between "
                       "'is' and '==' in Python? Then state which is correct "
                       "for list equality."}],
            temperature=0.2,
            max_completion_tokens=32768,
            extra_body={"reasoning_effort": effort},
        )
        c = r.choices[0].message.content or ""
        extra = {k: v for k, v in dict(r.choices[0].message).items()
                 if k not in ("content", "role", "tool_calls") and v not in (None, [], "")}
        report(f"4 reasoning_effort={effort}", len(c) > 0,
               f"{time.time() - t0:.1f}s out_len={len(c)} extra={list(extra)} "
               f"{usage_str(r.usage)}")
        if extra:
            print(f"   {effort} nonstandard fields:",
                  {k: str(v)[:150] for k, v in extra.items()}, flush=True)
    except Exception as e:  # noqa: BLE001
        report(f"4 reasoning_effort={effort}", False,
               f"exception {type(e).__name__}: {str(e)[:400]}")

print(f"\nRESULT: {ok} passed, {fail} failed", flush=True)
sys.exit(0 if fail == 0 else 1)
