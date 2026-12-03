#!/usr/bin/env python3
"""A/B latency probe: request-level chat_template_kwargs.enable_thinking
on the live vLLM E4B server (port 8010).

The vllm/vllm-openai:nightly image does NOT support the server-side
--chat-template-kwargs flag, so thinking-off must be delivered per
request — exactly what adk_submission's apply_thinking_config_to_model
does for thinking_budget: 0. This probe measures the effect directly:

  A baseline : no chat_template_kwargs
  B off      : {"enable_thinking": false}
  C on       : {"enable_thinking": true}

Streaming, identical prompt, max_tokens=300. Records first chunk /
first token latency, total time, token counts, and whether reasoning
tokens appeared in the stream.

Usage: .venv/bin/python gemma4-swe/scripts/probe_e4b_thinking_latency.py
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
PORT = int(os.environ.get("E4B_PORT", "8010"))
MODEL = "gemma-4-e4b-it-qat-w4a16-ct"
PROMPT = "What is 17 * 23? Reply with only the number."


def probe(label: str, extra: dict | None) -> dict:
    body = {
        "model": MODEL,
        "stream": True,
        "temperature": 0.1,
        "top_p": 0.95,
        "max_tokens": 300,
        "stream_options": {"include_usage": True},
        "messages": [{"role": "user", "content": PROMPT}],
    }
    if extra is not None:
        body["chat_template_kwargs"] = extra
    t0 = time.perf_counter()
    first_chunk = first_tok = None
    usage: dict = {}
    saw_reasoning = False
    content = ""
    with requests.post(
            f"http://127.0.0.1:{PORT}/v1/chat/completions", json=body,
            stream=True, timeout=300,
            headers={"Authorization": "Bearer EMPTY"}) as r:
        r.raise_for_status()
        for line in r.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                ch = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if first_chunk is None:
                first_chunk = time.perf_counter() - t0
            choices = ch.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                if delta.get("reasoning_content"):
                    saw_reasoning = True
                    if first_tok is None:
                        first_tok = time.perf_counter() - t0
                if delta.get("content"):
                    content += delta["content"]
                    if first_tok is None:
                        first_tok = time.perf_counter() - t0
            u = ch.get("usage")
            if u:
                usage = u
    total = time.perf_counter() - t0
    details = usage.get("completion_tokens_details")
    row = {
        "label": label,
        "first_chunk_s": round(first_chunk, 2) if first_chunk else None,
        "first_token_s": round(first_tok, 2) if first_tok else None,
        "total_s": round(total, 2),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "reasoning_tokens": (
            details.get("reasoning_tokens") if isinstance(details, dict)
            else usage.get("reasoning_tokens")),
        "saw_reasoning_stream": saw_reasoning,
        "content_head": content[:120],
    }
    print(
        f"{label:10s} first_chunk={row['first_chunk_s']}s "
        f"first_tok={row['first_token_s']}s total={row['total_s']}s "
        f"comp={row['completion_tokens']} "
        f"reasoning={row['reasoning_tokens']} "
        f"saw_reasoning={saw_reasoning} "
        f"content={row['content_head']!r}", flush=True)
    return row


def main() -> None:
    rows = [
        probe("A_baseline", None),
        probe("B_off", {"enable_thinking": False}),
        probe("C_on", {"enable_thinking": True}),
    ]
    out = ROOT / "results" / "e4b_ttc_v3_thinking_probe.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        {"port": PORT, "model": MODEL, "prompt": PROMPT, "probes": rows},
        indent=2, ensure_ascii=True), encoding="utf-8")
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
