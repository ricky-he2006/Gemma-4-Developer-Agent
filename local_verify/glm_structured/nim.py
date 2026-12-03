"""OpenAI-compatible NIM client for the structured SWE teacher.

Default teacher model is DeepSeek V4.1 Flash after GLM-5.3 EOL on NIM.
Uses only standard chat-completions parameters; reasoning_effort is sent
only for models known to accept it (GLM family), otherwise omitted.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from openai import OpenAI

DEFAULT_MODEL = os.environ.get(
    "TEACHER_MODEL", "nvidia/nemotron-3-ultra-550b-a55b"
)
DEFAULT_BASE = os.environ.get(
    "GLM_NIM_BASE",
    f"http://127.0.0.1:{os.environ.get('GLM_NIM_PROXY_PORT', '8900')}/v1",
)

SUPPORTED_EFFORTS = {"max", "high", "medium", "low"}


def _supports_reasoning_effort(model: str) -> bool:
    """GLM NIM endpoints accept reasoning_effort; DeepSeek/etc. generally do not."""
    m = (model or "").lower()
    if os.environ.get("TEACHER_REASONING_EFFORT_FORCE"):
        return True
    return "glm" in m or m.startswith("z-ai/")


class NimClient:
    def __init__(
        self,
        base_url: str = DEFAULT_BASE,
        model: str = DEFAULT_MODEL,
        log_path: Path | None = None,
    ) -> None:
        self.model = model or DEFAULT_MODEL
        self.base_url = base_url
        # Proxy injects the real NVIDIA key; local callers use a placeholder.
        self.client = OpenAI(base_url=base_url, api_key="EMPTY", timeout=2400.0)
        self.log_path = Path(log_path) if log_path else None
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.reasoning_tokens = 0
        self._unsupported_efforts: set[str] = set()
        self._disable_reasoning_effort = not _supports_reasoning_effort(self.model)

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict | None = None,
        reasoning_effort: str = "high",
        temperature: float = 0.2,
        max_completion_tokens: int = 8192,
        response_format: dict | None = None,
    ) -> dict[str, Any]:
        effort = (reasoning_effort or "high").lower()
        if effort not in SUPPORTED_EFFORTS:
            effort = "high"
        if effort in self._unsupported_efforts:
            effort = "high" if "high" not in self._unsupported_efforts else "max"

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_completion_tokens": max_completion_tokens,
        }
        used_effort = None
        if not self._disable_reasoning_effort:
            kwargs["extra_body"] = {"reasoning_effort": effort}
            used_effort = effort
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice or "auto"
        if response_format:
            kwargs["response_format"] = response_format

        t0 = time.time()
        resp = self._create_with_retries(kwargs)
        if self._disable_reasoning_effort:
            used_effort = None
        latency = time.time() - t0
        self.calls += 1
        usage = getattr(resp, "usage", None)
        pt = getattr(usage, "prompt_tokens", 0) or 0 if usage else 0
        ct = getattr(usage, "completion_tokens", 0) or 0 if usage else 0
        details = getattr(usage, "completion_tokens_details", None) if usage else None
        rt = 0
        if details is not None:
            rt = getattr(details, "reasoning_tokens", 0) or 0
            if isinstance(details, dict):
                rt = details.get("reasoning_tokens") or 0
        self.prompt_tokens += pt
        self.completion_tokens += ct
        self.reasoning_tokens += int(rt or 0)

        choice = resp.choices[0]
        message = choice.message
        tool_calls = []
        for tc in message.tool_calls or []:
            tool_calls.append({
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments or "{}",
                },
            })
        extra = {}
        for key in ("reasoning_content", "reasoning"):
            val = getattr(message, key, None)
            if val:
                extra[key] = val

        out = {
            "role": "assistant",
            "content": message.content or "",
            "tool_calls": tool_calls,
            "finish_reason": choice.finish_reason,
            "usage": {
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "reasoning_tokens": int(rt or 0),
            },
            "latency_s": round(latency, 2),
            "reasoning_effort": used_effort,
            "extra": extra,
        }
        self._log(messages, out, tools=bool(tools))
        return out

    def _create_with_retries(self, kwargs: dict[str, Any], *,
                             max_retries: int = 12) -> Any:
        """Call chat.completions with long backoff on 429/5xx.

        The local proxy already retries a few times, but Ultra + 3 workers
        still exhaust that and used to kill whole attempts. Keep waiting
        inside the attempt instead of burning a burst slot on rate limits.
        """
        last_exc: Exception | None = None
        for attempt in range(max_retries + 1):
            try:
                return self.client.chat.completions.create(**kwargs)
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                msg = str(exc).lower()
                if "reasoning_effort" in msg and "extra_body" in kwargs:
                    self._disable_reasoning_effort = True
                    kwargs = dict(kwargs)
                    kwargs.pop("extra_body", None)
                    continue
                retryable = any(
                    tok in msg
                    for tok in (
                        "429", "too many requests", "rate limit",
                        "500", "502", "503", "504",
                        "internal server error",
                        "proxy queue timeout",
                        "connection error", "timeout",
                    )
                )
                if not retryable or attempt >= max_retries:
                    raise
                # Cap wait: 15s, 30s, 60s, ... up to 120s between tries.
                delay = min(120.0, 15.0 * (2 ** min(attempt, 3)))
                time.sleep(delay)
        assert last_exc is not None
        raise last_exc

    def usage_summary(self) -> dict[str, int]:
        return {
            "api_calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "reasoning_tokens": self.reasoning_tokens,
        }

    def _log(self, messages: list[dict], out: dict, tools: bool) -> None:
        if not self.log_path:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        row = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "model": self.model,
            "n_messages": len(messages),
            "tools": tools,
            "reasoning_effort": out.get("reasoning_effort"),
            "latency_s": out.get("latency_s"),
            "usage": out.get("usage"),
            "n_tool_calls": len(out.get("tool_calls") or []),
            "finish_reason": out.get("finish_reason"),
            "content_preview": (out.get("content") or "")[:300],
        }
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
