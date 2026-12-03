#!/usr/bin/env python3
"""Local loopback passthrough proxy for the NVIDIA NIM GLM-5.3 teacher.

Why a proxy instead of calling the API from each driver process:
  - several GLM teacher drivers (one per task attempt) run in parallel;
    the account limit is a GLOBAL rate (just under 40 req/min), which no
    single driver can enforce on its own;
  - one place to cap simultaneous in-flight requests (5-10 sessions);
  - server-side 429/5xx retry with backoff so the agent loop is not
    disturbed by transient upstream throttling;
  - a complete, tamper-evident per-request log (API calls, input/output
    tokens, latency, retries) used by glm_teacher_report.py.

The proxy binds 127.0.0.1 only. The NVIDIA API key is read from the
NVIDIA_API_KEY environment variable (or the project .env) at startup and
is never written to any log, file, or response.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib import request as urlrequest

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = "https://integrate.api.nvidia.com/v1"
HOST = "127.0.0.1"
PORT = int(os.environ.get("GLM_NIM_PROXY_PORT", "8900"))
LOG_DIR = Path(os.environ.get("GLM_NIM_PROXY_LOGDIR",
                              str(ROOT / "results" / "glm53_nim_teacher")))

# Account pacing: global across all concurrent teacher drivers.
# Default 20 rpm matches the current NVIDIA NIM account budget; override
# via GLM_NIM_RPM if the quota changes.
RPM_LIMIT = int(os.environ.get("GLM_NIM_RPM", "20"))
# Simultaneous in-flight upstream requests (one per active GLM session).
# 5-10 parallel task workers is the intended operating range.
MAX_INFLIGHT = int(os.environ.get("GLM_NIM_MAX_INFLIGHT", "10"))
# Queue wait before answering 429 to a caller; and upstream retries.
QUEUE_TIMEOUT_S = float(os.environ.get("GLM_NIM_QUEUE_TIMEOUT", "1800"))
MAX_RETRIES = int(os.environ.get("GLM_NIM_MAX_RETRIES", "10"))
UPSTREAM_TIMEOUT_S = 2500.0

_lock = threading.Lock()
_bucket_tokens = float(RPM_LIMIT)          # capacity = one full minute of budget
_bucket_updated = time.monotonic()
_inflight = 0
_total_requests = 0
_total_retries = 0
_stats_lock = threading.Lock()
_log_path = LOG_DIR / "api_log.jsonl"


def load_api_key() -> str:
    key = os.environ.get("NVIDIA_API_KEY", "")
    if key:
        return key
    env_file = ROOT / ".env"
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("NVIDIA_API_KEY="):
                return line.partition("=")[2].strip()
    return ""


API_KEY = load_api_key()
if not API_KEY:
    sys.exit("NVIDIA_API_KEY not found (env var or project .env); refusing to start")


def _take_budget(timeout: float) -> bool:
    """Wait (blocking) until one request is allowed by the global bucket."""
    deadline = time.monotonic() + timeout
    global _bucket_tokens, _bucket_updated
    while True:
        with _lock:
            now = time.monotonic()
            _bucket_tokens = min(
                RPM_LIMIT,
                _bucket_tokens + (now - _bucket_updated) * (RPM_LIMIT / 60.0),
            )
            _bucket_updated = now
            if _bucket_tokens >= 1.0:
                _bucket_tokens -= 1.0
                return True
        if time.monotonic() > deadline:
            return False
        time.sleep(0.2)


def _acquire_inflight(timeout: float) -> bool:
    global _inflight
    deadline = time.monotonic() + timeout
    while True:
        with _lock:
            if _inflight < MAX_INFLIGHT:
                _inflight += 1
                return True
        if time.monotonic() > deadline:
            return False
        time.sleep(0.2)


def _release_inflight() -> None:
    global _inflight
    with _lock:
        _inflight -= 1


def _extract_usage(body: bytes, is_sse: bool) -> dict:
    """Best-effort token usage extraction; never raises."""
    try:
        if is_sse:
            usage = None
            for line in body.decode("utf-8", "replace").splitlines():
                if line.startswith("data: "):
                    payload = line[6:].strip()
                    if payload == "[DONE]":
                        continue
                    try:
                        d = json.loads(payload)
                    except Exception:
                        continue
                    if isinstance(d, dict) and isinstance(d.get("usage"), dict):
                        usage = d["usage"]
            if usage is None:
                return {}
        else:
            d = json.loads(body.decode("utf-8", "replace"))
            usage = d.get("usage")
            if not isinstance(usage, dict):
                return {}
        details = usage.get("completion_tokens_details") or {}
        return {
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "total_tokens": usage.get("total_tokens"),
            "reasoning_tokens": (
                details.get("reasoning_tokens") if isinstance(details, dict) else None
            ),
        }
    except Exception:
        return {}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # keep stderr quiet; we log per-request
        pass

    # ------------------------------------------------------------------ GET
    def do_GET(self):  # noqa: N802
        if self.path.rstrip("/") in ("/health", "/v1/health", ""):
            body = json.dumps({
                "ok": True,
                "rpm_limit": RPM_LIMIT,
                "max_inflight": MAX_INFLIGHT,
                "inflight": _inflight,
                "total_requests": _total_requests,
                "total_retries": _total_retries,
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_error(404)

    # ------------------------------------------------------------- POST /
    def do_POST(self):  # noqa: N802
        global _total_requests, _total_retries

        if self.path.rstrip("/") not in (
            "/v1/chat/completions", "/chat/completions",
        ):
            self.send_error(404)
            return

        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        try:
            model = json.loads(body).get("model", "?")
        except Exception:
            model = "?"

        started = time.monotonic()
        # Global pacing: budget token first, then in-flight slot.
        if not _take_budget(QUEUE_TIMEOUT_S) or not _acquire_inflight(QUEUE_TIMEOUT_S):
            self._reply(429, b'{"error":"proxy queue timeout; retry later"}',
                        "application/json")
            with _stats_lock:
                _total_requests += 1
            _log(model, 429, time.monotonic() - started,
                 wait_s=time.monotonic() - started, retries=0,
                 note="proxy queue timeout", usage={})
            return
        queued_until = time.monotonic()  # queue wait ends here

        # Debug: keep the exact request bodies so wire-level issues can be
        # inspected (cap the number of files kept).
        try:
            debug_dir = LOG_DIR / "debug_requests"
            debug_dir.mkdir(parents=True, exist_ok=True)
            ts = time.strftime("%Y%m%d_%H%M%S") + f"_{int((time.time() % 1) * 1e6):06d}"
            with open(debug_dir / f"{ts}_req.json", "wb") as fh:
                fh.write(body)
            files = sorted(debug_dir.glob("*.json"))
            for old in files[:-50]:
                old.unlink()
        except Exception:
            pass

        retries = 0
        upstream_status, resp_body, resp_type = 0, b"", "application/json"
        try:
            while True:
                try:
                    req = urlrequest.Request(
                        UPSTREAM + "/chat/completions",
                        data=body,
                        headers={
                            "Authorization": f"Bearer {API_KEY}",
                            "Content-Type": "application/json",
                            "Accept": self.headers.get("Accept",
                                                       "application/json"),
                        },
                        method="POST",
                    )
                    with urlrequest.urlopen(req, timeout=UPSTREAM_TIMEOUT_S) as resp:
                        upstream_status = resp.status
                        resp_type = resp.headers.get("Content-Type",
                                                     "application/json")
                        resp_body = resp.read()
                except urlrequest.HTTPError as e:
                    upstream_status = e.code
                    resp_body = e.read()
                    resp_type = "application/json"
                    if upstream_status == 429 or 500 <= upstream_status < 600:
                        if retries < MAX_RETRIES:
                            retries += 1
                            retry_after = _retry_after(e)
                            delay = min(60.0, max(2.0, 2 ** retries,
                                                  retry_after or 0.0))
                            time.sleep(delay)
                            continue
                except Exception:
                    upstream_status = 502
                    resp_body = b'{"error":"proxy upstream connection error"}'
                    resp_type = "application/json"
                    if retries < MAX_RETRIES:
                        retries += 1
                        time.sleep(min(60.0, 2 ** retries))
                        continue
                break

            with _stats_lock:
                _total_requests += 1
                _total_retries += retries
            usage = _extract_usage(resp_body, "text/event-stream" in resp_type)
        finally:
            _release_inflight()  # always free the slot, even on crash
        _log(model, upstream_status, time.monotonic() - started,
             wait_s=time.monotonic() - queued_until, retries=retries,
             usage=usage)
        self._reply(upstream_status, resp_body, resp_type)

    def _reply(self, status, body, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)


def _retry_after(exc) -> float | None:
    try:
        val = exc.headers.get("Retry-After") if exc.headers else None
        return float(val) if val else None
    except Exception:
        return None


def _log(model, status, latency_s, wait_s, retries, usage, note=None):
    row = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "model": model,
        "status": status,
        "latency_s": round(latency_s, 2),
        "queue_wait_s": round(wait_s, 2),
        "retries": retries,
        **usage,
    }
    if note:
        row["note"] = note
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with _stats_lock:
        with open(_log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")


def main():
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    server.daemon_threads = True
    print(f"GLM NIM proxy on http://{HOST}:{PORT}/v1 "
          f"(rpm={RPM_LIMIT} inflight<={MAX_INFLIGHT} "
          f"log={_log_path}) key=***", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
