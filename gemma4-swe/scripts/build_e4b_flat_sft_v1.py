#!/usr/bin/env python3
"""Curate e4b_flat_sft_v1.jsonl from existing verified flat-tool SWE trajectories.

Sources:
  - gemma4-swe/data/trajectories_s4/
  - gemma4-swe/data/combined_all_noloop_sft/
  - gemma4-swe/data/glm_teacher_v2_pristine/
  - gemma4-swe/data/gold_oracle_sft/
  - gemma4-swe/data/teacher_acquisition_v1/
  - 12 passing e4b_ttc_arm4_2 dev91 traces

Strict filters:
  1. Verified passing only (evaluator_resolved / blind_resolved / hidden_resolved / gold_verified / trajectories_s4).
  2. Flat native tools ONLY: {run_command, read_file, edit_file, submit_patch}.
     Drop any trace using run_skill_script, load_skill, or any other tool, or >5 consecutive errors.
  3. Hard-exclude all 38 frozen val instance_ids from gemma4-swe/data/splits/validation.jsonl (assert 0 overlap).
  4. Deduplicate by (instance_id, final_patch_sha256).
"""
from __future__ import annotations

import glob
import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "gemma4-swe" / "data" / "e4b_flat_sft_v1.jsonl"
VAL_PATH = ROOT / "gemma4-swe" / "data" / "splits" / "validation.jsonl"
DEV_PATH = ROOT / "gemma4-swe" / "data" / "splits" / "train.jsonl"

ALLOWED_TOOLS = {"run_command", "read_file", "edit_file", "submit_patch"}
FORBIDDEN_TOOLS = {"run_skill_script", "load_skill"}


def load_ids(path: Path) -> set[str]:
    ids: set[str] = set()
    with path.open() as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                tid = obj.get("instance_id") or obj.get("task_id")
                if tid:
                    ids.add(tid)
    return ids


def extract_tool_names(messages: list[dict]) -> list[str]:
    names: list[str] = []
    for m in messages:
        for tc in m.get("tool_calls") or []:
            if isinstance(tc, dict):
                fn = (tc.get("function") or {}).get("name") or tc.get("name")
                if fn:
                    names.append(fn)
    return names


def max_consecutive_errors(messages: list[dict]) -> int:
    cur = 0
    best = 0
    for m in messages:
        if m.get("role") == "tool":
            c = str(m.get("content") or "")
            if ("INVALID_ARGUMENTS" in c or "FileEditError" in c or '"status": "error"' in c):
                cur += 1
                best = max(best, cur)
            else:
                cur = 0
    return best


def has_traceback_repair(messages: list[dict]) -> bool:
    """True if trace has >=1 failed test/error followed by another edit_file and a later pass/submit."""
    saw_fail = False
    repaired = False
    for m in messages:
        role = m.get("role")
        if role == "tool":
            c = str(m.get("content") or "")
            if "FAILED" in c or "AssertionError" in c or "Traceback" in c or '"exit_code": 1' in c:
                saw_fail = True
            elif saw_fail and repaired and ("passed" in c or "100%" in c or '"patch_size"' in c):
                return True
        elif role == "assistant" and saw_fail:
            for tc in m.get("tool_calls") or []:
                fn = (tc.get("function") or {}).get("name")
                if fn == "edit_file":
                    repaired = True
    return False


def compute_patch_sha(messages: list[dict], fallback_sha: str | None = None) -> str:
    if fallback_sha:
        return fallback_sha
    edits = []
    for m in messages:
        for tc in m.get("tool_calls") or []:
            fn = (tc.get("function") or {}).get("name")
            if fn == "edit_file":
                edits.append((tc.get("function") or {}).get("arguments", ""))
    blob = "\n".join(str(e) for e in edits) if edits else json.dumps(messages[-2:], sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8", errors="replace")).hexdigest()


def is_verified_json(obj: dict, source_name: str) -> bool:
    if source_name == "trajectories_s4":
        return bool(obj.get("messages"))
    elig = obj.get("eligibility") or {}
    if isinstance(elig, dict):
        if elig.get("blind_resolved") is True or elig.get("hidden_resolved") is True or elig.get("gold_verified") is True:
            return True
    metrics = obj.get("metrics") or {}
    if isinstance(metrics, dict):
        if metrics.get("hidden_resolved") is True or metrics.get("v3_resolved") is True:
            return True
    return False


def trace_steps_to_messages(trace_obj: dict) -> list[dict]:
    msgs: list[dict] = []
    call_idx = 0
    for st in trace_obj.get("steps") or []:
        src = st.get("source")
        author = (st.get("extra") or {}).get("author") or ""
        msg_txt = st.get("message") or ""
        tcs = st.get("tool_calls") or []
        if src == "user":
            msgs.append({"role": "user", "content": msg_txt})
        elif src == "system":
            continue
        elif src == "agent":
            if author == "fresh_escalation_solver" and msg_txt.strip() == "SKIPPED":
                continue
            if tcs:
                oai_tcs = []
                tool_resps = []
                for tc in tcs:
                    call_idx += 1
                    tid = tc.get("tool_call_id") or f"call_{call_idx}"
                    fn = tc.get("function_name")
                    args = tc.get("arguments") or {}
                    oai_tcs.append({
                        "id": tid,
                        "type": "function",
                        "function": {"name": fn, "arguments": json.dumps(args)},
                    })
                    obs = (st.get("observation") or {}).get("content", "")
                    tool_resps.append({"role": "tool", "tool_call_id": tid, "name": fn, "content": str(obs)})
                msgs.append({"role": "assistant", "content": msg_txt, "tool_calls": oai_tcs})
                msgs.extend(tool_resps)
            elif msg_txt:
                msgs.append({"role": "assistant", "content": msg_txt})
    return msgs


def pct(vals: list[int], q: float) -> int:
    s = sorted(vals)
    idx = (len(s) - 1) * q
    lo, hi = math.floor(idx), math.ceil(idx)
    if lo == hi:
        return s[lo]
    return int(round(s[lo] + (s[hi] - s[lo]) * (idx - lo)))


def main() -> None:
    val_ids = load_ids(VAL_PATH)
    dev_ids = load_ids(DEV_PATH)
    assert len(val_ids) == 38, f"Expected 38 val_ids, got {len(val_ids)}"

    candidates: list[dict] = []

    # 1. JSON directory pools
    dir_pools = [
        ("trajectories_s4", sorted((ROOT / "gemma4-swe" / "data" / "trajectories_s4").glob("*.json"))),
        ("combined_all_noloop_sft", sorted((ROOT / "gemma4-swe" / "data" / "combined_all_noloop_sft").glob("*.json"))),
        ("glm_teacher_v2_pristine", sorted((ROOT / "gemma4-swe" / "data" / "glm_teacher_v2_pristine").glob("*.json"))),
        ("gold_oracle_sft", sorted((ROOT / "gemma4-swe" / "data" / "gold_oracle_sft").glob("*.json"))),
        ("teacher_acquisition_v1", sorted((ROOT / "gemma4-swe" / "data" / "teacher_acquisition_v1" / "staging").rglob("*.json"))),
    ]
    for src_name, paths in dir_pools:
        for p in paths:
            try:
                obj = json.loads(p.read_text())
            except Exception:
                continue
            if not isinstance(obj, dict) or not obj.get("messages"):
                continue
            if not is_verified_json(obj, src_name):
                continue
            tid = obj.get("task_id") or obj.get("instance_id") or p.stem
            candidates.append({
                "instance_id": tid,
                "source_dir": src_name,
                "messages": obj["messages"],
                "patch_sha": compute_patch_sha(obj["messages"]),
            })

    # 2. 12 passing e4b_ttc_arm4_2 dev91 traces
    for p in sorted(glob.glob(str(ROOT / "results/improvement_program_v1/candidate_e4b_ttc_arm4_2_dev91_c*/run_result.finalized.json"))):
        exp_dir = Path(p).parent
        d = json.loads(Path(p).read_text())
        for t in d["tasks"]:
            if not t.get("evaluator_resolved"):
                continue
            tid = t["task_id"]
            tr_path = exp_dir / t["trajectory_path"]
            if not tr_path.is_file():
                continue
            msgs = trace_steps_to_messages(json.loads(tr_path.read_text()))
            if not msgs:
                continue
            candidates.append({
                "instance_id": tid,
                "source_dir": "e4b_ttc_arm4_2_dev91",
                "messages": msgs,
                "patch_sha": compute_patch_sha(msgs, t.get("final_patch_sha256")),
            })

    # Filter & deduplicate
    drop_reasons = Counter()
    seen_keys: set[tuple[str, str]] = set()
    kept: list[dict] = []

    for c in candidates:
        tid = c["instance_id"]
        if tid in val_ids:
            drop_reasons["frozen_val_excluded"] += 1
            continue
        msgs = c["messages"]
        tools = extract_tool_names(msgs)
        if not tools or any(t in FORBIDDEN_TOOLS for t in tools) or not set(tools).issubset(ALLOWED_TOOLS):
            drop_reasons["non_flat_or_forbidden_tools"] += 1
            continue
        if max_consecutive_errors(msgs) > 5:
            drop_reasons["runaway_error_loop"] += 1
            continue
        key = (tid, c["patch_sha"])
        if key in seen_keys:
            drop_reasons["duplicate_instance_patch"] += 1
            continue
        seen_keys.add(key)
        kept.append(c)

    # Assert 0 val overlap
    kept_ids = {r["instance_id"] for r in kept}
    assert not (kept_ids & val_ids), f"VAL LEAKAGE DETECTED: {kept_ids & val_ids}"

    # Write JSONL
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w") as f:
        for r in kept:
            f.write(json.dumps(r) + "\n")

    # Token length distribution using Gemma 4 tokenizer if available, else char/4 estimate
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(ROOT / "models" / "gemma-4-E4B-it-qat-w4a16-ct"))
    tok_lens = []
    repair_count = 0
    for r in kept:
        txt = json.dumps(r["messages"])
        tok_lens.append(len(tok.encode(txt, add_special_tokens=False)))
        if has_traceback_repair(r["messages"]):
            repair_count += 1

    by_src = Counter(r["source_dir"] for r in kept)
    dev_overlap = len(kept_ids & dev_ids)
    ext_count = len(kept_ids - dev_ids)

    print(f"Saved {len(kept)} trajectories to {OUT_PATH.relative_to(ROOT)}")
    print(f"Dropped: {dict(drop_reasons)}")
    print(f"Total kept: {len(kept)} | Unique instance_id: {len(kept_ids)} | Val overlap: {len(kept_ids & val_ids)}")
    print(f"By source_dir: {dict(by_src)}")
    print(f"Dev91 overlap (unique IDs): {dev_overlap} | External/SWE-smith unique IDs: {ext_count}")
    print(f"Token lengths: p50={pct(tok_lens, 0.5)}, p90={pct(tok_lens, 0.9)}, p99={pct(tok_lens, 0.99)}, max={max(tok_lens)}")
    print(f"Traceback-repair trajectories: {repair_count}/{len(kept)} ({100*repair_count/len(kept):.1f}%)")


if __name__ == "__main__":
    main()
