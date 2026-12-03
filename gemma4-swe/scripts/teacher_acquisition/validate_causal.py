#!/usr/bin/env python3
"""Causal + patch-preservation validation for compressed acquisition traces.

Never fabricates tool outputs. Marks acquisition_eligible only when checks pass.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from schema import normalize_args, parse_args, validate_messages  # noqa: E402

PIPE = HERE.parents[1]
OUT = PIPE / "data" / "teacher_acquisition_v1"
RAW = OUT / "teacher_acquisition_raw_v1"
CMP = OUT / "teacher_acquisition_compressed_v1"
REPORTS = OUT / "reports"

FILE_REF_RE = re.compile(
    r"(?:filepath|path)['\"]?\s*[:=]\s*['\"]([^'\"]+)['\"]|"
    r"\b([\w./-]+\.py)\b"
)


def _iter_tool_calls(messages: list[dict]) -> list[tuple[str, dict, int]]:
    out = []
    for i, m in enumerate(messages):
        if m.get("role") != "assistant":
            continue
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            name = fn.get("name") or ""
            args = normalize_args(name, parse_args(fn.get("arguments")))
            out.append((name, args, i))
    return out


def _discovered_files(messages: list[dict]) -> set[str]:
    seen: set[str] = set()
    for name, args, _ in _iter_tool_calls(messages):
        if name in {"read_file", "edit_file", "write_file"}:
            fp = str(args.get("filepath") or "").lstrip("./")
            if fp:
                seen.add(fp)
        if name == "run_command":
            # grep/find hits often print paths; count command target hints only lightly
            cmd = str(args.get("command") or "")
            for m in re.finditer(r"([\w./-]+\.py)", cmd):
                seen.add(m.group(1).lstrip("./"))
    return seen


def causal_check(messages: list[dict]) -> dict[str, Any]:
    """Heuristic causal validity: edits/reads reference previously evidenced files."""
    errors: list[str] = []
    warnings: list[str] = []
    evidenced: set[str] = set()
    edits_before_evidence = 0

    for i, m in enumerate(messages):
        if m.get("role") != "assistant":
            continue
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            name = fn.get("name") or ""
            args = normalize_args(name, parse_args(fn.get("arguments")))
            if name in {"read_file", "run_command"}:
                if name == "read_file":
                    fp = str(args.get("filepath") or "").lstrip("./")
                    if fp:
                        evidenced.add(fp)
                else:
                    for mm in re.finditer(r"([\w./-]+\.py)", str(args.get("command") or "")):
                        evidenced.add(mm.group(1).lstrip("./"))
            elif name in {"edit_file", "write_file"}:
                fp = str(args.get("filepath") or "").lstrip("./")
                # Teacher-created scratch/repro files need not be pre-read.
                scratch = bool(
                    fp.startswith("workspace/")
                    or fp.startswith("/tmp")
                    or "repro" in fp
                    or "reproduction" in fp
                    or fp.endswith("_test.py")
                    and "/" not in fp
                )
                if fp and fp not in evidenced and not scratch:
                    # Allow edit if same message also read it earlier in tool_calls order
                    prior_in_msg = False
                    for tc2 in m.get("tool_calls") or []:
                        if tc2 is tc:
                            break
                        fn2 = tc2.get("function") or {}
                        n2 = fn2.get("name") or ""
                        a2 = normalize_args(n2, parse_args(fn2.get("arguments")))
                        if n2 == "read_file" and str(a2.get("filepath") or "").lstrip("./") == fp:
                            prior_in_msg = True
                            break
                    if not prior_in_msg:
                        edits_before_evidence += 1
                        errors.append(f"msg{i}:edit_without_prior_evidence:{fp}")
                if fp:
                    evidenced.add(fp)

        # Hindsight leakage: assistant prose citing .py files never evidenced
        content = m.get("content") or ""
        if isinstance(content, str) and content.strip():
            for mm in re.finditer(r"\b([\w./-]+\.py)\b", content):
                fp = mm.group(1).lstrip("./")
                # skip generic names
                if fp in evidenced or fp.startswith("test"):
                    continue
                # Only warn — prose may mention planned files
                warnings.append(f"msg{i}:prose_file_not_yet_evidenced:{fp}")

    # Must have ≥1 edit and submit
    tools = _iter_tool_calls(messages)
    n_edit = sum(1 for n, _, _ in tools if n == "edit_file")
    n_submit = sum(1 for n, _, _ in tools if n == "submit_patch")
    if n_edit < 1:
        errors.append("no_edit_file")
    if n_submit < 1:
        errors.append("no_submit_patch")

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "warnings": warnings[:30],
        "edits_before_evidence": edits_before_evidence,
        "n_edit": n_edit,
        "n_submit": n_submit,
        "n_evidenced_files": len(evidenced),
    }


def extract_patch_from_messages(messages: list[dict]) -> str:
    """Best-effort: concatenate edit_file old/new into a pseudo unified sense.

    For preservation check we compare against stored final.diff using
    filepath+new_string presence, not full rewrite.
    """
    edits = []
    for name, args, _ in _iter_tool_calls(messages):
        if name != "edit_file":
            continue
        edits.append(
            {
                "filepath": args.get("filepath"),
                "old_string": args.get("old_string"),
                "new_string": args.get("new_string"),
            }
        )
    return json.dumps(edits, sort_keys=True)


def patch_preserved(task_id: str, messages: list[dict]) -> dict[str, Any]:
    raw_dir = RAW / task_id
    diff = ""
    for name in ("blind_final.diff", "final.diff"):
        p = raw_dir / name
        if p.is_file() and p.stat().st_size > 10:
            diff = p.read_text(encoding="utf-8", errors="replace")
            break
    if not diff.strip():
        return {"ok": False, "reason": "missing_raw_diff", "overlap": 0.0}

    # Prefer content overlap with the verified raw diff over brittle path headers.
    # (Teacher diffs often use different path prefixes than student filepath.)
    files_ok = 0
    files_total = 0
    new_hits = 0
    old_hits = 0
    for name, args, _ in _iter_tool_calls(messages):
        if name != "edit_file":
            continue
        files_total += 1
        fp = str(args.get("filepath") or "").lstrip("./")
        base = Path(fp).name if fp else ""
        if fp and (
            fp in diff
            or f"a/{fp}" in diff
            or f"b/{fp}" in diff
            or (base and (f"/{base}" in diff or base in diff))
        ):
            files_ok += 1
        ns = str(args.get("new_string") or "")
        os_ = str(args.get("old_string") or "")
        hit_new = False
        for line in ns.splitlines():
            line = line.strip()
            if len(line) >= 16 and line in diff:
                hit_new = True
                break
        if not hit_new and ns.strip():
            probe = ns.strip()
            if len(probe) > 100:
                probe = probe[len(probe) // 5 : len(probe) // 5 + 80]
            if probe and probe in diff:
                hit_new = True
        if hit_new:
            new_hits += 1
        for line in os_.splitlines():
            line = line.strip()
            if len(line) >= 16 and line in diff:
                old_hits += 1
                break

    # Pass if we have edits and most new_string content lands in the verified diff.
    # Path header match is supportive but not required when content hits are strong.
    content_ok = files_total >= 1 and new_hits >= max(1, (files_total + 1) // 2)
    path_ok = files_total >= 1 and files_ok >= max(1, files_total // 2)
    ok = content_ok and (path_ok or new_hits == files_total or (new_hits + old_hits) >= files_total)
    return {
        "ok": ok,
        "files_total": files_total,
        "files_in_diff": files_ok,
        "new_string_hits": new_hits,
        "old_string_hits": old_hits,
        "raw_diff_chars": len(diff),
        "reason": None if ok else "compressed_edits_mismatch_raw_diff",
    }


def feasibility_band(n_tools: int) -> str:
    if n_tools <= 30:
        return "<=30"
    if n_tools <= 40:
        return "31-40"
    if n_tools <= 50:
        return "41-50"
    return ">50"


def validate_one(path: Path, *, v3_resolved: bool | None, require_v3_fail: bool) -> dict[str, Any]:
    rec = json.loads(path.read_text(encoding="utf-8"))
    tid = rec.get("task_id") or path.stem
    messages = rec.get("messages") or []
    schema = validate_messages(messages)
    causal = causal_check(messages)
    patch = patch_preserved(tid, messages)

    raw_meta = {}
    mp = RAW / tid / "meta.json"
    if mp.is_file():
        raw_meta = json.loads(mp.read_text(encoding="utf-8"))
    elig = (raw_meta.get("eligibility") or {}) if raw_meta else {}
    gold_exposed = bool(elig.get("oracle_exposed") or rec.get("gold_exposed"))
    hidden = elig.get("hidden_resolved")
    if hidden is None:
        hidden = rec.get("hidden_resolved")
    if hidden is None:
        hidden = True  # only ingested if hidden pass historically

    n_tools = schema["n_tools"]
    band = feasibility_band(n_tools)

    acquisition_eligible = (
        (not require_v3_fail or v3_resolved is False)
        and hidden is not False
        and not gold_exposed
        and schema["ok"]
        and causal["ok"]
        and patch["ok"]
        and schema["n_edit"] >= 1
        and schema["n_submit"] >= 1
        and (RAW / tid).is_dir()
    )

    out = {
        "task_id": tid,
        "source": rec.get("source"),
        "role": rec.get("role"),
        "v3_resolved": v3_resolved,
        "gold_exposed": gold_exposed,
        "hidden_resolved": hidden,
        "tool_schema_valid": schema["ok"],
        "tool_schema_errors": schema["errors"][:20],
        "causally_valid": causal["ok"],
        "causal_errors": causal["errors"][:20],
        "causal_warnings": causal["warnings"][:10],
        "patch_preserved": patch["ok"],
        "patch_check": patch,
        "n_tools": n_tools,
        "feasibility_band": band,
        "n_edit": schema["n_edit"],
        "n_submit": schema["n_submit"],
        "n_pytest": schema["n_pytest"],
        "n_read": schema["n_read"],
        "n_search": schema["n_search"],
        "acquisition_eligible": acquisition_eligible,
        "raw_preserved": (RAW / tid).is_dir(),
    }
    # annotate record
    rec["validation"] = {
        k: out[k]
        for k in (
            "tool_schema_valid",
            "causally_valid",
            "patch_preserved",
            "hidden_resolved",
            "gold_exposed",
            "acquisition_eligible",
            "feasibility_band",
            "v3_resolved",
        )
    }
    rec["acquisition_eligible"] = acquisition_eligible
    path.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    return out


def main() -> None:
    pool_path = OUT / "acquisition_pool.json"
    v3_map: dict[str, bool] = {}
    require_v3_fail = False
    if pool_path.is_file():
        pool = json.loads(pool_path.read_text(encoding="utf-8"))
        for tid in pool.get("fail_tasks") or []:
            v3_map[tid] = False
        for tid in pool.get("pass_tasks") or []:
            v3_map[tid] = True
        require_v3_fail = True

    results = []
    for f in sorted(CMP.glob("*.json")):
        tid = f.stem
        results.append(
            validate_one(
                f,
                v3_resolved=v3_map.get(tid),
                require_v3_fail=require_v3_fail and tid in v3_map,
            )
        )

    # If pool exists, non-fail compressed should not remain — warn
    summary = {
        "n": len(results),
        "acquisition_eligible": sum(1 for r in results if r["acquisition_eligible"]),
        "schema_valid": sum(1 for r in results if r["tool_schema_valid"]),
        "causal_valid": sum(1 for r in results if r["causally_valid"]),
        "patch_preserved": sum(1 for r in results if r["patch_preserved"]),
        "hidden_resolved": sum(1 for r in results if r["hidden_resolved"] is not False),
        "bands": {},
        "ineligible": [r for r in results if not r["acquisition_eligible"]],
        "eligible_tasks": [r["task_id"] for r in results if r["acquisition_eligible"]],
    }
    from collections import Counter

    summary["bands"] = dict(Counter(r["feasibility_band"] for r in results))
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "causal_validation.json").write_text(
        json.dumps({"summary": summary, "results": results}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, default=str)[:2000])


if __name__ == "__main__":
    main()
