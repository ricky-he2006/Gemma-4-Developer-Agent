#!/usr/bin/env python3
"""CPU-only scorecard metrics + 120-task serial projection + complementarity.

Does not start/stop GPU jobs. Does not touch protected assets or Kaggle.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

R = Path(__file__).resolve().parents[2]
SCORECARDS = Path(__file__).resolve().parent
BRIEF = R / "MORNING_BRIEF.md"

# Kaggle serial wall-clock risk bands (hours for 120 tasks at mean sec/task).
SAFE_H = 9.5
BORDERLINE_H = 11.0


def patch_files(patch_text: str) -> set[str]:
    return set(re.findall(r"^(?:--- a/|\+\+\+ b/)(\S+)", patch_text or "", re.M))


def load_gold_files() -> dict[str, set[str]]:
    gold: dict[str, set[str]] = {}
    p = R / "gemma4-swe/data/splits/validation.jsonl"
    if not p.exists():
        return gold
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        gold[row["instance_id"]] = patch_files(row.get("patch", ""))
    return gold


def max_elapsed_s(obj: Any) -> float | None:
    best: float | None = None

    def walk(x: Any) -> None:
        nonlocal best
        if isinstance(x, dict):
            v = x.get("elapsed_s")
            if isinstance(v, (int, float)):
                best = v if best is None else max(best, float(v))
            for child in x.values():
                walk(child)
        elif isinstance(x, list):
            for child in x:
                walk(child)

    walk(obj)
    return best


def _count_tools(tdata: dict) -> int:
    fm = tdata.get("final_metrics") or {}
    tools = fm.get("total_tool_calls", fm.get("tool_calls", 0)) or 0
    if tools:
        return int(tools)
    tools = 0
    for s in tdata.get("steps") or []:
        if not isinstance(s, dict):
            continue
        tc = s.get("tool_calls")
        if isinstance(tc, list):
            tools += len(tc)
        elif isinstance(tc, dict):
            tools += 1
        extra = s.get("extra") or {}
        if isinstance(extra, dict) and isinstance(extra.get("tool_calls"), list):
            tools += len(extra["tool_calls"])
        msg = s.get("message") or {}
        if isinstance(msg, dict):
            parts = msg.get("content") or msg.get("parts") or []
            if isinstance(parts, list):
                tools += sum(
                    1
                    for p in parts
                    if isinstance(p, dict) and ("functionCall" in p or "function_call" in p)
                )
    return int(tools)


def analyze_panel(
    roots: list[Path],
    *,
    panel: str,
    gold: dict[str, set[str]] | None = None,
) -> dict:
    """Aggregate metrics from one or more run roots containing task_results.jsonl (+ traces/patches)."""
    gold = gold if gold is not None else load_gold_files()
    rows = []
    for root in roots:
        root = Path(root)
        # layout A: root/results/task_results.jsonl
        # layout B: root/task_results.jsonl
        candidates = [root / "results" / "task_results.jsonl", root / "task_results.jsonl"]
        tr = next((c for c in candidates if c.is_file()), None)
        if tr is None:
            continue
        base = tr.parent
        for line in tr.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            iid = r.get("instance_id") or r.get("task_id")
            if not iid:
                continue
            resolved = bool(r.get("resolved"))
            exit_code = r.get("test_exit_code")
            pfile = base / "patches" / f"{iid}.patch"
            ptext = pfile.read_text(errors="replace") if pfile.exists() else ""
            tfiles = patch_files(ptext)
            gfiles = gold.get(iid, set())
            right_file = bool(tfiles & gfiles) if tfiles and gfiles else False
            # ext16 may not be in validation gold — still count nonempty
            if panel == "ext16" and not gfiles:
                right_file = None  # unknown gold

            tfile = base / "traces" / f"trace_{iid}.json"
            tdata = json.loads(tfile.read_text()) if tfile.exists() else {}
            tools = _count_tools(tdata) if tdata else 0
            sec = max_elapsed_s(tdata) if tdata else None

            lfile = base / "logs" / f"{iid}.log"
            ltext = lfile.read_text(errors="replace") if lfile.exists() else ""
            combined = json.dumps(tdata) + "\n" + ltext + "\n" + str(r.get("error") or "")
            fee = ("FileEditError" in combined) or ("old_string not found" in combined)
            err = str(r.get("error") or "")
            err_l = err.lower()
            timeout = (
                r.get("error") == "agent_timeout"
                or "timed out" in err_l
                or "agent timed out" in ltext.lower()
                or "timeout" in err_l
            )
            # Agent/infra failures only (not ordinary pytest fail exit=1).
            budget_hit = ("exceeded" in err_l and ("turn" in err_l or "tool" in err_l or "budget" in err_l))
            bad_exit = exit_code in (2, 124) or timeout or budget_hit
            rows.append(
                {
                    "iid": iid,
                    "resolved": resolved,
                    "exit": exit_code,
                    "tools": tools,
                    "non_empty": len(ptext.strip()) > 0,
                    "rf": right_file,
                    "fee": fee,
                    "timeout": timeout,
                    "bad_exit": bool(bad_exit),
                    "sec": sec,
                    "panel": panel,
                }
            )

    n = len(rows)
    if n == 0:
        return {
            "panel": panel,
            "n": 0,
            "resolved": 0,
            "resolved_ids": [],
            "right_file_pct": None,
            "nonempty_pct": None,
            "file_edit_error": 0,
            "timeout_or_bad_exit": 0,
            "avg_tools": None,
            "mean_sec_task": None,
            "proj_120_hours": None,
            "proj_flag": "NO_DATA",
        }

    res_ids = [r["iid"] for r in rows if r["resolved"]]
    rf_known = [r for r in rows if r["rf"] is not None]
    rf_pct = (100.0 * sum(1 for r in rf_known if r["rf"]) / len(rf_known)) if rf_known else None
    ne_pct = 100.0 * sum(r["non_empty"] for r in rows) / n
    fee = sum(1 for r in rows if r["fee"])
    tox = sum(1 for r in rows if r["timeout"] or r["bad_exit"])
    avg_tools = sum(r["tools"] for r in rows) / n
    secs = [r["sec"] for r in rows if isinstance(r["sec"], (int, float))]
    mean_sec = (sum(secs) / len(secs)) if secs else None
    proj_h, flag = project_120(mean_sec)
    return {
        "panel": panel,
        "n": n,
        "resolved": len(res_ids),
        "resolved_ids": res_ids,
        "right_file_pct": rf_pct,
        "nonempty_pct": ne_pct,
        "file_edit_error": fee,
        "timeout_or_bad_exit": tox,
        "avg_tools": avg_tools,
        "mean_sec_task": mean_sec,
        "mean_sec_n": len(secs),
        "proj_120_hours": proj_h,
        "proj_flag": flag,
        "rows": rows,
    }


def project_120(mean_sec: float | None) -> tuple[float | None, str]:
    if mean_sec is None:
        return None, "NO_DATA"
    hours = mean_sec * 120 / 3600.0
    if hours <= SAFE_H:
        return hours, "SAFE"
    if hours <= BORDERLINE_H:
        return hours, "BORDERLINE"
    return hours, "CUTOFF_RISK"


def combine_panels(val: dict, ext: dict) -> dict:
    """Merge val32+ext16 for /48 totals and a pooled mean-sec projection."""
    v_ids = val.get("resolved_ids") or []
    e_ids = ext.get("resolved_ids") or []
    n = (val.get("n") or 0) + (ext.get("n") or 0)
    resolved = (val.get("resolved") or 0) + (ext.get("resolved") or 0)
    # pooled RF / NE / tools / fee / tox from row lists when present
    rows = (val.get("rows") or []) + (ext.get("rows") or [])
    if rows:
        rf_known = [r for r in rows if r["rf"] is not None]
        rf_pct = (100.0 * sum(1 for r in rf_known if r["rf"]) / len(rf_known)) if rf_known else None
        ne_pct = 100.0 * sum(r["non_empty"] for r in rows) / len(rows)
        fee = sum(1 for r in rows if r["fee"])
        tox = sum(1 for r in rows if r["timeout"] or r["bad_exit"])
        avg_tools = sum(r["tools"] for r in rows) / len(rows)
        secs = [r["sec"] for r in rows if isinstance(r["sec"], (int, float))]
        mean_sec = (sum(secs) / len(secs)) if secs else None
    else:
        rf_pct = val.get("right_file_pct")
        ne_pct = val.get("nonempty_pct")
        fee = (val.get("file_edit_error") or 0) + (ext.get("file_edit_error") or 0)
        tox = (val.get("timeout_or_bad_exit") or 0) + (ext.get("timeout_or_bad_exit") or 0)
        avg_tools = val.get("avg_tools")
        mean_sec = val.get("mean_sec_task")
    proj_h, flag = project_120(mean_sec)
    return {
        "panel": "combined48",
        "n": n,
        "resolved": resolved,
        "resolved_ids_val32": v_ids,
        "resolved_ids_ext16": e_ids,
        "right_file_pct": rf_pct,
        "nonempty_pct": ne_pct,
        "file_edit_error": fee,
        "timeout_or_bad_exit": tox,
        "avg_tools": avg_tools,
        "mean_sec_task": mean_sec,
        "proj_120_hours": proj_h,
        "proj_flag": flag,
    }


def fmt_pct(x: float | None) -> str:
    return "—" if x is None else f"{x:.1f}%"


def fmt_num(x: float | None, nd: int = 1) -> str:
    return "—" if x is None else f"{x:.{nd}f}"


def render_scorecard_md(meta: dict, val: dict, ext: dict, comb: dict) -> str:
    """Full schema scorecard markdown."""
    name = meta["name"]
    kaggle = meta.get("kaggle_public", "—")
    expected = meta.get("expected_kaggle", "—")
    status = meta.get("status", "")
    notes = meta.get("notes", "")
    package = meta.get("package", "")

    def block(title: str, d: dict, denom: str) -> str:
        res = d.get("resolved", 0)
        n = d.get("n", 0) or 0
        return "\n".join(
            [
                f"### {title}",
                "",
                "| Metric | Value |",
                "|---|---|",
                f"| Resolved | **{res}/{n if n else denom}** |",
                f"| Right File % | {fmt_pct(d.get('right_file_pct'))} |",
                f"| Non-Empty % | {fmt_pct(d.get('nonempty_pct'))} |",
                f"| FileEditError count | {d.get('file_edit_error', 0)} |",
                f"| Timeout / Exit≠0 count | {d.get('timeout_or_bad_exit', 0)} |",
                f"| Avg Tools | {fmt_num(d.get('avg_tools'))} |",
                f"| Mean Sec/Task | {fmt_num(d.get('mean_sec_task'))} |",
                f"| Projected 120-Task Serial Hours | {fmt_num(d.get('proj_120_hours'), 2)} (**{d.get('proj_flag', 'NO_DATA')}**) |",
                f"| Solved IDs | {', '.join(d.get('resolved_ids') or d.get('resolved_ids_val32') or []) or '—'} |",
            ]
        )

    # combined solved split
    comb_solved = (
        f"val32: {', '.join(comb.get('resolved_ids_val32') or []) or '—'}  \n"
        f"ext16: {', '.join(comb.get('resolved_ids_ext16') or []) or '—'}"
    )

    lines = [
        f"# Scorecard: `{name}`",
        "",
        f"_Generated {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')} (CPU audit). Protocol: local val32+ext16 unless noted._",
        "",
        "## Headline",
        "",
        "| Metric | Value | Notes |",
        "|---|---|---|",
        f"| Local val32 | **{val.get('resolved', 0)}/{val.get('n') or 32}** | |",
        f"| Local ext16 | **{ext.get('resolved', 0)}/{ext.get('n') or 16}** | |",
        f"| Local Total /48 | **{comb.get('resolved', 0)}/{comb.get('n') or 48}** | |",
        f"| Kaggle public | **{kaggle}** | {status} |",
        f"| Expected Kaggle | **{expected}** | |",
        f"| Combined Mean Sec/Task | {fmt_num(comb.get('mean_sec_task'))} | |",
        f"| Projected 120-Task Serial Hours | {fmt_num(comb.get('proj_120_hours'), 2)} | **{comb.get('proj_flag', 'NO_DATA')}** (SAFE≤9.5h, BORDERLINE 9.5–11.0h, CUTOFF_RISK>11.0h) |",
        "",
        block("val32", {**val, "resolved_ids": val.get("resolved_ids") or []}, "32"),
        "",
        block("ext16", {**ext, "resolved_ids": ext.get("resolved_ids") or []}, "16"),
        "",
        "### Total /48",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Resolved | **{comb.get('resolved', 0)}/{comb.get('n') or 48}** |",
        f"| Right File % | {fmt_pct(comb.get('right_file_pct'))} |",
        f"| Non-Empty % | {fmt_pct(comb.get('nonempty_pct'))} |",
        f"| FileEditError count | {comb.get('file_edit_error', 0)} |",
        f"| Timeout / Exit≠0 count | {comb.get('timeout_or_bad_exit', 0)} |",
        f"| Avg Tools | {fmt_num(comb.get('avg_tools'))} |",
        f"| Mean Sec/Task | {fmt_num(comb.get('mean_sec_task'))} |",
        f"| Projected 120-Task Serial Hours | {fmt_num(comb.get('proj_120_hours'), 2)} (**{comb.get('proj_flag', 'NO_DATA')}**) |",
        "",
        "**Solved (split):**",
        "",
        comb_solved,
        "",
        "## Package",
        "",
        package or "—",
        "",
        "## Notes",
        "",
        notes or "—",
        "",
    ]
    return "\n".join(lines)


def write_scorecard(path: Path, meta: dict, val: dict, ext: dict) -> dict:
    comb = combine_panels(val, ext)
    # strip heavy rows before JSON dump helpers
    val_light = {k: v for k, v in val.items() if k != "rows"}
    ext_light = {k: v for k, v in ext.items() if k != "rows"}
    path.write_text(render_scorecard_md(meta, val_light, ext_light, comb))
    payload = {"meta": meta, "val32": val_light, "ext16": ext_light, "combined": comb}
    path.with_suffix(".json").write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def append_morning_brief(section_title: str, body_md: str) -> None:
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    block = f"\n\n## {stamp} — {section_title}\n\n{body_md.rstrip()}\n"
    if BRIEF.exists():
        BRIEF.write_text(BRIEF.read_text() + block)
    else:
        BRIEF.write_text(f"# Morning Brief\n{block}")


def brief_snippet(payload: dict) -> str:
    m = payload["meta"]
    v, e, c = payload["val32"], payload["ext16"], payload["combined"]
    return "\n".join(
        [
            f"- Candidate: `{m['name']}`",
            f"- Local: val32 **{v.get('resolved', 0)}/{v.get('n') or 32}** | ext16 **{e.get('resolved', 0)}/{e.get('n') or 16}** | Total **{c.get('resolved', 0)}/{c.get('n') or 48}**",
            f"- RF {fmt_pct(c.get('right_file_pct'))} | NE {fmt_pct(c.get('nonempty_pct'))} | FEE {c.get('file_edit_error', 0)} | Timeout/Exit≠0 {c.get('timeout_or_bad_exit', 0)} | Avg tools {fmt_num(c.get('avg_tools'))}",
            f"- Mean Sec/Task {fmt_num(c.get('mean_sec_task'))} → **120-task serial {fmt_num(c.get('proj_120_hours'), 2)}h ({c.get('proj_flag')})**",
            f"- Kaggle public: **{m.get('kaggle_public', '—')}** | Expected: **{m.get('expected_kaggle', '—')}**",
            f"- Solved val32: {', '.join(c.get('resolved_ids_val32') or []) or '—'}",
            f"- Solved ext16: {', '.join(c.get('resolved_ids_ext16') or []) or '—'}",
            f"- Scorecard: `experiments/scorecards/{Path(m.get('card_file', m['name'] + '.md')).name}`",
        ]
    )


# ---------- corpus locations (read-only) ----------

CORPORA: dict[str, dict] = {
    "g001_challenger": {
        "meta": {
            "name": "G001 sft82 (submitted challenger)",
            "card_file": "g001_challenger.md",
            "kaggle_public": "PENDING (ref 59165460)",
            "expected_kaggle": "~0.05–0.08 (guess vs onpolicy 0.01 / clean59 0.08)",
            "status": "submitted",
            "package": "Bounded G001 `exp_G001_e4b_sft82`, 24/24/3min/30s at submit. Current on-disk challenger zip may be budget_28 — see budget_28 card.",
            "notes": "Phase0 locked bar 7/48 under Kaggle budgets.",
        },
        "val32_globs": [
            "results/improvement_program_v1/candidate_exp_G001_e4b_sft82_kaggle_val32_c*",
        ],
        "ext16_roots": [
            "experiments/exp_G002_rft_v2b/gate_g001_c0",
            "experiments/exp_G002_rft_v2b/gate_g001_c1",
            "experiments/exp_G002_rft_v2b/gate_g001_c2",
        ],
    },
    "g001_budget_28": {
        "meta": {
            "name": "G001 budget_28 (local promote)",
            "card_file": "g001_budget_28.md",
            "kaggle_public": "not submitted",
            "expected_kaggle": "≥ G001 PENDING (~0.05–0.08+)",
            "status": "local promote only",
            "package": "`submissions/exp_G001_budget_28` — 28/28/3.5min/30s + frozen G001 LoRA.",
            "notes": "Beat 7/48 → 8/48; promoted local challenger zip only.",
        },
        "val32_globs": [
            "results/improvement_program_v1/candidate_exp_G001_budget_28_val32_c*",
        ],
        "ext16_roots": [
            "experiments/exp_G001_budget_28/gate_c0",
            "experiments/exp_G001_budget_28/gate_c1",
            "experiments/exp_G001_budget_28/gate_c2",
        ],
    },
    "onpolicy_v2": {
        "meta": {
            "name": "e4b_ttc_arm4_3_onpolicy_v2",
            "card_file": "e4b_ttc_arm4_3_onpolicy_v2.md",
            "kaggle_public": 0.01,
            "expected_kaggle": "0.01 (matches bounded 5/48)",
            "status": "scored",
            "package": "Protected `submissions/e4b_ttc_arm4_3_onpolicy_v2` + `adapters/e4b_onpolicy_v2`. Loose bar 5/32 was budget-inflated.",
            "notes": "Optimize under 24/24/3/30; do not chase loose 5/32.",
        },
        "val32_globs": [
            "results/improvement_program_v1/candidate_exp_onpolicy_v2_kaggle_val32_c*",
        ],
        "ext16_roots": [
            "experiments/exp_G002_rft_v2_gate/results_onpolicy_c0",
            "experiments/exp_G002_rft_v2_gate/results_onpolicy_c1",
            "experiments/exp_G002_rft_v2_gate/results_onpolicy_c2",
        ],
    },
    "clean59": {
        "meta": {
            "name": "e4b_ttc_arm4_2_clean59",
            "card_file": "e4b_ttc_arm4_2_clean59.md",
            "kaggle_public": 0.08,
            "expected_kaggle": "0.08 (observed); refresh after /48",
            "status": "running / partial OK",
            "package": "`submissions/e4b_ttc_arm4_2_clean59` + `adapters/e4b_clean59_v1`; local clone `exp_clean59_kaggle08_local48`.",
            "notes": "Highest known public score; local /48 in flight.",
        },
        "val32_globs": [
            "results/improvement_program_v1/candidate_exp_clean59_kaggle08_local48_val32_c*",
        ],
        "ext16_roots": [
            "experiments/exp_clean59_kaggle08_local48/gate_c0",
            "experiments/exp_clean59_kaggle08_local48/gate_c1",
            "experiments/exp_clean59_kaggle08_local48/gate_c2",
        ],
        "summary_json": "experiments/exp_clean59_kaggle08_local48/summary.json",
    },
    "arm4_2": {
        "meta": {
            "name": "e4b_ttc_arm4_2",
            "card_file": "e4b_ttc_arm4_2.md",
            "kaggle_public": 0.05,
            "expected_kaggle": "0.05 (observed); refresh after /48",
            "status": "queued behind clean59",
            "package": "No-LoRA SequentialAgent; local clone `exp_arm4_2_kaggle05_local48`; budgets 24/24/3/30, sampling 0.1/0.4.",
            "notes": "dev91 12/91=13.2% is a different panel.",
        },
        "val32_globs": [
            "results/improvement_program_v1/candidate_exp_arm4_2_kaggle05_local48_val32_c*",
        ],
        "ext16_roots": [
            "experiments/exp_arm4_2_kaggle05_local48/gate_c0",
            "experiments/exp_arm4_2_kaggle05_local48/gate_c1",
            "experiments/exp_arm4_2_kaggle05_local48/gate_c2",
        ],
        "summary_json": "experiments/exp_arm4_2_kaggle05_local48/summary.json",
    },
}


def resolve_glob_dirs(patterns: list[str]) -> list[Path]:
    import glob

    out: list[Path] = []
    for pat in patterns:
        out.extend(Path(p) for p in sorted(glob.glob(str(R / pat))))
    # de-dupe preserving order
    seen = set()
    uniq = []
    for p in out:
        if p in seen:
            continue
        seen.add(p)
        uniq.append(p)
    return uniq


def build_candidate(key: str) -> dict | None:
    spec = CORPORA[key]
    gold = load_gold_files()
    val_dirs = resolve_glob_dirs(spec.get("val32_globs") or [])
    ext_dirs = [R / p for p in (spec.get("ext16_roots") or [])]
    val = analyze_panel(val_dirs, panel="val32", gold=gold)
    ext = analyze_panel(ext_dirs, panel="ext16", gold=gold)
    meta = dict(spec["meta"])
    if val["n"] == 0 and ext["n"] == 0:
        meta["status"] = meta.get("status", "") + " (no local rows yet)"
    elif val["n"] and val["n"] < 32:
        meta["status"] = f"partial val32 {val['n']}/32"
    card = SCORECARDS / meta["card_file"]
    payload = write_scorecard(card, meta, val, ext)
    return payload


def complementarity_matrix(payloads: dict[str, dict]) -> str:
    """Pairwise union/overlap for selection slots."""
    # use combined solved ids
    sets: dict[str, set[str]] = {}
    split: dict[str, dict[str, list[str]]] = {}
    for k, p in payloads.items():
        c = p["combined"]
        v = list(c.get("resolved_ids_val32") or [])
        e = list(c.get("resolved_ids_ext16") or [])
        sets[k] = set(v) | set(e)
        split[k] = {"val32": v, "ext16": e}

    lines = [
        "# Per-task complementarity & overlap (CPU)",
        "",
        f"_Generated {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}_",
        "",
        "## Solved task_ids by candidate",
        "",
    ]
    for k, sp in split.items():
        lines.append(f"### `{k}` — total {len(sets[k])}")
        lines.append(f"- val32 ({len(sp['val32'])}): {', '.join(sp['val32']) or '—'}")
        lines.append(f"- ext16 ({len(sp['ext16'])}): {', '.join(sp['ext16']) or '—'}")
        lines.append("")

    keys = list(sets.keys())
    lines += [
        "## Pairwise |A ∩ B| / |A ∪ B|",
        "",
        "| A | B | overlap | union | Jaccard |",
        "|---|---|---:|---:|---:|",
    ]
    for i, a in enumerate(keys):
        for b in keys[i + 1 :]:
            inter = sets[a] & sets[b]
            union = sets[a] | sets[b]
            jac = (len(inter) / len(union)) if union else 0.0
            lines.append(f"| {a} | {b} | {len(inter)} | {len(union)} | {jac:.2f} |")

    # Focus pairs for 2 Kaggle slots: no-LoRA × LoRA
    focus_a = [k for k in ("clean59", "arm4_2") if k in sets]
    focus_b = [k for k in ("g001_challenger", "g001_budget_28", "onpolicy_v2") if k in sets]
    lines += [
        "",
        "## Selection-slot coverage (no-LoRA × LoRA)",
        "",
        "| no-LoRA | LoRA | |A∪B| | |A∩B| | unique_A | unique_B |",
        "|---|---|---:|---:|---:|---:|",
    ]
    best = None
    for a in focus_a:
        for b in focus_b:
            inter = sets[a] & sets[b]
            union = sets[a] | sets[b]
            ua = len(sets[a] - sets[b])
            ub = len(sets[b] - sets[a])
            lines.append(f"| {a} | {b} | {len(union)} | {len(inter)} | {ua} | {ub} |")
            if best is None or len(union) > best[0]:
                best = (len(union), a, b, len(inter), ua, ub)
    if best:
        lines += [
            "",
            f"**Widest coverage so far:** `{best[1]}` ∪ `{best[2]}` = **{best[0]}** unique solves "
            f"(overlap {best[3]}; unique {best[4]}+{best[5]}).",
            "",
            "_Note: partial/in-flight candidates under-count until `/48` completes._",
            "",
        ]
    return "\n".join(lines)


def update_index(payloads: dict[str, dict]) -> None:
    rows = [
        "# Local vs Kaggle scorecards",
        "",
        "Local panels are **different**:",
        "- **val32** — 32 tasks, `fastapi` + `rich` (held-out)",
        "- **ext16** — 16 tasks, SWE-smith repo-disjoint (`pygments` / `click` / `charset_normalizer`)",
        "- **Total /48** — val32 + ext16 (no overlap)",
        "- **Kaggle public** — third hidden panel (not the same as either local panel)",
        "",
        "Full metrics live in each card + matching `.json`.",
        "",
        "| Candidate | val32 | ext16 | Total /48 | Mean Sec/Task | 120h proj | Flag | Kaggle | Expected | Card |",
        "|---|---:|---:|---:|---:|---:|---|---|---|---|",
    ]
    order = ["arm4_2", "clean59", "onpolicy_v2", "g001_challenger", "g001_budget_28"]
    for k in order:
        if k not in payloads:
            continue
        p = payloads[k]
        v, e, c, m = p["val32"], p["ext16"], p["combined"], p["meta"]
        rows.append(
            f"| `{m['name']}` | **{v.get('resolved', 0)}/{v.get('n') or 32}** | "
            f"**{e.get('resolved', 0)}/{e.get('n') or 16}** | "
            f"**{c.get('resolved', 0)}/{c.get('n') or 48}** | "
            f"{fmt_num(c.get('mean_sec_task'))} | {fmt_num(c.get('proj_120_hours'), 2)}h | "
            f"**{c.get('proj_flag')}** | **{m.get('kaggle_public')}** | {m.get('expected_kaggle')} | "
            f"[{m['card_file']}]({m['card_file']}) |"
        )
    rows += [
        "",
        "## Solved IDs (split by panel)",
        "",
        "| Candidate | val32 solved | ext16 solved |",
        "|---|---|---|",
    ]
    for k in order:
        if k not in payloads:
            continue
        p = payloads[k]
        c, m = p["combined"], p["meta"]
        rows.append(
            f"| `{m['name']}` | {', '.join(c.get('resolved_ids_val32') or []) or '—'} | "
            f"{', '.join(c.get('resolved_ids_ext16') or []) or '—'} |"
        )
    rows += [
        "",
        "## Calibration notes",
        "",
        "- SAFE ≤ 9.5h, BORDERLINE 9.5–11.0h, CUTOFF_RISK > 11.0h for projected 120-task serial wall-clock.",
        "- Public LB ≠ linear map of local panels; clean59 0/32+4/16=4/48 → 0.08 while arm4_2 3/32+3/16=6/48 → 0.05.",
        "- Complementarity: [COMPLEMENTARITY.md](COMPLEMENTARITY.md)",
        "",
    ]
    (SCORECARDS / "README.md").write_text("\n".join(rows))
