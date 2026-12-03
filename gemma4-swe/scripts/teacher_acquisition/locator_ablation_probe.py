#!/usr/bin/env python3
"""Locator/RCA ablation probe — no SFT, no full 48-sweep.

Runs blind teacher attempts with the revised locator priority and measures
localization/RCA quality. Gold is used ONLY offline for metrics.

Usage:
  # development probes
  python locator_ablation_probe.py --tasks fastapi_14258 fastapi_13920

  # 10–15 residue blind probe
  python locator_ablation_probe.py --from-pool --limit 15

Writes: results/teacher_acquisition_v1/locator_ablation_v1/
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIPE = HERE.parents[1]
PROJ = PIPE.parent
sys.path.insert(0, str(PROJ / "local_verify"))
sys.path.insert(0, str(PIPE / "scripts"))

from glm_structured.orchestrator import run_attempt  # noqa: E402
from glm_structured.repo_map import path_evidence_class  # noqa: E402
import glm_structured_pilot as pilot  # noqa: E402

OUT = PROJ / "results" / "teacher_acquisition_v1" / "locator_ablation_v1"
POOL = PIPE / "data" / "teacher_acquisition_v1" / "acquisition_pool.json"
REPORTS = PIPE / "data" / "teacher_acquisition_v1" / "reports"
TASKS_JSONL = PROJ / "gemma-4-developer-agent" / "tasks.jsonl"

# Development probes (gold-informed for debugging; marked explicitly).
DEV_PROBES = ["fastapi_14258", "fastapi_13920"]


def _load_task(tid: str) -> dict:
    with TASKS_JSONL.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("instance_id") == tid:
                return row
    raise SystemExit(f"unknown task {tid}")


def _gold_files(task: dict) -> list[str]:
    diff = task.get("patch") or ""
    files = []
    for m in re.finditer(r"^\+\+\+\s+b/(.+)$", diff, re.M):
        files.append(m.group(1).strip())
    if not files:
        for m in re.finditer(r"^diff --git a/(.+?) b/(.+)$", diff, re.M):
            files.append(m.group(2).strip())
    # normalize
    out = []
    for f in files:
        f = f.lstrip("./")
        if f and f not in out:
            out.append(f)
    return out


def _paths_from_phase(blob: dict | None) -> list[str]:
    if not blob:
        return []
    paths = []
    for key in ("likely_files", "files_to_modify"):
        for p in blob.get(key) or []:
            if isinstance(p, str):
                paths.append(p.split(":", 1)[0].strip().lstrip("./"))
    by = blob.get("evidence_by_class") or {}
    if isinstance(by, dict):
        for bucket in by.values():
            for item in bucket or []:
                if isinstance(item, str):
                    paths.append(item.split(":", 1)[0].strip().lstrip("./"))
    # evidence strings
    for item in blob.get("evidence") or []:
        if isinstance(item, str) and ".py" in item:
            paths.append(item.split(":", 1)[0].strip().lstrip("./"))
    # dedupe preserve order
    seen = set()
    out = []
    for p in paths:
        if p and p not in seen:
            seen.add(p)
            out.append(p)
    return out


def _read_share_docs(raw_path: Path) -> dict:
    n_read = n_docs = 0
    first_impl = None
    if not raw_path.is_file():
        return {"n_read": 0, "docs_src_read_share": None, "first_impl_read": None}
    for line in raw_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        ev = json.loads(line)
        if ev.get("type") != "tool" or ev.get("tool") != "read_file":
            continue
        args = ev.get("args") or {}
        path = str(args.get("path") or args.get("filepath") or "")
        if not path:
            continue
        n_read += 1
        if path_evidence_class(path) == "doc_example":
            n_docs += 1
        elif path_evidence_class(path) == "implementation" and first_impl is None:
            # only count pre-RCA if phase is locator*
            if str(ev.get("phase") or "").startswith("locator"):
                first_impl = path
    return {
        "n_read": n_read,
        "docs_src_read_share": round(n_docs / n_read, 4) if n_read else None,
        "first_impl_read": first_impl,
        "docs_reads": n_docs,
    }


def score_attempt(tid: str, attempt_dir: Path, task: dict, *, gold_informed: bool) -> dict:
    gold = _gold_files(task)
    gold_set = set(gold)
    meta = {}
    mp = attempt_dir / "metadata.json"
    if mp.is_file():
        meta = json.loads(mp.read_text(encoding="utf-8"))
    locator = meta.get("locator") or {}
    rca = meta.get("rca") or {}
    # phase results also in raw
    if not locator or not rca:
        raw = attempt_dir / "raw_trajectory.jsonl"
        if raw.is_file():
            for line in raw.read_text(encoding="utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                ev = json.loads(line)
                if ev.get("type") == "phase_result" and ev.get("phase") in {
                    "locator", "locator_continue",
                }:
                    locator = ev.get("result") or locator
                if ev.get("type") == "phase_result" and ev.get("phase") in {
                    "rca", "rca_continue",
                }:
                    rca = ev.get("result") or rca

    loc_files = _paths_from_phase(locator)
    rca_files = _paths_from_phase(rca)

    def recall_at(files: list[str], k: int) -> float:
        if not gold_set:
            return 0.0
        top = set(files[:k])
        return round(len(top & gold_set) / len(gold_set), 4)

    def hit_any(files: list[str], k: int) -> bool:
        return bool(gold_set and set(files[:k]) & gold_set)

    read_stats = _read_share_docs(attempt_dir / "raw_trajectory.jsonl")
    el = {}
    elp = attempt_dir / "eligibility.json"
    if elp.is_file():
        el = json.loads(elp.read_text(encoding="utf-8"))

    # Offline postmortem fields if present from a prior run — not required.
    post = {}
    # We don't run oracle postmortem here (keeps probe lean); optional later.

    return {
        "task_id": tid,
        "attempt": attempt_dir.name,
        "selection_gold_informed": gold_informed,
        "gold_files": gold,
        "locator_files": loc_files[:15],
        "rca_files": rca_files[:15],
        "gold_recall_at_5": recall_at(loc_files, 5),
        "gold_recall_at_10": recall_at(loc_files, 10),
        "gold_in_locator_top5": hit_any(loc_files, 5),
        "gold_in_locator_top10": hit_any(loc_files, 10),
        "implementation_evidence_locator": bool(
            (locator or {}).get("implementation_evidence_established")
        ),
        "implementation_evidence_rca": bool(
            (rca or {}).get("implementation_evidence_established")
        ),
        "rca_root_cause": (rca or {}).get("root_cause"),
        "docs_src_read_share": read_stats["docs_src_read_share"],
        "first_impl_read": read_stats["first_impl_read"],
        "n_read": read_stats["n_read"],
        "hidden_resolved": bool(el.get("blind_resolved") or el.get("blind_feedback_resolved")),
        "real_edit": el.get("real_edit"),
        "api_calls": (meta.get("metrics") or {}).get("api_calls") or meta.get("api_calls"),
        "runtime_seconds": meta.get("runtime_seconds"),
        "status": meta.get("status"),
        "model": meta.get("model") or os.environ.get("TEACHER_MODEL"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--from-pool", action="store_true",
                    help="Sample from need_fresh_teacher residue")
    ap.add_argument("--limit", type=int, default=15)
    ap.add_argument("--probes-only", action="store_true",
                    help="Only fastapi_14258 + fastapi_13920")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--model", default=os.environ.get(
        "TEACHER_MODEL", "nvidia/nemotron-3-ultra-550b-a55b"))
    ap.add_argument("--skip-proxy-check", action="store_true")
    ap.add_argument("--out", type=Path, default=OUT,
                    help="isolated output root; must be new for immutable evidence")
    ap.add_argument("--locator-variant", choices=["v2"], default="v2")
    args = ap.parse_args()

    os.environ["TEACHER_MODEL"] = args.model
    os.environ["LOCATOR_VARIANT"] = args.locator_variant
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refusing to append/overwrite non-empty experiment root: {out}")
    out.mkdir(parents=True, exist_ok=True)
    reports = out / "reports"
    reports.mkdir(parents=True, exist_ok=True)

    gold_informed: set[str] = set()
    if args.probes_only or not args.tasks and not args.from_pool:
        tasks = list(DEV_PROBES)
        gold_informed = set(DEV_PROBES)
    elif args.tasks:
        tasks = list(args.tasks)
        gold_informed = {t for t in tasks if t in DEV_PROBES}
    else:
        pool = json.loads(POOL.read_text(encoding="utf-8"))
        residue = list(pool.get("need_fresh_teacher") or [])
        # Prefer putting probes first, then residue (not gold-shape filtered).
        tasks = []
        for t in DEV_PROBES:
            if t in residue and t not in tasks:
                tasks.append(t)
                gold_informed.add(t)
        for t in residue:
            if t not in tasks:
                tasks.append(t)
            if len(tasks) >= args.limit:
                break

    if not args.skip_proxy_check:
        pilot.ensure_proxy(restart=False)

    # Persist provenance before the first teacher call. Gold labels are not
    # included in this manifest or passed into the solving prompts.
    def file_sha(path: Path) -> str:
        h = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
                h.update(block)
        return h.hexdigest()

    snap_dir = PROJ / "gemma-4-developer-agent" / "snapshots"
    snapshot_fps = {}
    for tid in tasks:
        snap = snap_dir / f"{tid}.tgz"
        if not snap.is_file():
            raise SystemExit(f"missing task snapshot; refusing teacher run: {snap}")
        snapshot_fps[tid] = {"path": str(snap.relative_to(PROJ)), "sha256": file_sha(snap), "size": snap.stat().st_size}
    git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJ, text=True).strip()
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=PROJ, text=True)
    manifest = {
        "experiment_id": out.name, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "purpose": "blind DEVELOPMENT locator/RCA ablation; not acquisition data",
        "locator_variant": args.locator_variant,
        "teacher_model": args.model, "task_ids": tasks,
        "selection_gold_informed": sorted(gold_informed), "gold_passed_to_solver": False,
        "task_snapshots": snapshot_fps,
        "git_commit": git_commit, "working_tree_dirty": bool(status),
        "working_tree_status_sha256": hashlib.sha256(status.encode()).hexdigest(),
        "role_prompt_sha256": file_sha(PROJ / "local_verify/glm_structured/roles.py"),
        "repo_map_sha256": file_sha(PROJ / "local_verify/glm_structured/repo_map.py"),
        "orchestrator_sha256": file_sha(PROJ / "local_verify/glm_structured/orchestrator.py"),
        "sandbox_sha256": file_sha(PROJ / "local_verify/glm_structured/sandbox.py"),
        "evaluator": "local_verify/glm_structured/evaluate.py or task hidden evaluator; exact result refs recorded per attempt",
        "pre_run": True,
    }
    (out / "manifest.pre_run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"locator ablation probe n={len(tasks)} model={args.model} out={out}")
    rows = []
    for tid in tasks:
        task = _load_task(tid)
        # Fresh attempt under ablation root (do not touch glm_fresh / glm53 trees).
        tid_dir = out / tid
        tid_dir.mkdir(parents=True, exist_ok=True)
        existing = sorted(
            tid_dir.glob("attempt_*"),
            key=lambda p: int(p.name.split("_")[1]),
        )
        n = (int(existing[-1].name.split("_")[1]) + 1) if existing else 1
        attempt_dir = tid_dir / f"attempt_{n}"
        print(f"=== {tid} attempt_{n} gold_informed={tid in gold_informed} ===", flush=True)
        t0 = time.time()
        try:
            run_attempt(
                task=task,
                attempt=n,
                results_root=out,
                mode="blind_independent",
            )
        except Exception as e:
            print(f"FAILED {tid}: {e}", flush=True)
            attempt_dir.mkdir(parents=True, exist_ok=True)
            (attempt_dir / "probe_error.txt").write_text(str(e), encoding="utf-8")
        dt = time.time() - t0
        row = score_attempt(
            tid, attempt_dir, task, gold_informed=(tid in gold_informed),
        )
        row["wall_seconds"] = round(dt, 1)
        rows.append(row)
        (attempt_dir / "probe_metrics.json").write_text(
            json.dumps(row, indent=2) + "\n", encoding="utf-8"
        )
        print(
            f"  top5_hit={row['gold_in_locator_top5']} recall@5={row['gold_recall_at_5']} "
            f"docs_share={row['docs_src_read_share']} hidden={row['hidden_resolved']}",
            flush=True,
        )

    # Aggregate
    def avg(xs):
        xs = [x for x in xs if x is not None]
        return round(sum(xs) / len(xs), 4) if xs else None

    summary = {
        "n": len(rows),
        "model": args.model,
        "generator": f"locator_ablation_{args.locator_variant}",
        "gold_in_locator_top5_rate": avg([1.0 if r["gold_in_locator_top5"] else 0.0 for r in rows]),
        "gold_in_locator_top10_rate": avg([1.0 if r["gold_in_locator_top10"] else 0.0 for r in rows]),
        "mean_gold_recall_at_5": avg([r["gold_recall_at_5"] for r in rows]),
        "mean_docs_src_read_share": avg([r["docs_src_read_share"] for r in rows]),
        "implementation_evidence_locator_rate": avg(
            [1.0 if r["implementation_evidence_locator"] else 0.0 for r in rows]
        ),
        "implementation_evidence_rca_rate": avg(
            [1.0 if r["implementation_evidence_rca"] else 0.0 for r in rows]
        ),
        "hidden_pass": sum(1 for r in rows if r["hidden_resolved"]),
        "probe_rows": rows,
        "note": (
            "Gold used offline for metrics only. Tasks in selection_gold_informed "
            "are development probes; residue tasks are blind acquisition candidates."
        ),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (reports / "locator_ablation_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: summary[k] for k in summary if k != "probe_rows"}, indent=2))


if __name__ == "__main__":
    main()
