#!/usr/bin/env python3
"""Offline gold-only metrics for old and corrected deterministic repo maps.

Gold is read only after candidate maps are created and never passed to a solver.
The output is diagnostic evidence, not teacher training data.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT.parent
TASKS = PROJECT / "gemma-4-developer-agent/tasks.jsonl"
SNAPS = PROJECT / "gemma-4-developer-agent/snapshots"
OLD_MAPS = PROJECT / "results/glm53_nim_teacher_v2"
OUT = ROOT / "data/improvement_program_v1/locator_map_ablation_offline_v2.json"
TASK_IDS = [
    "fastapi_13786", "fastapi_14099", "fastapi_14186", "fastapi_14262",
    "fastapi_14266", "fastapi_14371", "fastapi_14448", "fastapi_14479",
    "fastapi_14512", "fastapi_14605", "fastapi_14609", "fastapi_14953",
]


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def gold_files(task: dict) -> list[str]:
    patch = task.get("patch") or ""
    files = re.findall(r"^\+\+\+\s+b/(.+)$", patch, re.M)
    if not files:
        files = [b for _, b in re.findall(r"^diff --git a/(.+?) b/(.+)$", patch, re.M)]
    return list(dict.fromkeys(x.strip().lstrip("./") for x in files if x.strip()))


def task_rows() -> dict[str, dict]:
    out = {}
    for line in TASKS.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if row.get("instance_id") in TASK_IDS:
                out[row["instance_id"]] = row
    return out


def path_from_hit(hit: str) -> str:
    return hit.split(" (kw_hits=", 1)[0].strip()


def classify(path: str, mp: dict) -> str:
    rel = path.replace("\\", "/").lstrip("./")
    parts = rel.split("/")
    if any(p == "docs_src" or p.startswith("docs") or p in {"docs", "examples", "tutorials"} for p in parts):
        return "DOC/EXAMPLE"
    if any(p in {"tests", "test", "testing", "spec"} for p in parts) or Path(rel).name.startswith("test_") or Path(rel).name.endswith("_test.py"):
        return "TEST"
    roots = set(mp.get("important_source_directories") or [])
    if parts and parts[0] in roots:
        return "IMPLEMENTATION"
    return "OTHER"


def ranking(mp: dict, *, version: str) -> list[str]:
    if version == "v1":
        return [path_from_hit(x) for x in mp.get("keyword_file_matches") or []]
    return [path_from_hit(x) for x in mp.get("keyword_file_matches") or []]


def measure(mp: dict, gold: list[str], version: str) -> dict:
    order = ranking(mp, version=version)
    gold_set = set(gold)
    impl_gold = {p for p in gold if classify(p, mp) == "IMPLEMENTATION"}

    def recall(items: list[str], wanted: set[str], k: int) -> float | None:
        if not wanted:
            return None
        return len(set(items[:k]) & wanted) / len(wanted)

    rank_by_path = {p: i + 1 for i, p in enumerate(order)}
    impl_rank = min((rank_by_path[p] for p in impl_gold if p in rank_by_path), default=None)
    top10 = order[:10]
    return {
        "generator": mp.get("generator", version),
        "top_ranked_files": order[:10],
        "gold_recall_at_5": recall(order, gold_set, 5),
        "gold_recall_at_10": recall(order, gold_set, 10),
        "gold_implementation_recall_at_5": recall(order, impl_gold, 5),
        "gold_implementation_recall_at_10": recall(order, impl_gold, 10),
        "first_gold_implementation_rank": impl_rank,
        "docs_src_fraction_top10": (sum(p.startswith("docs_src/") for p in top10) / len(top10)) if top10 else None,
        "map_file_counts": {
            "total": len(mp.get("files") or []),
            "implementation": sum(classify(x.get("path", ""), mp) == "IMPLEMENTATION" for x in mp.get("files") or []),
            "test": sum(classify(x.get("path", ""), mp) == "TEST" for x in mp.get("files") or []),
            "docs_src": sum(str(x.get("path", "")).startswith("docs_src/") for x in mp.get("files") or []),
        },
    }


def mean(rows: list[dict], key: str) -> float | None:
    vals = [r[key] for r in rows if r.get(key) is not None]
    return sum(vals) / len(vals) if vals else None


def main() -> None:
    sys.path.insert(0, str(PROJECT / "local_verify"))
    from glm_structured.repo_map import build_repo_map_from_snapshot
    rejected_ranker_path = PROJECT / "results/improvement_program_v1/locator_rank_v3_rejected.py"
    spec = importlib.util.spec_from_file_location("rejected_locator_ranker", rejected_ranker_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load archived rejected ranker for reproducible comparison")
    rejected_ranker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rejected_ranker)
    rank_repo_map_v3 = rejected_ranker.rank_repo_map_v3

    tasks = task_rows()
    records = []
    for tid in TASK_IDS:
        task = tasks[tid]
        old_path = OLD_MAPS / tid / "attempt_1/repo_map.json"
        old = json.loads(old_path.read_text()) if old_path.is_file() else None
        fixed_v2 = build_repo_map_from_snapshot(SNAPS / f"{tid}.tgz", task.get("problem_statement") or "")
        fixed_v3 = rank_repo_map_v3(fixed_v2)
        gold = gold_files(task)
        versions = {}
        for name, mp in (("historical_v1", old), ("corrected_v2", fixed_v2), ("corrected_v3", fixed_v3)):
            versions[name] = measure(mp, gold, name) if mp else None
        records.append({
            "task_id": tid, "split": "DEVELOPMENT", "selection_gold_informed": False,
            "gold_used_only_for_offline_metrics": True, "gold_files": gold,
            "old_map_path": str(old_path.relative_to(PROJECT)) if old else None,
            "old_map_sha256": sha(old_path) if old else None,
            "snapshot_sha256": sha(SNAPS / f"{tid}.tgz"),
            "versions": versions,
        })
    summaries = {}
    for name in ("historical_v1", "corrected_v2", "corrected_v3"):
        rows = [r["versions"][name] for r in records if r["versions"][name] is not None]
        summaries[name] = {
            "n": len(rows),
            "mean_gold_recall_at_5": mean(rows, "gold_recall_at_5"),
            "mean_gold_recall_at_10": mean(rows, "gold_recall_at_10"),
            "mean_gold_implementation_recall_at_5": mean(rows, "gold_implementation_recall_at_5"),
            "mean_gold_implementation_recall_at_10": mean(rows, "gold_implementation_recall_at_10"),
            "mean_first_gold_implementation_rank": mean(rows, "first_gold_implementation_rank"),
            "mean_docs_src_fraction_top10": mean(rows, "docs_src_fraction_top10"),
        }
    out = {
        "experiment": "locator_map_ablation_offline_v2",
        "purpose": "offline ranking comparison only; no teacher/agent execution and no gold sent to a solver",
        "selection_gold_informed": False,
        "task_ids": TASK_IDS,
        "source_hashes": {
            "repo_map_py": sha(PROJECT / "local_verify/glm_structured/repo_map.py"),
            "rank_v3_rejected_py": sha(rejected_ranker_path),
        },
        "summaries": summaries,
        "rows": records,
        "limitations": [
            "Historical v1 maps are prior artifacts with runtime provenance not verified here.",
            "Metrics evaluate deterministic keyword rankings, not the teacher's final file choice or RCA.",
            "Corrected v2/v3 maps were generated without reading gold; gold was read only for these offline metrics.",
        ],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
