#!/usr/bin/env python3
"""Gold-only offline old/new locator ranking analysis for 12 DEV probes."""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT
PIPE = ROOT / "gemma4-swe"
TASK_FILE = PROJECT / "gemma-4-developer-agent/tasks.jsonl"
SNAPSHOTS = PROJECT / "gemma-4-developer-agent/snapshots"
OLD_MAP_ROOT = PROJECT / "results/glm53_nim_teacher_v2"
OUT = PIPE / "data/improvement_program_v1/locator_rankings_extended.json"
TASK_IDS = [
    "fastapi_13786", "fastapi_14099", "fastapi_14186", "fastapi_14262",
    "fastapi_14266", "fastapi_14371", "fastapi_14448", "fastapi_14479",
    "fastapi_14512", "fastapi_14605", "fastapi_14609", "fastapi_14953",
]


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def gold_files(task: dict) -> list[str]:
    patch = task.get("patch") or ""
    files = re.findall(r"^\+\+\+\s+b/(.+)$", patch, re.M)
    if not files:
        files = [b for _, b in re.findall(r"^diff --git a/(.+?) b/(.+)$", patch, re.M)]
    return list(dict.fromkeys(x.strip().lstrip("./") for x in files if x.strip()))


def top_paths(mp: dict | None) -> list[str]:
    if not mp:
        return []
    return [x.split(" (kw_hits=", 1)[0].strip() for x in mp.get("keyword_file_matches") or []]


def reciprocal_rank(order: list[str], targets: set[str]) -> float:
    ranks = [i + 1 for i, p in enumerate(order) if p in targets]
    return 1 / min(ranks) if ranks else 0.0


def metrics(order: list[str], gold: list[str], classes: dict[str, str]) -> dict:
    target = set(gold)
    implementation = {p for p in target if classes.get(p) == "IMPLEMENTATION"}
    docs = {p for p in target if classes.get(p) == "DOC/EXAMPLE"}
    tests = {p for p in target if classes.get(p) == "TEST"}
    out = {
        "gold_files": gold,
        "gold_implementation_files": sorted(implementation),
        "gold_doc_example_files": sorted(docs),
        "gold_test_files": sorted(tests),
        "ranking_top10": order[:10],
        "first_gold_rank": min([i + 1 for i, p in enumerate(order) if p in target], default=None),
        "first_implementation_rank": min([i + 1 for i, p in enumerate(order) if p in implementation], default=None),
        "implementation_mrr": reciprocal_rank(order, implementation),
        "any_gold_mrr": reciprocal_rank(order, target),
        "any_gold_file_hit_at_k": {str(k): bool(set(order[:k]) & target) for k in (1, 3, 5, 10)},
        "all_gold_files_hit_at_k": {str(k): bool(target) and target <= set(order[:k]) for k in (1, 3, 5, 10)},
        "any_implementation_hit_at_k": {str(k): bool(set(order[:k]) & implementation) for k in (1, 3, 5, 10)},
        "all_implementation_files_hit_at_k": {str(k): bool(implementation) and implementation <= set(order[:k]) for k in (1, 3, 5, 10)},
        "implementation_file_recall_at_k": {str(k): (len(set(order[:k]) & implementation) / len(implementation) if implementation else None) for k in (1, 3, 5, 10)},
        "doc_example_file_recall_at_k": {str(k): (len(set(order[:k]) & docs) / len(docs) if docs else None) for k in (1, 3, 5, 10)},
        "test_file_recall_at_k": {str(k): (len(set(order[:k]) & tests) / len(tests) if tests else None) for k in (1, 3, 5, 10)},
        "any_doc_test_gold_hit_at_k": {str(k): bool(set(order[:k]) & (docs | tests)) for k in (1, 3, 5, 10)},
        "all_file_recall_at_k": {str(k): (len(set(order[:k]) & target) / len(target) if target else None) for k in (1, 3, 5, 10)},
        "docs_src_share_top5": (sum(p.startswith("docs_src/") for p in order[:5]) / len(order[:5])) if order[:5] else None,
        "package_library_share_top5": (sum(classes.get(p) == "IMPLEMENTATION" for p in order[:5]) / len(order[:5])) if order[:5] else None,
        "tests_share_top5": (sum(classes.get(p) == "TEST" for p in order[:5]) / len(order[:5])) if order[:5] else None,
        "top5_category_counts": {c: sum(classes.get(p) == c for p in order[:5]) for c in ("IMPLEMENTATION", "TEST", "DOC/EXAMPLE", "OTHER")},
    }
    return out


def summarize(rows: list[dict], version: str) -> dict:
    selected = [r["versions"][version] for r in rows]
    def avg(path):
        vals=[]
        for r in selected:
            x=r
            for k in path: x=x[k]
            if x is not None: vals.append(x)
        return sum(vals)/len(vals) if vals else None
    def rate(path):
        vals=[]
        for r in selected:
            x=r
            for k in path: x=x[k]
            vals.append(bool(x))
        return sum(vals)/len(vals) if vals else None
    return {
        "n": len(selected),
        "mean_implementation_mrr": avg(("implementation_mrr",)),
        "mean_any_gold_mrr": avg(("any_gold_mrr",)),
        "implementation_file_recall_at_k": {str(k): avg(("implementation_file_recall_at_k", str(k))) for k in (1,3,5,10)},
        "doc_example_file_recall_at_k": {str(k): avg(("doc_example_file_recall_at_k", str(k))) for k in (1,3,5,10)},
        "test_file_recall_at_k": {str(k): avg(("test_file_recall_at_k", str(k))) for k in (1,3,5,10)},
        "all_file_recall_at_k": {str(k): avg(("all_file_recall_at_k", str(k))) for k in (1,3,5,10)},
        "any_gold_task_hit_rate_at_k": {str(k): rate(("any_gold_file_hit_at_k", str(k))) for k in (1,3,5,10)},
        "all_gold_task_hit_rate_at_k": {str(k): rate(("all_gold_files_hit_at_k", str(k))) for k in (1,3,5,10)},
        "any_implementation_task_hit_rate_at_k": {str(k): rate(("any_implementation_hit_at_k", str(k))) for k in (1,3,5,10)},
        "all_implementation_task_hit_rate_at_k": {str(k): rate(("all_implementation_files_hit_at_k", str(k))) for k in (1,3,5,10)},
        "mean_docs_src_share_top5": avg(("docs_src_share_top5",)),
        "mean_package_library_share_top5": avg(("package_library_share_top5",)),
        "mean_tests_share_top5": avg(("tests_share_top5",)),
    }


def main():
    sys.path.insert(0, str(PROJECT / "local_verify"))
    from glm_structured.repo_map import build_repo_map_from_snapshot, path_evidence_class
    tasks = {}
    for line in TASK_FILE.read_text(encoding="utf-8").splitlines():
        if line.strip():
            item = json.loads(line)
            if item.get("instance_id") in TASK_IDS:
                tasks[item["instance_id"]] = item
    rows=[]
    for tid in TASK_IDS:
        task=tasks[tid]
        snap=SNAPSHOTS/f"{tid}.tgz"
        oldp=OLD_MAP_ROOT/tid/"attempt_1/repo_map.json"
        old=json.loads(oldp.read_text()) if oldp.is_file() else None
        new=build_repo_map_from_snapshot(snap, task.get("problem_statement") or "")
        gold=gold_files(task)
        all_paths=set(gold)|set(top_paths(old))|set(top_paths(new))
        classes={p:path_evidence_class(p) for p in all_paths}
        # Normalize repo_map's labels to the categories in this report.
        classes={p:("DOC/EXAMPLE" if c in {"doc_example","docs","doc"} else "TEST" if c in {"test","tests"} else "IMPLEMENTATION" if c in {"implementation","source"} else "OTHER") for p,c in classes.items()}
        versions={}
        for name,mp in (("old",old),("new",new)):
            versions[name]=metrics(top_paths(mp),gold,classes)
            versions[name]["map_sha256"]=sha(oldp) if name=="old" and oldp.is_file() else hashlib.sha256(json.dumps(mp,sort_keys=True).encode()).hexdigest() if mp else None
        kinds=sorted({classes[p] for p in gold})
        rows.append({"task_id":tid,"selection_gold_informed":False,"gold_evaluator_only":True,"snapshot_sha256":sha(snap),"gold_task_kinds":kinds,"has_gold_docs_or_tests":bool({"DOC/EXAMPLE","TEST"}&set(kinds)),"versions":versions})
    doc_test=[r for r in rows if r["has_gold_docs_or_tests"]]
    out={
        "experiment":"locator_rankings_extended_offline",
        "purpose":"Offline ranking-only evaluation; gold read after map construction and never passed to solver.",
        "task_ids":TASK_IDS,
        "selection_gold_informed":False,
        "source_hashes":{"repo_map_py":sha(PROJECT/"local_verify/glm_structured/repo_map.py")},
        "summaries":{"old":summarize(rows,"old"),"new":summarize(rows,"new")},
        "doc_or_test_gold_task_count":len(doc_test),
        "pure_doc_or_test_gold_task_count":sum(not r["versions"]["new"]["gold_implementation_files"] for r in rows if r["has_gold_docs_or_tests"]),
        "doc_or_test_task_hit_rates_top5":{
            v: sum(r["versions"][v]["any_gold_file_hit_at_k"]["5"] for r in doc_test)/len(doc_test) if doc_test else None for v in ("old","new")
        },
        "doc_or_test_file_hit_rates_top5":{
            v: sum(r["versions"][v]["any_doc_test_gold_hit_at_k"]["5"] for r in doc_test)/len(doc_test) if doc_test else None for v in ("old","new")
        },
        "doc_or_test_gold_file_recall_top5":{
            v: (sum((r["versions"][v]["all_file_recall_at_k"]["5"] or 0) for r in doc_test)/len(doc_test) if doc_test else None) for v in ("old","new")
        },
        "rows":rows,
        "limitations":["This measures ranking only, not files actually read, RCA quality, patch correctness, or hidden PASS.","Old map files come from historical runs with incomplete runtime provenance.","The 12 tasks were outcome-enriched DEVELOPMENT diagnostics, though gold did not influence selection."]
    }
    OUT.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"summaries":out["summaries"],"doc_or_test_gold_task_count":len(doc_test),"pure_doc_or_test_gold_task_count":out["pure_doc_or_test_gold_task_count"],"doc_or_test_task_hit_rates_top5":out["doc_or_test_task_hit_rates_top5"],"doc_or_test_file_hit_rates_top5":out["doc_or_test_file_hit_rates_top5"]},indent=2))
    print(f"wrote {OUT}")


if __name__=="__main__": main()
