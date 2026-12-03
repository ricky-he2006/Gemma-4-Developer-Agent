#!/usr/bin/env python3
"""Offline gold-based shape and prior-attempt audit for the 48 DEV residue."""
from __future__ import annotations

import difflib
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PIPE = ROOT / "gemma4-swe"
TASKS = ROOT / "gemma-4-developer-agent/tasks.jsonl"
SNAPS = ROOT / "gemma-4-developer-agent/snapshots"
POOL = PIPE / "data/teacher_acquisition_v1/acquisition_pool.json"
OUT = PIPE / "data/improvement_program_v1/teacher_residue_offline_audit.json"
ATTEMPT_ROOTS = {
    "Nemotron_glm53_v2": ROOT / "results/glm53_nim_teacher_v2",
    "Nemotron_glm_fresh": ROOT / "results/teacher_acquisition_v1/glm_fresh",
    "DeepSeek": ROOT / "results/deepseek_v41_teacher_v1",
    "Codex": ROOT / "results/codex_teacher",
    "Qwen_clean": ROOT / "results/qwen_teacher_clean",
    "Qwen_web_assisted": ROOT / "results/qwen_teacher_web_assisted",
}


def sha(path: Path) -> str | None:
    if not path.is_file(): return None
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
    return h.hexdigest()


def load_tasks():
    return {d["instance_id"]:d for d in map(json.loads,TASKS.read_text().splitlines()) if d.get("instance_id")}


def gold_patch_info(patch: str) -> dict:
    files=[]
    sections=re.split(r"(?=^diff --git )",patch,flags=re.M)
    for section in sections:
        match=re.search(r"^diff --git a/(.+?) b/(.+)$",section,re.M)
        if not match: continue
        old,new=match.groups()
        ren=re.search(r"^rename from (.+)\nrename to (.+)$",section,re.M)
        if ren: old,new=ren.groups()
        files.append((old,new,"new file mode" in section,"deleted file mode" in section))
    if not files:
        for f in re.findall(r"^\+\+\+\s+b/(.+)$",patch,re.M): files.append((f,f,False,False))
    normalized=[]
    for old,new,is_add,is_delete in files:
        normalized.append({"old":old,"new":new,"rename":old!=new,"add":is_add,"delete":is_delete})
    plus=sum(1 for l in patch.splitlines() if l.startswith("+") and not l.startswith("+++"))
    minus=sum(1 for l in patch.splitlines() if l.startswith("-") and not l.startswith("---"))
    shape="file_operation_or_rename" if any(x["rename"] or x["add"] or x["delete"] for x in normalized) else "multi_file" if len(normalized)>1 else "tiny_single_file" if plus+minus<=10 else "moderate_single_file"
    return {"files":normalized,"unique_files":list(dict.fromkeys(x["new"] for x in normalized)),"file_count":len(set(x["new"] for x in normalized)),"added_lines":plus,"removed_lines":minus,"changed_lines":plus+minus,"shape":shape}


def topic_tags(problem: str, patch_info: dict) -> list[str]:
    text=problem.lower(); tags=[]
    patterns={
        "API_behavior":r"\b(api|endpoint|http|status code|request|response|route|parameter|header|cookie|auth|return value)\b",
        "typing_type_system":r"\b(type|typing|annotation|generic|mypy|pyright|type hint|typevar|typed dict|pydantic)\b",
        "compatibility":r"\b(compatib|backward|breaking change|deprecat|version|python 3\.|pydantic v[12])\b",
        "test_driven_edge_case":r"\b(test|regression|edge case|when .* empty|none|zero|multiple|nested|duplicate|unexpected)\b",
        "architectural":r"\b(refactor|architecture|design|abstraction|subsystem|protocol|middleware)\b",
    }
    for tag,pat in patterns.items():
        if re.search(pat,text): tags.append(tag)
    if patch_info["file_count"]>1 or patch_info["changed_lines"]>60: tags.append("architectural")
    if not tags: tags.append("other")
    return sorted(set(tags))


def attempt_dirs(root: Path, tid: str):
    folder=root/tid
    if not folder.is_dir(): return []
    return sorted((p for p in folder.glob("attempt_*") if p.is_dir()),key=lambda p:int(p.name.split("_")[-1]) if p.name.split("_")[-1].isdigit() else 0)


def parse_diff_paths(diff: str) -> tuple[list[str],int,int]:
    paths=[]
    for old,new in re.findall(r"^diff --git a/(.+?) b/(.+)$",diff,re.M):
        paths.append(new)
    if not paths:
        paths=re.findall(r"^\+\+\+\s+b/(.+)$",diff,re.M)
    plus=sum(1 for x in diff.splitlines() if x.startswith("+") and not x.startswith("+++"))
    minus=sum(1 for x in diff.splitlines() if x.startswith("-") and not x.startswith("---"))
    return list(dict.fromkeys(x.strip().lstrip("./") for x in paths)),plus,minus


def evaluate_attempt(root_name: str, path: Path, gold: dict, gold_lines: int) -> dict:
    meta_p=path/"metadata.json"; meta=json.loads(meta_p.read_text()) if meta_p.is_file() else {}
    elig_p=path/"eligibility.json"; eligibility=json.loads(elig_p.read_text()) if elig_p.is_file() else {}
    offline_p=path/"offline_gold_classification.json"; offline=json.loads(offline_p.read_text()) if offline_p.is_file() else {}
    diff_p=next((p for p in (path/"final.diff",path/"agent_patch.diff",path/"final.patch") if p.is_file()),None)
    diff=diff_p.read_text(errors="replace") if diff_p else ""
    teacher_paths,plus,minus=parse_diff_paths(diff)
    gset=set(gold["unique_files"]); overlap=sorted(set(teacher_paths)&gset)
    resolved=eligibility.get("resolved")
    status=str(meta.get("status") or "UNKNOWN")
    err=(path/"error.txt").read_text(errors="replace") if (path/"error.txt").is_file() else ""
    api_calls=meta.get("metrics",{}).get("api_calls")
    tool_calls=meta.get("metrics",{}).get("tool_calls")
    pytest_n=meta.get("metrics",{}).get("pytests")
    repairs=meta.get("metrics",{}).get("repairs")
    timeout="timeout" in status.lower() or "exceeded session timeout" in err.lower()
    infra= status.lower()=="error" and (not api_calls or any(x in err.lower() for x in ("connection", "http 410", "provider", "proxy", "timeout")))
    test_log=(path/"hidden_eval/pytest.log") if (path/"hidden_eval/pytest.log").is_file() else (path/"pytest.log")
    test_text=test_log.read_text(errors="replace") if test_log.is_file() else ""
    failed_tests=bool(re.search(r"\bfailed\b|ERRORS?\b|\bERROR\b",test_text,re.I))
    if infra: category="infrastructure_failure"
    elif timeout: category="timeout"
    elif not teacher_paths:
        category="no_patch_or_commit_RCA/localization_unresolved"
    elif gold["file_count"]>1 and overlap and len(overlap)<len(gset):
        category="incomplete_multi_file_fix"
    elif not overlap:
        category="wrong_localization"
    elif resolved is True:
        category="verified_success"
    elif failed_tests and (repairs is None or repairs==0):
        category="test_failure_not_repaired"
    else:
        category="correct_gold_file_localization_semantics_or_implementation_failure"
    overengineered=bool(teacher_paths and ((plus+minus)>max(80,5*max(1,gold_lines)) or len(teacher_paths)>max(4,gold["file_count"]+2)))
    if overengineered and category not in {"infrastructure_failure","timeout","verified_success"}:
        extra="heuristic_over_engineering"
    else: extra=None
    return {
        "teacher_source":root_name,"attempt_id":meta.get("attempt",path.name),"attempt_path":str(path.relative_to(ROOT)),
        "model":meta.get("model"),"status":status,"resolved":resolved,"runtime_seconds":meta.get("runtime_seconds"),
        "api_calls":api_calls,"tool_calls":tool_calls,"real_edit":eligibility.get("real_edit",meta.get("metrics",{}).get("real_edit")),
        "submitted":eligibility.get("submitted",meta.get("metrics",{}).get("submitted")),"pytest_calls":pytest_n,"repairs":repairs,
        "failed_tests_in_logs":failed_tests,"changed_files":teacher_paths,"changed_lines":plus+minus,
        "gold_file_overlap_evaluator_only":overlap,"gold_file_coverage_evaluator_only":len(overlap)/len(gset) if gset else None,
        "gold_files":gold["unique_files"],"existing_offline_label":offline.get("label"),"existing_offline_details":offline.get("details"),
        "primary_failure_category":category,"secondary_failure_category":extra,"infrastructure_error_text":err[:500] if infra else None,
        "diff_available":bool(diff_p),"diff_sha256":sha(diff_p) if diff_p else None,
    }


def main():
    sys.path.insert(0,str(ROOT/"local_verify"))
    from glm_structured.repo_map import build_repo_map_from_snapshot,path_evidence_class
    pool=json.loads(POOL.read_text()); ids=list(pool.get("need_fresh_teacher") or [])
    tasks=load_tasks(); rows=[]
    for tid in ids:
        task=tasks[tid]; patch=task.get("patch") or ""; info=gold_patch_info(patch)
        problem=task.get("problem_statement") or ""
        tags=topic_tags(problem,info)
        map_row={}
        oldp=ATTEMPT_ROOTS["Nemotron_glm53_v2"]/tid/"attempt_1/repo_map.json"
        snap=SNAPS/f"{tid}.tgz"
        if snap.is_file():
            new_map=build_repo_map_from_snapshot(snap,problem)
            impl_gold=[p for p in info["unique_files"] if path_evidence_class(p)=="implementation"]
            for label,mp in (("old",json.loads(oldp.read_text()) if oldp.is_file() else None),("new",new_map)):
                order=[x.split(" (kw_hits=",1)[0].strip() for x in (mp or {}).get("keyword_file_matches",[])]
                ranks={p:i+1 for i,p in enumerate(order)}
                map_row[label]={"any_gold_implementation_hit_at_5":any(p in ranks and ranks[p]<=5 for p in impl_gold),"best_gold_implementation_rank":min([ranks[p] for p in impl_gold if p in ranks],default=None),"top5":order[:5]}
        attempts=[]
        for src,root in ATTEMPT_ROOTS.items():
            for ap in attempt_dirs(root,tid):
                if (ap/"metadata.json").is_file(): attempts.append(evaluate_attempt(src,ap,info,info["changed_lines"]))
                else:
                    # Keep unstructured historical runs visible; outcome is UNKNOWN.
                    candidates=[p for p in ap.iterdir() if p.is_file()]
                    if candidates:
                        attempts.append({"teacher_source":src,"attempt_id":ap.name,"attempt_path":str(ap.relative_to(ROOT)),"status":"UNKNOWN (no metadata.json)","resolved":None,"primary_failure_category":"unclassified_missing_metadata","files_present":[p.name for p in candidates[:25]],"diff_available":any(p.name in {"final.diff","agent_patch.diff"} for p in candidates)})
        rows.append({"task_id":tid,"split":"DEVELOPMENT","gold_used_only_offline":True,"problem_statement":problem,"gold_task_shape":info,"topic_tags":tags,"old_vs_new_locator":{"source_hash_old":sha(oldp),"snapshot_sha256":sha(snap),**map_row},"teacher_attempts":attempts})
    categories=Counter(); shapes=Counter(); tags=Counter(); source_summary={}
    attempts_all=[]
    for r in rows:
        shapes[r["gold_task_shape"]["shape"]]+=1
        tags.update(r["topic_tags"])
        attempts_all.extend(r["teacher_attempts"])
    for a in attempts_all: categories[a.get("primary_failure_category","UNKNOWN")]+=1
    for src in ATTEMPT_ROOTS:
        xs=[a for a in attempts_all if a.get("teacher_source")==src]
        source_summary[src]={"attempt_count":len(xs),"task_count":len({r["task_id"] for r in rows if any(a.get("teacher_source")==src for a in r["teacher_attempts"])}),"primary_failure_categories":dict(Counter(a.get("primary_failure_category","UNKNOWN") for a in xs)),"metadata_count":sum(a.get("status")!="UNKNOWN (no metadata.json)" for a in xs)}
    new_help=[r["task_id"] for r in rows if (r.get("old_vs_new_locator",{}).get("new") or {}).get("any_gold_implementation_hit_at_5") and not (r.get("old_vs_new_locator",{}).get("old") or {}).get("any_gold_implementation_hit_at_5")]
    output={
        "experiment":"teacher_residue_offline_audit","n_development_residue_tasks":len(rows),
        "selection_gold_informed":True,"gold_passed_to_solver":False,
        "category_definitions":{"tiny_single_file":"one changed file and <=10 added+removed lines","moderate_single_file":"one changed file and >10 changed lines","multi_file":"more than one distinct gold file","file_operation_or_rename":"gold patch adds/deletes/renames files"},
        "gold_shape_counts":dict(shapes),"topic_tag_counts":dict(tags),
        "teacher_attempt_failure_counts":dict(categories),"teacher_sources":source_summary,
        "tasks_where_corrected_locator_top5_adds_gold_implementation_hit":new_help,
        "aggregate_insight":"New locator plausibility can only be claimed task-by-task where it raises a gold implementation file into top five. Attempts with submitted files outside gold targets indicate localization failure; attempts editing the correct gold file but failing remain semantic/implementation cases that locator alone is unlikely to repair. Missing/no-patch attempts do not provide enough evidence to choose between localization, RCA, and stopping policy.",
        "limitations":["Gold is used only in this offline evaluator analysis; no gold or derived labels are passed to a solver.","Teacher attempts are heterogeneous across model, scaffold, and evaluation provenance; failure counts are attempt-level, not independent task estimates.","Over-engineering is a screening heuristic based on patch size/file count, not a definitive RCA label.","Historical metadata is incomplete for some Codex/Qwen artifacts; those attempts remain unclassified."],
        "tasks":rows,
    }
    OUT.parent.mkdir(parents=True,exist_ok=True);OUT.write_text(json.dumps(output,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"gold_shape_counts":output["gold_shape_counts"],"topic_tag_counts":output["topic_tag_counts"],"teacher_attempt_failure_counts":output["teacher_attempt_failure_counts"],"teacher_sources":source_summary,"locator_added_hits":len(new_help),"out":str(OUT)},indent=2))


if __name__=="__main__": main()
