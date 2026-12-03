#!/usr/bin/env python3
"""Overnight 7-check skills-only ladder. Waits for prior GPU job. No Kaggle. No LoRA.

Does not touch:
  submission.zip, submission_e4b_best.zip, submission_e4b_challenger.zip (unless promote),
  submissions/exp_clean59_skills_repolens_patchcheck/, adapters/
Does not interrupt experiments/exp_clean59_skills_overnight/run_overnight.py.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import yaml

R = Path.cwd()
sys.path.insert(0, str(R / "experiments"))
sys.path.insert(0, str(R / "experiments/scorecards"))
sys.path.insert(0, str(R / "experiments/exp_ladder_b35_portable"))

import run_frozen_g001_ladder as L  # noqa: E402
import scorecard_lib as SC  # noqa: E402
import run_ladder as PL  # noqa: E402

OUT = R / "experiments/exp_clean59_skills_7checks_overnight"
OUT.mkdir(exist_ok=True)
CONTROL = R / "submissions/exp_clean59_skills_repolens_patchcheck"
CONTROL_SHA = (R / "experiments/exp_clean59_skills_ablations/step4_tree_sha256.txt").read_text().strip()
MODEL = "gemma-4-e4b-it-qat-w4a16-ct"
CHALLENGER_SHA = "ba0ba4c6b1349937f1eb29cad9baa10c7a738acc5a82f093494aeaec98223ff4"
VERIFY_SRC = OUT / "verify_7checks.py"
LOCATE_SRC = OUT / "locate_smart.py"
STEP4 = {
    "label": "exp_clean59_skills_repolens_patchcheck",
    "val32": 4,
    "ext16": 4,
    "total": 8,
    "file_edit_error": 22,
    "mean_sec_task": 179.72628278533617,
    "proj_120_hours": 5.990876092844539,
    "proj_flag": "SAFE",
    "ADK_VALIDATION": "OK",
    "sub": CONTROL,
}


def tree_sha(root: Path) -> str:
    h = hashlib.sha256()
    for f in sorted(x for x in root.rglob("*") if x.is_file()):
        h.update(str(f.relative_to(root)).encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def assert_control_untouched() -> None:
    got = tree_sha(CONTROL)
    assert got == CONTROL_SHA, (got, CONTROL_SHA)
    print("CONTROL_UNTOUCHED_OK", flush=True)


def assert_protected_core() -> None:
    fp = json.loads((R / "experiments/exp_G002_rft_v2/protected_fingerprints.json").read_text())
    for p, h in fp.items():
        assert L.sha(Path(p)) == h, p
    print("PROTECTED_OK", flush=True)


def assert_challenger(promoted: bool, new_sha: str | None) -> None:
    got = hashlib.sha256((R / "submission_e4b_challenger.zip").read_bytes()).hexdigest()
    if promoted:
        assert new_sha and got == new_sha
    else:
        assert got == CHALLENGER_SHA, got
    print("CHALLENGER_CHECK_OK", got[:16], flush=True)


def prior_overnight_busy() -> bool:
    # Do not interrupt EXP2 overnight runner or its children / vllm ladder
    r = subprocess.run(["pgrep", "-af", "exp_clean59_skills_overnight/run_overnight.py"], capture_output=True, text=True)
    if r.returncode == 0 and r.stdout.strip():
        return True
    r2 = subprocess.run(["pgrep", "-af", "vllm-e4b-ladder|run_external.py.*gate|exp_clean59_skills_bestof2"], capture_output=True, text=True)
    # vllm alone after overnight still counts as busy if overnight parent alive; if only defunct leftovers ignore
    if r.returncode == 0:
        return True
    # If overnight log not complete and docker ladder up from that job
    log = R / "experiments/exp_clean59_skills_overnight/overnight.log"
    if log.exists() and "OVERNIGHT_COMPLETE" not in log.read_text()[-8000:]:
        # still running if parent alive
        return subprocess.run(["pgrep", "-f", "exp_clean59_skills_overnight/run_overnight.py"], capture_output=True).returncode == 0
    return False


def wait_for_gpu_free(poll_s: int = 60) -> None:
    print("WAIT_FOR_PRIOR_OVERNIGHT_GPU", flush=True)
    while True:
        busy = subprocess.run(
            ["pgrep", "-f", "experiments/exp_clean59_skills_overnight/run_overnight.py"],
            capture_output=True,
        ).returncode == 0
        if not busy:
            # also wait until ladder container from that job is gone or stopped
            ps = subprocess.run(["docker", "ps", "--filter", "name=vllm-e4b-ladder", "--format", "{{.Names}}"], capture_output=True, text=True)
            if not ps.stdout.strip():
                print("GPU_FREE", flush=True)
                return
            # overnight may have left container; stop only if overnight parent is gone
            print("STOPPING_LEFTOVER_VLLM_AFTER_PRIOR", flush=True)
            subprocess.run(["docker", "stop", "vllm-e4b-ladder"], check=False)
            subprocess.run(["docker", "rm", "-f", "vllm-e4b-ladder"], check=False)
            print("GPU_FREE", flush=True)
            return
        print("PRIOR_STILL_RUNNING sleep", poll_s, flush=True)
        time.sleep(poll_s)


def clone_control(dest_name: str) -> Path:
    dest = R / "submissions" / dest_name
    for src in CONTROL.rglob("*"):
        if not src.is_file():
            continue
        rel = src.relative_to(CONTROL)
        if rel.parts and rel.parts[0] == "adapters":
            continue
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target)
    assert not (dest / "adapters").exists()
    for p in (dest / "sub_agents").glob("*.yaml"):
        text = re.sub(r"^adapter:\s+\S+\n", "", p.read_text(), flags=re.M)
        text = re.sub(r"model:\s+\S+", f"model: {MODEL}", text)
        assert "31b" not in text.lower()
        p.write_text(text)
    return dest


def assert_prompts_agent_sampling_untouched(sub: Path) -> None:
    for rel in [
        "prompts/baseline_solver.md",
        "prompts/escalation_solver.md",
        "prompts/system.md",
        "agent.yaml",
        "configs/sampling.yaml",
        "configs/sampling_escalation.yaml",
    ]:
        assert (sub / rel).read_bytes() == (CONTROL / rel).read_bytes(), rel


def build_o1() -> Path:
    sub = clone_control("exp_clean59_skills_7checks")
    assert_prompts_agent_sampling_untouched(sub)
    assert (sub / "eval_config.yaml").read_bytes() == (CONTROL / "eval_config.yaml").read_bytes()
    assert (sub / "skills/repolens/scripts/locate.py").read_bytes() == (
        CONTROL / "skills/repolens/scripts/locate.py"
    ).read_bytes()
    # ONLY upgrade verify.py
    dst = sub / "skills/patchcheck/scripts/verify.py"
    dst.write_text(VERIFY_SRC.read_text())
    # ascii
    assert dst.read_text().encode("ascii", "replace").decode("ascii") == dst.read_text()
    return sub


def build_o2(from_sub: Path) -> Path:
    # clone control then apply O1 verify + smart locate (or copy from O1)
    sub = clone_control("exp_clean59_skills_7checks_smartlocate")
    assert_prompts_agent_sampling_untouched(sub)
    shutil.copy2(from_sub / "skills/patchcheck/scripts/verify.py", sub / "skills/patchcheck/scripts/verify.py")
    # ONLY upgrade locate.py beyond O1
    (sub / "skills/repolens/scripts/locate.py").write_text(LOCATE_SRC.read_text())
    assert (sub / "eval_config.yaml").read_bytes() == (CONTROL / "eval_config.yaml").read_bytes()
    assert (sub / "agent.yaml").read_bytes() == (CONTROL / "agent.yaml").read_bytes()
    return sub


def build_o3(parent: Path, parent_label: str) -> Path:
    sub = clone_control("exp_clean59_skills_7checks_b40")
    # copy skills from parent (7checks or smartlocate)
    shutil.copy2(parent / "skills/patchcheck/scripts/verify.py", sub / "skills/patchcheck/scripts/verify.py")
    shutil.copy2(parent / "skills/repolens/scripts/locate.py", sub / "skills/repolens/scripts/locate.py")
    # prompts/agent/sampling must remain Step4
    assert_prompts_agent_sampling_untouched(sub)
    # ONLY eval_config
    (sub / "eval_config.yaml").write_text(
        yaml.safe_dump(
            {
                "evaluation": {
                    "max_time_minutes": 5.0,
                    "max_tool_calls": 40,
                    "max_turns": 40,
                    "timeout_seconds": 30,
                }
            },
            sort_keys=False,
        )
    )
    (OUT / "o3_parent.txt").write_text(parent_label + "\n")
    return sub


def beats_step4(s: dict) -> bool:
    if s.get("ADK_VALIDATION") != "OK" or s.get("proj_flag") != "SAFE":
        return False
    if s.get("proj_120_hours") is not None and s["proj_120_hours"] > 9.5:
        return False
    if s["ext16"] < 4:
        return False
    if s["total"] >= 9:
        return True
    if s["total"] == 8 and (s.get("file_edit_error") is not None) and s["file_edit_error"] < 22:
        return True
    return False


def better(a: dict, b: dict) -> dict:
    if a["total"] != b["total"]:
        return a if a["total"] > b["total"] else b
    fa, fb = a.get("file_edit_error") or 999, b.get("file_edit_error") or 999
    if fa != fb:
        return a if fa < fb else b
    ma, mb = a.get("mean_sec_task") or 9e9, b.get("mean_sec_task") or 9e9
    return a if ma <= mb else b


def eval_base(label: str, sub: Path) -> dict:
    from adk_submission import validate_directory

    validate_directory(sub)
    assert not (sub / "adapters").exists()
    blob = "\n".join(p.read_text() for p in sub.rglob("*.yaml"))
    assert "31b" not in blob.lower()
    assert MODEL in blob
    print("ADK_VALIDATION=OK", label, flush=True)
    step = OUT / label
    step.mkdir(exist_ok=True)
    for c in ("vllm-e4b-ladder", "vllm-e4b-clean59", "vllm-e4b-arm4-2"):
        subprocess.run(["docker", "rm", "-f", c], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    PL.start_vllm("vllm-e4b-ladder", None, None)
    time.sleep(3)
    act = PL.probe_base()
    (step / "activation.json").write_text(json.dumps(act, indent=2))
    v = PL.run_val32_base(label, f"submissions/{label}", "vllm-e4b-ladder", step)
    e = PL.run_ext16_base(label, sub, "vllm-e4b-ladder", step)
    subprocess.run(["docker", "stop", "vllm-e4b-ladder"], check=False)

    gold = SC.load_gold_files()
    latest = []
    for c in range(3):
        dirs = sorted((R / "results/improvement_program_v1").glob(f"candidate_{label}_val32_c{c}_*"))
        assert dirs, label
        latest.append(dirs[-1])
    val_m = SC.analyze_panel(latest, panel="val32", gold=gold)
    ext_m = SC.analyze_panel([step / f"gate_c{i}" for i in range(3)], panel="ext16", gold=gold)
    comb = SC.combine_panels(val_m, ext_m)
    meta = {
        "name": label,
        "card_file": f"{label}.md",
        "kaggle_public": "— (local 7checks overnight; no upload)",
        "expected_kaggle": "—",
        "status": f"skills-only no-LoRA; ADK_OK; 120h={comb.get('proj_flag')}",
        "package": str(sub),
        "notes": "prompts/agent/sampling untouched vs Step4; skills scripts only (+eval for b40)",
    }
    payload = SC.write_scorecard(R / "experiments/scorecards" / f"{label}.md", meta, val_m, ext_m)
    summary = {
        "label": label,
        "val32": v["resolved"],
        "ext16": e["resolved"],
        "total": v["resolved"] + e["resolved"],
        "solved_val32": v.get("ids"),
        "solved_ext16": e.get("ids"),
        "file_edit_error": comb.get("file_edit_error"),
        "mean_sec_task": comb.get("mean_sec_task"),
        "proj_flag": comb.get("proj_flag"),
        "proj_120_hours": comb.get("proj_120_hours"),
        "ADK_VALIDATION": "OK",
        "activation": act,
        "sub": sub,
        "combined_metrics": {k: comb[k] for k in comb if k != "rows"},
    }
    (step / "summary.json").write_text(json.dumps({k: summary[k] for k in summary if k != "sub"}, indent=2) + "\n")
    SC.append_morning_brief(f"7checks `{label}`", SC.brief_snippet(payload))
    print(
        "EXP_DONE",
        json.dumps({k: summary[k] for k in ("label", "val32", "ext16", "total", "file_edit_error", "proj_flag", "proj_120_hours")}, indent=2),
        flush=True,
    )
    return summary


def package_challenger(sub: Path, summary: dict) -> str:
    out = R / "submission_e4b_challenger.zip"
    if out.exists():
        out.unlink()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for dirpath, _, filenames in os.walk(sub):
            for fn in sorted(filenames):
                full = Path(dirpath) / fn
                rel = full.relative_to(sub)
                if rel.parts and rel.parts[0] == "adapters":
                    continue
                z.write(full, str(rel).replace("\\", "/"))
    h = hashlib.sha256(out.read_bytes()).hexdigest()
    (OUT / "challenger_promoted.json").write_text(
        json.dumps(
            {
                "candidate": summary["label"],
                "sha256": h,
                "combined": f"{summary['total']}/48",
                "val32": f"{summary['val32']}/32",
                "ext16": f"{summary['ext16']}/16",
                "file_edit_error": summary.get("file_edit_error"),
                "proj_120_hours": summary.get("proj_120_hours"),
                "kaggle_upload": False,
            },
            indent=2,
        )
        + "\n"
    )
    return h


def comparison_table(rows: list[dict]) -> str:
    lines = [
        "| Candidate | val32 | ext16 | Total /48 | FEE | Mean Sec | 120h | Flag |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for s in rows:
        ms = s.get("mean_sec_task")
        ph = s.get("proj_120_hours")
        ms_s = f"{ms:.1f}" if isinstance(ms, float) else "—"
        ph_s = f"{ph:.2f}h" if isinstance(ph, float) else str(ph)
        lines.append(
            f"| `{s['label']}` | {s['val32']}/32 | {s['ext16']}/16 | **{s['total']}/48** | "
            f"{s.get('file_edit_error')} | {ms_s} | {ph_s} | {s.get('proj_flag')} |"
        )
    return "\n".join(lines)


def main() -> None:
    assert_protected_core()
    assert_control_untouched()
    assert_challenger(False, None)
    wait_for_gpu_free(60)
    assert_protected_core()
    assert_control_untouched()
    assert_challenger(False, None)
    os.environ["KAGGLE_SANDBOX_DIR"] = L.SANDBOX

    from adk_submission import validate_directory

    results = {"step4": {k: STEP4[k] for k in STEP4 if k != "sub"}}

    print("=== O1 exp_clean59_skills_7checks ===", flush=True)
    o1 = build_o1()
    validate_directory(o1)
    r1 = eval_base("exp_clean59_skills_7checks", o1)
    results["O1"] = {k: r1[k] for k in r1 if k != "sub"}
    assert_control_untouched()
    assert_challenger(False, None)

    print("=== O2 exp_clean59_skills_7checks_smartlocate ===", flush=True)
    o2 = build_o2(o1)
    validate_directory(o2)
    r2 = eval_base("exp_clean59_skills_7checks_smartlocate", o2)
    results["O2"] = {k: r2[k] for k in r2 if k != "sub"}
    assert_control_untouched()
    assert_challenger(False, None)

    # O3 parent: better of O1/O2 if >=8 SAFE else O1
    parent = better(r1, r2)
    if parent["total"] < 8 or parent.get("proj_flag") != "SAFE":
        parent = r1
        parent_sub = o1
        parent_label = r1["label"]
    else:
        parent_sub = parent["sub"]
        parent_label = parent["label"]
    print("=== O3 parent", parent_label, parent["total"], "===", flush=True)
    o3 = build_o3(parent_sub, parent_label)
    validate_directory(o3)
    r3 = eval_base("exp_clean59_skills_7checks_b40", o3)
    results["O3"] = {k: r3[k] for k in r3 if k != "sub"}
    assert_control_untouched()

    pool = [STEP4, r1, r2, r3]
    best = STEP4
    for s in pool[1:]:
        best = better(best, s)

    promoted = False
    sha = None
    if best["label"] != STEP4["label"] and beats_step4(best):
        sha = package_challenger(best["sub"], best)
        promoted = True
        SC.append_morning_brief(
            f"PROMOTED 7checks `{best['label']}`",
            f"- sha256=`{sha}` **{best['total']}/48** ext16={best['ext16']}/16 FEE={best.get('file_edit_error')} SAFE — not uploaded\n",
        )
    else:
        print("NO_PROMOTE", best["label"], best["total"], best.get("ext16"), best.get("file_edit_error"), flush=True)

    table = comparison_table([STEP4, r1, r2, r3])
    print("==== COMPARISON ====\n" + table, flush=True)
    if sha:
        print("PROMOTED_SHA256", sha, flush=True)
    else:
        print(
            "CHALLENGER_UNCHANGED",
            hashlib.sha256((R / "submission_e4b_challenger.zip").read_bytes()).hexdigest(),
            flush=True,
        )

    SC.append_morning_brief(
        "7checks overnight comparison",
        table
        + f"\n\n- Best: `{best['label']}` {best['total']}/48 FEE={best.get('file_edit_error')}; promoted={promoted}\n"
        + "- Gate: >=9/48+ext16>=4 OR 8/48+ext16>=4+FEE<22; SAFE<=9.5h; no Kaggle upload\n"
        + "- prompts/agent/sampling untouched vs Step4 for all three packages\n",
    )

    payloads = {}
    for lab in [
        STEP4["label"],
        "exp_clean59_skills_7checks",
        "exp_clean59_skills_7checks_smartlocate",
        "exp_clean59_skills_7checks_b40",
    ]:
        p = R / "experiments/scorecards" / f"{lab}.json"
        if p.exists():
            payloads[lab] = json.loads(p.read_text())
    if payloads:
        (R / "experiments/scorecards/COMPLEMENTARITY.md").write_text(SC.complementarity_matrix(payloads))

    (OUT / "summary.json").write_text(
        json.dumps(
            {
                "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "results": results,
                "best": {k: best[k] for k in best if k != "sub"},
                "promoted": promoted,
                "sha256": sha,
                "kaggle_upload": False,
            },
            indent=2,
        )
        + "\n"
    )
    assert_control_untouched()
    assert_protected_core()
    assert_challenger(promoted, sha)
    print("SEVENCHECKS_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
