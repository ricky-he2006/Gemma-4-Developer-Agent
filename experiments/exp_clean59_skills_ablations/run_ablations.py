#!/usr/bin/env python3
"""4 single-variable no-LoRA skills ablations vs Step4 control. No auto Kaggle upload.

Does NOT modify submissions/exp_clean59_skills_repolens_patchcheck/ (control).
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

OUT = R / "experiments/exp_clean59_skills_ablations"
OUT.mkdir(exist_ok=True)
CONTROL = R / "submissions/exp_clean59_skills_repolens_patchcheck"
CONTROL_SHA = (OUT / "step4_tree_sha256.txt").read_text().strip()
MODEL = "gemma-4-e4b-it-qat-w4a16-ct"
STEP4 = {
    "label": "exp_clean59_skills_repolens_patchcheck",
    "val32": 4,
    "ext16": 4,
    "total": 8,
    "file_edit_error": 22,
    "mean_sec_task": 179.72628278533617,
    "proj_120_hours": 5.990876092844539,
    "proj_flag": "SAFE",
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


def clone_control(dest_name: str) -> Path:
    """Copy control tree into submissions/<name> without deleting any directory tree."""
    dest = R / "submissions" / dest_name
    for src in CONTROL.rglob("*"):
        if not src.is_file():
            continue
        rel = src.relative_to(CONTROL)
        # never copy adapters into ablation clones
        if rel.parts and rel.parts[0] == "adapters":
            continue
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target)
    assert not (dest / "adapters").exists()
    # strip any accidental adapter lines; pin E4B base only
    for p in (dest / "sub_agents").glob("*.yaml"):
        text = re.sub(r"^adapter:\s+\S+\n", "", p.read_text(), flags=re.M)
        text = re.sub(r"model:\s+\S+", f"model: {MODEL}", text)
        assert "31b" not in text.lower()
        p.write_text(text)
    return dest


def set_eval(sub: Path, budgets: dict) -> None:
    (sub / "eval_config.yaml").write_text(yaml.safe_dump({"evaluation": dict(budgets)}, sort_keys=False))


def set_sampling_temp(sub: Path, temperature: float) -> None:
    for p in (sub / "configs").glob("sampling*.yaml"):
        d = yaml.safe_load(p.read_text())
        d["temperature"] = temperature
        d["top_p"] = d.get("top_p", 0.95)
        d["max_output_tokens"] = 8192
        d["thinking_config"] = {"thinking_budget": 1024, "include_thoughts": True}
        # keep top_k if present
        p.write_text(yaml.safe_dump(d, sort_keys=False))


def append_repolens_test_footer(sub: Path) -> None:
    """Append test-assertion footer to locate.py without changing existing formatting."""
    loc = sub / "skills/repolens/scripts/locate.py"
    src = loc.read_text()
    # idempotent marker
    if "MATCHING TEST ASSERTIONS" in src:
        return
    footer_fn = r'''

def _print_matching_test_assertions(root, queries, max_lines=35):
    """Append-only footer: top-2 matching def test_* bodies (does not alter prior output)."""
    import ast as _ast
    tests = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]
        for fn in filenames:
            if not (fn.startswith("test_") or fn.endswith("_test.py")):
                continue
            path = os.path.join(dirpath, fn)
            rel = os.path.relpath(path, root)
            try:
                body = open(path, encoding="utf-8", errors="replace").read()
            except Exception:
                continue
            if not any(q in body for q in queries):
                continue
            try:
                tree = _ast.parse(body)
            except Exception:
                continue
            for node in tree.body:
                if isinstance(node, (_ast.FunctionDef, _ast.AsyncFunctionDef)) and node.name.startswith("test_"):
                    start = getattr(node, "lineno", 1) or 1
                    end = getattr(node, "end_lineno", start) or start
                    lines = body.splitlines()[start - 1 : end]
                    tests.append((rel, node.name, lines))
            if len(tests) >= 8:
                break
        if len(tests) >= 8:
            break
    if not tests:
        return
    out = ["", "=== MATCHING TEST ASSERTIONS ==="]
    used = 2
    for rel, name, lines in tests[:2]:
        header = "# TEST: %s :: %s" % (rel, name)
        chunk = [header] + lines
        if used + len(chunk) > max_lines:
            remain = max_lines - used - 1
            if remain < 3:
                break
            chunk = [header] + lines[: remain - 1]
        out.extend(chunk)
        used = len(out)
        if used >= max_lines:
            break
    print("\n".join(out[:max_lines]))
'''
    # Hook into main() just before final print(text) / end
    if "print(text)" in src:
        src = src.replace(
            "    print(text)\n",
            "    print(text)\n"
            "    try:\n"
            "        _print_matching_test_assertions(root, queries, max_lines=35)\n"
            "    except Exception:\n"
            "        pass\n",
            1,
        )
        # insert helper before main
        src = src.replace("\ndef main():\n", footer_fn + "\ndef main():\n", 1)
    else:
        src = src + "\n" + footer_fn + "\n"
    loc.write_text(src)


def add_patch_auditor(sub: Path) -> None:
    # Omit adapter key entirely (ADK treats `adapter: none` as a missing named adapter).
    (sub / "sub_agents" / "patch_auditor.yaml").write_text(
        f"""name: patch_auditor
agent_class: LlmAgent
model: {MODEL}
description: >
  Single-turn read-only diff auditor (unadapted E4B). Verify the current
  git diff addresses the issue in the right file(s). No edits.
instruction: |
  You are a read-only auditor with get_status and read_file only.
  Check whether the current workspace changes likely fix the reported issue
  in the correct file(s). Do NOT edit. Reply: PASS or FAIL, files, one sentence.
tools:
  - get_status
  - read_file
generate_content_config: !include ../configs/sampling.yaml
"""
    )
    for p in (sub / "sub_agents").glob("*.yaml"):
        if p.name == "patch_auditor.yaml":
            continue
        text = p.read_text()
        if "patch_auditor.yaml" in text:
            continue
        m = re.search(r"^tools:\n(?:.*\n)*?(?=generate_content_config:)", text, re.M)
        if not m:
            raise RuntimeError(p)
        block = text[m.start() : m.end()]
        if "agent_tool:" in block:
            continue
        insert = (
            block.rstrip()
            + "\n  - agent_tool:\n"
            + "      config_path: sub_agents/patch_auditor.yaml\n"
            + "      skip_summarization: true\n"
        )
        text = text[: m.start()] + insert + "\n" + text[m.end() :]
        p.write_text(text)
    hook = (
        "\n\nAfter `patchcheck` succeeds and before `submit_patch`, call `patch_auditor` "
        "once to verify the diff addresses the issue in the right file; then submit.\n"
    )
    for name in ("baseline_solver.md", "escalation_solver.md"):
        p = sub / "prompts" / name
        if "patch_auditor" not in p.read_text():
            # scrub non-ascii that may appear
            t = p.read_text(encoding="utf-8") + hook
            t = t.encode("ascii", "replace").decode("ascii")
            p.write_text(t)


def better(a: dict, b: dict) -> dict:
    """Prefer higher total; tie-break lower FEE then lower mean_sec."""
    if a["total"] != b["total"]:
        return a if a["total"] > b["total"] else b
    fa, fb = a.get("file_edit_error") or 999, b.get("file_edit_error") or 999
    if fa != fb:
        return a if fa < fb else b
    ma, mb = a.get("mean_sec_task") or 9e9, b.get("mean_sec_task") or 9e9
    return a if ma <= mb else b


def beats_step4(s: dict) -> bool:
    if s.get("proj_flag") != "SAFE" or s.get("ADK_VALIDATION") != "OK":
        return False
    if s["ext16"] < 4:
        return False
    if s["total"] >= 9:
        return True
    if s["total"] == 8 and (s.get("file_edit_error") is not None) and s["file_edit_error"] < 22:
        return True
    return False


def eval_base(label: str, sub: Path) -> dict:
    from adk_submission import validate_directory

    validate_directory(sub)
    assert not (sub / "adapters").exists()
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
    val_m = SC.analyze_panel(SC.resolve_glob_dirs([f"results/improvement_program_v1/candidate_{label}_val32_c*"]), panel="val32", gold=gold)
    ext_m = SC.analyze_panel([step / f"gate_c{i}" for i in range(3)], panel="ext16", gold=gold)
    comb = SC.combine_panels(val_m, ext_m)
    meta = {
        "name": label,
        "card_file": f"{label}.md",
        "kaggle_public": "— (local ablation; no auto-upload)",
        "expected_kaggle": "—",
        "status": f"no-LoRA ablation; ADK_OK; 120h={comb.get('proj_flag')}",
        "package": str(sub),
        "notes": "single-variable ablation vs Step4 skills control",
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
    SC.append_morning_brief(f"ablation `{label}`", SC.brief_snippet(payload))
    print("ABLATION_DONE", json.dumps({k: summary[k] for k in ("label", "val32", "ext16", "total", "file_edit_error", "proj_flag")}, indent=2), flush=True)
    return summary


def package_challenger(sub: Path, summary: dict) -> str:
    out = R / "submission_e4b_challenger.zip"
    if out.exists():
        out.unlink()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for dirpath, _, filenames in os.walk(sub):
            for fn in sorted(filenames):
                full = Path(dirpath) / fn
                z.write(full, str(full.relative_to(sub)).replace("\\", "/"))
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


def main() -> None:
    assert_protected_core()
    assert_control_untouched()
    os.environ["KAGGLE_SANDBOX_DIR"] = L.SANDBOX
    results = {"step4": {k: STEP4[k] for k in STEP4 if k != "sub"}}

    # TEST A
    print("=== TEST A exp_clean59_skills_b28 ===", flush=True)
    a = clone_control("exp_clean59_skills_b28")
    set_eval(
        a,
        {"max_time_minutes": 3.5, "max_tool_calls": 28, "max_turns": 28, "timeout_seconds": 30},
    )
    from adk_submission import validate_directory

    validate_directory(a)
    ra = eval_base("exp_clean59_skills_b28", a)
    results["A"] = {k: ra[k] for k in ra if k != "sub"}
    assert_control_untouched()

    base_b = better(STEP4, ra)
    print("BASE_FOR_B", base_b["label"], base_b["total"], flush=True)

    # TEST B
    print("=== TEST B exp_clean59_skills_t02 ===", flush=True)
    b = clone_control("exp_clean59_skills_t02")
    # inherit eval from base_b if A won with tighter budgets
    if base_b["label"] == "exp_clean59_skills_b28":
        set_eval(
            b,
            {"max_time_minutes": 3.5, "max_tool_calls": 28, "max_turns": 28, "timeout_seconds": 30},
        )
    set_sampling_temp(b, 0.2)
    validate_directory(b)
    rb = eval_base("exp_clean59_skills_t02", b)
    results["B"] = {k: rb[k] for k in rb if k != "sub"}
    assert_control_untouched()

    base_c = better(base_b, rb)
    print("BASE_FOR_C", base_c["label"], base_c["total"], flush=True)

    # TEST C
    print("=== TEST C exp_clean59_skills_repolens_tests ===", flush=True)
    c = clone_control("exp_clean59_skills_repolens_tests")
    # copy non-skill config from best parent clone if needed
    if base_c["label"] == "exp_clean59_skills_b28":
        set_eval(
            c,
            {"max_time_minutes": 3.5, "max_tool_calls": 28, "max_turns": 28, "timeout_seconds": 30},
        )
    if base_c["label"] == "exp_clean59_skills_t02":
        # inherit B's eval+sampling
        if (R / "submissions/exp_clean59_skills_t02/eval_config.yaml").exists():
            shutil.copy2(R / "submissions/exp_clean59_skills_t02/eval_config.yaml", c / "eval_config.yaml")
        for p in (R / "submissions/exp_clean59_skills_t02/configs").glob("sampling*.yaml"):
            shutil.copy2(p, c / "configs" / p.name)
    # Also if base is B which itself inherited A budgets - already handled by copying t02 configs
    if base_c["label"] == "exp_clean59_skills_b28":
        pass
    append_repolens_test_footer(c)
    validate_directory(c)
    rc = eval_base("exp_clean59_skills_repolens_tests", c)
    results["C"] = {k: rc[k] for k in rc if k != "sub"}
    assert_control_untouched()

    base_d = better(base_c, rc)
    print("BASE_FOR_D", base_d["label"], base_d["total"], flush=True)

    # TEST D
    print("=== TEST D exp_clean59_skills_auditor ===", flush=True)
    d = clone_control("exp_clean59_skills_auditor")
    # inherit best parent's eval/sampling/skills edits
    parent = R / "submissions" / base_d["label"]
    if base_d["label"] != STEP4["label"] and parent.exists():
        shutil.copy2(parent / "eval_config.yaml", d / "eval_config.yaml")
        for p in (parent / "configs").glob("sampling*.yaml"):
            shutil.copy2(p, d / "configs" / p.name)
        # if C added footer, bring locate.py from C
        if base_d["label"] == "exp_clean59_skills_repolens_tests":
            shutil.copy2(parent / "skills/repolens/scripts/locate.py", d / "skills/repolens/scripts/locate.py")
        elif (R / "submissions/exp_clean59_skills_repolens_tests/skills/repolens/scripts/locate.py").exists() and "MATCHING TEST ASSERTIONS" in (
            R / "submissions/exp_clean59_skills_repolens_tests/skills/repolens/scripts/locate.py"
        ).read_text():
            # if best isn't C but C exists and was in lineage via better() - only copy if base is C
            pass
    # If best is C, footer already copied. If best is earlier but C beat? base_d is best so OK.
    # If lineage should include C footer only when C is ancestor - user said clone best of A/B/C
    if base_d["label"] == "exp_clean59_skills_repolens_tests":
        pass
    elif base_d["label"] in ("exp_clean59_skills_b28", "exp_clean59_skills_t02", STEP4["label"]):
        # best didn't include C's locate change — correct per "clone the best"
        pass
    add_patch_auditor(d)
    validate_directory(d)
    rd = eval_base("exp_clean59_skills_auditor", d)
    results["D"] = {k: rd[k] for k in rd if k != "sub"}
    assert_control_untouched()

    # Pick overall best among step4 + ablations
    pool = [STEP4, ra, rb, rc, rd]
    best = STEP4
    for s in pool[1:]:
        best = better(best, s)

    promoted = False
    sha = None
    if best["label"] != STEP4["label"] and beats_step4(best):
        sha = package_challenger(best["sub"], best)
        promoted = True
        SC.append_morning_brief(
            f"PROMOTED ablation `{best['label']}`",
            f"- sha256=`{sha}` **{best['total']}/48** FEE={best.get('file_edit_error')} SAFE — not uploaded\n",
        )
    else:
        print("NO_PROMOTE_ABLATIONS", best["label"], best["total"], best.get("file_edit_error"), flush=True)

    # comparison table
    rows = [STEP4, ra, rb, rc, rd]
    table = [
        "| Candidate | val32 | ext16 | Total /48 | FEE | Mean Sec | 120h | Flag |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for s in rows:
        table.append(
            f"| `{s['label']}` | {s['val32']}/32 | {s['ext16']}/16 | **{s['total']}/48** | "
            f"{s.get('file_edit_error')} | {s.get('mean_sec_task'):.1f} | {s.get('proj_120_hours'):.2f}h | {s.get('proj_flag')} |"
            if isinstance(s.get("mean_sec_task"), float)
            else f"| `{s['label']}` | {s['val32']}/32 | {s['ext16']}/16 | **{s['total']}/48** | {s.get('file_edit_error')} | — | {s.get('proj_120_hours')} | {s.get('proj_flag')} |"
        )
    table_md = "\n".join(table)
    print("==== COMPARISON ====\n" + table_md, flush=True)
    if sha:
        print("PROMOTED_SHA256", sha, flush=True)
    else:
        # keep existing challenger (step4 banked)
        if (R / "submission_e4b_challenger.zip").exists():
            print("CHALLENGER_UNCHANGED", hashlib.sha256((R / "submission_e4b_challenger.zip").read_bytes()).hexdigest(), flush=True)

    SC.append_morning_brief("skills ablations comparison", table_md + f"\n\n- Best: `{best['label']}` {best['total']}/48 FEE={best.get('file_edit_error')}; promoted={promoted}\n")

    # refresh complementarity lightly
    payloads = {}
    for lab in [
        STEP4["label"],
        "exp_clean59_skills_b28",
        "exp_clean59_skills_t02",
        "exp_clean59_skills_repolens_tests",
        "exp_clean59_skills_auditor",
    ]:
        p = R / "experiments/scorecards" / f"{lab}.json"
        if p.exists():
            payloads[lab] = json.loads(p.read_text())
    if payloads:
        (R / "experiments/scorecards/COMPLEMENTARITY.md").write_text(SC.complementarity_matrix(payloads))

    (OUT / "ablation_summary.json").write_text(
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
    print("ABLATIONS_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
