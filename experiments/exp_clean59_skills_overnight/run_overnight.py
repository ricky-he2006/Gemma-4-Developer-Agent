#!/usr/bin/env python3
"""Overnight additive no-LoRA E4B experiments on Step4 skills control.

EXP1: prompt-only repro-stop
EXP2: best-of-2 tournament (fixer_a / fixer_b / selector)
EXP3: combine if EXP1 or EXP2 >= 8/48 SAFE

Never touches:
  submission.zip, submission_e4b_best.zip, submission_e4b_challenger.zip,
  submissions/exp_clean59_skills_repolens_patchcheck/, adapters/
Never auto-uploads to Kaggle.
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

OUT = R / "experiments/exp_clean59_skills_overnight"
OUT.mkdir(exist_ok=True)
CONTROL = R / "submissions/exp_clean59_skills_repolens_patchcheck"
CONTROL_SHA = (R / "experiments/exp_clean59_skills_ablations/step4_tree_sha256.txt").read_text().strip()
MODEL = "gemma-4-e4b-it-qat-w4a16-ct"
CHALLENGER_SHA = "ba0ba4c6b1349937f1eb29cad9baa10c7a738acc5a82f093494aeaec98223ff4"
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

REPRO_STOP_APPENDIX = """

## Additive overnight rules (do not replace prior rules)
1. **Bug-Specific Repro Check:** Before `submit_patch`, run a quick 10-15 line `/tmp/repro.py` that reproduces the exact failure in the issue (confirm it fails on unmodified code / the issue edge case, and passes with your edit). Do NOT undo a fix that matches the issue spec just because an outdated legacy test asserted the old buggy behavior.
2. **Single Final Submit:** Call `submit_patch()` ONCE as your final tool call and immediately stop with no further tool calls.
"""

FIXER_A_PROMPT = """You are Attempt-1 fixer_a (unadapted E4B). Budget: at most 18 tool calls.

Use Step-4 skills flow: call `repolens` at most once, edit library source only (never `tests/`), call `patchcheck` at most once.

## Order
1. Locate via `repolens` or one short grep + `read_file` (<=120 lines).
2. Write/run `/tmp/repro.py` (10-15 lines) that reproduces the issue.
3. `edit_file` one surgical library fix.
4. Run `patchcheck` (`run_skill_script` patchcheck/scripts/verify.py).
5. Save candidate then RESET workspace (do NOT call `submit_patch`):
   `cd /workspace && git diff > /tmp/cand1.patch`
   Write `/tmp/cand1.json` with keys: pytest_ok (bool), repro_ok (bool), n_files (int), note (str).
   Copy repro: `cp -f /tmp/repro.py /tmp/cand1_repro.py` if present.
   Then: `cd /workspace && git checkout -- . && git clean -fd -e /tmp`
6. Final message must start with `STATUS: CAND1_SAVED` (or `STATUS: CAND1_EMPTY` if no diff).

Hard rules: never edit tests/docs; never call `submit_patch`; keep prose under 15 words/turn.
"""

FIXER_B_PROMPT = """You are Attempt-2 fixer_b (unadapted E4B, independent trajectory). Budget: at most 18 tool calls. Workspace starts clean.

Use an ALTERNATE search/edit angle vs Attempt-1 (different symbol/file/edge case). Skills: `repolens` once, `patchcheck` once. Never edit `tests/`.

## Order
1. Alternate locate (different query / nearby file) via `repolens` or grep + `read_file`.
2. Write/run `/tmp/repro.py` for the issue edge case.
3. `edit_file` a different surgical approach than the obvious first fix.
4. Run `patchcheck`.
5. Save candidate (do NOT `submit_patch`):
   `cd /workspace && git diff > /tmp/cand2.patch`
   Write `/tmp/cand2.json` with pytest_ok, repro_ok, n_files, note.
   `cp -f /tmp/repro.py /tmp/cand2_repro.py` if present.
   Then: `cd /workspace && git checkout -- . && git clean -fd -e /tmp`
6. Final message: `STATUS: CAND2_SAVED` or `STATUS: CAND2_EMPTY`.

Hard rules: never edit tests/docs; never call `submit_patch`; keep prose under 15 words/turn.
"""

SELECTOR_PROMPT = """You are the deterministic selector. Do NOT invent a new patch.

1. Call once:
   `run_skill_script(skill_name="patchcheck", file_path="scripts/select_best.py", args=["--root","/workspace"])`
2. Read the JSON output. The script applies the winning patch into `/workspace`.
3. Call `submit_patch()` ONCE as your final tool call and stop.

If select_best reports no valid candidate, still call `submit_patch()` only if `git diff` is non-empty; otherwise reply `STATUS: NO_CANDIDATE` with no tools.
Keep prose under 10 words/turn.
"""

SELECT_BEST_PY = r'''#!/usr/bin/env python3
"""Pick best of /tmp/cand1.patch vs /tmp/cand2.patch and apply winner.

Scoring (higher better):
  +4  non-empty diff
  +4  no tests/ edits
  +4  all changed .py files ast.parse
  +3  pytest targeted pass (derived)
  +2  repro script pass (candN_repro.py) if --prefer-repro
  +1  smaller clean diff size (tie-break inverted into score via relative size)

Stdlib only. Always exit 0. Prints one-line JSON.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import subprocess
import sys
import tempfile


def sh(args, timeout=90, cwd=None):
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=timeout, cwd=cwd)
        return r.returncode, r.stdout or "", r.stderr or ""
    except Exception as exc:
        return 1, "", str(exc)[:200]


def is_test_path(rel):
    parts = rel.replace("\\", "/").split("/")
    return (
        any(p in ("tests", "test", "testing") for p in parts[:-1])
        or parts[-1].startswith("test_")
        or parts[-1].endswith("_test.py")
    )


def patch_files(patch_text):
    files = []
    for line in patch_text.splitlines():
        if line.startswith("+++ b/"):
            files.append(line[6:].strip())
        elif line.startswith("+++ ") and not line.startswith("+++ /dev/null"):
            files.append(line[4:].strip())
    out = []
    for f in files:
        if f.startswith("b/"):
            f = f[2:]
        if f and f != "/dev/null":
            out.append(f)
    return out


def ast_ok(root, files):
    for rel in files:
        if not rel.endswith(".py"):
            continue
        path = os.path.join(root, rel)
        if not os.path.isfile(path):
            return False
        try:
            ast.parse(open(path, encoding="utf-8", errors="replace").read())
        except Exception:
            return False
    return True


def derive_tests(root, src_files):
    mods = [os.path.basename(f)[:-3] for f in src_files if f.endswith(".py")]
    tests = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in {"__pycache__", ".git", ".pytest_cache"} and not d.startswith(".")]
        for fn in filenames:
            if not (fn.startswith("test_") or fn.endswith("_test.py")):
                continue
            stem = fn[:-3]
            if any(m in stem for m in mods if len(m) >= 3):
                tests.append(os.path.relpath(os.path.join(dirpath, fn), root))
            if len(tests) >= 3:
                return tests
    return tests


def reset_workspace(root):
    sh(["git", "-C", root, "checkout", "--", "."], timeout=30)
    sh(["git", "-C", root, "clean", "-fd", "-e", "/tmp"], timeout=30)


def apply_patch(root, patch_path):
    reset_workspace(root)
    rc, out, err = sh(["git", "-C", root, "apply", "--whitespace=nowarn", patch_path], timeout=30)
    if rc != 0:
        rc, out, err = sh(["git", "-C", root, "apply", "--reject", "--whitespace=nowarn", patch_path], timeout=30)
    return rc == 0, (out + err)[:300]


def score_candidate(root, n, prefer_repro):
    patch_path = "/tmp/cand%d.patch" % n
    meta_path = "/tmp/cand%d.json" % n
    repro_path = "/tmp/cand%d_repro.py" % n
    info = {
        "n": n,
        "exists": os.path.isfile(patch_path),
        "empty": True,
        "tests_edit": False,
        "ast_ok": False,
        "pytest_ok": False,
        "repro_ok": False,
        "diff_bytes": 0,
        "score": -999,
        "files": [],
        "meta": {},
    }
    if not info["exists"]:
        return info
    patch = open(patch_path, encoding="utf-8", errors="replace").read()
    info["diff_bytes"] = len(patch.encode("utf-8", errors="replace"))
    info["empty"] = info["diff_bytes"] < 8
    if os.path.isfile(meta_path):
        try:
            info["meta"] = json.loads(open(meta_path, encoding="utf-8").read())
        except Exception:
            info["meta"] = {}
    if info["empty"]:
        return info
    files = patch_files(patch)
    info["files"] = files
    info["tests_edit"] = any(is_test_path(f) for f in files)
    ok_apply, _ = apply_patch(root, patch_path)
    if not ok_apply:
        info["score"] = -50
        reset_workspace(root)
        return info
    info["ast_ok"] = ast_ok(root, [f for f in files if not is_test_path(f)])
    # pytest
    tests = derive_tests(root, [f for f in files if f.endswith(".py") and not is_test_path(f)])
    if tests:
        cmd = ["python3", "-m", "pytest", "-x", "-q", "--tb=line"] + tests
        rc, out, err = sh(cmd, timeout=60, cwd=root)
        info["pytest_ok"] = rc == 0
    elif info["meta"].get("pytest_ok") is True:
        info["pytest_ok"] = True
    # repro
    if prefer_repro and os.path.isfile(repro_path):
        rc, out, err = sh(["python3", repro_path], timeout=30, cwd=root)
        info["repro_ok"] = rc == 0
    elif info["meta"].get("repro_ok") is True:
        info["repro_ok"] = True
    score = 0
    if not info["empty"]:
        score += 4
    if not info["tests_edit"]:
        score += 4
    if info["ast_ok"]:
        score += 4
    if info["pytest_ok"]:
        score += 3
    if prefer_repro and info["repro_ok"]:
        score += 6  # hard prioritize issue-specific repro
    elif info["repro_ok"]:
        score += 2
    # smaller diff bonus (cap)
    score += max(0, 2 - info["diff_bytes"] // 2000)
    info["score"] = score
    reset_workspace(root)
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/workspace")
    ap.add_argument("--prefer-repro", action="store_true")
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    c1 = score_candidate(root, 1, a.prefer_repro)
    c2 = score_candidate(root, 2, a.prefer_repro)
    # choose
    winner = None
    if c1["score"] >= c2["score"] and c1["score"] > -10 and not c1["empty"]:
        winner = 1
    elif c2["score"] > -10 and not c2["empty"]:
        winner = 2
    elif c1["score"] > -10 and not c1["empty"]:
        winner = 1
    applied = False
    if winner is not None:
        applied, _ = apply_patch(root, "/tmp/cand%d.patch" % winner)
    # leave winner applied for submit_patch
    out = {
        "winner": winner,
        "applied": applied,
        "prefer_repro": bool(a.prefer_repro),
        "cand1": {k: c1[k] for k in c1 if k != "meta"},
        "cand2": {k: c2[k] for k in c2 if k != "meta"},
        "cand1_meta": c1.get("meta"),
        "cand2_meta": c2.get("meta"),
    }
    print(json.dumps(out, sort_keys=True))


if __name__ == "__main__":
    main()
'''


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
    # challenger banked Step4 must stay put unless we promote (checked separately)
    chal = R / "submission_e4b_challenger.zip"
    assert chal.exists()
    print("PROTECTED_OK", flush=True)


def assert_challenger_unchanged_unless_promoted(promoted: bool, new_sha: str | None) -> None:
    got = hashlib.sha256((R / "submission_e4b_challenger.zip").read_bytes()).hexdigest()
    if promoted:
        assert new_sha and got == new_sha
    else:
        assert got == CHALLENGER_SHA, got
    print("CHALLENGER_CHECK_OK", got[:16], flush=True)


def clone_control(dest_name: str) -> Path:
    """Copy control tree without deleting any directory tree."""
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


def scrub_ascii(path: Path) -> None:
    t = path.read_text(encoding="utf-8")
    path.write_text(t.encode("ascii", "replace").decode("ascii"))


def build_exp1() -> Path:
    sub = clone_control("exp_clean59_skills_v3_repro_stop")
    # zero changes to skills/eval/sampling/agent — only append prompts
    for name in ("baseline_solver.md", "escalation_solver.md"):
        p = sub / "prompts" / name
        text = p.read_text(encoding="utf-8")
        if "Bug-Specific Repro Check" not in text:
            p.write_text(text + REPRO_STOP_APPENDIX)
        scrub_ascii(p)
    # verify untouched artifacts vs control
    for rel in (
        "skills/repolens/scripts/locate.py",
        "skills/patchcheck/scripts/verify.py",
        "agent.yaml",
        "eval_config.yaml",
        "configs/sampling.yaml",
    ):
        assert (sub / rel).read_bytes() == (CONTROL / rel).read_bytes(), rel
    return sub


def write_agent_yaml(sub: Path, stages: list[str]) -> None:
    lines = [
        f"# Root agent — no-LoRA {MODEL} best-of-2 overnight",
        "name: gemma4_e4b_skills_bestof2",
        "agent_class: SequentialAgent",
        "description: >",
        "  Three-stage no-LoRA tournament: fixer_a, fixer_b, deterministic selector.",
        "sub_agents:",
    ]
    for s in stages:
        lines.append(f"  - config_path: sub_agents/{s}.yaml")
    (sub / "agent.yaml").write_text("\n".join(lines) + "\n")


def write_fixer_yaml(sub: Path, name: str, prompt_rel: str) -> None:
    (sub / "sub_agents" / f"{name}.yaml").write_text(
        f"""name: {name}
agent_class: LlmAgent
model: {MODEL}
description: >
  No-LoRA E4B attempt agent ({name}). Saves candidate patch; does not submit.
instruction: !include ../{prompt_rel}
output_key: {name}_status
include_contents: default
disallow_transfer_to_parent: true
disallow_transfer_to_peers: true
skills:
  - skills/repolens
  - skills/patchcheck
tools:
  - run_command
  - read_file
  - edit_file
  - write_file
  - get_status
generate_content_config: !include ../configs/sampling.yaml
"""
    )


def write_selector_yaml(sub: Path) -> None:
    (sub / "sub_agents" / "selector.yaml").write_text(
        f"""name: selector
agent_class: LlmAgent
model: {MODEL}
description: >
  Deterministic selector: run select_best.py then submit_patch once.
instruction: !include ../prompts/selector.md
include_contents: none
disallow_transfer_to_parent: true
disallow_transfer_to_peers: true
skills:
  - skills/patchcheck
tools:
  - run_command
  - get_status
  - submit_patch
generate_content_config: !include ../configs/sampling.yaml
"""
    )


def ensure_sampling_t1(sub: Path) -> None:
    for p in (sub / "configs").glob("sampling*.yaml"):
        d = yaml.safe_load(p.read_text()) or {}
        d["temperature"] = 1.0
        d["top_p"] = 0.95
        d["top_k"] = 64
        d["max_output_tokens"] = 8192
        d["thinking_config"] = {"thinking_budget": 1024, "include_thoughts": True}
        p.write_text(yaml.safe_dump(d, sort_keys=False))


def set_eval_bestof2(sub: Path) -> None:
    # harness standard key is timeout_seconds (== command_timeout)
    (sub / "eval_config.yaml").write_text(
        yaml.safe_dump(
            {
                "evaluation": {
                    "max_time_minutes": 5.5,
                    "max_tool_calls": 42,
                    "max_turns": 42,
                    "timeout_seconds": 30,
                }
            },
            sort_keys=False,
        )
    )


def patch_skill_md_for_select(sub: Path, prefer_repro: bool) -> None:
    sk = sub / "skills/patchcheck/SKILL.md"
    extra = (
        "\n\nAlso provides `scripts/select_best.py` for best-of-2 tournament selection:\n\n"
        "    run_skill_script(\n"
        '      skill_name="patchcheck",\n'
        '      file_path="scripts/select_best.py",\n'
        f'      args=["--root", "/workspace"{", \"--prefer-repro\"" if prefer_repro else ""}],\n'
        "    )\n"
    )
    text = sk.read_text()
    if "select_best.py" not in text:
        sk.write_text(text + extra)


def build_exp2(*, prefer_repro: bool, dest_name: str, with_repro_prompt: bool) -> Path:
    sub = clone_control(dest_name)
    # Keep repolens + patchcheck verify.py intact; ADD select_best.py only
    (sub / "skills/patchcheck/scripts/select_best.py").write_text(SELECT_BEST_PY)
    patch_skill_md_for_select(sub, prefer_repro=prefer_repro)

    # Replace 2-stage with 3-stage; remove old sub_agent yamls content by overwrite
    (sub / "prompts" / "fixer_a.md").write_text(FIXER_A_PROMPT + (REPRO_STOP_APPENDIX if with_repro_prompt else ""))
    (sub / "prompts" / "fixer_b.md").write_text(FIXER_B_PROMPT + (REPRO_STOP_APPENDIX if with_repro_prompt else ""))
    sel = SELECTOR_PROMPT
    if prefer_repro:
        sel = sel.replace(
            'args=["--root","/workspace"]',
            'args=["--root","/workspace","--prefer-repro"]',
        )
    (sub / "prompts" / "selector.md").write_text(sel)
    for name in ("fixer_a.md", "fixer_b.md", "selector.md"):
        scrub_ascii(sub / "prompts" / name)

    write_fixer_yaml(sub, "fixer_a", "prompts/fixer_a.md")
    write_fixer_yaml(sub, "fixer_b", "prompts/fixer_b.md")
    write_selector_yaml(sub)
    write_agent_yaml(sub, ["fixer_a", "fixer_b", "selector"])
    ensure_sampling_t1(sub)
    set_eval_bestof2(sub)

    # Remove obsolete stage yamls if present (overwrite not delete tree — leave files but unused)
    # agent.yaml no longer references baseline/fresh_escalation
    assert "repolens" in (sub / "skills/repolens/scripts/locate.py").read_text()[:200] or (
        sub / "skills/repolens/scripts/locate.py"
    ).exists()
    # locate.py byte-identical to control
    assert (sub / "skills/repolens/scripts/locate.py").read_bytes() == (
        CONTROL / "skills/repolens/scripts/locate.py"
    ).read_bytes()
    assert (sub / "skills/patchcheck/scripts/verify.py").read_bytes() == (
        CONTROL / "skills/patchcheck/scripts/verify.py"
    ).read_bytes()
    return sub


def beats_step4_strict(s: dict) -> bool:
    if s.get("proj_flag") != "SAFE" or s.get("ADK_VALIDATION") != "OK":
        return False
    if s.get("proj_120_hours") is not None and s["proj_120_hours"] > 9.5:
        return False
    return s["total"] >= 9 and s["ext16"] >= 4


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
    # score ONLY latest val32 dirs for this label
    latest = []
    for c in range(3):
        dirs = sorted((R / "results/improvement_program_v1").glob(f"candidate_{label}_val32_c{c}_*"))
        assert dirs, f"missing val32 dirs for {label} c{c}"
        latest.append(dirs[-1])
    val_m = SC.analyze_panel(latest, panel="val32", gold=gold)
    ext_m = SC.analyze_panel([step / f"gate_c{i}" for i in range(3)], panel="ext16", gold=gold)
    comb = SC.combine_panels(val_m, ext_m)
    meta = {
        "name": label,
        "card_file": f"{label}.md",
        "kaggle_public": "— (local overnight; no upload)",
        "expected_kaggle": "—",
        "status": f"no-LoRA overnight; ADK_OK; 120h={comb.get('proj_flag')}",
        "package": str(sub),
        "notes": "additive on Step4 skills control; E4B base only",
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
        "scorecard_resolved": comb.get("resolved"),
        "scorecard_n": comb.get("n"),
    }
    (step / "summary.json").write_text(json.dumps({k: summary[k] for k in summary if k != "sub"}, indent=2) + "\n")
    SC.append_morning_brief(f"overnight `{label}`", SC.brief_snippet(payload))
    print(
        "EXP_DONE",
        json.dumps(
            {k: summary[k] for k in ("label", "val32", "ext16", "total", "file_edit_error", "proj_flag", "proj_120_hours")},
            indent=2,
        ),
        flush=True,
    )
    return summary


def package_challenger(sub: Path, summary: dict) -> str:
    out = R / "submission_e4b_challenger.zip"
    # only overwrite when promotion gate already verified by caller
    if out.exists():
        out.unlink()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for dirpath, _, filenames in os.walk(sub):
            for fn in sorted(filenames):
                full = Path(dirpath) / fn
                # never package adapters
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
    assert_challenger_unchanged_unless_promoted(False, None)
    os.environ["KAGGLE_SANDBOX_DIR"] = L.SANDBOX

    from adk_submission import validate_directory

    results = {"step4": {k: STEP4[k] for k in STEP4 if k != "sub"}}

    # --- EXP 1 ---
    print("=== EXP1 exp_clean59_skills_v3_repro_stop ===", flush=True)
    e1 = build_exp1()
    validate_directory(e1)
    r1 = eval_base("exp_clean59_skills_v3_repro_stop", e1)
    results["EXP1"] = {k: r1[k] for k in r1 if k != "sub"}
    assert_control_untouched()
    assert_challenger_unchanged_unless_promoted(False, None)

    # --- EXP 2 ---
    print("=== EXP2 exp_clean59_skills_bestof2 ===", flush=True)
    e2 = build_exp2(prefer_repro=False, dest_name="exp_clean59_skills_bestof2", with_repro_prompt=False)
    validate_directory(e2)
    r2 = eval_base("exp_clean59_skills_bestof2", e2)
    results["EXP2"] = {k: r2[k] for k in r2 if k != "sub"}
    assert_control_untouched()
    assert_challenger_unchanged_unless_promoted(False, None)

    # --- EXP 3 (conditional) ---
    r3 = None
    run_exp3 = (
        (r1["total"] >= 8 and r1.get("proj_flag") == "SAFE")
        or (r2["total"] >= 8 and r2.get("proj_flag") == "SAFE")
    )
    if run_exp3:
        print("=== EXP3 exp_clean59_skills_bestof2_repro ===", flush=True)
        e3 = build_exp2(
            prefer_repro=True,
            dest_name="exp_clean59_skills_bestof2_repro",
            with_repro_prompt=True,
        )
        validate_directory(e3)
        r3 = eval_base("exp_clean59_skills_bestof2_repro", e3)
        results["EXP3"] = {k: r3[k] for k in r3 if k != "sub"}
        assert_control_untouched()
    else:
        print("SKIP_EXP3 (neither EXP1 nor EXP2 reached >=8/48 SAFE)", flush=True)
        SC.append_morning_brief(
            "overnight EXP3 skipped",
            f"- EXP1={r1['total']}/48 {r1.get('proj_flag')}; EXP2={r2['total']}/48 {r2.get('proj_flag')} — combine gate not met\n",
        )

    pool = [STEP4, r1, r2] + ([r3] if r3 else [])
    best = STEP4
    for s in pool[1:]:
        # prefer higher total; then lower FEE; then lower mean_sec
        if s["total"] != best["total"]:
            if s["total"] > best["total"]:
                best = s
            continue
        fa, fb = s.get("file_edit_error") or 999, best.get("file_edit_error") or 999
        if fa != fb:
            if fa < fb:
                best = s
            continue
        ma, mb = s.get("mean_sec_task") or 9e9, best.get("mean_sec_task") or 9e9
        if ma < mb:
            best = s

    promoted = False
    sha = None
    if best["label"] != STEP4["label"] and beats_step4_strict(best):
        sha = package_challenger(best["sub"], best)
        promoted = True
        SC.append_morning_brief(
            f"PROMOTED overnight `{best['label']}`",
            f"- sha256=`{sha}` **{best['total']}/48** ext16={best['ext16']}/16 FEE={best.get('file_edit_error')} SAFE — not uploaded\n",
        )
    else:
        print("NO_PROMOTE", best["label"], best["total"], best.get("ext16"), best.get("file_edit_error"), flush=True)

    rows = [STEP4, r1, r2] + ([r3] if r3 else [])
    table = comparison_table(rows)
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
        "overnight skills experiments comparison",
        table
        + f"\n\n- Best: `{best['label']}` {best['total']}/48 FEE={best.get('file_edit_error')}; promoted={promoted}\n"
        + "- Gate: promote only if >=9/48 with ext16>=4 and SAFE<=9.5h; no Kaggle upload\n",
    )

    payloads = {}
    for lab in [
        STEP4["label"],
        "exp_clean59_skills_v3_repro_stop",
        "exp_clean59_skills_bestof2",
        "exp_clean59_skills_bestof2_repro",
    ]:
        p = R / "experiments/scorecards" / f"{lab}.json"
        if p.exists():
            payloads[lab] = json.loads(p.read_text())
    if payloads:
        (R / "experiments/scorecards/COMPLEMENTARITY.md").write_text(SC.complementarity_matrix(payloads))

    (OUT / "overnight_summary.json").write_text(
        json.dumps(
            {
                "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "results": results,
                "best": {k: best[k] for k in best if k != "sub"},
                "promoted": promoted,
                "sha256": sha,
                "kaggle_upload": False,
                "exp3_ran": bool(r3),
            },
            indent=2,
        )
        + "\n"
    )
    assert_control_untouched()
    assert_protected_core()
    assert_challenger_unchanged_unless_promoted(promoted, sha)
    print("OVERNIGHT_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
