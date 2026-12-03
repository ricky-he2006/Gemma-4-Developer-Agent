#!/usr/bin/env python3
"""Re-run Test D after fixing adapter: none compile crash. No auto-upload."""
from __future__ import annotations
import datetime, hashlib, json, os, sys
from pathlib import Path

R = Path.cwd()
sys.path.insert(0, str(R / "experiments/exp_clean59_skills_ablations"))
code = (R / "experiments/exp_clean59_skills_ablations/run_ablations.py").read_text()
code = code.replace("if __name__ == \"__main__\":\n    main()\n", "")
ns: dict = {}
exec(compile(code, "ab.py", "exec"), ns)

OUT = ns["OUT"]
STEP4 = ns["STEP4"]
better = ns["better"]
beats_step4 = ns["beats_step4"]
package_challenger = ns["package_challenger"]
eval_base = ns["eval_base"]
assert_control_untouched = ns["assert_control_untouched"]
assert_protected_core = ns["assert_protected_core"]
SC = ns["SC"]

assert_protected_core()
assert_control_untouched()
sub = R / "submissions/exp_clean59_skills_auditor"
# ensure no adapter key
p = sub / "sub_agents/patch_auditor.yaml"
assert "adapter:" not in p.read_text()
assert "31b" not in p.read_text().lower()

rd = eval_base("exp_clean59_skills_auditor", sub)
assert_control_untouched()

# load prior A/B/C summaries
def load(lab):
    return json.loads((OUT / lab / "summary.json").read_text())

ra = load("exp_clean59_skills_b28")
rb = load("exp_clean59_skills_t02")
rc = load("exp_clean59_skills_repolens_tests")
# attach sub paths for packaging
ra["sub"] = R / "submissions/exp_clean59_skills_b28"
rb["sub"] = R / "submissions/exp_clean59_skills_t02"
rc["sub"] = R / "submissions/exp_clean59_skills_repolens_tests"
rd["sub"] = sub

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

rows = [STEP4, ra, rb, rc, rd]
table = [
    "| Candidate | val32 | ext16 | Total /48 | FEE | Mean Sec | 120h | Flag |",
    "|---|---:|---:|---:|---:|---:|---:|---|",
]
for s in rows:
    ms = s.get("mean_sec_task")
    ph = s.get("proj_120_hours")
    ms_s = f"{ms:.1f}" if isinstance(ms, float) else "—"
    ph_s = f"{ph:.2f}h" if isinstance(ph, float) else str(ph)
    table.append(
        f"| `{s['label']}` | {s['val32']}/32 | {s['ext16']}/16 | **{s['total']}/48** | "
        f"{s.get('file_edit_error')} | {ms_s} | {ph_s} | {s.get('proj_flag')} |"
    )
table_md = "\n".join(table)
print("==== COMPARISON ====\n" + table_md, flush=True)
if sha:
    print("PROMOTED_SHA256", sha, flush=True)
else:
    if (R / "submission_e4b_challenger.zip").exists():
        print(
            "CHALLENGER_UNCHANGED",
            hashlib.sha256((R / "submission_e4b_challenger.zip").read_bytes()).hexdigest(),
            flush=True,
        )

SC.append_morning_brief(
    "skills ablations comparison (Test D re-run)",
    table_md + f"\n\n- Best: `{best['label']}` {best['total']}/48 FEE={best.get('file_edit_error')}; promoted={promoted}\n"
    "- Test D note: first pass crashed on `adapter: none` (ADK AdapterNotFoundError); re-ran with adapter key omitted (true no-LoRA).\n",
)

payloads = {}
for lab in [
    STEP4["label"],
    "exp_clean59_skills_b28",
    "exp_clean59_skills_t02",
    "exp_clean59_skills_repolens_tests",
    "exp_clean59_skills_auditor",
]:
    pth = R / "experiments/scorecards" / f"{lab}.json"
    if pth.exists():
        payloads[lab] = json.loads(pth.read_text())
if payloads:
    (R / "experiments/scorecards/COMPLEMENTARITY.md").write_text(SC.complementarity_matrix(payloads))

(OUT / "ablation_summary.json").write_text(
    json.dumps(
        {
            "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "results": {
                "step4": {k: STEP4[k] for k in STEP4 if k != "sub"},
                "A": {k: ra[k] for k in ra if k != "sub"},
                "B": {k: rb[k] for k in rb if k != "sub"},
                "C": {k: rc[k] for k in rc if k != "sub"},
                "D": {k: rd[k] for k in rd if k != "sub"},
            },
            "best": {k: best[k] for k in best if k != "sub"},
            "promoted": promoted,
            "sha256": sha,
            "kaggle_upload": False,
            "test_d_rerun": True,
            "test_d_fix": "removed literal adapter: none (ADK treats it as named adapter)",
        },
        indent=2,
    )
    + "\n"
)
assert_control_untouched()
assert_protected_core()
print("ABLATIONS_COMPLETE", flush=True)
