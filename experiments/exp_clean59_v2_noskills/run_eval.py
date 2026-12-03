#!/usr/bin/env python3
"""Eval exp_clean59_v2_noskills (E4B, no LoRA, no skills). Optional Kaggle upload on gate.

Protects: submission.zip, submission_e4b_best.zip, submission_e4b_challenger.zip,
submissions/e4b_ttc_arm4_3_onpolicy_v2/, adapters/.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

R = Path.cwd()
sys.path.insert(0, str(R / "experiments"))
sys.path.insert(0, str(R / "experiments/scorecards"))
sys.path.insert(0, str(R / "experiments/exp_ladder_b35_portable"))

import run_frozen_g001_ladder as L  # noqa: E402
import scorecard_lib as SC  # noqa: E402
import run_ladder as PL  # noqa: E402

OUT = R / "experiments/exp_clean59_v2_noskills"
LABEL = "exp_clean59_v2_noskills"
SUB = R / "submissions" / LABEL
MODEL = "gemma-4-e4b-it-qat-w4a16-ct"
CLEAN59_LOCAL = {"val32": 0, "ext16": 4, "total": 4}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def assert_protected() -> None:
    fp = json.loads((R / "experiments/exp_G002_rft_v2/protected_fingerprints.json").read_text())
    for p, h in fp.items():
        assert L.sha(Path(p)) == h, p
    # explicit user-listed
    assert (R / "submissions/e4b_ttc_arm4_3_onpolicy_v2").is_dir()
    assert (R / "adapters").is_dir()
    assert not (SUB / "adapters").exists()
    assert not (SUB / "skills").exists()
    print("PROTECTED_OK", flush=True)


def package_tmp() -> tuple[Path, str]:
    out = Path("/tmp/submission_clean59_v2.zip")
    if out.exists():
        out.unlink()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for dirpath, _, filenames in os.walk(SUB):
            for fn in sorted(filenames):
                full = Path(dirpath) / fn
                rel = full.relative_to(SUB)
                if rel.parts and rel.parts[0] in ("adapters", "skills"):
                    continue
                z.write(full, str(rel).replace("\\", "/"))
    h = sha(out)
    (OUT / "package_sha256.txt").write_text(h + "\n")
    return out, h


def beats_gate(summary: dict) -> bool:
    if summary.get("ADK_VALIDATION") != "OK":
        return False
    if summary.get("proj_flag") != "SAFE":
        return False
    if summary.get("proj_120_hours") is not None and summary["proj_120_hours"] > 9.5:
        return False
    return summary["total"] >= 6 and summary["ext16"] >= 4


def main() -> None:
    assert_protected()
    from adk_submission import validate_directory

    validate_directory(SUB)
    print("ADK_VALIDATION=OK", flush=True)
    os.environ["KAGGLE_SANDBOX_DIR"] = L.SANDBOX

    step = OUT / "eval"
    step.mkdir(exist_ok=True)
    for c in ("vllm-e4b-ladder", "vllm-e4b-clean59", "vllm-e4b-arm4-2"):
        subprocess.run(["docker", "rm", "-f", c], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    PL.start_vllm("vllm-e4b-ladder", None, None)
    time.sleep(3)
    act = PL.probe_base()
    (step / "activation.json").write_text(json.dumps(act, indent=2))
    v = PL.run_val32_base(LABEL, f"submissions/{LABEL}", "vllm-e4b-ladder", step)
    e = PL.run_ext16_base(LABEL, SUB, "vllm-e4b-ladder", step)
    subprocess.run(["docker", "stop", "vllm-e4b-ladder"], check=False)

    gold = SC.load_gold_files()
    latest = []
    for c in range(3):
        dirs = sorted((R / "results/improvement_program_v1").glob(f"candidate_{LABEL}_val32_c{c}_*"))
        assert dirs, c
        latest.append(dirs[-1])
    val_m = SC.analyze_panel(latest, panel="val32", gold=gold)
    ext_m = SC.analyze_panel([step / f"gate_c{i}" for i in range(3)], panel="ext16", gold=gold)
    comb = SC.combine_panels(val_m, ext_m)
    meta = {
        "name": LABEL,
        "card_file": f"{LABEL}.md",
        "kaggle_public": "— (upload only if gate)",
        "expected_kaggle": "hope >= clean59 0.08 if gate",
        "status": f"no-LoRA no-skills 6tools b28 T0.2; ADK_OK; 120h={comb.get('proj_flag')}",
        "package": str(SUB),
        "notes": "clone of e4b_ttc_arm4_2_clean59 minus adapter; +6tools +b28 +T0.2 thoughts",
    }
    payload = SC.write_scorecard(R / "experiments/scorecards" / f"{LABEL}.md", meta, val_m, ext_m)
    summary = {
        "label": LABEL,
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
        "combined_metrics": {k: comb[k] for k in comb if k != "rows"},
        "clean59_baseline_local": CLEAN59_LOCAL,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    SC.append_morning_brief(f"`{LABEL}`", SC.brief_snippet(payload))

    table = (
        "| Candidate | val32 | ext16 | Total /48 | FEE | 120h | Flag |\n"
        "|---|---:|---:|---:|---:|---:|---|\n"
        f"| clean59 (0.08 LB local) | {CLEAN59_LOCAL['val32']}/32 | {CLEAN59_LOCAL['ext16']}/16 | "
        f"**{CLEAN59_LOCAL['total']}/48** | — | — | SAFE |\n"
        f"| `{LABEL}` | {summary['val32']}/32 | {summary['ext16']}/16 | **{summary['total']}/48** | "
        f"{summary.get('file_edit_error')} | {summary.get('proj_120_hours'):.2f}h | {summary.get('proj_flag')} |\n"
    )
    print("==== COMPARISON ====\n" + table, flush=True)

    uploaded = False
    ref = None
    pkg_sha = None
    if beats_gate(summary):
        zpath, pkg_sha = package_tmp()
        print("PACKAGE_SHA256", pkg_sha, flush=True)
        print("UPLOADING", zpath, flush=True)
        msg = f"exp_clean59_v2_noskills 6tools b28 T02 SAFE [{pkg_sha[:8]}]"
        r = subprocess.run(
            [
                str(R / ".venv/bin/kaggle"),
                "competitions",
                "submit",
                "-c",
                "gemma-4-developer-agent",
                "-f",
                str(zpath),
                "-m",
                msg,
            ],
            capture_output=True,
            text=True,
        )
        print(r.stdout, flush=True)
        print(r.stderr, flush=True)
        # confirm queue
        q = subprocess.run(
            [str(R / ".venv/bin/kaggle"), "competitions", "submissions", "-c", "gemma-4-developer-agent"],
            capture_output=True,
            text=True,
        )
        print(q.stdout.splitlines()[:8], flush=True)
        uploaded = r.returncode == 0
        SC.append_morning_brief(
            f"Kaggle upload `{LABEL}`",
            table
            + f"\n- packaged `/tmp/submission_clean59_v2.zip` sha256=`{pkg_sha}`\n"
            + f"- upload_rc={r.returncode} uploaded={uploaded}\n"
            + f"- queue head:\n```\n"
            + "\n".join(q.stdout.splitlines()[:8])
            + "\n```\n",
        )
    else:
        print("NO_UPLOAD gate failed", summary["total"], summary["ext16"], summary.get("proj_flag"), flush=True)
        SC.append_morning_brief(
            f"`{LABEL}` no upload",
            table + f"\n- Gate requires >=6/48 with ext16>=4 SAFE; got {summary['total']}/48 ext16={summary['ext16']}/16\n",
        )

    (OUT / "final.json").write_text(
        json.dumps(
            {
                "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "summary": summary,
                "uploaded": uploaded,
                "package_sha256": pkg_sha,
                "kaggle_message": "exp_clean59_v2_noskills 6tools b28 T02 SAFE" if uploaded else None,
            },
            indent=2,
        )
        + "\n"
    )
    assert_protected()
    # ensure protected zips unchanged
    print("CHALLENGER", sha(R / "submission_e4b_challenger.zip")[:16], flush=True)
    print("BEST", sha(R / "submission_e4b_best.zip")[:16], flush=True)
    print("EVAL_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
