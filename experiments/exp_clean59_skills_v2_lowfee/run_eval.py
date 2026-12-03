#!/usr/bin/env python3
"""Eval exp_clean59_skills_v2_lowfee on val32+ext16 (E4B base, no LoRA). No Kaggle upload."""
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
import run_ladder as PL  # noqa: E402  # portable helpers: run_val32_base/run_ext16_base/start_vllm

OUT = R / "experiments/exp_clean59_skills_v2_lowfee"
LABEL = "exp_clean59_skills_v2_lowfee"
SUB = R / "submissions" / LABEL
STEP4_FEE = 22
MODEL = "gemma-4-e4b-it-qat-w4a16-ct"


def assert_protected_core() -> None:
    fp = json.loads((R / "experiments/exp_G002_rft_v2/protected_fingerprints.json").read_text())
    for p, h in fp.items():
        assert L.sha(Path(p)) == h, p
    print("PROTECTED_OK", flush=True)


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
    meta = {
        "file": "submission_e4b_challenger.zip",
        "candidate": LABEL,
        "sha256": h,
        "bytes": out.stat().st_size,
        "val32": f"{summary['val32']}/32",
        "ext16": f"{summary['ext16']}/16",
        "combined": f"{summary['total']}/48",
        "file_edit_error": summary.get("file_edit_error"),
        "proj_120_hours": summary.get("proj_120_hours"),
        "proj_flag": summary.get("proj_flag"),
        "replaced_step4": True,
        "kaggle_upload": False,
    }
    (OUT / "challenger_promoted.json").write_text(json.dumps(meta, indent=2) + "\n")
    return h


def main() -> None:
    assert_protected_core()
    os.environ["KAGGLE_SANDBOX_DIR"] = L.SANDBOX
    from adk_submission import validate_directory

    validate_directory(SUB)
    assert not (SUB / "adapters").exists()
    print("ADK_VALIDATION=OK", LABEL, flush=True)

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
    val_dirs = SC.resolve_glob_dirs([f"results/improvement_program_v1/candidate_{LABEL}_val32_c*"])
    ext_dirs = [step / f"gate_c{i}" for i in range(3)]
    val_m = SC.analyze_panel(val_dirs, panel="val32", gold=gold)
    ext_m = SC.analyze_panel(ext_dirs, panel="ext16", gold=gold)
    comb = SC.combine_panels(val_m, ext_m)
    meta = {
        "name": LABEL,
        "card_file": f"{LABEL}.md",
        "kaggle_public": "— (local; banked challenger lineage)",
        "expected_kaggle": "aim beat Step4 FEE while keeping >=8/48",
        "status": f"ADK_OK; 120h={comb.get('proj_flag')}; no LoRA",
        "package": str(SUB),
        "notes": "v2 low-FEE: locate no lineno prefixes; turn-9 edit discipline; twin-path patchcheck",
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
        "step4_fee": STEP4_FEE,
        "activation": act,
        "combined_metrics": {k: comb[k] for k in comb if k != "rows"},
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (step / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    # complementarity refresh
    payloads = {}
    for k in SC.CORPORA:
        try:
            payloads[k] = SC.build_candidate(k)
        except Exception as exc:  # noqa: BLE001
            print("CORPUS_SKIP", k, exc, flush=True)
    for lab in (
        "exp_clean59_skills_repolens_patchcheck",
        LABEL,
        "exp_G001_b35_6tools_calibrated",
        "exp_hybrid_g001_clean59_reviewer",
    ):
        p = R / "experiments/scorecards" / f"{lab}.json"
        if p.exists():
            payloads[lab] = json.loads(p.read_text())
    (R / "experiments/scorecards/COMPLEMENTARITY.md").write_text(SC.complementarity_matrix(payloads))
    SC.update_index(payloads)

    safe = summary.get("proj_flag") == "SAFE"
    beat = (
        summary["total"] >= 8
        and summary["ext16"] >= 4
        and summary.get("file_edit_error") is not None
        and summary["file_edit_error"] < STEP4_FEE
        and safe
    )
    promoted = False
    sha = None
    if beat:
        sha = package_challenger(SUB, summary)
        promoted = True
        print("PROMOTED_V2", sha, flush=True)
    else:
        print(
            "NO_PROMOTE_V2",
            json.dumps(
                {
                    "total": summary["total"],
                    "ext16": summary["ext16"],
                    "fee": summary.get("file_edit_error"),
                    "step4_fee": STEP4_FEE,
                    "safe": safe,
                }
            ),
            flush=True,
        )

    # brief
    winner = LABEL if promoted else "exp_clean59_skills_repolens_patchcheck"
    if promoted:
        win_line = (
            f"- **Promoted** `{LABEL}` over Step4: **{summary['val32']}/32+{summary['ext16']}/16="
            f"{summary['total']}/48** FEE **{summary.get('file_edit_error')}** < {STEP4_FEE}; "
            f"120h **{summary.get('proj_120_hours'):.2f}h SAFE**; sha256=`{sha}`"
        )
    else:
        bank = json.loads((OUT / "step4_banked.json").read_text())
        win_line = (
            f"- Kept banked Step4 challenger: **8/48** FEE 22; v2 got "
            f"**{summary['val32']}/32+{summary['ext16']}/16={summary['total']}/48** "
            f"FEE={summary.get('file_edit_error')} flag={summary.get('proj_flag')} (no overwrite)"
        )
        sha = bank["sha256"]

    SC.append_morning_brief(
        f"`{LABEL}` local /48",
        "\n".join(
            [
                SC.brief_snippet(payload),
                f"- Step4 FEE baseline: **{STEP4_FEE}**",
                win_line,
                "- No Kaggle upload executed.",
            ]
        ),
    )
    assert_protected_core()

    # Final print for user
    bank = json.loads((OUT / "step4_banked.json").read_text()) if not promoted else json.loads((OUT / "challenger_promoted.json").read_text())
    print("==== WINNING_CHALLENGER ====", flush=True)
    print("candidate:", bank.get("candidate", winner), flush=True)
    print("breakdown:", bank.get("combined") or f"{summary['total']}/48", flush=True)
    print("val32/ext16:", bank.get("val32"), bank.get("ext16"), flush=True)
    print("FileEditError:", bank.get("file_edit_error", summary.get("file_edit_error")), flush=True)
    print("120h:", bank.get("proj_120_hours", summary.get("proj_120_hours")), bank.get("proj_flag", summary.get("proj_flag")), flush=True)
    print("sha256:", bank["sha256"], flush=True)
    print(
        "MANUAL_UPLOAD_COMMANDS:\n"
        "cp -f submission_e4b_challenger.zip /tmp/submission.zip\n"
        "# then: kaggle competitions submit -c <COMPETITION> -f /tmp/submission.zip -m \"clean59_skills no-LoRA banked\"\n"
        "# (repo submission.zip left untouched; do NOT run upload from this agent)",
        flush=True,
    )
    (OUT / "final_print.txt").write_text(
        json.dumps({"bank": bank, "v2_summary": summary, "promoted": promoted}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
