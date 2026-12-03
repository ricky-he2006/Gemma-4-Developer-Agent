#!/usr/bin/env python3
"""Build/eval exp_clean59_lora_b28_6tools; upload today's best to Kaggle.

E4B only. No new LoRA training. No skills. Does not modify protected assets.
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

OUT = R / "experiments/exp_clean59_lora_b28_6tools"
OUT.mkdir(exist_ok=True)
SRC = R / "submissions/e4b_ttc_arm4_2_clean59"
LABEL = "exp_clean59_lora_b28_6tools"
SUB = R / "submissions" / LABEL
ADAPTER_NAME = "e4b_clean59_v1"
MODEL = "gemma-4-e4b-it-qat-w4a16-ct"
V2 = R / "submissions/exp_clean59_v2_noskills"
V2_SHA = (OUT / "v2_noskills_tree_sha256.txt").read_text().strip()
V2_SUMMARY = {
    "label": "exp_clean59_v2_noskills",
    "val32": 1,
    "ext16": 4,
    "total": 5,
    "file_edit_error": 13,
    "mean_sec_task": 141.10163946449757,
    "proj_120_hours": 4.703387982149919,
    "proj_flag": "SAFE",
    "ADK_VALIDATION": "OK",
    "sub": V2,
}
SIX = ["run_command", "read_file", "edit_file", "write_file", "get_status", "submit_patch"]
GUARD = """

## Local operating constraints (portable)
- Cap every `read_file` slice to <= 120 lines around `git grep -n` matches (stay under ADK ~14k-token compaction).
- Commit a best-effort source edit by tool call 12; never modify `tests/`; place scratch scripts in `/tmp` only.
"""


def sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def tree_sha(root: Path) -> str:
    h = hashlib.sha256()
    for f in sorted(x for x in root.rglob("*") if x.is_file()):
        h.update(str(f.relative_to(root)).encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def assert_protected() -> None:
    fp = json.loads((R / "experiments/exp_G002_rft_v2/protected_fingerprints.json").read_text())
    for p, h in fp.items():
        assert L.sha(Path(p)) == h, p
    assert tree_sha(V2) == V2_SHA, "exp_clean59_v2_noskills mutated"
    assert (R / "submissions/e4b_ttc_arm4_3_onpolicy_v2").is_dir()
    assert (R / "adapters").is_dir()
    # root adapters/e4b_clean59_v1 must remain; we only copy into submission bundle
    print("PROTECTED_OK", flush=True)


def build_package() -> Path:
    # copy clean59 files without deleting destination trees via rmtree
    for src in SRC.rglob("*"):
        if not src.is_file():
            continue
        rel = src.relative_to(SRC)
        if rel.parts and rel.parts[0] == "skills":
            continue
        target = SUB / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target)
    # ensure adapter bundled from clean59 (or root adapters mirror) into submission only
    ad_src = SRC / "adapters" / ADAPTER_NAME
    if not (ad_src / "adapter_model.safetensors").exists():
        ad_src = R / "adapters" / ADAPTER_NAME
    ad_dst = SUB / "adapters" / ADAPTER_NAME
    ad_dst.mkdir(parents=True, exist_ok=True)
    for fn in ("adapter_model.safetensors", "adapter_config.json"):
        shutil.copy2(ad_src / fn, ad_dst / fn)
    assert not (SUB / "skills").exists()

    # sampling: T=0.2 + thinking 1024 (as specified; matches v2 surgical lift)
    samp = {
        "temperature": 0.2,
        "top_p": 0.95,
        "max_output_tokens": 8192,
        "thinking_config": {"thinking_budget": 1024, "include_thoughts": True},
        "top_k": 64,
    }
    (SUB / "configs/sampling.yaml").write_text(yaml.safe_dump(samp, sort_keys=False))
    (SUB / "configs/sampling_escalation.yaml").write_text(yaml.safe_dump(samp, sort_keys=False))

    (SUB / "eval_config.yaml").write_text(
        yaml.safe_dump(
            {
                "evaluation": {
                    "max_time_minutes": 3.5,
                    "max_tool_calls": 28,
                    "max_turns": 28,
                    "timeout_seconds": 30,
                }
            },
            sort_keys=False,
        )
    )

    # prompts: keep clean59 repro-first; add same two portable guardrails as v2
    for name in ("baseline_solver.md", "escalation_solver.md"):
        p = SUB / "prompts" / name
        t = p.read_text(encoding="utf-8")
        if "Local operating constraints" not in t:
            t = t + GUARD
        p.write_text(t.encode("ascii", "replace").decode("ascii"))

    for p in (SUB / "sub_agents").glob("*.yaml"):
        text = p.read_text()
        # preserve / ensure adapter
        if re.search(r"^adapter:\s+", text, re.M):
            text = re.sub(r"^adapter:\s+\S+", f"adapter: {ADAPTER_NAME}", text, flags=re.M)
        else:
            text = text.replace(f"model: {MODEL}\n", f"model: {MODEL}\nadapter: {ADAPTER_NAME}\n", 1)
        text = re.sub(r"model:\s+\S+", f"model: {MODEL}", text)
        assert "31b" not in text.lower()
        # strip skills if any
        text = re.sub(r"^skills:\n(?:[ \t]+- .+\n)+", "", text, flags=re.M)
        m = re.search(r"^tools:\n(?:[ \t]+- .+\n)+", text, re.M)
        assert m, p
        tools_block = "tools:\n" + "".join(f"  - {t}\n" for t in SIX)
        text = text[: m.start()] + tools_block + text[m.end() :]
        p.write_text(text)

    assert "adapter: e4b_clean59_v1" in (SUB / "sub_agents/baseline_solver.yaml").read_text()
    assert "adapter: e4b_clean59_v1" in (SUB / "sub_agents/fresh_escalation_solver.yaml").read_text()
    return SUB


def package_zip(sub: Path, out: Path) -> str:
    if out.exists():
        out.unlink()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for dirpath, _, filenames in os.walk(sub):
            for fn in sorted(filenames):
                full = Path(dirpath) / fn
                rel = full.relative_to(sub)
                if rel.parts and rel.parts[0] == "skills":
                    continue
                z.write(full, str(rel).replace("\\", "/"))
    return sha_file(out)


def beats_lora_gate(s: dict) -> bool:
    if s.get("ADK_VALIDATION") != "OK" or s.get("proj_flag") != "SAFE":
        return False
    if s.get("proj_120_hours") is not None and s["proj_120_hours"] > 9.5:
        return False
    return s["total"] >= 6 and s["ext16"] >= 4


def main() -> None:
    assert_protected()
    print("=== BUILD", LABEL, "===", flush=True)
    build_package()
    from adk_submission import validate_directory

    validate_directory(SUB)
    print("ADK_VALIDATION=OK", flush=True)
    assert_protected()

    os.environ["KAGGLE_SANDBOX_DIR"] = L.SANDBOX
    step = OUT / "eval"
    step.mkdir(exist_ok=True)
    adapter_path = SUB / "adapters" / ADAPTER_NAME
    adapter_rel = str(adapter_path)

    for c in ("vllm-e4b-ladder", "vllm-e4b-clean59", "vllm-e4b-arm4-2"):
        subprocess.run(["docker", "rm", "-f", c], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    PL.start_vllm("vllm-e4b-ladder", ADAPTER_NAME, adapter_path)
    time.sleep(3)
    act = L.probe_logits([ADAPTER_NAME])
    (step / "activation.json").write_text(json.dumps(act, indent=2))
    assert act.get("activation_passed") and float(act.get("max_abs_delta_logit") or 0) > 0, act
    print("ACTIVATION_OK", act.get("max_abs_delta_logit"), flush=True)

    v = L.run_val32(LABEL, f"submissions/{LABEL}", adapter_rel, "vllm-e4b-ladder", step, None)
    e = L.run_ext16(LABEL, SUB, adapter_path, "vllm-e4b-ladder", step, None)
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
        "kaggle_public": "— (today slot upload decision)",
        "expected_kaggle": "—",
        "status": f"clean59 LoRA + 6tools + b28; ADK_OK; 120h={comb.get('proj_flag')}",
        "package": str(SUB),
        "notes": "preserves e4b_clean59_v1; no skills; no new training",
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
        "sub": SUB,
        "combined_metrics": {k: comb[k] for k in comb if k != "rows"},
    }
    (OUT / "summary.json").write_text(json.dumps({k: summary[k] for k in summary if k != "sub"}, indent=2) + "\n")
    SC.append_morning_brief(f"`{LABEL}`", SC.brief_snippet(payload))
    print(
        "LORA_DONE",
        json.dumps({k: summary[k] for k in ("label", "val32", "ext16", "total", "file_edit_error", "proj_flag", "proj_120_hours")}, indent=2),
        flush=True,
    )
    assert_protected()

    # ---- STEP 2: choose upload ----
    if beats_lora_gate(summary):
        chosen = summary
        msg = "exp_clean59_lora_b28_6tools e4b_clean59_v1 6tools b28 SAFE"
    else:
        chosen = dict(V2_SUMMARY)
        msg = "exp_clean59_v2_noskills noLoRA 6tools b28 T02 5/48 SAFE"
        print("FALLBACK_TO_V2_NOSKILLS", summary["total"], summary["ext16"], summary.get("proj_flag"), flush=True)

    zpath = Path("/tmp/submission_final_today.zip")
    pkg_sha = package_zip(chosen["sub"], zpath)
    print("PACKAGE_SHA256", pkg_sha, flush=True)
    print("UPLOAD_CANDIDATE", chosen["label"], f"{chosen['total']}/48", "msg=", msg, flush=True)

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
            f"{msg} [{pkg_sha[:8]}]",
        ],
        capture_output=True,
        text=True,
    )
    print("SUBMIT_RC", r.returncode, flush=True)
    print(r.stdout, flush=True)
    print(r.stderr, flush=True)

    q = subprocess.run(
        [str(R / ".venv/bin/kaggle"), "competitions", "submissions", "-c", "gemma-4-developer-agent"],
        capture_output=True,
        text=True,
    )
    head = "\n".join(q.stdout.splitlines()[:10])
    print("QUEUE\n" + head, flush=True)

    # parse ref/date from first data row if present
    ref = None
    ts = None
    for line in q.stdout.splitlines():
        if line.strip().startswith("----") or "fileName" in line or not line.strip():
            continue
        parts = line.split()
        if parts and parts[0].isdigit():
            ref = parts[0]
            # date usually columns after fileName
            m = re.search(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d+)", line)
            ts = m.group(1) if m else None
            break

    table = (
        "| Candidate | val32 | ext16 | Total /48 | FEE | 120h | Flag |\n"
        "|---|---:|---:|---:|---:|---:|---|\n"
        f"| `exp_clean59_v2_noskills` | {V2_SUMMARY['val32']}/32 | {V2_SUMMARY['ext16']}/16 | "
        f"**{V2_SUMMARY['total']}/48** | {V2_SUMMARY['file_edit_error']} | {V2_SUMMARY['proj_120_hours']:.2f}h | {V2_SUMMARY['proj_flag']} |\n"
        f"| `{LABEL}` | {summary['val32']}/32 | {summary['ext16']}/16 | **{summary['total']}/48** | "
        f"{summary.get('file_edit_error')} | {summary.get('proj_120_hours'):.2f}h | {summary.get('proj_flag')} |\n"
        f"| **uploaded** | — | — | **{chosen['label']}** | — | — | ref={ref} |\n"
    )
    SC.append_morning_brief(
        "today Kaggle slot upload",
        table
        + f"\n- packaged `/tmp/submission_final_today.zip` sha256=`{pkg_sha}`\n"
        + f"- message: `{msg} [{pkg_sha[:8]}]`\n"
        + f"- submit_rc={r.returncode}; Ref **{ref}** @ `{ts}`\n"
        + f"- queue head:\n```\n{head}\n```\n"
        + "- protected assets + `exp_clean59_v2_noskills/` untouched\n",
    )

    (OUT / "final.json").write_text(
        json.dumps(
            {
                "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "lora_summary": {k: summary[k] for k in summary if k != "sub"},
                "uploaded_label": chosen["label"],
                "message": msg,
                "package_sha256": pkg_sha,
                "submit_rc": r.returncode,
                "kaggle_ref": ref,
                "kaggle_timestamp": ts,
            },
            indent=2,
        )
        + "\n"
    )
    assert_protected()
    print("CHALLENGER", sha_file(R / "submission_e4b_challenger.zip")[:16], flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
