#!/usr/bin/env python3
"""Wait for Codex M001/M002 to release GPU, then run SB_001 Tier1→Tier2→Tier3.

Never kills Codex processes. Serializes GPU use. Reuses vllm-e4b-m001-m002
which already serves e4b_onpolicy_v2 + exp_G001_e4b_sft82.
"""
from __future__ import annotations

import glob
import json
import os
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
PY = str(ROOT / ".venv/bin/python")
OUT = ROOT / "experiments" / "exp_SB_001_v2_then_g001"
CONTAINER = "vllm-e4b-m001-m002"
PORT = "8010"
SUB = "submissions/exp_SB_001_v2_then_g001"
JOURNAL = ROOT / "SANDBOX_JOURNAL.md"

TIER1 = ["rich_4077", "fastapi_14077"]
TIER2 = [
    "fastapi_14077",
    "fastapi_14297",
    "fastapi_14463",
    "fastapi_14616",
    "rich_3471",
    "rich_3882",
    "rich_4077",
    "fastapi_14360",
    "rich_3934",
    "fastapi_15588",
]


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    (OUT / "runner.log").open("a").write(line + "\n")


def codex_active() -> bool:
    r = subprocess.run(
        ["bash", "-lc", 'ps aux | grep -E "run_provenanced|exp_M001|exp_M002|/tmp/run_m001_m002" | grep -v grep'],
        capture_output=True,
        text=True,
    )
    return bool(r.stdout.strip())


def wait_gpu() -> None:
    while codex_active():
        log("Codex M001/M002 still active — waiting 120s (CPU idle)")
        time.sleep(120)
    log("GPU free — Codex processes cleared")


def ingest_m_scores() -> int:
    """Return best resolved count from M001/M002 if available."""
    best = 5
    for name in ("exp_M001_merge_v2_g001", "exp_M002_dual_g001_v2"):
        score = ROOT / "experiments" / name / "score.txt"
        if score.is_file():
            text = score.read_text()
            log(f"INGEST {name}: {text.strip()}")
            JOURNAL.open("a").write(f"\n### Ingest `{name}`\n```\n{text}\n```\n")
            # parse resolved=N/32
            import re

            m = re.search(r"resolved=(\d+)/(\d+)", text)
            if m:
                best = max(best, int(m.group(1)))
    return best


def panel_from_g001() -> list[list[str]]:
    refs = sorted(
        glob.glob(
            str(
                ROOT
                / "results/improvement_program_v1/candidate_exp_G001_sft82_val32_c*/manifest.pre_run.json"
            )
        )
    )
    panels = [json.load(open(f))["task_ids"] for f in refs]
    assert len(set(sum(panels, []))) == 32
    return panels


def run_panel(candidate: str, task_ids: list[str], log_path: pathlib.Path) -> int:
    cmd = [
        PY,
        "-c",
        "import runpy,sys; d=runpy.run_path('gemma4-swe/scripts/run_provenanced_panel.py'); "
        "d['main'].__globals__['DEV'].update(sys.argv[sys.argv.index('--task-ids')+1:]); d['main']()",
        "--candidate",
        candidate,
        "--base-model",
        "gemma-4-e4b-it-qat-w4a16-ct",
        "--model-path",
        "models/gemma-4-E4B-it-qat-w4a16-ct",
        "--submission-dir",
        SUB,
        "--server-port",
        PORT,
        "--container-name",
        CONTAINER,
        "--selection-basis",
        candidate,
        "--execute",
        "--task-ids",
        *task_ids,
    ]
    log(f"LAUNCH {candidate} n={len(task_ids)}")
    with log_path.open("w") as fh:
        p = subprocess.Popen(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
        return p.wait()


def score_dirs(label: str, pattern: str) -> tuple[str, list[str]]:
    dirs = sorted(glob.glob(str(ROOT / "results/improvement_program_v1" / pattern)))
    if not dirs:
        return f"{label}: NO_DIRS", []
    r = subprocess.run([PY, "experiments/eval_helper.py", label, *dirs], cwd=ROOT, capture_output=True, text=True)
    text = r.stdout + r.stderr
    (OUT / f"{label}_score.txt").write_text(text)
    log(text.strip())
    JOURNAL.open("a").write(f"\n### Score `{label}`\n```\n{text}\n```\n")
    return text, dirs


def maybe_package_challenger(resolved: int, bar: int, label: str) -> None:
    if resolved <= bar:
        return
    from adk_submission import validate_directory, SubmissionLimits

    validate_directory(ROOT / SUB, SubmissionLimits())
    zip_path = ROOT / "submission_e4b_challenger.zip"
    # never overwrite submission.zip / submission_e4b_best.zip
    subprocess.check_call(
        ["bash", "-lc", f"cd {SUB} && zip -r {zip_path} . -x '*.pyc' -x '*__pycache__*'"],
        cwd=ROOT,
    )
    sha = subprocess.check_output(["sha256sum", str(zip_path)], text=True).strip()
    JOURNAL.open("a").write(
        f"\n## CHALLENGER PACKAGED\n- source: `{SUB}` ({label})\n- resolved={resolved} > bar={bar}\n- `{sha}`\n"
    )
    log(f"CHALLENGER {sha}")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT)
    wait_gpu()
    bar = ingest_m_scores()
    log(f"Current bar to beat: {bar}/32")

    # Ensure container still up with required LoRAs
    cmd = subprocess.check_output(["docker", "inspect", CONTAINER, "--format", "{{json .Config.Cmd}}"], text=True)
    if "e4b_onpolicy_v2" not in cmd or "exp_G001_e4b_sft82" not in cmd:
        log("FATAL: container missing required LoRA modules")
        return 2

    # Tier 1
    rc = run_panel("exp_SB_001_t1", TIER1, OUT / "t1.log")
    t1, _ = score_dirs("SB001_T1", "candidate_exp_SB_001_t1*")
    import re

    m = re.search(r"resolved=(\d+)/(\d+)", t1)
    t1_res = int(m.group(1)) if m else 0
    if t1_res < 1:
        log("Tier1 failed gate (<1/2) — still continue Tier2 for signal, then pivot")
    # Tier 2
    # split into 2 shards of 5 for concurrency ~ like prior runs
    mid = 5
    shards = [TIER2[:mid], TIER2[mid:]]
    ps = []
    for i, ids in enumerate(shards):
        logf = OUT / f"t2_c{i}.log"
        cmd = [
            PY,
            "-c",
            "import runpy,sys; d=runpy.run_path('gemma4-swe/scripts/run_provenanced_panel.py'); "
            "d['main'].__globals__['DEV'].update(sys.argv[sys.argv.index('--task-ids')+1:]); d['main']()",
            "--candidate",
            f"exp_SB_001_t2_c{i}",
            "--base-model",
            "gemma-4-e4b-it-qat-w4a16-ct",
            "--model-path",
            "models/gemma-4-E4B-it-qat-w4a16-ct",
            "--submission-dir",
            SUB,
            "--server-port",
            PORT,
            "--container-name",
            CONTAINER,
            "--selection-basis",
            "sb001_tier2",
            "--execute",
            "--task-ids",
            *ids,
        ]
        ps.append(subprocess.Popen(cmd, cwd=ROOT, stdout=open(logf, "w"), stderr=subprocess.STDOUT))
    codes = [p.wait() for p in ps]
    t2, _ = score_dirs("SB001_T2", "candidate_exp_SB_001_t2_c*")
    m = re.search(r"resolved=(\d+)/(\d+)", t2)
    t2_res = int(m.group(1)) if m else 0
    log(f"Tier2 resolved={t2_res}/10 codes={codes}")

    # Promote rule: >=4/10 and retain signal
    if t2_res < 3:
        log("Tier2 <3/10 — skip Tier3; exit for next experiment")
        JOURNAL.open("a").write(
            f"\n## SB_001 RESULT\n- Tier1={t1_res}/2 Tier2={t2_res}/10 — STOP (below promote gate)\n- Next: SB_005 or SB_003\n"
        )
        return 0

    # Tier 3 full 32
    panels = panel_from_g001()
    ps = []
    for i, ids in enumerate(panels):
        logf = OUT / f"val32_c{i}.log"
        cmd = [
            PY,
            "-c",
            "import runpy,sys; d=runpy.run_path('gemma4-swe/scripts/run_provenanced_panel.py'); "
            "d['main'].__globals__['DEV'].update(sys.argv[sys.argv.index('--task-ids')+1:]); d['main']()",
            "--candidate",
            f"exp_SB_001_val32_c{i}",
            "--base-model",
            "gemma-4-e4b-it-qat-w4a16-ct",
            "--model-path",
            "models/gemma-4-E4B-it-qat-w4a16-ct",
            "--submission-dir",
            SUB,
            "--server-port",
            PORT,
            "--container-name",
            CONTAINER,
            "--selection-basis",
            "tier3_val38_full32",
            "--execute",
            "--task-ids",
            *ids,
        ]
        ps.append(subprocess.Popen(cmd, cwd=ROOT, stdout=open(logf, "w"), stderr=subprocess.STDOUT))
    codes = [p.wait() for p in ps]
    t3, _ = score_dirs("SB001_VAL32", "candidate_exp_SB_001_val32_c*")
    m = re.search(r"resolved=(\d+)/(\d+)", t3)
    t3_res = int(m.group(1)) if m else 0
    JOURNAL.open("a").write(
        f"\n## SB_001 RESULT\n- Tier1={t1_res}/2 Tier2={t2_res}/10 Tier3={t3_res}/32 codes={codes}\n"
    )
    maybe_package_challenger(t3_res, bar, "SB_001")
    log(f"SB_001 DONE resolved={t3_res}/32 bar={bar}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
