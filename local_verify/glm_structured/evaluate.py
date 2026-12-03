"""Private hidden evaluator — runs ONLY after the teacher attempt finishes.

GLM never sees test_patch. Reuses local_verify/in_container.py via Docker.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "gemma-4-developer-agent"
HERE = ROOT / "local_verify"
IMAGE = "gemma4-sandbox:local"


def private_evaluate(task: dict, patch_text: str, outdir: Path) -> dict[str, Any]:
    outdir = Path(outdir)
    if outdir.exists():
        shutil.rmtree(outdir)
    data = outdir / "_data"
    data.mkdir(parents=True)
    (data / "patch.diff").write_text(patch_text or "", encoding="utf-8")

    # Snapshot resolution (same as verify_patch).
    snap = PKG / "snapshots" / f"{task['instance_id']}.tgz"
    if not snap.is_file():
        snap = PKG / "snapshots" / (
            f"{task['repo'].split('/')[-1]}_{task['instance_id'].rsplit('_', 1)[-1]}.tgz"
        )
    if not snap.is_file():
        return {"resolved": False, "error": f"missing snapshot for {task['instance_id']}"}

    cmd = [
        "docker", "run", "--rm", "--network", "none",
        "-e", "VERIFY_MODE=agent",
        "-v", f"{PKG / 'wheels'}:/wheels:ro",
        "-v", f"{PKG / 'tasks.jsonl'}:/data/tasks.jsonl:ro",
        "-v", f"{PKG / 'sandbox' / 'setup.py'}:/sandbox/setup.py:ro",
        "-v", f"{snap}:/data/snapshot.tgz:ro",
        "-v", f"{data / 'patch.diff'}:/data/patch.diff:ro",
        "-v", f"{HERE / 'in_container.py'}:/opt/verify/in_container.py:ro",
        "-v", f"{outdir}:/out",
        IMAGE, "python3", "/opt/verify/in_container.py", task["instance_id"],
    ]
    log = outdir / "container.log"
    with log.open("w", encoding="utf-8") as fh:
        proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, timeout=2400)
    report_path = outdir / "report.json"
    if not report_path.is_file():
        return {
            "resolved": False,
            "error": f"no report (docker rc={proc.returncode})",
            "container_log": log.read_text(encoding="utf-8", errors="replace")[-4000:],
        }
    return json.loads(report_path.read_text(encoding="utf-8"))
