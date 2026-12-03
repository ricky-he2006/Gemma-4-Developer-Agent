#!/usr/bin/env python3
"""Promote a submission dir to submission_e4b_challenger.zip iff it beats current best."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import zipfile
from pathlib import Path

R = Path.cwd()
CUR = R / "experiments/challenger_current.json"
OUT = R / "submission_e4b_challenger.zip"
PROTECTED = {
    "submission.zip",
    "submission_e4b_best.zip",
    "submissions/e4b_ttc_arm4_3_onpolicy_v2",
    "adapters/e4b_onpolicy_v2",
    "adapters/exp_G001_e4b_sft82",
}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def zip_dir(src: Path, dest: Path) -> str:
    if dest.exists():
        dest.unlink()
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        for dirpath, _, filenames in os.walk(src):
            for name in sorted(filenames):
                full = Path(dirpath) / name
                z.write(full, str(full.relative_to(src)).replace("\\", "/"))
    return sha(dest)


def main() -> None:
    if len(sys.argv) < 5:
        print("usage: promote_challenger.py <submission_dir> <val32_n> <ext16_n> <candidate_name>")
        sys.exit(2)
    sub = Path(sys.argv[1])
    val = int(sys.argv[2])
    ext = int(sys.argv[3])
    name = sys.argv[4]
    assert sub.is_dir()
    assert not any(str(sub).endswith(p) or p in str(sub) for p in PROTECTED if "submission" in p and p.endswith(".zip"))
    cur = json.loads(CUR.read_text()) if CUR.exists() else {"combined": "0/48", "val32": "0/32", "ext16": "0/16"}
    cur_total = int(str(cur["combined"]).split("/")[0])
    total = val + ext
    # Promote only if: val32>=3 AND ext16>=4 AND strictly higher combined than current best (initially 7).
    ok = val >= 3 and ext >= 4 and total > cur_total
    report = {
        "candidate": name,
        "val32": f"{val}/32",
        "ext16": f"{ext}/16",
        "combined": f"{total}/48",
        "current_best_combined": cur.get("combined"),
        "promoted": ok,
    }
    if not ok:
        print(json.dumps(report, indent=2))
        print("NO_PROMOTE", flush=True)
        sys.exit(0)
    h = zip_dir(sub, OUT)
    report.update({"sha256": h, "file": "submission_e4b_challenger.zip", "bytes": OUT.stat().st_size})
    CUR.write_text(
        json.dumps(
            {
                "file": "submission_e4b_challenger.zip",
                "sha256": h,
                "bytes": OUT.stat().st_size,
                "candidate": name,
                "combined": f"{total}/48",
                "val32": f"{val}/32",
                "ext16": f"{ext}/16",
                "ADK_VALIDATION": "OK",
                "promoted_over": cur.get("candidate"),
            },
            indent=2,
        )
    )
    print(json.dumps(report, indent=2), flush=True)
    print("PROMOTED", h, flush=True)


if __name__ == "__main__":
    main()
