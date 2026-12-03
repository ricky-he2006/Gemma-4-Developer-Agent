#!/usr/bin/env python3
"""Mark every archived WEB-ASSISTED attempt as non-training-eligible (§1).

The web-enabled pilot was run under results/qwen_teacher_web_assisted/ and is
preserved there. Because ``web_search``/``web_fetch`` were REGISTERED in that
run, every trajectory from it is treated as ``web_assisted`` and is NOT
training data — whether or not a particular attempt actually called a web tool.
The capability's mere availability taints the run for competition-compatibility
purposes (spec §1: "Mark every trajectory from it:
{'web_assisted': true, 'training_eligible': false}").

This script walks the archive and (re)writes each attempt's ``metadata.json``,
reusing ``teacher_metadata.build_attempt_metadata`` for the shared integrity
signals, then forces the three eligibility flags off and records the taint
reason. It writes only ``metadata.json`` into existing attempt dirs and never
touches the clean run, Submission 2, V10, or V10.1.

Usage:
  python mark_web_assisted.py [--root-dir results/qwen_teacher_web_assisted]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import teacher_metadata as tmeta  # noqa: E402

PIPE = os.path.dirname(HERE)
PROJ = os.path.dirname(PIPE)
WEB = os.path.join(PROJ, "results", "qwen_teacher_web_assisted")

TAINT_REASON = ("web_search/web_fetch were registered/available in this run; "
                "archive is analysis-only, NOT training data (spec section 1)")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root-dir", default=WEB,
                    help="web-assisted archive (default "
                         "results/qwen_teacher_web_assisted)")
    args = ap.parse_args()
    root = args.root_dir
    if not os.path.isabs(root):
        root = os.path.join(PROJ, root)
    root = os.path.abspath(root)
    if not os.path.isdir(root):
        sys.exit(f"archive dir does not exist: {root}")

    marked = 0
    for task in sorted(os.listdir(root)):
        tdir = os.path.join(root, task)
        if not os.path.isdir(tdir) or task.startswith("."):
            continue
        for name in sorted(os.listdir(tdir)):
            if not name.startswith("attempt_"):
                continue
            adir = os.path.join(tdir, name)
            if not os.path.isdir(adir):
                continue
            try:
                attempt = int(name.rsplit("_", 1)[1])
            except ValueError:
                attempt = 0
            meta = tmeta.build_attempt_metadata(task, attempt, {}, adir)
            # Force the archive-wide taint on (the web capability was present
            # for the whole run, regardless of per-attempt usage).
            meta["web_assisted"] = True
            meta["competition_compatible"] = False
            meta["training_eligible"] = False
            meta["tainted_reason"] = TAINT_REASON
            meta.setdefault("exposure_guarantees", {})["web_tools_available"] = True
            with open(os.path.join(adir, "metadata.json"), "w",
                      encoding="utf-8") as fh:
                json.dump(meta, fh, indent=2)
            marked += 1
            print(f"marked {os.path.relpath(adir, PROJ)}")
    print(f"\n[mark_web_assisted] marked {marked} attempt(s) under "
          f"{os.path.relpath(root, PROJ)}")


if __name__ == "__main__":
    main()
