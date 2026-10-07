#!/usr/bin/env python3
"""Build submission.zip with POSIX (forward-slash) entry names.

Windows zip tooling (PowerShell 5.1 Compress-Archive AND .NET
ZipFile.CreateFromDirectory) stores entry names with backslashes, which
breaks path-based extraction on Linux — the competition harness side
(prompts\\system.md becomes a junk filename, so !include fails).
This script guarantees forward slashes and self-verifies the result.

Usage:  python make_zip.py [src_dir] [out_zip]
        (defaults: ./submission -> ./submission.zip)

CONVENTION: the root ./submission.zip is the "currently submittable" slot —
Kaggle requires the uploaded file to be named exactly submission.zip.
Versioned history lives in submissions/ (submission_1.zip, submission_2.zip,
...). Whenever a new version is promoted (e.g. submission_3 with the LoRA
adapter), re-zip it and COPY it over the root submission.zip:
        Copy-Item .\\submissions\\submission_3.zip .\\submission.zip -Force
"""
import os
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "submission")
    OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "submission.zip")
    if not os.path.isdir(SRC):
        sys.exit(f"ERROR: {SRC} not found")

    try:
        # "w" mode truncates the existing zip; no separate delete needed.
        with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
            for dirpath, _, filenames in os.walk(SRC):
                for name in sorted(filenames):
                    full = os.path.join(dirpath, name)
                    arc = os.path.relpath(full, SRC).replace(os.sep, "/")
                    z.write(full, arc)
    except PermissionError:
        sys.exit(
            "FAIL: " + OUT + " is locked by another process.\n"
            "Usual cause: an earlier PowerShell ZipFile.OpenRead(...) that was\n"
            "never disposed. Fix: open a NEW PowerShell window and re-run, or in\n"
            "the old window run:  [GC]::Collect(); [GC]::WaitForPendingFinalizers()"
        )

    with zipfile.ZipFile(OUT) as z:
        names = z.namelist()
        print("submission.zip entries:")
        for n in names:
            print("  " + n)

    bad = [n for n in names if "\\" in n]
    if bad:
        sys.exit(f"FAIL: backslash entry names present: {bad}")
    if "agent.yaml" not in names:
        sys.exit("FAIL: agent.yaml is not at the archive root")
    print("PASS: forward-slash entries, agent.yaml at root. Ready to submit.")


if __name__ == "__main__":
    main()
