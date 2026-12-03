#!/usr/bin/env python3
"""Compute exact Tier-2 / Tier-3 metrics from run_provenanced_panel outputs."""
import json
import pathlib
import re
import sys


def patch_files(patch_text: str) -> set[str]:
    return set(re.findall(r"^(?:--- a/|\+\+\+ b/)(\S+)", patch_text or "", re.M))


def main() -> None:
    if len(sys.argv) < 3:
        print("Usage: eval_helper.py <label> <run_dir1> [<run_dir2> ...]")
        sys.exit(1)
    label = sys.argv[1]
    run_dirs = [pathlib.Path(p) for p in sys.argv[2:]]

    gold_files = {}
    for line in pathlib.Path("gemma4-swe/data/splits/validation.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        gold_files[row["instance_id"]] = patch_files(row.get("patch", ""))

    rows = []
    for rd in run_dirs:
        tr = rd / "results" / "task_results.jsonl"
        for line in tr.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            iid = r["instance_id"]
            resolved = bool(r.get("resolved"))
            exit_code = r.get("test_exit_code")
            pfile = rd / "results" / "patches" / f"{iid}.patch"
            ptext = pfile.read_text(errors="replace") if pfile.exists() else ""
            tfiles = patch_files(ptext)
            gfiles = gold_files.get(iid, set())
            right_file = bool(tfiles & gfiles) if tfiles and gfiles else False

            tfile = rd / "results" / "traces" / f"trace_{iid}.json"
            tdata = json.loads(tfile.read_text()) if tfile.exists() else {}
            fm = tdata.get("final_metrics", {})
            tools = fm.get("total_tool_calls", fm.get("tool_calls", 0))
            if not tools and tdata.get("steps"):
                tools = sum(len(s.get("tool_calls", [])) for s in tdata["steps"])

            lfile = rd / "results" / "logs" / f"{iid}.log"
            ltext = lfile.read_text(errors="replace") if lfile.exists() else ""
            combined = json.dumps(tdata) + "\n" + ltext
            fee = ("FileEditError" in combined) or ("old_string not found" in combined)
            to300 = (r.get("error") == "agent_timeout") or ("timed out" in str(r.get("error") or "").lower()) or ("agent timed out" in ltext.lower())
            rows.append({
                "iid": iid, "resolved": resolved, "exit": exit_code,
                "tools": tools, "non_empty": len(ptext) > 0,
                "rf": right_file, "fee": fee, "to300": to300,
            })

    n = len(rows)
    res = sum(r["resolved"] for r in rows)
    rf_all = sum(r["rf"] for r in rows)
    failed = [r for r in rows if not r["resolved"]]
    rf_fail = sum(r["rf"] for r in failed)
    ne = sum(r["non_empty"] for r in rows)
    avg_t = sum(r["tools"] for r in rows) / n if n else 0
    ex2 = sum(1 for r in rows if r["exit"] == 2)
    ex124 = sum(1 for r in rows if r["exit"] == 124)
    fee = sum(r["fee"] for r in rows)
    to300 = sum(r["to300"] for r in rows)
    print(
        f"{label}: n={n} | resolved={res}/{n} ({100*res/n:.1f}%) | "
        f"rf_all={rf_all}/{n} ({100*rf_all/n:.1f}%) | rf_fail={rf_fail}/{len(failed)} ({100*rf_fail/len(failed) if failed else 0:.1f}%) | "
        f"non_empty={ne}/{n} ({100*ne/n:.1f}%) | avg_tools={avg_t:.1f} | "
        f"exit=2:{ex2} | exit=124:{ex124} | FileEditError:{fee} | timeout_300s:{to300}"
    )
    print("  RESOLVED:", [r["iid"] for r in rows if r["resolved"]])


if __name__ == "__main__":
    main()
