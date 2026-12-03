#!/usr/bin/env python3
"""Compare arm4_2_dev91 vs arm4_3 + e4b_onpolicy_v2 on dev91 (all 91 + unseen slice)."""
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "gemma4-swe/scripts"))
import run_provenanced_panel as rpp  # noqa: E402


def patch_files(t: str) -> set[str]:
    return set(re.findall(r"^(?:--- a/|\+\+\+ b/)(\S+)", t or "", re.M))


def load_run(pattern: str, gold_files: dict[str, set[str]], v2_ids: set[str]) -> list[dict]:
    rows = []
    for rd in sorted((ROOT / "results/improvement_program_v1").glob(pattern)):
        tr = rd / "results/task_results.jsonl"
        if not tr.is_file():
            continue
        for line in tr.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            iid = r["instance_id"]
            pfile = rd / "results/patches" / f"{iid}.patch"
            ptext = pfile.read_text(errors="replace") if pfile.exists() else ""
            tfiles = patch_files(ptext)
            gfiles = gold_files.get(iid, set())
            rf = bool(tfiles & gfiles) if tfiles and gfiles else False
            tfile = rd / "results/traces" / f"trace_{iid}.json"
            tdata = json.loads(tfile.read_text()) if tfile.exists() else {}
            fm = tdata.get("final_metrics", {})
            tools = fm.get("total_tool_calls", fm.get("tool_calls", 0))
            if not tools and tdata.get("steps"):
                tools = sum(len(s.get("tool_calls", [])) for s in tdata["steps"])
            lfile = rd / "results/logs" / f"{iid}.log"
            ltext = lfile.read_text(errors="replace") if lfile.exists() else ""
            comb = json.dumps(tdata) + "\n" + ltext
            fee = ("FileEditError" in comb) or ("old_string not found" in comb)
            to300 = (
                (r.get("error") == "agent_timeout")
                or ("timed out" in str(r.get("error") or "").lower())
                or ("agent timed out" in ltext.lower())
            )
            rows.append({
                "iid": iid,
                "res": bool(r.get("resolved")),
                "unseen": iid not in v2_ids,
                "rf": rf,
                "ne": len(ptext) > 0,
                "tools": tools,
                "exit": r.get("test_exit_code"),
                "ex2": r.get("test_exit_code") == 2,
                "ex124": r.get("test_exit_code") == 124,
                "fee": fee,
                "to300": to300,
                "rd": str(rd.name),
            })
    return rows


def summarize(label: str, rows: list[dict]) -> None:
    if not rows:
        print(f"{label}: 0 rows")
        return
    n = len(rows)
    res = sum(x["res"] for x in rows)
    un = [x for x in rows if x["unseen"]]
    un_res = sum(x["res"] for x in un)
    rf = sum(x["rf"] for x in rows)
    ne = sum(x["ne"] for x in rows)
    avg_t = sum(x["tools"] for x in rows) / n
    ex2 = sum(x["ex2"] for x in rows)
    ex124 = sum(x["ex124"] for x in rows)
    fee = sum(x["fee"] for x in rows)
    to300 = sum(x["to300"] for x in rows)
    print(
        f"{label}: n={n} | res={res}/{n} ({100*res/n:.1f}%) | "
        f"unseen={un_res}/{len(un)} ({100*un_res/len(un) if un else 0:.1f}%) | "
        f"rf={rf}/{n} ({100*rf/n:.1f}%) | ne={ne}/{n} ({100*ne/n:.1f}%) | "
        f"avg_tools={avg_t:.1f} | ex2={ex2} | ex124={ex124} | fee={fee} | to300={to300}"
    )


def main() -> None:
    gold_files = {}
    for line in (ROOT / "gemma4-swe/data/splits/train.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            gold_files[r["instance_id"]] = patch_files(r.get("patch", ""))
    v2_ids = {
        json.loads(l)["instance_id"]
        for l in (ROOT / "gemma4-swe/data/e4b_onpolicy_v2_merged.jsonl").read_text().splitlines()
        if l.strip()
    }
    dev91 = set(rpp.DEV)
    print(f"dev91={len(dev91)} | in_v2_train={len(dev91 & v2_ids)} | unseen_dev91={len(dev91 - v2_ids)}")

    r42 = load_run("candidate_e4b_ttc_arm4_2_dev91_c*", gold_files, v2_ids)
    r43 = load_run("candidate_audit_arm4_3_v2_dev91_c*", gold_files, v2_ids)
    summarize("arm4_2_dev91", r42)
    summarize("arm4_3_v2_dev91", r43)

    if r42 and r43:
        s42 = {x["iid"] for x in r42 if x["res"]}
        s43 = {x["iid"] for x in r43 if x["res"]}
        m43 = {x["iid"]: x for x in r43}
        fixed = sorted(s43 - s42)
        regressed = sorted(s42 - s43)
        print(f"\nFIXED ({len(fixed)}): {fixed}")
        print(f"  FIXED unseen: {[i for i in fixed if i not in v2_ids]}")
        print(f"REGRESSED ({len(regressed)}): {regressed}")
        unseen_rf_fail = [
            x["iid"] for x in r43 if x["unseen"] and x["rf"] and not x["res"]
        ]
        print(f"UNSEEN right_file=True & resolved=False ({len(unseen_rf_fail)}): {unseen_rf_fail[:10]}")


if __name__ == "__main__":
    main()
