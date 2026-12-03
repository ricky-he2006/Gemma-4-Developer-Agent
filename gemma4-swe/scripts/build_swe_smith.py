#!/usr/bin/env python3
"""Submission 4 trajectories from SWE-smith Python patches.

Each example is rendered in the same tool shape as the 90 dev tasks:
one read of the changed lines, a small edit whose old_string is inside
that read, the real diff as the tool reply, then submit. The 129
competition tasks are excluded by dropping fastapi, rich, requests, and
httpx. Raw agent logs are not used.

Writes gemma4-swe/data/trajectories_s4/<instance_id>.json
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_trajectories as bt  # noqa: E402

PIPE = os.path.dirname(HERE)
OUT = os.path.join(PIPE, "data", "trajectories_s4")
SYSTEM_MD = os.path.join(
    os.path.dirname(PIPE), "submissions", "submission_3", "prompts", "system.md")
MAX_EDITS = 4
# Competition repos. Their gold patches must not enter this set.
SKIP = ("fastapi", "tiangolo", "textualize", "encode__httpx", "encode/httpx",
        "psf__requests", "psf/requests", "requests__requests")


def is_competition(instance_id, repo):
    blob = f"{instance_id} {repo}".lower()
    return any(k in blob for k in SKIP)


def plans_for_patch(patch_text):
    """Grounded edits taken from the diff itself. No repo checkout."""
    plans = []
    for f in bt.parse_patch(patch_text or ""):
        if len(plans) >= MAX_EDITS:
            break
        if f["is_new"]:
            content = "\n".join(ln for h in f["hunks"] for ln in h["post_lines"])
            if content and len(content) <= bt.EDIT_CHAR_CAP:
                plans.append({"kind": "write", "path": f["path"], "content": content})
            continue
        pre = []
        for h in f["hunks"]:
            pre.extend(h["pre_lines"])
        src = "\n".join(pre)
        if not src:
            continue
        lines = src.splitlines()
        for h in f["hunks"]:
            if len(plans) >= MAX_EDITS:
                break
            old, new = bt.edit_pair(src, h)
            if not old or old not in src:
                continue
            span = bt.read_span_for(lines, old)
            if not span:
                continue
            plans.append({
                "kind": "edit", "path": f["path"], "old": old, "new": new,
                "start": span[0], "end": span[1],
                "read": "\n".join(lines[span[0] - 1:span[1]]),
            })
    return plans


def build_messages(row, plans):
    with open(SYSTEM_MD, encoding="utf-8") as fh:
        system = fh.read().strip()
    repo = row.get("repo") or row["instance_id"]
    layout = "\n".join(f"./{p['path']}" for p in plans)
    task = {
        "repo": repo,
        "problem_statement": row.get("problem_statement") or "",
        "hints_text": "",
    }
    msg = [
        {"role": "system", "content": system},
        {"role": "user", "content": bt.harness_user_prompt(task, layout)},
    ]
    call = 0

    def act(content, name, args, resp, loss=True):
        nonlocal call
        call += 1
        assistant = {
            "role": "assistant",
            "content": content,
            "tool_calls": [{
                "id": f"call_{call}",
                "type": "function",
                "function": {"name": name, "arguments": args},
            }],
        }
        if not loss:
            assistant["loss"] = False
        msg.append(assistant)
        msg.append({
            "role": "tool",
            "name": name,
            "tool_call_id": f"call_{call}",
            "content": resp,
        })

    edits = [p for p in plans if p["kind"] == "edit"]
    if edits:
        first = edits[0]
        read = {
            "status": "ok", "filepath": first["path"],
            "start_line": first["start"], "end_line": first["end"],
            "total_lines": first["end"], "content": first["read"],
        }
        act(f"Reading {first['path']}.", "read_file",
            {"filepath": first["path"], "start_line": first["start"],
             "end_line": first["end"]},
            json.dumps(read))
        kind = bt.recovery_kind(row["instance_id"])
        if kind == "noop":
            act(f"Applying the fix in {first['path']}.", "edit_file",
                {"filepath": first["path"], "old_string": first["old"],
                 "new_string": first["old"]},
                bt.ERR_IDENTICAL, loss=False)
        elif kind == "missing_old":
            act(f"Applying the fix in {first['path']}.", "edit_file",
                {"filepath": first["path"], "new_string": first["new"][:200]},
                bt.ERR_MISSING_OLD, loss=False)
        for plan in edits:
            if plan is not first:
                read = {
                    "status": "ok", "filepath": plan["path"],
                    "start_line": plan["start"], "end_line": plan["end"],
                    "total_lines": plan["end"], "content": plan["read"],
                }
                act(f"Reading {plan['path']}.", "read_file",
                    {"filepath": plan["path"], "start_line": plan["start"],
                     "end_line": plan["end"]},
                    json.dumps(read))
            act(f"Applying the fix in {plan['path']}.", "edit_file",
                {"filepath": plan["path"], "old_string": plan["old"],
                 "new_string": plan["new"]},
                bt.edit_ok_response(plan["path"], plan["old"], plan["new"]))
    for plan in plans:
        if plan["kind"] != "write":
            continue
        act(f"Creating {plan['path']}.", "write_file",
            {"filepath": plan["path"], "content": plan["content"]},
            json.dumps({"status": "ok", "filepath": plan["path"],
                        "bytes_written": len(plan["content"].encode())}))
    act("Submitting the patch.", "submit_patch", {},
        json.dumps({"status": "ok",
                    "patch_size": len((row.get("patch") or "").encode()),
                    "files_changed": len({p["path"] for p in plans})}))
    primary = plans[0]["path"]
    msg.append({"role": "assistant",
                "content": f"Fixed the issue in {primary}: applied one small "
                           f"edit and submitted the patch."})
    return msg


def main():
    sys.exit(
        "Retired. SWE-smith rows were turned into the same gold-patch script "
        "(read the diff, paste the edit, pretend the test passed). "
        "v10 accepts an external trajectory only after traces_to_v10.py sees "
        "a real pytest result."
    )
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=2000)
    args = ap.parse_args()
    from datasets import load_dataset
    os.makedirs(OUT, exist_ok=True)
    ds = load_dataset("SWE-bench/SWE-smith-py", split="train", streaming=True)
    kept = skipped = scanned = 0
    reasons = {}
    for row in ds:
        scanned += 1
        if kept >= args.limit:
            break
        iid = row["instance_id"]
        if is_competition(iid, row.get("repo") or ""):
            skipped += 1
            reasons["competition"] = reasons.get("competition", 0) + 1
            continue
        plans = plans_for_patch(row.get("patch") or "")
        if not any(p["kind"] == "edit" for p in plans):
            skipped += 1
            reasons["no_edit"] = reasons.get("no_edit", 0) + 1
            continue
        messages = build_messages(row, plans)
        rec = {
            "task_id": iid, "repo": row.get("repo"), "split": "train",
            "source": "swe_smith_py_v1",
            "messages": messages,
        }
        safe = iid.replace("/", "_")[:180]
        with open(os.path.join(OUT, f"{safe}.json"), "w", encoding="utf-8") as fh:
            json.dump(rec, fh, ensure_ascii=False)
        kept += 1
        if kept % 200 == 0:
            print(f"kept {kept} scanned {scanned}", flush=True)
    print(json.dumps({"kept": kept, "scanned": scanned, "skipped": skipped,
                      "reasons": reasons, "out": OUT}))


if __name__ == "__main__":
    main()
