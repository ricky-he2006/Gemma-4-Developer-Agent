#!/usr/bin/env python3
"""Build dev91-only DPO preference pairs (chosen=pass, rejected=fail) with 0 val38 overlap."""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "gemma4-swe/scripts"))
import run_spark_onpolicy_distill as rsd  # noqa: E402


def fmt_traj(msgs: list[dict]) -> str:
    out = []
    for m in msgs:
        role = m.get("role")
        if role in ("system", "user"):
            continue
        if role == "assistant":
            tcs = m.get("tool_calls") or []
            parts = []
            for tc in tcs:
                if isinstance(tc, dict) and "function" in tc:
                    fn = tc["function"]
                    parts.append(f"{fn.get('name')}({fn.get('arguments')})")
            tc_s = "; ".join(parts)
            txt = (m.get("content") or "").strip()
            out.append(f"ASSISTANT: {txt} [TOOLS: {tc_s}]".strip())
        elif role == "tool":
            c = str(m.get("content", ""))[:300]
            out.append(f"TOOL: {c}")
    return "\n".join(out)[:12000]


def main() -> None:
    val_ids = {
        json.loads(l)["instance_id"]
        for l in (ROOT / "gemma4-swe/data/splits/validation.jsonl").read_text().splitlines()
        if l.strip()
    }
    held_ids = set(json.loads((ROOT / "gemma4-swe/data/splits/clean_heldout.json").read_text())["tasks"])
    forbidden = val_ids | held_ids
    train_map = {
        json.loads(l)["instance_id"]: json.loads(l)
        for l in (ROOT / "gemma4-swe/data/splits/train.jsonl").read_text().splitlines()
        if l.strip()
    }

    chosen_by_id: dict[str, list[dict]] = {}
    for l in (ROOT / "gemma4-swe/data/e4b_onpolicy_v2_merged.jsonl").read_text().splitlines():
        if not l.strip():
            continue
        r = json.loads(l)
        iid = r["instance_id"]
        if iid in train_map and iid not in forbidden:
            chosen_by_id[iid] = r["messages"]

    rejected_by_id: dict[str, list[dict]] = {}
    for rd in sorted((ROOT / "results/improvement_program_v1").glob("candidate_audit_arm4_3_v2_dev91_c*")):
        tr = rd / "results/task_results.jsonl"
        if not tr.is_file():
            continue
        for line in tr.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            iid = r["instance_id"]
            if iid in forbidden:
                continue
            tp = rd / "results/traces" / f"trace_{iid}.json"
            if not tp.exists():
                continue
            if r.get("resolved") and iid not in chosen_by_id:
                pp = rd / "results/patches" / f"{iid}.patch"
                rec, _ = rsd.trace_to_sft_record(tp, train_map[iid], pp.read_text(errors="replace") if pp.exists() else "")
                if rec:
                    chosen_by_id[iid] = rec["messages"]
            elif not r.get("resolved"):
                t = json.loads(tp.read_text())
                msgs = []
                for s in t.get("steps", []):
                    if s.get("source") == "user":
                        msgs.append({"role": "user", "content": s.get("message", "")})
                    elif s.get("source") == "agent":
                        tcs = [
                            {"type": "function", "function": {"name": tc.get("function_name"), "arguments": json.dumps(tc.get("arguments", {}))}}
                            for tc in s.get("tool_calls", [])
                        ]
                        msgs.append({"role": "assistant", "content": s.get("message", "") or "", "tool_calls": tcs})
                    if s.get("observation"):
                        obs = s["observation"]
                        msgs.append({"role": "tool", "content": obs.get("content", "")})
                if len(msgs) >= 3:
                    rejected_by_id[iid] = msgs

    pairs = []
    for iid in sorted(set(chosen_by_id) & set(rejected_by_id)):
        assert iid not in forbidden
        c_msgs = chosen_by_id[iid]
        prompt = next((m["content"] for m in c_msgs if m["role"] == "user"), "")
        pairs.append({
            "instance_id": iid,
            "prompt": prompt[:4000],
            "chosen": fmt_traj(c_msgs),
            "rejected": fmt_traj(rejected_by_id[iid]),
        })

    out = ROOT / "experiments/exp_G003_dpo/pairs.jsonl"
    out.write_text("\n".join(json.dumps(p) for p in pairs) + "\n")
    print(f"Wrote {len(pairs)} DPO pairs to {out} (val38_overlap=0)")


if __name__ == "__main__":
    main()
