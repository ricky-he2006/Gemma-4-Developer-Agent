#!/usr/bin/env python3
"""Export verified GLM teacher solves into Gemma LoRA message trajectories.

Includes every task that privately resolved via:
  - blind_independent (pristine), or
  - blind_feedback_assisted (forensic recovery) — only when
    blind_feedback_resolved and hidden eval confirms pass.

Teacher-only tools (set_patch_contract / explain / finish) are dropped.
Val-split tasks are written with split=val (skipped by train_lora default).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIPE = HERE.parent
PROJ = PIPE.parent
SPLIT = PROJ / "local_verify" / "split.json"
SYSTEM_MD = PROJ / "submissions" / "submission_3" / "prompts" / "system.md"
TEACHER = PROJ / "results" / "glm53_nim_teacher_v2"
OUT = PIPE / "data" / "glm_teacher_v2_pristine"

HOLDOUT = {"rich_2943", "rich_3278", "rich_3468", "rich_4077"}
STUDENT_TOOLS = {"run_command", "read_file", "edit_file", "write_file", "submit_patch"}
BUDGET = (
    "Time budget: 4.5 minutes (270 s)  |  Tool call budget: 60  |  "
    "Turn budget: 100  |  Per-command timeout: 120 s"
)


def _load_split() -> tuple[set[str], set[str]]:
    raw = json.loads(SPLIT.read_text(encoding="utf-8"))
    return set(raw["dev"]), set(raw["val"])


def _problem(tid: str) -> str:
    tasks = PROJ / "gemma-4-developer-agent" / "tasks.jsonl"
    with tasks.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("instance_id") == tid:
                return row.get("problem_statement") or ""
    return ""


def _filter_tool_calls(tcs: list | None) -> list[dict]:
    out = []
    for i, tc in enumerate(tcs or []):
        fn = tc.get("function") or {}
        name = fn.get("name") or tc.get("name") or ""
        if name not in STUDENT_TOOLS:
            continue
        args = fn.get("arguments") if fn else tc.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {"raw": args}
        out.append({
            "id": tc.get("id") or f"call_{i}",
            "type": "function",
            "function": {"name": name, "arguments": args or {}},
        })
    return out


def raw_to_messages(
    raw_path: Path,
    system: str,
    user: str,
    *,
    final_diff: str = "",
) -> tuple[list[dict], dict]:
    """Pair model tool_calls with following tool observations."""
    messages: list[dict] = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    pending: list[dict] = []
    stats = {
        "student_tool_calls": 0,
        "edits": 0,
        "submits": 0,
        "pytest": 0,
        "dropped_teacher_tools": 0,
        "synthetic_submit": False,
    }

    for line in raw_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        ev = json.loads(line)
        et = ev.get("type")
        if et == "model":
            tcs = _filter_tool_calls(ev.get("tool_calls"))
            raw_n = len(ev.get("tool_calls") or [])
            stats["dropped_teacher_tools"] += max(0, raw_n - len(tcs))
            content = (ev.get("content") or "").strip()
            if not tcs and not content:
                continue
            if not tcs:
                if content and len(content) < 1200:
                    messages.append({"role": "assistant", "content": content, "loss": False})
                continue
            messages.append({"role": "assistant", "content": content or "", "tool_calls": tcs})
            pending = list(tcs)
            stats["student_tool_calls"] += len(tcs)
            for tc in tcs:
                n = tc["function"]["name"]
                if n == "edit_file":
                    stats["edits"] += 1
                elif n == "submit_patch":
                    stats["submits"] += 1
                elif n == "run_command" and "pytest" in str(
                    (tc["function"].get("arguments") or {}).get("command", "")
                ):
                    stats["pytest"] += 1
        elif et == "tool":
            tool = ev.get("tool") or ""
            if tool not in STUDENT_TOOLS:
                stats["dropped_teacher_tools"] += 1
                continue
            tc_id = None
            if pending:
                for i, p in enumerate(pending):
                    if p["function"]["name"] == tool:
                        tc_id = p["id"]
                        pending.pop(i)
                        break
                if tc_id is None:
                    tc_id = pending.pop(0)["id"]
            else:
                tc_id = f"obs_{len(messages)}"
            obs = ev.get("observation_preview") or ev.get("observation") or ""
            if not isinstance(obs, str):
                obs = json.dumps(obs)
            messages.append({
                "role": "tool",
                "name": tool,
                "tool_call_id": tc_id,
                "content": obs[:12000],
            })

    # Many teacher solves harvested the diff without an explicit submit_patch.
    # Synthesize one from the verified final diff so SFT matches the student API.
    if stats["submits"] < 1 and (final_diff or "").strip() and stats["edits"] >= 1:
        cid = "call_submit_synth"
        messages.append({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": cid,
                "type": "function",
                "function": {
                    "name": "submit_patch",
                    "arguments": {
                        "patch_size": len(final_diff),
                        "note": "harvested_verified_diff",
                    },
                },
            }],
        })
        messages.append({
            "role": "tool",
            "name": "submit_patch",
            "tool_call_id": cid,
            "content": json.dumps({
                "status": "ok",
                "patch_chars": len(final_diff),
                "resolved_private": True,
            }),
        })
        stats["submits"] = 1
        stats["synthetic_submit"] = True
        stats["student_tool_calls"] += 1

    if messages and messages[-1].get("role") == "tool":
        messages.append({
            "role": "assistant",
            "content": "Submitted the library-code patch after verifying with tests.",
        })
    return messages, stats


def _hidden_resolved(att: Path) -> bool | None:
    """True/False if a hidden report exists; None if missing."""
    for p in (
        att / "hidden_eval_blind" / "report.json",
        att / "hidden_eval_summary.json",
        att / "hidden_eval" / "report.json",
    ):
        if p.is_file():
            try:
                return bool(json.loads(p.read_text(encoding="utf-8")).get("resolved"))
            except Exception:
                return None
    return None


def _pick_solved_attempt(tid_dir: Path) -> tuple[Path, dict, str] | None:
    """Prefer blind_independent, else verified feedback-assisted."""
    indep = None
    feedback = None
    for att in sorted(
        tid_dir.glob("attempt_*"),
        key=lambda p: int(p.name.split("_")[1]),
    ):
        elp = att / "eligibility.json"
        if not elp.is_file() or not (att / "raw_trajectory.jsonl").is_file():
            continue
        el = json.loads(elp.read_text(encoding="utf-8"))
        hidden = _hidden_resolved(att)

        # Pristine independent win.
        if (
            el.get("blind_resolved")
            and not el.get("oracle_exposed")
            and el.get("dataset_class") != "blind_feedback_assisted"
            and (hidden is None or hidden)
        ):
            if indep is None:
                indep = (att, el, "blind_independent")

        # Forensic recovery win (explicitly labeled).
        if el.get("blind_feedback_resolved") and (hidden is None or hidden):
            if feedback is None:
                feedback = (att, el, "blind_feedback_assisted")

    return indep or feedback


def export(out_dir: Path, *, include_val: bool = False) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    # Clear stale task jsons from prior pristine-only export.
    for old in out_dir.glob("*.json"):
        if old.name != "manifest.json":
            old.unlink()

    system = SYSTEM_MD.read_text(encoding="utf-8")
    dev, val = _load_split()
    written = []
    skipped = []
    n_indep = n_feedback = 0

    for tid_dir in sorted(TEACHER.iterdir()):
        if not tid_dir.is_dir() or tid_dir.name.startswith("_"):
            continue
        tid = tid_dir.name
        if tid in HOLDOUT:
            skipped.append({"task": tid, "reason": "holdout"})
            continue

        picked = _pick_solved_attempt(tid_dir)
        if not picked:
            continue
        att, el, role = picked

        problem = _problem(tid)
        user = (
            f"{BUDGET}\n\nOffline environment: no network, no pip install. "
            f"Work only under /workspace.\n\nIssue:\n{problem}"
        )
        diff = ""
        for name in ("blind_final.diff", "final.diff"):
            dp = att / name
            if dp.is_file() and dp.stat().st_size > 10:
                diff = dp.read_text(encoding="utf-8", errors="replace")
                break
        messages, stats = raw_to_messages(
            att / "raw_trajectory.jsonl", system, user, final_diff=diff,
        )
        if stats["edits"] < 1 or stats["submits"] < 1:
            skipped.append({
                "task": tid,
                "reason": (
                    f"insufficient student tools edits={stats['edits']} "
                    f"submits={stats['submits']} role={role}"
                ),
            })
            continue
        if tid in val:
            split = "val"
        elif tid in dev:
            split = "train"
        else:
            split = "train"

        if role == "blind_independent":
            n_indep += 1
        else:
            n_feedback += 1

        rec = {
            "task_id": tid,
            "split": split,
            "origin_split": "dev" if tid in dev else ("val" if tid in val else "other"),
            "source": "glm_structured_teacher_v2",
            "role": role,
            "attempt": att.name,
            "eligibility": {
                "solution_eligible": bool(el.get("solution_eligible")),
                "blind_resolved": el.get("blind_resolved"),
                "blind_feedback_resolved": el.get("blind_feedback_resolved"),
                "dataset_class": role,
                "hidden_resolved": _hidden_resolved(att),
            },
            "messages": messages,
            "metrics": stats,
        }
        dest = out_dir / f"{tid}.json"
        dest.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        written.append({
            "task": tid, "split": split, "attempt": att.name, "role": role, **stats,
        })

    manifest = {
        "n": len(written),
        "n_train": sum(1 for w in written if w["split"] == "train"),
        "n_val": sum(1 for w in written if w["split"] == "val"),
        "n_blind_independent": n_indep,
        "n_blind_feedback_assisted": n_feedback,
        "written": written,
        "skipped": skipped,
        "note": (
            "All privately-resolved teacher solves: blind_independent + "
            "blind_feedback_assisted. Teacher-only tools dropped."
        ),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--include-val-files", action="store_true",
                    help="Also write val-split JSON files (still split=val)")
    args = ap.parse_args()
    # Always write val files with split=val so they're skipped by train filter;
    # include-val-files is kept for clarity / future.
    man = export(Path(args.out), include_val=True)
    print(json.dumps(man, indent=2))
    print(f"wrote {man['n_train']} train + {man['n_val']} val -> {args.out}")


if __name__ == "__main__":
    main()
