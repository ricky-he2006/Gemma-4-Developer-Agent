#!/usr/bin/env python3
"""Build gold-free, snapshot-bound locator hints for a DEVELOPMENT panel."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "gemma-4-developer-agent"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-ids", nargs="+", required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    dev = set(json.loads((ROOT / "local_verify/split.json").read_text())["dev"])
    heldout = set(json.loads((ROOT / "gemma4-swe/data/splits/clean_heldout.json").read_text())["tasks"])
    task_map = {}
    for line in (PKG / "tasks.jsonl").read_text().splitlines():
        if line.strip():
            raw = json.loads(line)
            # Deliberately retain only solver-visible, non-gold fields.
            task_map[raw["instance_id"]] = {
                "repo": raw["repo"],
                "problem_statement": raw["problem_statement"],
            }
    task_ids = args.task_ids
    if len(task_ids) != len(set(task_ids)) or not set(task_ids) <= dev or set(task_ids) & heldout:
        raise SystemExit("task list must contain unique canonical DEVELOPMENT IDs only")

    sys.path.insert(0, str(ROOT / "local_verify"))
    from glm_structured.repo_map import build_repo_map_from_snapshot

    profiles = {}
    for task_id in task_ids:
        task = task_map[task_id]
        snapshot = PKG / "snapshots" / f"{task_id}.tgz"
        mp = build_repo_map_from_snapshot(snapshot, task["problem_statement"])
        by_class = mp.get("keyword_file_matches_by_class") or {}

        def paths(category: str, limit: int) -> list[str]:
            result = []
            for item in by_class.get(category, []):
                path = str(item).split(" (kw_hits=", 1)[0].strip()
                if path and path not in result:
                    result.append(path)
                if len(result) == limit:
                    break
            return result

        profiles[task_id] = {
            "problem_statement_sha256": hashlib.sha256(task["problem_statement"].encode()).hexdigest(),
            "snapshot_sha256": sha(snapshot),
            "repo": task["repo"],
            "generator": mp.get("generator"),
            "implementation": paths("implementation", 5),
            "tests": paths("test", 3),
            "docs_examples": paths("doc_example", 2),
        }

    result = {
        "version": "locator_hints_v1",
        "gold_or_test_patch_read": False,
        "selection_gold_informed": False,
        "generation_basis": "problem statement + exact task snapshot only",
        "source_sha256": {
            "repo_map_py": sha(ROOT / "local_verify/glm_structured/repo_map.py"),
            "builder_script": sha(Path(__file__).resolve()),
        },
        "profiles": profiles,
    }
    out = args.output if args.output.is_absolute() else ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"output": str(out.relative_to(ROOT)), "tasks": len(profiles),
                      "gold_or_test_patch_read": False}, indent=2))


if __name__ == "__main__":
    main()
