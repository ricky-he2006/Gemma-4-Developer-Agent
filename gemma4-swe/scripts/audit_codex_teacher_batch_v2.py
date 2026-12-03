#!/usr/bin/env python3
"""Audit the partial, provenance-safe Codex teacher batch v2.

This audits teacher patch evidence only. Codex CLI traces are not Gemma
competition-schema trajectories and must never be exported as SFT rows.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
MATRIX = ROOT / "gemma4-swe/data/improvement_program_v1/failure_matrix.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def patch_files(path: Path) -> list[str]:
    if not path.is_file() or not path.stat().st_size:
        return []
    p = subprocess.run(
        ["git", "apply", "--numstat", str(path)],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    return sorted(line.split("\t", 2)[2] for line in p.stdout.splitlines() if len(line.split("\t", 2)) == 3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_root", type=Path)
    ap.add_argument("--write-failure-matrix", action="store_true")
    args = ap.parse_args()
    run_root = args.run_root.resolve()
    manifest_path = run_root / "manifest.json"
    manifest = load_json(manifest_path)
    run_id = manifest["experiment_id"]
    runner_path = ROOT / "local_verify/codex_teacher_sweep_snapshot_v2.py"
    runner_hash_matches = sha256(runner_path) == manifest.get("script_sha256")

    task_rows = []
    for task_id in manifest["tasks"]:
        directory = run_root / task_id / "attempt_1"
        meta_path = directory / "metadata.json"
        infra_path = run_root / task_id / "infrastructure_error.json"
        snapshot = manifest["task_snapshots"][task_id]
        archive = Path(snapshot["snapshot_path"])
        prov_path = archive.with_suffix(".provenance.json")
        prov = load_json(prov_path) if prov_path.exists() else {}
        snapshot_valid = (
            archive.is_file()
            and sha256(archive) == snapshot["snapshot_sha256"]
            and prov.get("clean_head") == snapshot.get("base_commit")
            and prov.get("git_archive_used") is False
        )

        row = {
            "task_id": task_id,
            "baseline": "repro_baseline_v1",
            "baseline_outcome": "FAIL",
            "experiment_id": run_id,
            "attempt_id": f"{run_id}:{task_id}:1",
            "snapshot_path": str(archive.relative_to(ROOT)),
            "snapshot_sha256": snapshot.get("snapshot_sha256"),
            "snapshot_base_commit": snapshot.get("base_commit"),
            "snapshot_tree_sha256": prov.get("tree"),
            "snapshot_provenance_valid": snapshot_valid,
            "selection_gold_informed": bool(manifest.get("selection_gold_informed")),
            "gold_oracle_passed_to_solver": bool(manifest.get("gold_oracle_passed_to_solver")),
            "solver_network": manifest.get("network"),
            "teacher_model": manifest.get("model"),
            "prompt_profile": manifest.get("prompt_profile"),
            "runner_script_sha256_matches_manifest": runner_hash_matches,
            "tool_interface": "Codex exec/custom tool; not Gemma competition schema",
            "gemma_schema_compatible": False,
            "submit_patch_occurred": False,
            "sft_eligible": False,
            "source": "unknown",
        }

        if meta_path.is_file():
            meta = load_json(meta_path)
            ev_path = directory / "hidden_eval/report.json"
            ev = load_json(ev_path) if ev_path.is_file() else {}
            patch = directory / "final.diff"
            patch_hash = sha256(patch) if patch.is_file() else None
            files = patch_files(patch)
            patch_size = patch.stat().st_size if patch.is_file() else 0
            resolved = bool(meta.get("resolved")) and bool(ev.get("resolved"))
            same_attempt_patch_bound = (
                patch.is_file()
                and ev.get("patch_chars") == patch_size
                and meta.get("attempt_id") == row["attempt_id"]
                and runner_hash_matches
            )
            row.update({
                "status": "verified_patch_pass" if resolved else "private_evaluator_fail",
                "resolved": resolved,
                "teacher_attempt_id": meta.get("attempt_id"),
                "teacher_base_commit": meta.get("base_commit"),
                "real_edit": bool(meta.get("real_edit")),
                "real_pytest": bool(meta.get("real_pytest")),
                "pytest_failure_repair_success": bool(meta.get("pytest_failure_repair_success")),
                "tool_call_count": meta.get("tool_call_count"),
                "runtime_seconds": meta.get("runtime_seconds"),
                "patch_path": str(patch.relative_to(ROOT)),
                "patch_sha256": patch_hash,
                "patch_bytes": patch_size,
                "patch_files": files,
                "test_or_runner_files_changed": any(
                    f.startswith(("tests/", "test/")) or f in {"pyproject.toml", "uv.lock", "pytest.ini"}
                    for f in files
                ),
                "evaluator_report_path": str(ev_path.relative_to(ROOT)),
                "evaluator_report_sha256": sha256(ev_path) if ev_path.is_file() else None,
                "evaluator_result": ev.get("resolved"),
                "evaluator_pytest_exit_code": ev.get("pytest_exit_code"),
                "evaluator_junit": ev.get("junit"),
                "evaluator_required_functions": ev.get("required_functions", []),
                "evaluator_required_not_passed": ev.get("required_not_passed", []),
                "evaluator_patch_bytes_match": ev.get("patch_chars") == patch_size,
                "evaluator_patch_sha256_recorded_by_original_runner": False,
                "evaluator_same_patch_procedurally_bound": same_attempt_patch_bound,
                "no_forbidden_information": bool(meta.get("no_forbidden_information")),
                "no_web": bool(meta.get("no_web")),
                "final_submission_occurred": bool(meta.get("final_submission_occurred")),
            })
            if task_id == "requests_6589" and (ev.get("junit") or {}).get("errored", 0) > 0:
                row["evaluator_infrastructure_contamination"] = (
                    "187 fixture errors from recursive httpbin fixture; result is FAIL and not counted as a pass"
                )
        elif infra_path.is_file():
            infra = load_json(infra_path)
            error = infra.get("error", "")
            if "ProviderLimitError" in error or "usage_limit_reached" in error:
                status = "provider_rate_limited_before_solver_completion"
            else:
                status = "harness_setup_failure_before_solver"
            rate_files = sorted(directory.glob("inference/*.rate_limit.json"))
            rate = load_json(rate_files[-1]) if rate_files else None
            row.update({
                "status": status,
                "infrastructure_error": error,
                "http_rate_limit": rate,
                "solver_started": False,
                "counted_as_teacher_failure": False,
            })
        else:
            row.update({"status": "not_started", "counted_as_teacher_failure": False})
        task_rows.append(row)

    successful = [r for r in task_rows if r.get("status") == "verified_patch_pass"]
    attempted = [r for r in task_rows if r.get("status") in {"verified_patch_pass", "private_evaluator_fail"}]
    infra = [r for r in task_rows if r.get("status", "").startswith("provider_rate_limited") or r.get("status") == "harness_setup_failure_before_solver"]
    result = {
        "report_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "run_root": str(run_root.relative_to(ROOT)),
        "experiment_id": run_id,
        "manifest_sha256": sha256(manifest_path),
        "runner_sha256": manifest.get("script_sha256"),
        "runner_hash_matches_manifest": runner_hash_matches,
        "selection_gold_informed": bool(manifest.get("selection_gold_informed")),
        "gold_oracle_passed_to_solver": bool(manifest.get("gold_oracle_passed_to_solver")),
        "requested_tasks": len(task_rows),
        "solver_attempted": len(attempted),
        "verified_private_passes": len(successful),
        "private_evaluator_failures": sum(r.get("status") == "private_evaluator_fail" for r in task_rows),
        "infrastructure_or_provider_blocked": len(infra),
        "solve_rate_among_attempted": len(successful) / len(attempted) if attempted else None,
        "solve_at_1_over_requested": len(successful) / len(task_rows) if task_rows else None,
        "training_eligible_examples": 0,
        "reason_not_training_eligible": "Codex exec traces do not use Gemma competition tool schema and contain no submit_patch call.",
        "heldout_touched": False,
        "tasks": task_rows,
    }
    out_json = ROOT / "gemma4-swe/data/improvement_program_v1/codex_teacher_batch_v2_audit.json"
    out_md = out_json.with_suffix(".md")
    out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Codex teacher batch v2: patch-evidence audit", "",
        f"- Attempted: {len(attempted)}/{len(task_rows)} requested tasks.",
        f"- Exact private-evaluator PASS patches: {len(successful)}.",
        f"- Evaluator FAIL: {result['private_evaluator_failures']}.",
        f"- Provider/harness blocked before solver completion: {len(infra)}.",
        "- SFT-eligible rows: **0**; this tool trace does not match Gemma's competition tool schema and has no `submit_patch`.",
        "- Gold/oracle passed to solver: **false**; clean held-out untouched.", "",
        "| Task | Outcome | Tools | Patch bytes | Evaluator | Notes |", "|---|---|---:|---:|---|---|",
    ]
    for r in task_rows:
        junit = r.get("evaluator_junit") or {}
        ev = (f"{junit.get('passed', 0)} passed / {junit.get('failed', 0)} failed / "
              f"{junit.get('errored', 0)} errored" if junit else "not run")
        note = r.get("status", "")
        if r.get("evaluator_infrastructure_contamination"):
            note += "; httpbin fixture errors"
        lines.append(f"| `{r['task_id']}` | {r.get('status')} | {r.get('tool_call_count', '—')} | {r.get('patch_bytes', '—')} | {ev} | {note} |")
    lines += ["", "Passing patches are retained as patch evidence only. They are not inserted into acquisition SFT data.", ""]
    out_md.write_text("\n".join(lines), encoding="utf-8")

    if args.write_failure_matrix:
        matrix = load_json(MATRIX)
        by_id = {r.get("task_id", r.get("instance_id")): r for r in matrix["rows"]}
        for row in task_rows:
            target = by_id[row["task_id"]]
            target["codex_teacher_patch_evidence_v2"] = row
        matrix["last_updated"] = datetime.now(timezone.utc).isoformat()
        MATRIX.write_text(json.dumps(matrix, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in (
        "requested_tasks", "solver_attempted", "verified_private_passes",
        "private_evaluator_failures", "infrastructure_or_provider_blocked",
        "training_eligible_examples", "solve_rate_among_attempted",
    )}, indent=2))


if __name__ == "__main__":
    main()
