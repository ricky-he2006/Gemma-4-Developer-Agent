#!/usr/bin/env python3
"""Build evidence-only lineage and failure matrix for improvement_program_v1."""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PIPE = ROOT / "gemma4-swe"
OUT = PIPE / "data/improvement_program_v1"


def sha(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def summary(path: Path) -> dict:
    if not path.is_file():
        return {"path": str(path.relative_to(ROOT)), "n": None, "solved": None, "outcomes": {}}
    rows = [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
    return {
        "path": str(path.relative_to(ROOT)), "n": len(rows),
        "solved": sum(bool(r.get("resolved")) for r in rows),
        "outcomes": {r["instance_id"]: bool(r.get("resolved")) for r in rows},
        "timeout": sum("timeout" in str(r.get("error", "")).lower() or r.get("exit_code") == -1 for r in rows),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    adapters = []
    for p in sorted((PIPE / "adapters").glob("swe_lora*/adapter_model.safetensors")):
        cfg = p.with_name("adapter_config.json")
        name = p.parent.name
        adapters.append({
            "name": name, "path": str(p.relative_to(ROOT)), "sha256": sha(p),
            "config_path": str(cfg.relative_to(ROOT)), "config_sha256": sha(cfg),
            "historical_parent": "UNKNOWN",
            "training_data": "UNKNOWN; associate via evidence/config note where available",
            "training_hparams": "UNKNOWN unless corresponding config/log evidence documented below",
        })
    artifact_map = {
        "swe_lora": ("base-era adapter/current mutable path; parent unknown", None, None, "UNKNOWN"),
        "swe_lora_v1": ("v1", "UNKNOWN; log/config linkage is insufficient to assign a specific dataset", "UNKNOWN", "UNKNOWN; train_lora.log reports 6 steps, 1 epoch, loss 22.47; evaluation linkage uncertain"),
        "swe_lora_v3": ("v3", "UNKNOWN; log/config linkage is insufficient to assign a specific dataset", "UNKNOWN", "24 steps, 2 epochs, loss 3.473 in train_lora_v3.log; adapter output/submission copy failed at end"),
        "swe_lora_v4": ("v4", "UNKNOWN", "UNKNOWN", "UNKNOWN"),
        "swe_lora_v5": ("v5", "UNKNOWN", "UNKNOWN", "UNKNOWN"),
        "swe_lora_v7": ("v7", "UNKNOWN", "UNKNOWN", "UNKNOWN"),
        "swe_lora_v8": ("v8", "UNKNOWN; log/config linkage is insufficient to assign a specific dataset", "UNKNOWN", "24 steps, 2 epochs, loss 4.018; eval sample results/cmp_val_adapter_v8"),
        "swe_lora_v9": ("v9", "UNKNOWN; log/config linkage is insufficient to assign a specific dataset", "UNKNOWN", "24 steps, 2 epochs, loss 4.932; eval sample results/cmp_val_adapter_v9"),
        "swe_lora_v10": ("v10", "data/v10", "train/config_v10.yaml", "5 examples; 5 optimizer steps reported by v10 pipeline; exact loss UNKNOWN here"),
        "swe_lora_noloop": ("noloop", "data/combined_noloop_sft", "train/config_noloop.yaml", "21 steps, 3 epochs, loss 2.129"),
        "swe_lora_all": ("all", "data/combined_all_sft", "train/config_all.yaml", "18 steps, 2 epochs, loss 1.993"),
        "swe_lora_all_noloop": ("all_noloop", "data/combined_all_noloop_sft", "train/config_all.yaml", "26 steps, 2 epochs, loss 2.8"),
        "swe_lora_combined_glm_gold": ("combined_glm_gold", "data/combined_glm_gold_sft", "train/config_combined_glm_gold.yaml", "18 steps, 3 epochs, loss 5.166"),
        "swe_lora_recover_v3": ("recover_v3", "data/recover_v3_mix_sft", "train/config_recover_v3.yaml", "15 steps, 1 epoch, loss 4.886; parent declared swe_lora_v3"),
    }
    results = {}
    for p in sorted((ROOT / "results").glob("*/summary.jsonl")):
        results[p.parent.name] = summary(p)
    v3 = results.get("v3_dev_matrix", {}).get("outcomes", {})
    base = results.get("v101_base_dev", {}).get("outcomes", {})
    teacher_rows = json.loads((PIPE / "data/training_inventory_v1/canonical_trajectory_manifest.json").read_text()).get("records", [])
    teacher_pass = {r["task_id"] for r in teacher_rows if r.get("trajectory_kind") == "genuine_teacher_acquisition" and r.get("teacher_resolved") is True and r.get("training_eligible") is True}
    matrix = []
    for tid in sorted(set(v3) | set(base)):
        matrix.append({
            "task_id": tid, "split": "DEVELOPMENT" if tid in set(json.loads((ROOT / "local_verify/split.json").read_text())["dev"]) else "UNKNOWN",
            "base_resolved": base.get(tid), "historical_v3_resolved": v3.get(tid),
            "recovery_resolved": None, "genuine_teacher_verified": tid in teacher_pass,
            "failure_category": "UNKNOWN",
        })
    configs = {}
    for name, (stage, data, cfg, note) in artifact_map.items():
        if name == "swe_lora": continue
        cpath = PIPE / cfg if cfg else None
        configs[name] = {
            "stage": stage, "training_data": data or "UNKNOWN",
            "training_config": cfg or "UNKNOWN", "config_sha256": sha(cpath) if cpath else None,
            "known_training_note": note,
            "training_data_count_and_mixture": "see dataset manifest; exact consumed rows may be UNKNOWN",
        }
    lineage = {
        "program": "improvement_program_v1",
        "evidence_policy": "missing values remain UNKNOWN; no inference from adapter name alone",
        "base_model": {
            "path": "models/gemma-4-31B-it-qat-w4a16-ct",
            "config_sha256": sha(ROOT / "models/gemma-4-31B-it-qat-w4a16-ct/config.json"),
            "weights_sha256": sha(ROOT / "models/gemma-4-31B-it-qat-w4a16-ct/model.safetensors"),
        },
        "adapter_artifacts": adapters,
        "training_evidence": configs,
        "evaluation_summaries": results,
        "historical_v3": {
            "development": results.get("v3_dev_matrix"),
            "clean_heldout": results.get("clean_heldout_v3"),
            "exact_checkpoint_identity": "UNKNOWN; three byte identities exist and historical runtime did not record a weight hash",
        },
        "base_vs_v3_paired_64": {
            "both": sorted(t for t in set(base)&set(v3) if base[t] and v3[t]),
            "base_only": sorted(t for t in set(base)&set(v3) if base[t] and not v3[t]),
            "v3_only": sorted(t for t in set(base)&set(v3) if not base[t] and v3[t]),
        },
        "targets": {"dev_n": 91, "historical_v3_solves": 18, "20_percent_min_solves": 19, "additional_for_20_percent": 1, "25_percent_min_solves": 23, "additional_for_25_percent": 5, "30_percent_min_solves": 28, "additional_for_30_percent": 10, "129_task_simple_fraction_30_percent_solves": 39, "interpretation": "DEVELOPMENT is a prioritization proxy, not a calibrated Kaggle score estimate"},
    }
    (OUT / "experiment_lineage.json").write_text(json.dumps(lineage, indent=2) + "\n")
    (OUT / "failure_matrix.json").write_text(json.dumps({"rows": matrix}, indent=2) + "\n")
    md = [
        "# Teacher→student failure analysis (evidence as of 2026-11-11)", "",
        "## Main finding", "",
        "The strongest evidence is a bad training mixture/policy overwrite: recovery continued from a v3-declared parent on 122 examples, of which 90 (73.8%) were oracle and only 32 (26.2%) teacher-added, while the acquisition examples were not a controlled, provenance-clean replacement. Recovery then scored 0/6 on the untouched clean holdout versus the historical v3 artifact's 1/6. This supports degradation but does not isolate its cause because checkpoint identity and evaluation configuration are not fully pinned.", "",
        "## Competing mechanisms", "",
        "- **Policy overwrite — supported, not isolated.** Recovery config used LR 2e-5, rank 16, alpha 32, one epoch and 15 updates. `recover_v3_mix_sft/manifest.json` declares 90 oracle + 32 teacher rows. The clean holdout regressed 1/6→0/6. Exact lost task is `fastapi_14851`; other v3 holdout statuses are unchanged failures. No aligned trace-level malformed-tool comparison exists for this candidate, so tool-policy attribution remains UNKNOWN.",
        "- **Trajectory-length mismatch — strong evidence.** The 24 eligible genuine acquisition traces have compressed calls: 3≤30, 2 at 31–35, 6 at 36–40, 12 at 41–50, 1>50; median is in the 41–50 band, while 11/24 are ≤40. Many GLM pristine entries are 50–69 student-normalized calls and may have synthetic submits. The 4.5-minute/60-call student budget leaves little slack. Preservation v3 traces are short (prior audit lists 4–9 tool calls) but are not eligible as training data due provenance failure.",
        "- **Teacher RCA/semantics — strong.** `root_cause_deep_dive.md` documents Nemotron real edits but wrong semantics on fastapi_14258 (gold is a small router self-identity guard; teacher built cycle detection), fastapi_13920 (vendored helper vs targeted import), fastapi_14186/14262 (incomplete multi-file fixes). Fresh mining recorded zero solves and RCA_SEMANTICS as dominant.",
        "- **Locator pollution — mixed.** The recorded two-task v1 ablation is gold-informed in task selection; both runs put `pdm_build.py` first, achieved 0/2 gold implementation Recall@5/10 and 0 hidden passes, despite eventual implementation reads (17 and 14 reads). `repo_map.py` now deterministically prioritizes implementation/tests and demotes docs, but the measured failure was not specifically docs_src (docs read share 0); keyword/localization quality remains poor. A separate paired old-vs-new blind ablation is still needed.",
        "- **Bad mixture — strongly supported.** `combined_glm_gold_sft` manifest: 65 oracle + 37 teacher, with only 74 train and 28 val; `combined_all_sft`: 68 oracle + 37 teacher, all 105 train; `combined_all_noloop_sft`: 69 oracle + 37 teacher, all 106 train. `recover_v3_mix_sft`: 90 oracle + 32 teacher. Scripted/oracle `trajectories_s4` are 2,000 additional examples but were not proven included in recovery. v10 is a much smaller 5-example preservation recipe and is not the same treatment.",
        "- **Tool-schema shift — plausible, exact training alignment UNKNOWN.** Acquisition compression validates 24/24 schemas and submit presence. However older GLM export records report synthetic submits in many rows; train sets also combine schemas/roles. The 18 old preservation traces have only 8/18 schema-valid under current normalization and 17/18 submit in the prior audit. Recovery rollout malformed-tool rates are not currently joined to adapter hashes.",
        "- **Excessive update — plausible.** Earlier v3-like recipe used 1e-4 LR, rank 16, alpha 32, 2 epochs; recover reduced LR to 2e-5 and one epoch yet still made 15 optimizer steps on a 122-example mixed corpus. v10 used rank/alpha 8, LR 1e-5, max 5 steps, clipping 0.5 and reports preserved local validation behavior. Adapter deltas/losses are not comparable enough to prove drift magnitude; recovery train loss 4.886 vs v3 3.473 is not a quality metric.",
        "- **Evaluation/checkpoint ambiguity — confirmed.** Candidate weight hashes disagree: current mutable adapter d43fc23b…, submission_lora_v3 bf3f33a1…, committed adapter ea90d21b…. Historical v3 points to the submission directory, but no weight hash at evaluation time. Do not treat old 18/91 as a reproducible contemporary baseline.",
        "",
        "## Performance gap", "",
        "Historical result is 18/91 (19.78%). Reaching at least 20%, 25%, and 30% on 91 tasks requires 19 (+1), 23 (+5), and 28 (+10) solves respectively. A simple 30% pass fraction over 129 tasks is 39 solves. Neither conversion is a Kaggle score prediction; task distribution, hidden tests, timeouts, and scoring aggregation differ. Optimize net acquired wins while preserving prior wins.",
        "",
        "## UNKNOWNs", "",
        "Exact parent hashes for many v1/v4/v5/v7/v8/v9 and combined adapters; per-run rank/config/data row linkage for some artifacts; complete 91-task paired base matrix (only 64 paired); adapter-aligned malformed-tool/timeout metrics; per-trajectory RCA labels for the full acquisition bank; historical v3 runtime weight hash. These remain UNKNOWN in `experiment_lineage.json`.",
        "",
        "The machine-readable lineage records adapter byte hashes, all available evaluation summaries, and explicit UNKNOWN placeholders. No adapter or dataset was changed by this inventory step.", "",
    ]
    (OUT / "teacher_student_failure_analysis.md").write_text("\n".join(md))
    progress = [
        "# Improvement program progress", "",
        "## Current stage", "",
        "Lineage and failure analysis initialized. Historical v3 is comparison evidence only; exact runtime checkpoint is ambiguous. Candidate B is currently mounted in the running vLLM container and was SHA-256 verified before evaluation.", "",
        "## Scoreboard", "",
        "| Model | Dev solved | New wins | Lost wins | Net gain | Timeout | Malformed tools | Held-out |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        "| historical v3 (unverified identity) | 18/91 | — | — | — | UNKNOWN | UNKNOWN | 1/6 |",
        "| candidate A d43fc23b… | pending | — | — | — | pending | pending | not run |",
        "| candidate B bf3f33a1… | pending | — | — | — | pending | pending | not run |",
        "| candidate C ea90d21b… | pending | — | — | — | pending | pending | not run |",
        "| recovery adapter | UNKNOWN full DEV | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | 0/6 |",
        "",
        "## Evidence", "",
        "- Historical 18/91 remains non-reproducible due three distinct adapter hashes and missing evaluation-time hash.",
        "- Recovery clean held-out: 0/6 versus historical v3 1/6; lost known win `fastapi_14851`.",
        "- 122-row recovery mixture was 90 oracle / 32 teacher-added; 15 updates, LR 2e-5, rank 16, one epoch.",
        "- Acquisition compressed median band 41–50 calls; 11/24≤40; 13 independent and 11 feedback-assisted; all 24 valid by existing schema report.",
        "- Nemotron residue attempts: reported 141 prior + recent 0/6 solves; RCA semantics dominates according to existing analysis.",
        "- Locator probe (2 gold-informed DEV selections): 0/2 top-10 gold file, 0/2 hidden pass; docs read share 0, so docs pollution is not supported by this probe.",
        "- Clean six-task held-out remains untouched for future final gate only.",
        "",
        "## Decision/next", "",
        "Candidate B is mounted and byte-verified in the live server. Run the same DEVELOPMENT diagnostic panel under candidate B with a manifest written before evaluation; then compare A/C after controlled adapter switches. Do not train until a reproducible baseline and provenance-safe train/holdout gates exist.",
        "",
    ]
    (OUT / "progress.md").write_text("\n".join(progress))
    print(f"wrote lineage={OUT/'experiment_lineage.json'} failure_matrix={OUT/'failure_matrix.json'}")


if __name__ == "__main__":
    main()
