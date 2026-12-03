"""Train adapters/exp_G003_crossrepo_rft from the anti-dilution blend (G00182=82 + short new Pass8)."""
from pathlib import Path
import sys
import json
import hashlib

R = Path.cwd()
OUT = R / "experiments/exp_G003_crossrepo_rft"
sys.path.insert(0, str(R / "gemma4-swe/train"))
sys.path.insert(0, str(R / "gemma4-swe/scripts"))
import train_lora  # noqa: E402
from sanitize_sft_tool_schema import process_record  # noqa: E402


def sha(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def preflight(args, cfg):
    data = Path(args.data)
    m = json.loads((data / "manifest.json").read_text())
    a = json.loads((OUT / "split_audit.json").read_text())
    gate = json.loads((R / "experiments/exp_G002_rft_v2_gate/gate_plan.json").read_text())
    ext16 = set(gate["repo_disjoint_task_ids"])
    held = set(a["val32"] + a["val38"] + a["clean_heldout"]) | ext16
    dest = Path(args.out)
    assert m.get("heldout_overlap", 0) == 0 and m.get("ext16_overlap", 0) == 0
    assert m["G00182"] == 82, m["G00182"]
    assert m.get("selected_new_traces", 0) >= 0
    assert int(m.get("pass8_short", 0)) + int(m.get("swe_short", 0)) == int(m.get("selected_new_traces", 0))
    assert int(m.get("total_training_traces", len(m["rows"]))) == 106
    assert m.get("super_teacher") is False
    assert not dest.exists() or not any(dest.iterdir()), "Refusing output overwrite"
    # Match G001 LoRA recipe; allow step-budget keys so we do not overfit with larger data.
    g001_cfg = __import__("yaml").safe_load((R / "experiments/exp_G001_sft82/config.yaml").read_text())
    for k in ("rank", "alpha", "max_len", "lr", "dropout", "batch", "grad_accum", "target_modules"):
        assert cfg[k] == g001_cfg[k], (k, cfg[k], g001_cfg[k])
    assert int(cfg.get("max_steps", 0)) == 22, cfg.get("max_steps")
    assert int(cfg.get("save_steps", 0)) == 16, cfg.get("save_steps")  # 0.75x of 22
    assert (
        cfg["rank"] == 16
        and cfg["alpha"] == 32
        and cfg["max_len"] == 8192
        and set(cfg["target_modules"]) == {"q_proj", "k_proj", "v_proj", "o_proj"}
    )
    original = json.loads((OUT / "unchanged_g001_hashes.json").read_text())
    system = (R / "submissions/exp_G001_sft82/prompts/baseline_solver.md").read_text()
    assert hashlib.sha256(system.encode()).hexdigest() == original["prompts/baseline_solver.md"] == m["system_prompt_sha256"]
    rev = {
        r["patch_sha256"]
        for r in json.loads(
            (R / "gemma4-swe/data/improvement_program_v1/training_patch_revocations.json").read_text()
        )["patches"]
    }
    valid = {r["attempt_id"]: r for r in json.loads((OUT / "rollout_filter_audit.json").read_text()) if r.get("attempt_id")}
    g001_patches = set()
    pass8_patches = set()
    g001_n = 0
    for item in m["rows"]:
        p = R / item["path"]
        assert sha(p) == item["sha256"]
        r = json.loads(p.read_text())
        assert r["instance_id"] not in held
        h = r["final_patch_sha256"]
        systems = [x["content"] for x in r["messages"] if x.get("role") == "system"]
        assert systems and all(x == system for x in systems)
        _, issues, _ = process_record(r, normalize=False)
        assert not issues
        if item["source_group"] == "G00182":
            g001_n += 1
            s = r["source_provenance"]
            assert sha(R / s["source_path"]) == s["source_sha256"]
            if r.get("patch_hash_recovery"):
                assert sha(R / r["patch_hash_recovery"]["patch_path"]) == h
            # Retention bank keeps all 82, including duplicate-task pairs / revoked hashes.
            g001_patches.add(h)
        elif item["source_group"] in {"Pass8", "SWE"}:
            assert h not in rev
            assert h not in g001_patches and h not in pass8_patches
            pass8_patches.add(h)
            pr = r["provenance"]
            assert pr.get("total_tools", 999) <= 22
            assert pr.get("FileEditError", 0) == 0
            assert pr.get("malformed_tool_calls", 0) == 0

            def _abs(path):
                path = Path(path)
                return path if path.is_absolute() else R / path

            assert sha(_abs(pr["trajectory_path"])) == pr["trajectory_sha256"]
            if pr.get("evaluated_patch_path"):
                assert sha(_abs(pr["evaluated_patch_path"])) == h
            # Pass8 uses 728-attempt audit; SWE uses pass6_filter_audit
            if item["source_group"] == "Pass8":
                assert valid[pr["attempt_id"]].get("resolved") is True
                rows = [json.loads(l) for l in _abs(pr["task_results_path"]).read_text().splitlines() if l.strip()]
                rr = next(x for x in rows if x["attempt_id"] == pr["attempt_id"])
                assert rr["resolved"] is True and rr["evaluated_patch_sha256"] == h
            else:
                assert pr.get("resolved") is True
        else:
            raise AssertionError(f"unknown source_group {item['source_group']}")
    assert g001_n == 82
    dest.mkdir(exist_ok=True)
    (dest / "experiment_training_manifest.json").write_text(
        json.dumps(
            {
                "scope": "user_requested_G003_crossrepo_rft",
                "dataset_manifest_sha256": sha(data / "manifest.json"),
                "model_sha256": sha(Path(args.model_path) / "model.safetensors"),
                "init_adapter_sha256": sha(Path(args.init_adapter) / "adapter_model.safetensors"),
                "config_sha256": sha(Path(args.config)),
                "heldout_overlap": 0,
                "trainer_wrapper_sha256": sha(Path(__file__)),
                "original_trainer_sha256": sha(Path(train_lora.__file__)),
                "prompt_sha256": m["system_prompt_sha256"],
                "super_teacher": False,
                "G00182": 82,
                # Manifest uses pass8_short / selected_new_traces (not pass8_new_tasks_appended).
                "pass8_new_tasks": int(
                    m.get(
                        "pass8_new_tasks_appended",
                        m.get("selected_new_traces", m.get("pass8_short", 0)),
                    )
                ),
                "pass8_short": int(m.get("pass8_short", 0)),
                "swe_short": int(m.get("swe_short", 0)),
                "selected_new_traces": int(m.get("selected_new_traces", 0)),
                "max_steps": 22,
                "save_steps": 16,
                "ext16_overlap": int(m.get("ext16_overlap", 0)),
            },
            indent=2,
        )
    )
    return dest


train_lora._preflight_training_manifest = preflight
original_schemas = train_lora._runtime_tool_schemas
train_lora._runtime_tool_schemas = lambda: [
    t for t in original_schemas() if t["function"]["name"] in {"run_command", "read_file", "edit_file", "submit_patch"}
]
original_build = train_lora.build_samples


def build_samples(tokenizer, rows, inline_toolcalls, runtime_tool_schemas=None):
    samples = original_build(tokenizer, rows, inline_toolcalls, runtime_tool_schemas)
    stats = {
        "input_traces": len(rows),
        "usable_training_traces": len(samples),
        "usable_unique_tasks": len({r[0] for r in samples}),
        "max_len": 8192,
        "max_steps": 22,
        "save_steps": 16,
    }
    (OUT / "training_sample_stats.json").write_text(json.dumps(stats, indent=2))
    print("TRAINING_SAMPLE_STATS", json.dumps(stats), flush=True)
    return samples


train_lora.build_samples = build_samples
orig_eval = train_lora.eval_losses
train_lora.eval_losses = lambda model, collator, samples: orig_eval(model, collator, samples[:5])

sys.argv = [
    "train_rft",
    "--config",
    str(OUT / "config.yaml"),
    "--model-path",
    str(R / "models/gemma-4-E4B-it-qat-w4a16-ct"),
    "--init-adapter",
    str(R / "adapters/exp_G001_e4b_sft82"),
    "--data",
    str(OUT / "data"),
    "--out",
    str(R / "adapters/exp_G003_crossrepo_rft"),
]

manifest = json.loads((OUT / "data/manifest.json").read_text())
verified_ids = set()
no_submit = 0
# Pass8 + SWE traces are oracle-verified resolved; some lose loss-bearing
# submit_patch after context fitting even when tool_calls remain — allow them.
for item in manifest["rows"]:
    if item["source_group"] in {"Pass8", "SWE"}:
        record = json.loads((R / item["path"]).read_text())
        tid = record.get("task_id") or record.get("instance_id")
        verified_ids.add(tid)
        no_submit += int(not record.get("provenance", {}).get("submit_patch_present", True))

import inspect

main_source = inspect.getsource(train_lora.main)
needle = 'if not cfg.get("decision_windows") and "submit_patch" not in loss_text:'
assert main_source.count(needle) == 1
main_source = main_source.replace(
    needle,
    needle[:-1] + " and task_id not in _verified_rft_task_ids:",
)
# Inject G001-matched optimizer step budget (do NOT scale with larger dataset).
ta_needle = "args_t = TrainingArguments(\n        output_dir=args.out,"
ta_repl = (
    "args_t = TrainingArguments(\n"
    "        output_dir=args.out,\n"
    "        max_steps=22,"
)
assert main_source.count(ta_needle) == 1, "TrainingArguments site missing"
main_source = main_source.replace(ta_needle, ta_repl)
# Force step-based saves at 0.75x and keep final (1.0x) even if cfg omitted.
main_source = main_source.replace(
    'save_strategy="steps" if cfg.get("save_steps") else "epoch",\n        save_steps=int(cfg.get("save_steps") or 500),',
    'save_strategy="steps",\n        save_steps=16,',
)
main_source = main_source.replace(
    "save_total_limit=int(cfg.get(\"save_total_limit\") or 1),",
    "save_total_limit=3,",
)
train_lora.__dict__["_verified_rft_task_ids"] = verified_ids
exec(compile(main_source, "<g003-step-matched-main>", "exec"), train_lora.__dict__)
print(
    "VERIFIED_RFT_EXEMPT",
    json.dumps({"n_ids": len(verified_ids), "no_submit_flag": no_submit}),
    flush=True,
)
print(
    "TRAINING_STEP_BUDGET",
    json.dumps({"max_steps": 22, "save_steps": 16, "save_total_limit": 3}),
    flush=True,
)
train_lora.main()
