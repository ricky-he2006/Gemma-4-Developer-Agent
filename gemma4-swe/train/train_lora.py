#!/usr/bin/env python3
"""LoRA SFT on trajectory data (spec §8). Runs on the DGX Spark.

Key requirements honored:
  - completion-only loss: user/tool text is context; only assistant
    (tool-action + summary) tokens carry gradient,
  - programmatic validation of LoRA target modules against the actual
    module names of the base model (fail loudly if <4 found),
  - bf16, gradient checkpointing, batch=1 + accumulation, deterministic
    seed, resume support,
  - PEFT-format adapter output (adapter_model.safetensors +
    adapter_config.json) — the exact layout the competition serves.

Template alignment: before training, the first sample is rendered with the
base tokenizer and PRINTED. Diff it against one real L2 harness trace; if
the harness renders tool calls differently, set RENDER_TOOLCALLS="inline"
below so trajectories serialize tool calls inside the assistant content
instead of as structured tool_calls.

Usage (on the Spark):
  python train/train_lora.py --config train/config.yaml \
      --model-path /path/to/gemma-4-31b-it-qat-w4a16-ct
"""
import argparse
import glob
import json
import os
import random
import sys
import hashlib
import math
import platform
import subprocess
import time
import uuid
from pathlib import Path

# Native Gemma 4 tool format is <|tool_call>call:name{k:<|"|>v<|"|>}<tool_call|>.
# The chat template reads tool_calls[].function.{name,arguments}.
RENDER_TOOLCALLS = "structured"
# 8192 still OOM'd on 128GB unified (SIGKILL after step 1). 4096 + real
# gradient checkpointing + dropping unused MM towers is the working set.
MAX_LEN = 4096
PROBE_LIMIT = 3  # samples rendered+printed before training

STOP_PROJ = {"q_proj", "k_proj", "v_proj", "o_proj",
             "gate_proj", "up_proj", "down_proj"}


def _resolve_model_class():
    """Gemma 4 QAT is Gemma4ForConditionalGeneration (multimodal), not CausalLM."""
    try:
        from transformers import AutoModelForImageTextToText
        return AutoModelForImageTextToText
    except ImportError:
        pass
    try:
        from transformers import Gemma4ForConditionalGeneration
        return Gemma4ForConditionalGeneration
    except ImportError:
        pass
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM


def load_base(model_path, cfg):
    """Load the base model. Two supported checkpoints:

    qat: false  — plain bf16 Gemma 4 31B base (gemma-4-31b-it),
    qat: true   — the competition QAT W4A16 compressed-tensors checkpoint
                  (gemma-4-31b-it-qat-w4a16-ct). Load native CompressedTensors
                  config from the checkpoint — do NOT wrap BitsAndBytesConfig
                  (that conflicts with CompressedTensorsConfig).

    Run train/probe_model.py first — it diagnoses the checkpoint before
    any training budget is spent.
    """
    import torch
    from transformers import AutoTokenizer

    ModelClass = _resolve_model_class()
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if cfg.get("qat"):
        try:
            # Competition W4A16 compressed-tensors checkpoint. Decompress on
            # load (run_compressed=False) so layers expose .weight and PEFT
            # LoRA can attach; keep training on the same QAT weights.
            from transformers import AutoConfig, CompressedTensorsConfig
            raw_qc = AutoConfig.from_pretrained(model_path).quantization_config
            if isinstance(raw_qc, dict):
                raw_qc = {**raw_qc, "run_compressed": False}
            else:
                raw_qc = {**(raw_qc.to_dict() if hasattr(raw_qc, "to_dict")
                             else {}), "run_compressed": False}
            qcfg = CompressedTensorsConfig.from_dict(raw_qc)
            model = ModelClass.from_pretrained(
                model_path, device_map="auto", quantization_config=qcfg,
                torch_dtype=torch.bfloat16,
                attn_implementation=cfg.get("attn", "sdpa"))
            print(f"loaded QAT checkpoint decompressed for LoRA: {model_path}")
        except Exception as e:  # noqa: BLE001
            sys.exit(f"FATAL: QAT load failed ({e}). Run train/probe_model.py "
                     f"--model-path {model_path} for diagnosis. If the "
                     "checkpoint is a standard bf16 one, set qat: false. "
                     "Requires: pip install compressed-tensors")
    else:
        model = ModelClass.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, device_map="auto",
            attn_implementation=cfg.get("attn", "sdpa"))
        print(f"loaded bf16 base: {model_path}")
    drop_unused_mm_towers(model)
    if cfg.get("materialize_weights"):
        # Gemma E4B shares a mutable KV dictionary across layers. Offload input
        # copying breaks that sharing; materialize through the library API.
        from compressed_tensors.offload.module import remove_module_offload
        count = 0
        for module in list(model.modules()):
            if hasattr(module, "_original_forward_func"):
                remove_module_offload(module, onload_tensors=True)
                count += 1
        model.to("cuda")
        print(f"materialized weights; removed {count} offload wrappers", flush=True)
    return model, tokenizer


def drop_unused_mm_towers(model):
    """Free vision/audio towers — SWE trajectories are text-only.

    Gemma4ForConditionalGeneration only invokes these when pixel_values /
    input_features are passed; our collator never does.
    """
    import gc
    import torch

    root = getattr(model, "model", model)
    freed = []
    for attr in ("vision_tower", "embed_vision", "audio_tower", "embed_audio"):
        mod = getattr(root, attr, None)
        if mod is None:
            continue
        n = sum(p.numel() for p in mod.parameters())
        setattr(root, attr, None)
        freed.append(f"{attr}~{n * 2 / 1e9:.2f}GB")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if freed:
        print(f"dropped unused MM towers: {', '.join(freed)}")


def _rss_gb():
    try:
        with open("/proc/self/status", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / (1024 * 1024)
    except OSError:
        pass
    return -1.0


def set_seed(seed):
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def load_cfg(path):
    try:
        import yaml
        with open(path, encoding="utf-8") as f:
            return yaml.safe_load(f)
    except ImportError:
        sys.exit("pyyaml required: pip install pyyaml")


def load_trajectories(data_dir, splits=("train",)):
    rows = []
    skip = {"stats.json", "manifest.json", "sanity.json"}
    for p in sorted(glob.glob(os.path.join(data_dir, "*.json"))):
        if os.path.basename(p) in skip:
            continue
        with open(p, encoding="utf-8") as f:
            rec = json.load(f)
        if not isinstance(rec, dict) or not rec.get("messages"):
            continue
        if rec.get("split") in splits:
            sample_id = ("localized::" + rec["example_id"]
                         if rec.get("objective") == "localized_teacher_patch" else rec["task_id"])
            rows.append((sample_id, rec["messages"]))
    return rows


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _preflight_training_manifest(args, cfg):
    """Fail closed unless new SFT inputs and output are provenance-safe.

    The dataset directory must carry a manifest.json generated by its
    preparation/audit step with provenance_complete=true. Existing adapter
    directories are never overwritten; every training run gets a new output.
    """
    root = Path(__file__).resolve().parents[2]
    current_gate_path = (Path(args.eligibility_gate).resolve() if args.eligibility_gate else
                         root / "gemma4-swe/data/improvement_program_v1/current_training_data_eligibility_gate_v2.json")
    if current_gate_path.is_file():
        current_gate = json.loads(current_gate_path.read_text(encoding="utf-8"))
        if current_gate.get("status") != "ready":
            sys.exit(
                "FATAL: current improvement-program data gate is not ready; "
                f"status={current_gate.get('status')!r}. Refusing SFT on a "
                "historical or stale dataset split."
            )
    data_dir = Path(args.data).resolve()
    dataset_manifest_path = data_dir / "manifest.json"
    if not dataset_manifest_path.is_file():
        sys.exit(f"FATAL: missing dataset provenance manifest: {dataset_manifest_path}")
    dataset_manifest = json.loads(dataset_manifest_path.read_text(encoding="utf-8"))
    if args.eligibility_gate:
        gate = json.loads(current_gate_path.read_text(encoding="utf-8"))
        if (gate.get("scope") not in {"small_pilot_only", "mixed_objective_pilot_only"}
                or gate.get("dataset_path") != str(data_dir)
                or gate.get("dataset_manifest_sha256") != _sha256(dataset_manifest_path)
                or gate.get("baseline_checkpoint_sha256") != _sha256(Path(args.model_path) / "model.safetensors")
                or gate.get("no_oracle") is not True
                or gate.get("old_holdouts_protected") is not True
                or set(gate.get("training_task_ids", [])) & set(gate.get("evaluation_task_ids", []))):
            sys.exit("FATAL: scoped pilot gate does not bind exact data, model, and disjoint splits")
        if bool(cfg.get("mixed_objective")) != (gate.get("scope") == "mixed_objective_pilot_only"):
            sys.exit("FATAL: mixed-objective configuration and gate scope disagree")
        clean = json.loads((root / "gemma4-swe/data/splits/clean_heldout.json").read_text())["tasks"]
        reserved = json.loads((root / "gemma4-swe/data/improvement_program_v1/sft_candidate4_expanded_acquisition_v1/split_manifest.json").read_text())
        protected = set(clean) | set(reserved["acquisition_internal_holdout_ids"]) | set(reserved["preservation_internal_holdout_ids"])
        if set(gate["training_task_ids"]) & protected:
            sys.exit("FATAL: scoped training would consume a protected historical/clean holdout")
        development = json.loads((root / "local_verify/split.json").read_text())
        if not set(gate["training_task_ids"]) <= set(development["dev"]) - set(development["val"]):
            sys.exit("FATAL: scoped training includes a non-DEVELOPMENT task")
    if dataset_manifest.get("provenance_complete") is not True:
        sys.exit("FATAL: dataset manifest does not assert provenance_complete=true")
    output = Path(args.out).resolve()
    if output.exists() and any(output.iterdir()):
        sys.exit(f"FATAL: refusing to overwrite non-empty training output: {output}")

    data_files = []
    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    try:
        from sanitize_sft_tool_schema import process_record
    except Exception as e:
        sys.exit(f"FATAL: cannot load strict SFT tool-schema validator: {e}")
    for p in sorted(data_dir.glob("*.json")):
        if p.name in {"manifest.json", "stats.json", "sanity.json"}:
            continue
        record = json.loads(p.read_text(encoding="utf-8"))
        if args.eligibility_gate:
            listed = {r["path"]: r["sha256"] for r in dataset_manifest.get("rows", [])}
            if listed.get("train/" + p.name) != _sha256(p):
                sys.exit(f"FATAL: scoped pilot source hash mismatch: {p}")
            if record.get("task_id") not in gate["training_task_ids"]:
                sys.exit(f"FATAL: task outside scoped pilot gate: {p}")
        _, tool_issues, _ = process_record(record, normalize=False)
        if tool_issues:
            sys.exit(f"FATAL: {p} contains malformed tool calls: {tool_issues[:5]}")
        provenance = record.get("provenance") if isinstance(record, dict) else None
        if record.get("objective") == "localized_teacher_patch":
            # Partial edit supervision has no invented trajectory or submit event.
            # It can enter only the explicitly scoped mixed-objective experiment.
            if not args.eligibility_gate or gate.get("scope") != "mixed_objective_pilot_only":
                sys.exit("FATAL: localized edits require a mixed-objective gate")
            if not provenance or provenance.get("gold_exposed") is not False:
                sys.exit("FATAL: localized edit has unknown/gold provenance")
            if (provenance.get("training_eligible_for_localized_patch_objective") is not True
                    or provenance.get("autonomous_agent_trajectory") is not False
                    or provenance.get("synthetic_tool_results") is not False
                    or provenance.get("old_holdout_protected") is not False):
                sys.exit("FATAL: localized edit objective/protection flags invalid")
            source_patch = root / provenance["source_patch_path"]
            metadata_path = root / provenance["canonical_metadata_path"]
            metadata = json.loads(metadata_path.read_text())
            if (_sha256(metadata_path) != provenance["canonical_metadata_sha256"]
                    or metadata.get("task_id") != record["task_id"]
                    or metadata.get("eligibility", {}).get("no_gold_exposure") is not True
                    or metadata.get("eligibility", {}).get("oracle_exposed") is not False):
                sys.exit("FATAL: localized teacher canonical no-gold evidence is missing")
            replay_path = root / provenance["evaluator_replay_path"]
            replay = json.loads(replay_path.read_text())
            patch_hash = _sha256(source_patch)
            if (patch_hash != provenance["source_patch_sha256"]
                    or replay.get("teacher_patch_sha256") != patch_hash
                    or replay.get("task_snapshot_sha256") != provenance["snapshot_sha256"]
                    or replay.get("exact_source_teacher_resolved") is not True):
                sys.exit("FATAL: localized patch is not bound to exact snapshot/private replay")
            revocations_path = root / "gemma4-swe/data/improvement_program_v1/training_patch_revocations.json"
            revoked = json.loads(revocations_path.read_text())["patches"]
            if any(r["patch_sha256"] == patch_hash for r in revoked):
                sys.exit("FATAL: localized patch has a semantic revocation")
            if (len(record["messages"]) != 3
                    or [m["role"] for m in record["messages"]] != ["system", "user", "assistant"]
                    or len(record["messages"][-1].get("tool_calls", [])) != 1
                    or record["messages"][-1]["tool_calls"][0]["function"]["name"] != "edit_file"):
                sys.exit("FATAL: localized input must be issue/source -> one edit, without fake history")
            data_files.append({"path": str(p), "sha256": _sha256(p), "size": p.stat().st_size,
                               "task_id": record["task_id"], "objective": "localized_teacher_patch",
                               "snapshot_fingerprint": provenance["snapshot_sha256"],
                               "patch_sha256": patch_hash, "evaluator_replay_sha256": _sha256(replay_path)})
            continue
        # Evaluator PASS cannot override a subsequently demonstrated semantic defect.
        # Keep historical datasets intact while preventing reuse of rejected patches.
        revocations_path = root / "gemma4-swe/data/improvement_program_v1/training_patch_revocations.json"
        if revocations_path.is_file() and provenance:
            revocations = json.loads(revocations_path.read_text(encoding="utf-8"))
            for rejected in revocations["patches"]:
                if provenance.get("final_patch_sha256") == rejected["patch_sha256"]:
                    sys.exit(f"FATAL: {p} uses a semantically rejected patch: {rejected['reason']}")
        required = ("task_id", "task_split", "training_kind", "attempt_id",
                    "evaluator_attempt_id", "snapshot_fingerprint", "checkpoint_sha256",
                    "trajectory_sha256", "final_patch_sha256", "evaluator_patch_sha256",
                    "evaluator_result", "baseline_result", "tool_schema_valid",
                    "causal_valid", "patch_provenance_valid", "submit_patch_present")
        missing = [key for key in required if not provenance or not provenance.get(key)]
        if missing:
            sys.exit(f"FATAL: {p} lacks per-example provenance fields: {missing}")
        if provenance.get("evaluator_result") != "PASS":
            sys.exit(f"FATAL: {p} does not have a private evaluator PASS")
        if provenance.get("task_split") != "DEVELOPMENT":
            sys.exit(f"FATAL: {p} is not explicitly classified as DEVELOPMENT")
        if provenance.get("training_kind") not in {"acquisition", "preservation"}:
            sys.exit(f"FATAL: {p} has an unknown training_kind")
        if provenance.get("training_kind") == "acquisition" and provenance.get("baseline_result") != "FAIL":
            sys.exit(f"FATAL: acquisition row {p} does not prove baseline FAIL")
        if provenance.get("training_kind") == "preservation" and provenance.get("baseline_result") != "PASS":
            sys.exit(f"FATAL: preservation row {p} does not prove baseline PASS")
        if provenance.get("evaluator_attempt_id") != provenance.get("attempt_id"):
            sys.exit(f"FATAL: {p} evaluator is not bound to the trajectory attempt")
        if provenance.get("final_patch_sha256") != provenance.get("evaluator_patch_sha256"):
            sys.exit(f"FATAL: {p} evaluated patch hash differs from captured patch")
        if provenance.get("gold_exposed") is not False or provenance.get("oracle_assisted") is not False:
            sys.exit(f"FATAL: {p} gold/oracle status is not explicitly clean")
        for key in ("tool_schema_valid", "causal_valid", "patch_provenance_valid", "submit_patch_present"):
            if provenance.get(key) is not True:
                sys.exit(f"FATAL: {p} does not pass {key}")
        if provenance.get("malformed_tool_calls") != 0:
            sys.exit(f"FATAL: {p} does not explicitly attest malformed_tool_calls=0")
        if provenance.get("training_eligible") is not True:
            sys.exit(f"FATAL: {p} is not explicitly training_eligible")
        data_files.append({"path": str(p), "sha256": _sha256(p), "size": p.stat().st_size,
                           "task_id": provenance["task_id"],
                           "attempt_id": provenance["attempt_id"],
                           "snapshot_fingerprint": provenance["snapshot_fingerprint"],
                           "checkpoint_sha256": provenance["checkpoint_sha256"],
                           "trajectory_sha256": provenance["trajectory_sha256"],
                           "patch_sha256": provenance["final_patch_sha256"]})
    if not data_files:
        sys.exit("FATAL: no trajectory JSON files found in training dataset")
    cfg_path = Path(args.config).resolve()
    model_path = Path(args.model_path).resolve()
    model_identity = []
    for name in ("config.json", "model.safetensors", "generation_config.json",
                 "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
                 "processor_config.json"):
        p = model_path / name
        if p.is_file():
            model_identity.append({"path": str(p), "sha256": _sha256(p), "size": p.stat().st_size})
    if not model_identity:
        sys.exit(f"FATAL: cannot identify base model files under {model_path}")
    parent = None
    if args.init_adapter:
        parent_dir = Path(args.init_adapter).resolve()
        parent_weights = parent_dir / "adapter_model.safetensors"
        if not parent_weights.is_file():
            sys.exit(f"FATAL: missing parent adapter weights: {parent_weights}")
        parent = {"path": str(parent_weights), "sha256": _sha256(parent_weights)}

    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty_text = subprocess.check_output(["git", "status", "--porcelain"], text=True)
    except Exception as e:
        sys.exit(f"FATAL: cannot establish trainer source identity: {e}")
    runtime_tool_schemas = _runtime_tool_schemas() if cfg.get("include_runtime_tool_schemas") else None
    training_tool_schemas = runtime_tool_schemas
    if training_tool_schemas is not None and cfg.get("strip_runtime_tool_descriptions"):
        training_tool_schemas = _strip_tool_descriptions(training_tool_schemas)
    manifest = {
        "experiment_id": f"sft_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{uuid.uuid4().hex[:8]}",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base_model_path": str(model_path), "base_model_files": model_identity,
        "parent_adapter": parent, "training_config_path": str(cfg_path),
        "training_config_sha256": _sha256(cfg_path), "dataset_path": str(data_dir),
        "dataset_manifest_sha256": _sha256(dataset_manifest_path),
        "dataset_manifest": dataset_manifest, "dataset_files": data_files,
        "eligibility_gate_path": str(current_gate_path),
        "eligibility_gate_sha256": _sha256(current_gate_path),
        "semantic_revocations_sha256": (
            _sha256(revocations_path) if revocations_path.is_file() else None
        ),
        "trainer_sha256": _sha256(Path(__file__).resolve()),
        "runtime_tool_schemas": runtime_tool_schemas,
        "runtime_tool_schemas_sha256": (
            hashlib.sha256(json.dumps(runtime_tool_schemas, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            if runtime_tool_schemas is not None else None
        ),
        "training_tool_schemas": training_tool_schemas,
        "training_tool_schemas_sha256": (
            hashlib.sha256(json.dumps(training_tool_schemas, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            if training_tool_schemas is not None else None
        ),
        "training_tool_schema_mode": (
            "runtime_parameter_schema_without_descriptions"
            if training_tool_schemas is not None and cfg.get("strip_runtime_tool_descriptions")
            else "exact_runtime_schema" if training_tool_schemas is not None else "omitted"
        ),
        "git_commit": commit, "working_tree_dirty": bool(dirty_text),
        "working_tree_status_sha256": hashlib.sha256(dirty_text.encode()).hexdigest(),
        "python": sys.version, "platform": platform.platform(), "training_config": cfg,
        "pre_run": True,
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "trainer_source.py").write_bytes(Path(__file__).read_bytes())
    (output / "experiment_manifest.pre_run.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return output


# Vision tower uses Gemma4ClippableLinear (unsupported by PEFT). Exclude it;
# PEFT exclude_modules uses re.fullmatch on the full module key.
VISION_EXCLUDE_REGEX = r".*vision_tower.*"


def detect_target_modules(model, wanted=()):
    """Find real LoRA target modules in the base model (spec §8)."""
    full_names = [n for n, _ in model.named_modules()]
    leaf_names = {n.rsplit(".", 1)[-1] for n in full_names}
    if wanted:
        found = [w for w in wanted if w in leaf_names]
    else:
        found = sorted(STOP_PROJ & leaf_names)
    lm_hits = [n for n in full_names
               if "language_model" in n
               and n.rsplit(".", 1)[-1] in (set(found) if found else STOP_PROJ)]
    if len(found) < 4 or len(lm_hits) < 4:
        avail = sorted(n for n in leaf_names if "proj" in n or "mlp" in n)
        sys.exit(f"FATAL: only {found!r} match / {len(lm_hits)} LM hits. "
                 f"Available projection-like modules: {avail}. "
                 "LoRA on the wrong modules silently trains nothing useful — "
                 "pass target_modules explicitly in config.yaml.")
    print(f"LoRA target modules ({len(found)}): {found}")
    print(f"    exclude_modules={VISION_EXCLUDE_REGEX!r} "
          f"({len(lm_hits)} language_model hits)")
    return found


def _as_token_id_list(ids):
    """Normalize apply_chat_template output to a flat list[int]."""
    if ids is None:
        return []
    if hasattr(ids, "input_ids"):  # BatchEncoding
        ids = ids["input_ids"]
    if hasattr(ids, "ids") and not isinstance(ids, (list, tuple)):
        # tokenizers.Encoding
        ids = ids.ids
    if isinstance(ids, list) and ids and isinstance(ids[0], list):
        ids = ids[0]
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    return [int(x) for x in ids]


def _openai_messages(messages):
    """Flat {name, arguments} or already-OpenAI tool calls -> template shape."""
    out = []
    for m in messages:
        m = dict(m)
        tcs = m.get("tool_calls")
        if tcs:
            fixed = []
            for i, tc in enumerate(tcs):
                if "function" in tc:
                    fn = dict(tc["function"])
                    args = fn.get("arguments") or {}
                    if isinstance(args, str):
                        args = json.loads(args)
                    fn["arguments"] = args
                    fixed.append({**tc, "function": fn})
                else:
                    fixed.append({
                        "id": tc.get("id") or f"call_{i}",
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": tc.get("arguments") or {},
                        },
                    })
            m["tool_calls"] = fixed
        out.append(m)
    return out


def _mark_span(offsets, mask, start, end):
    for i, (a, b) in enumerate(offsets):
        if b <= start or a >= end:
            continue
        mask[i] = 1


def _runtime_tool_schemas():
    """Return the exact OpenAI tool declarations built by the installed SWE harness."""
    try:
        from types import SimpleNamespace
        from swegemma.tools import create_tools
        from google.adk.tools.function_tool import FunctionTool
        from google.adk.models.lite_llm import _function_declaration_to_tool_param
        functions = create_tools(SimpleNamespace())
        return [
            _function_declaration_to_tool_param(FunctionTool(func=fn)._get_declaration())
            for fn in functions.values()
        ]
    except Exception as exc:
        sys.exit(f"FATAL: cannot reproduce runtime tool schemas for SFT: {exc}")


def _strip_tool_descriptions(value):
    """Keep tool names and parameter constraints while avoiding long docstrings."""
    if isinstance(value, dict):
        return {key: _strip_tool_descriptions(item)
                for key, item in value.items() if key != "description"}
    if isinstance(value, list):
        return [_strip_tool_descriptions(item) for item in value]
    return value


def render_messages(tokenizer, messages, inline_toolcalls, runtime_tool_schemas=None):
    """(ids, assistant_token_mask). Loss is on tool calls and the final summary.

    Tool-response bodies stay masked. Assistant turns with loss=false (a
    deliberate bad edit shown only as context) are not trained. The empty
    thought channel is inserted only when this tokenizer's inference prefill
    includes it. Gemma model revisions differ at this boundary.
    """
    import re
    trainable, clean = [], []
    for m in messages:
        m = dict(m)
        trainable.append(bool(m.pop("loss", True)))
        clean.append(m)
    msgs = clean if inline_toolcalls else _openai_messages(clean)
    template_args = {}
    if runtime_tool_schemas is not None:
        template_args["tools"] = runtime_tool_schemas
    text = tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=False,
        enable_thinking=False, **template_args)
    first_assistant = next((i for i, m in enumerate(msgs)
                            if m.get("role") == "assistant"), None)
    if first_assistant is not None:
        inference_prefix = tokenizer.apply_chat_template(
            msgs[:first_assistant], tokenize=False, add_generation_prompt=True,
            enable_thinking=False, **template_args)
        if inference_prefix.endswith("<|channel>thought\n<channel|>"):
            text = text.replace("<|turn>model\n",
                                "<|turn>model\n<|channel>thought\n<channel|>")
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = _as_token_id_list(enc["input_ids"])
    offsets = enc["offset_mapping"]
    if hasattr(offsets, "tolist"):
        offsets = offsets.tolist()
    mask = [0] * len(ids)
    call_flags = [flag for flag, m in zip(trainable, clean) if m.get("tool_calls")]
    spans = list(re.finditer(r"<\|tool_call>.*?<tool_call\|>", text, flags=re.S))
    if len(spans) == len(call_flags):
        paired = zip(spans, call_flags)
    elif any(not flag for flag in call_flags):
        return ids, mask
    else:
        paired = ((span, True) for span in spans)
    for span, flag in paired:
        if flag:
            _mark_span(offsets, mask, span.start(), span.end())
    # Gemma puts the whole tool loop in one model turn: sentence, tool call,
    # tool response, sentence, tool call, ... The decision sentences and the
    # closing line sit outside the tool-call spans. They have to be trained
    # or the model never learns to choose a file or to stop after submit.
    assistants = [(flag, m) for flag, m in zip(trainable, clean)
                  if m.get("role") == "assistant"]
    opening = re.search(
        r"<\|turn>model\n(?:<\|channel>thought\n<channel\|>)?(.*?)<\|tool_call>",
        text, flags=re.S)
    if opening and assistants and assistants[0][0] and opening.group(1).strip():
        _mark_span(offsets, mask, opening.start(1), opening.end(1))
    gaps = list(re.finditer(
        r"<tool_response\|>(.*?)(?:<\|tool_call>|<turn\|>)", text, flags=re.S))
    for i, gap in enumerate(gaps):
        idx = i + 1
        if idx >= len(assistants) or not gap.group(1).strip():
            continue
        if assistants[idx][0]:
            _mark_span(offsets, mask, gap.start(1), gap.end(1))
    # Explicit final assistant messages need their terminal token supervised.
    # Keep supplied/context-only summaries masked exactly like prior actions.
    if clean and clean[-1].get("role") == "assistant" and trainable[-1]:
        final = clean[-1]
        if not final.get("tool_calls") and final.get("content"):
            start = text.rfind(final["content"])
            if start < 0:
                raise ValueError("Final assistant content is absent from rendered template")
            _mark_span(offsets, mask, start, len(text))
    return ids, mask


def _clip_observation(content, cap):
    """Keep the pytest summary. It sits at the end of a long traceback."""
    if "passed" in content or "FAILED" in content or "AssertionError" in content:
        return "...[truncated]\n" + content[-cap:]
    return content[:cap] + "\n...[truncated]"


def _fit_context(messages, tool_cap):
    """Drop the workspace tree and cap tool observations.

    Assistant text and tool calls stay whole. Left-truncating the token
    ids would delete the search that found the file and keep only the edit.
    """
    out = []
    for message in messages:
        message = dict(message)
        content = message.get("content")
        if not isinstance(content, str):
            out.append(message)
            continue
        if message.get("role") == "user":
            for marker in ("## Workspace Layout", "Here is the directory tree",
                           "The repository is located at"):
                at = content.find(marker)
                if at > 0:
                    content = content[:at].rstrip() + "\n"
                    break
            message["content"] = content
        elif message.get("role") == "tool" and len(content) > tool_cap:
            message["content"] = _clip_observation(content, tool_cap)
        out.append(message)
    return out


def build_samples(tokenizer, rows, inline_toolcalls, runtime_tool_schemas=None):
    samples = []
    for task_id, messages in rows:
        fitted = messages
        ids, mask = render_messages(tokenizer, fitted, inline_toolcalls, runtime_tool_schemas)
        if len(ids) > MAX_LEN:
            for cap in (2000, 1200, 800, 400, 250):
                fitted = _fit_context(messages, cap)
                ids, mask = render_messages(tokenizer, fitted, inline_toolcalls, runtime_tool_schemas)
                if len(ids) <= MAX_LEN:
                    print(f"  {task_id}: context fit with tool cap {cap} "
                          f"({len(ids)} tokens)")
                    break
        if len(ids) > MAX_LEN:
            print(f"WARNING {task_id}: {len(ids)} tokens after fitting "
                  "context — sample excluded")
            continue
        if not any(mask):
            print(f"WARNING {task_id}: no assistant tokens masked — "
                  "template mask failed; sample excluded")
            continue
        labels = [-100 if not m else t for t, m in zip(ids, mask)]
        samples.append((task_id, ids, labels))
    return samples


def build_decision_samples(tokenizer, rows, inline_toolcalls, runtime_tool_schemas=None):
    """Supervise each actual next call using its full authentic prefix.

    Never include the target's future tool result, shorten observations, or
    choose context from the answer. Oversized prefixes fail closed.
    """
    samples = []
    for task_id, messages in rows:
        messages = _fit_context(messages, 10**9)
        if not any(c.get("function", {}).get("name") == "submit_patch"
                   for m in messages for c in (m.get("tool_calls") or [])):
            sys.exit(f"FATAL: {task_id} does not supervise submit_patch")
        for index, message in enumerate(messages):
            final_response = (index == len(messages) - 1 and bool(message.get("content")))
            if (message.get("role") != "assistant" or not (message.get("tool_calls") or final_response)
                    or message.get("loss", True) is False):
                continue
            prefix = [{**m, "loss": False} if m.get("role") == "assistant" else dict(m)
                      for m in messages[:index]] + [{**message, "loss": True}]
            ids, mask = render_messages(tokenizer, prefix, inline_toolcalls, runtime_tool_schemas)
            if len(ids) > MAX_LEN or not any(mask):
                sys.exit(f"FATAL: {task_id} action {index} cannot fit intact ({len(ids)} tokens)")
            samples.append((f"{task_id}@action_{index}", ids,
                            [token if flag else -100 for token, flag in zip(ids, mask)]))
    return samples


def build_runtime_aligned_decisions(tokenizer, rows, inline_toolcalls, runtime_tool_schemas=None):
    """Use the actual inference prefix even for consecutive assistant messages."""
    import re
    if inline_toolcalls:
        raise ValueError("Runtime-aligned decisions require native structured tools")
    options = {"tools": runtime_tool_schemas} if runtime_tool_schemas is not None else {}
    samples = []
    for task_id, messages in rows:
        for index, message in enumerate(messages):
            if message.get("role") != "assistant" or message.get("loss", True) is False:
                continue
            if not message.get("tool_calls") and not message.get("content"):
                continue
            prefix_messages = [{k: v for k, v in m.items() if k != "loss"} for m in messages[:index]]
            prefix = tokenizer.apply_chat_template(
                _openai_messages(prefix_messages), tokenize=False,
                add_generation_prompt=True, enable_thinking=False, **options)
            isolated = [{"role": "user", "content": ""},
                        {k: v for k, v in message.items() if k != "loss"}]
            rendered = tokenizer.apply_chat_template(
                _openai_messages(isolated), tokenize=False,
                add_generation_prompt=False, enable_thinking=False, **options)
            marker = "<|turn>model\n"
            if marker not in rendered:
                raise ValueError("Native model-turn boundary missing from target")
            completion = rendered.rsplit(marker, 1)[1]
            if message.get("tool_calls") and not re.search(r"<\|tool_call>.*?<tool_call\|>", completion, re.S):
                raise ValueError("Native target tool call missing")
            encoded = tokenizer(prefix + completion, add_special_tokens=False, return_offsets_mapping=True)
            ids = _as_token_id_list(encoded["input_ids"])
            mask = [0] * len(ids)
            _mark_span(encoded["offset_mapping"], mask, len(prefix), len(prefix + completion))
            if len(ids) > MAX_LEN or not any(mask):
                raise ValueError(f"{task_id} action {index} exceeds context or has no labels")
            samples.append((f"{task_id}@action_{index}", ids,
                            [token if active else -100 for token, active in zip(ids, mask)]))
    return samples


def build_mixed_samples(tokenizer, rows, inline_toolcalls, runtime_tool_schemas=None):
    """Keep full agent decisions and supplied-localization edits distinct."""
    agent_rows = [(key, messages) for key, messages in rows if not key.startswith("localized::")]
    samples = build_decision_samples(tokenizer, agent_rows, inline_toolcalls, runtime_tool_schemas)
    edit_schema = [t for t in (runtime_tool_schemas or []) if t["function"]["name"] == "edit_file"]
    if len(edit_schema) != 1:
        sys.exit("FATAL: mixed objective needs the exact edit_file schema")
    for key, messages in rows:
        if not key.startswith("localized::"):
            continue
        ids, mask = render_messages(tokenizer, messages, inline_toolcalls, edit_schema)
        if len(ids) > MAX_LEN or not any(mask) or sum(mask) > 768:
            sys.exit(f"FATAL: localized edit {key} exceeds intact context/action budget")
        samples.append((key, ids, [token if flag else -100 for token, flag in zip(ids, mask)]))
    return samples


def _fingerprint(cfg, samples, parent_adapter_sha256=None):
    blob = {
        "samples": [{
            "task_id": task_id,
            "input_ids_sha256": hashlib.sha256(
                json.dumps(ids, separators=(",", ":")).encode()).hexdigest(),
            "labels_sha256": hashlib.sha256(
                json.dumps(labels, separators=(",", ":")).encode()).hexdigest(),
            "length": len(ids),
        } for task_id, ids, labels in samples],
        "lr": cfg.get("lr"),
        "rank": cfg.get("rank"),
        "alpha": cfg.get("alpha"),
        "targets": list(cfg.get("target_modules") or []),
        "max_grad_norm": cfg.get("max_grad_norm"),
        "max_len": MAX_LEN,
        "parent_adapter_sha256": parent_adapter_sha256,
    }
    return json.dumps(blob, sort_keys=True)


def eval_losses(model, collator, samples):
    """Per-example loss with dropout off. Train-mode loss is not comparable."""
    import torch
    model.eval()
    device = next(model.parameters()).device
    losses = []
    for sample in samples:
        batch = {k: v.to(device) for k, v in collator([sample]).items()}
        with torch.no_grad():
            out = model(**batch)
        losses.append((sample[0], float(out.loss.detach().float().cpu())))
        del out, batch
    return losses


def adapter_weight_norm(model):
    total = 0.0
    count = 0
    for name, param in model.named_parameters():
        if "lora_" not in name or not param.requires_grad:
            continue
        total += float(param.detach().float().pow(2).sum().cpu())
        count += 1
    return count, total ** 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="train/config.yaml")
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--data", default="data/trajectories")
    ap.add_argument("--out", default="adapters/swe_lora")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--init-adapter", default=None,
                    help="continue from an existing PEFT adapter dir instead "
                         "of initializing a fresh LoRA")
    ap.add_argument("--qat", action="store_true",
                    help="force QAT 4-bit load (overrides config)")
    ap.add_argument("--sanity", action="store_true",
                    help="compare base and fresh-LoRA loss on every sample, "
                         "then exit without saving weights")
    ap.add_argument("--eligibility-gate", default=None,
                    help="exact model/data-bound gate for an independently audited small pilot")
    args = ap.parse_args()
    cfg = load_cfg(args.config)
    if args.qat:
        cfg["qat"] = True
    global MAX_LEN
    if cfg.get("max_len"):
        MAX_LEN = int(cfg["max_len"])
    set_seed(cfg.get("seed", 1337))
    parent_adapter_sha256 = None
    if args.init_adapter:
        parent_weights = Path(args.init_adapter).resolve() / "adapter_model.safetensors"
        if not parent_weights.is_file():
            sys.exit(f"FATAL: missing parent adapter weights: {parent_weights}")
        parent_adapter_sha256 = _sha256(parent_weights)
    args.out = str(_preflight_training_manifest(args, cfg))

    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import Trainer, TrainingArguments

    model, tokenizer = load_base(args.model_path, cfg)

    # §8: programmatic target-module validation
    targets = detect_target_modules(
        model, wanted=cfg.get("target_modules") or ())

    rows = load_trajectories(args.data)
    print(f"loaded {len(rows)} train trajectories")
    runtime_tool_schemas = _runtime_tool_schemas() if cfg.get("include_runtime_tool_schemas") else None
    if runtime_tool_schemas is not None and cfg.get("strip_runtime_tool_descriptions"):
        runtime_tool_schemas = _strip_tool_descriptions(runtime_tool_schemas)
    sample_builder = (build_runtime_aligned_decisions if cfg.get("runtime_aligned_decisions") else
                      build_mixed_samples if cfg.get("mixed_objective") else
                      build_decision_samples if cfg.get("decision_windows") else build_samples)
    samples = sample_builder(tokenizer, rows,
                            inline_toolcalls=RENDER_TOOLCALLS == "inline",
                            runtime_tool_schemas=runtime_tool_schemas)
    if not samples:
        sys.exit("FATAL: zero usable samples — check RENDER_TOOLCALLS mode")

    # template alignment probe
    print("=" * 70)
    print("TEMPLATE PROBE — compare against a real L2 harness trace before")
    print("trusting this run (see module docstring). First sample renders:")
    for i, (task_id, ids, labels) in enumerate(samples):
        n_asst = sum(1 for label in labels if label != -100)
        loss_text = tokenizer.decode([tok for tok in labels if tok != -100])
        if i < PROBE_LIMIT:
            print(f"  [{task_id}] tokens={len(ids)} "
                  f"loss-bearing={n_asst} ({100 * n_asst / len(ids):.1f}%)")
        if i == 0:
            print(tokenizer.decode(ids, skip_special_tokens=False)[:4000])
        if not cfg.get("decision_windows") and "submit_patch" not in loss_text:
            sys.exit(f"FATAL: {task_id} does not supervise submit_patch — "
                     "the model would never learn to stop")
    print("=" * 70)

    class Collator:
        def __call__(self, batch):
            ids = [b[1] for b in batch]
            labels = [b[2] for b in batch]
            length = max(len(x) for x in ids)
            pad = tokenizer.pad_token_id or 0
            inp = torch.tensor(
                [[pad] * (length - len(x)) + x for x in ids], dtype=torch.long)
            lab = torch.tensor(
                [[-100] * (length - len(x)) + x for x in labels], dtype=torch.long)
            attn = (inp != pad).long()
            # Gemma4 multimodal forward requires mm_token_type_ids in train;
            # 0 = text tokens (we have no image/audio in SWE trajectories).
            mm = torch.zeros_like(inp)
            return {"input_ids": inp, "attention_mask": attn,
                    "mm_token_type_ids": mm, "labels": lab}

    base_losses = None
    if args.sanity:
        if not args.init_adapter:
            print("SANITY base forwards (dropout off)...", flush=True)
            base_losses = eval_losses(model, Collator(), samples)
            for task_id, loss in base_losses:
                print(f"  base {task_id} loss={loss:.4f}", flush=True)

    class DS:
        def __init__(self, items):
            self.items = items

        def __len__(self):
            return len(self.items)

        def __getitem__(self, i):
            return self.items[i]

    use_gc = bool(cfg.get("grad_checkpointing", True))
    args_t = TrainingArguments(
        output_dir=args.out,
        num_train_epochs=float(cfg.get("epochs", 1.5)),
        per_device_train_batch_size=int(cfg.get("batch", 1)),
        gradient_accumulation_steps=int(cfg.get("grad_accum", 8)),
        learning_rate=float(cfg.get("lr", 1e-4)),
        lr_scheduler_type=cfg.get("scheduler", "cosine"),
        warmup_ratio=float(cfg.get("warmup_ratio", 0.05)),
        weight_decay=float(cfg.get("weight_decay", 0.0)),
        bf16=True,
        logging_steps=1,
        save_strategy="steps" if cfg.get("save_steps") else "epoch",
        save_steps=int(cfg.get("save_steps") or 500),
        save_total_limit=int(cfg.get("save_total_limit") or 1),
        seed=cfg.get("seed", 1337),
        dataloader_num_workers=0,
        report_to=[],
        gradient_checkpointing=use_gc,
        gradient_checkpointing_kwargs={"use_reentrant": False} if use_gc else None,
        optim="adamw_torch",
        max_grad_norm=float(cfg.get("max_grad_norm", 1.0)),
        train_sampling_strategy=cfg.get("train_sampling", "random"),
    )
    if args.init_adapter:
        print(f"continuing from adapter: {args.init_adapter}", flush=True)
        model = PeftModel.from_pretrained(
            model, args.init_adapter, is_trainable=True)
    else:
        lora = LoraConfig(
            r=int(cfg.get("rank", 16)),
            lora_alpha=int(cfg.get("alpha", 2 * cfg.get("rank", 16))),
            lora_dropout=float(cfg.get("dropout", 0.05)),
            target_modules=targets,
            exclude_modules=VISION_EXCLUDE_REGEX,
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    # PEFT freezes base weights; without input grads, checkpointing is a no-op
    # and activation RAM blows past 128GB unified (SIGKILL 137 after step 1).
    if use_gc:
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
    for cfg_obj in (getattr(model, "config", None),
                    getattr(getattr(model, "get_base_model", lambda: None)(),
                            "config", None)):
        if cfg_obj is not None and hasattr(cfg_obj, "use_cache"):
            cfg_obj.use_cache = False
    print(f"RSS after LoRA wrap: {_rss_gb():.1f} GB | "
          f"grad_checkpointing={use_gc} MAX_LEN={MAX_LEN}")

    from transformers import TrainerCallback

    print("fresh-LoRA forwards (dropout off, same examples)...", flush=True)
    fresh_losses = eval_losses(model, Collator(), samples)
    for task_id, loss in fresh_losses:
        print(f"  fresh {task_id} loss={loss:.4f}", flush=True)
    worst = max(loss for _, loss in fresh_losses)
    if worst > 12:
        sys.exit("FATAL: fresh-LoRA loss too high — tool template or labels "
                 "are wrong")
    paired = []
    bad = []
    if base_losses is not None:
        base_map = dict(base_losses)
        for task_id, fresh in fresh_losses:
            base = base_map[task_id]
            gap = abs(fresh - base) / max(base, 1e-6)
            paired.append({"task_id": task_id, "base": base, "fresh": fresh,
                           "rel_gap": gap})
            print(f"  compare {task_id} base={base:.4f} fresh={fresh:.4f} "
                  f"rel_gap={gap:.4f}", flush=True)
        bad = [row for row in paired if row["rel_gap"] > 0.05]
    continuation = bool(args.init_adapter)
    finite_parent_losses = bool(fresh_losses) and all(
        math.isfinite(loss) and 0 <= loss <= 12 for _, loss in fresh_losses)
    if continuation:
        # A trained parent is not expected to match raw-base loss. Keep the
        # comparison diagnostic, but gate on successfully loading the exact
        # parent and finite, bounded losses over the exact tokenized corpus.
        bad = []
    if args.sanity:
        report_path = cfg.get("sanity_report", "data/v10/sanity.json")
        if not os.path.isabs(report_path):
            report_path = os.path.join(os.path.dirname(os.path.dirname(
                os.path.abspath(__file__))), report_path)
        os.makedirs(os.path.dirname(report_path), exist_ok=True)
        report = {
            "ok": finite_parent_losses and not bad,
            "mode": "parent_adapter_continuation" if continuation else "fresh_adapter",
            "parent_adapter_sha256": parent_adapter_sha256,
            "validated_parent_losses_finite_and_bounded": finite_parent_losses,
            "raw_base_comparison_is_informational": continuation,
            "fingerprint": _fingerprint(cfg, samples, parent_adapter_sha256),
            "pairs": paired,
            "parent_losses": [{"task_id": task_id, "loss": loss}
                              for task_id, loss in fresh_losses],
        }
        with open(report_path, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
        print(f"sanity report -> {report_path}", flush=True)
        if bad:
            sys.exit("FATAL: fresh LoRA does not match the base model on "
                     f"{len(bad)} example(s). Do not train.")
        print("SANITY OK — initialization and supervised sample losses validated. No weights saved.",
              flush=True)
        return

    if cfg.get("require_sanity"):
        report_path = cfg.get("sanity_report", "data/v10/sanity.json")
        if not os.path.isabs(report_path):
            report_path = os.path.join(os.path.dirname(os.path.dirname(
                os.path.abspath(__file__))), report_path)
        if not os.path.isfile(report_path):
            sys.exit(f"FATAL: missing {report_path}. Run with --sanity first.")
        with open(report_path, encoding="utf-8") as fh:
            report = json.load(fh)
        if not report.get("ok"):
            sys.exit("FATAL: sanity report is not ok")
        if report.get("fingerprint") != _fingerprint(cfg, samples, parent_adapter_sha256):
            sys.exit("FATAL: sanity report is for different data or config. "
                     "Re-run --sanity.")
        if args.init_adapter and (
                report.get("mode") != "parent_adapter_continuation" or
                report.get("parent_adapter_sha256") != parent_adapter_sha256 or
                report.get("validated_parent_losses_finite_and_bounded") is not True):
            sys.exit("FATAL: continuation sanity report does not validate the exact parent adapter.")

    class _Guard(TrainerCallback):
        def __init__(self):
            self.fresh = dict(fresh_losses)

        def on_step_end(self, args, state, control, model=None, **kwargs):  # noqa: ARG002
            step = state.global_step
            n_tensors, norm = adapter_weight_norm(model)
            print(f"RSS step {step}: {_rss_gb():.1f} GB | "
                  f"adapter_tensors={n_tensors} weight_norm={norm:.4f}",
                  flush=True)
            if step < 1 or step > len(samples):
                return
            if int(cfg.get("grad_accum", 1)) != 1:
                print("same-batch check skipped (grad_accum != 1)", flush=True)
                return
            if cfg.get("train_sampling", "random") != "sequential":
                print("same-batch check skipped (sampler is not sequential)",
                      flush=True)
                return
            task_id = samples[step - 1][0]
            model.eval()
            after = eval_losses(model, Collator(), [samples[step - 1]])[0][1]
            model.train()
            before = self.fresh[task_id]
            factor = float(cfg.get("step_loss_factor", 1.5))
            print(f"same-batch {task_id} fresh={before:.4f} "
                  f"after_step={after:.4f}", flush=True)
            if after > before * factor and after > before + 0.5:
                sys.exit(f"FATAL: step {step} moved {task_id} loss from "
                         f"{before:.3f} to {after:.3f}. Stopping before this "
                         "adapter can overwrite the base policy.")

    class V10Trainer(Trainer):
        def _clip_grad_norm(self, model):
            pre = super()._clip_grad_norm(model)
            pre_f = float(pre)
            post = min(pre_f, float(self.args.max_grad_norm))
            lr = self._get_learning_rate()
            print(f"grad_norm pre_clip={pre_f:.4f} post_clip={post:.4f} "
                  f"lr={lr}", flush=True)
            abort = float(cfg.get("grad_abort", 10.0))
            if pre_f > abort:
                sys.exit(f"FATAL: pre-clip grad norm {pre_f:.2f} > {abort}. "
                         "The step was not applied.")
            return pre

    import gc
    gc.collect()
    torch.cuda.empty_cache()

    trainer = V10Trainer(model=model, args=args_t,
                         train_dataset=DS(samples),
                         data_collator=Collator(),
                         callbacks=[_Guard()])
    trainer.train(resume_from_checkpoint=args.resume)
    model.save_pretrained(args.out)  # PEFT format: safetensors + adapter_config
    tokenizer.save_pretrained(args.out)
    print("POST-TRAIN eval losses (dropout off, same five traces)...",
          flush=True)
    after = eval_losses(model, Collator(), samples)
    before = dict(fresh_losses)
    rows = []
    for task_id, loss in after:
        rows.append({
            "task_id": task_id,
            "before": before[task_id],
            "after": loss,
        })
        print(f"  {task_id} before={before[task_id]:.4f} after={loss:.4f}",
              flush=True)
    report = os.path.join(args.out, "post_train_loss.json")
    with open(report, "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=2)
    print(f"adapter saved -> {args.out} | RSS={_rss_gb():.1f} GB")


if __name__ == "__main__":
    main()
