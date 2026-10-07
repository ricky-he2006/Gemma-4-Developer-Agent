"""Local structural check for a Gemma 4 submission (L0 — no Docker, no model).

Mimics adk-submission rules per HARNESS_README.md: YAML parse with !include
resolution relative to the including file, no escapes outside the submission
root, single declared model, tool names, generation constraints.

Usage:
  python local_verify/check_submission.py [submission_dir]
"""
import os
import sys
import yaml

ROOT_MODEL = "gemma-4-31b-it-qat-w4a16-ct"
BUILTIN_TOOLS = {
    "run_command", "read_file", "edit_file", "write_file", "get_status",
    "submit_patch", "search_similar_code", "get_code_neighbors",
    "get_code_subgraph",
}
ALLOWED_GEN_FIELDS = {
    "temperature", "top_p", "top_k", "max_output_tokens", "presence_penalty",
    "frequency_penalty", "stop_sequences", "response_mime_type", "seed",
    "thinking_config",
}

errors = []
notes = []


def fail(msg):
    errors.append(msg)


def walk_models(node, models):
    if isinstance(node, dict):
        if "model" in node:
            models.add(str(node["model"]))
        for v in node.values():
            walk_models(v, models)
    elif isinstance(node, list):
        for v in node:
            walk_models(v, models)


def main():
    default = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "submission")
    root = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else default)
    if not os.path.isdir(root):
        sys.exit(f"ERROR: {root} is not a directory")

    class Loader(yaml.SafeLoader):
        pass

    def include_constructor(loader, node):
        rel = loader.construct_scalar(node)
        base = getattr(loader, "_base_dir", root)
        target = os.path.normpath(os.path.join(base, rel))
        abs_root = os.path.abspath(root)
        abs_target = os.path.abspath(target)
        if abs_target != abs_root and not abs_target.startswith(abs_root + os.sep):
            fail(f"!include '{rel}' (in {base}) escapes submission root")
        if not os.path.isfile(target):
            fail(f"!include '{rel}' (in {base}) -> missing file: {target}")
            return f"<<MISSING:{rel}>>"
        with open(target, "r", encoding="utf-8") as f:
            content = f.read()
        if target.endswith((".yaml", ".yml")):
            sub = Loader(content)
            sub._base_dir = os.path.dirname(target)
            return sub.get_single_data()
        return content

    Loader.add_constructor("!include", include_constructor)

    def load_yaml(path):
        with open(path, "r", encoding="utf-8") as f:
            loader = Loader(f)
            loader._base_dir = os.path.dirname(os.path.abspath(path))
            return loader.get_single_data()

    # --- root config ---
    root_cfg_path = os.path.join(root, "agent.yaml")
    if not os.path.isfile(root_cfg_path):
        sys.exit("FAIL: agent.yaml missing at submission root")
    cfg = load_yaml(root_cfg_path)
    if not isinstance(cfg, dict):
        sys.exit("FAIL: agent.yaml did not parse to a mapping")

    notes.append(f"root agent name: {cfg.get('name')}")
    if cfg.get("agent_class", "LlmAgent") != "LlmAgent":
        fail(f"root agent_class is {cfg.get('agent_class')} (expected LlmAgent)")
    instr = cfg.get("instruction")
    if not isinstance(instr, str) or instr.startswith("<<MISSING"):
        fail("root instruction !include did not resolve to a string")
    else:
        notes.append(f"root instruction: {len(instr)} chars")
    gc = cfg.get("generate_content_config")
    if not isinstance(gc, dict):
        fail("root generate_content_config did not resolve to a dict")

    # --- tools ---
    tools = cfg.get("tools", [])
    names, agent_tools = set(), []
    for t in tools:
        if isinstance(t, str):
            names.add(t)
        elif isinstance(t, dict) and "agent_tool" in t:
            agent_tools.append(t["agent_tool"])
        else:
            fail(f"unrecognized tool entry: {t!r}")
    unknown = names - BUILTIN_TOOLS
    if unknown:
        fail(f"tools not in the 9 built-ins: {sorted(unknown)}")
    missing = BUILTIN_TOOLS - names
    if missing:
        notes.append(f"note: built-ins not attached to root: {sorted(missing)}")
    notes.append(f"root tools: {len(names)} built-ins + {len(agent_tools)} agent_tool(s)")

    # --- agent_tool refs ---
    sub_agents = []
    for at in agent_tools:
        cp = at.get("config_path")
        if not cp:
            fail("agent_tool without config_path")
            continue
        p = os.path.normpath(os.path.join(root, cp))
        if not os.path.isfile(p):
            fail(f"agent_tool config_path missing: {cp}")
            continue
        if not at.get("skip_summarization"):
            notes.append(f"note: {cp} has skip_summarization unset (context leaks)")
        sub_agents.append(load_yaml(p))

    for ref in cfg.get("sub_agents", []) or []:
        p = os.path.normpath(os.path.join(root, ref["config_path"]))
        if not os.path.isfile(p):
            fail(f"sub_agents config_path missing: {ref['config_path']}")
        else:
            sub_agents.append(load_yaml(p))

    for sa in sub_agents:
        if not isinstance(sa, dict) or "name" not in sa:
            fail(f"sub-agent config missing name: {sa!r}")
            continue
        notes.append(f"sub-agent: {sa['name']} (tools: {sa.get('tools')})")
        sinstr = sa.get("instruction")
        if not isinstance(sinstr, str) or sinstr.startswith("<<MISSING"):
            fail(f"sub-agent {sa['name']}: instruction !include did not resolve")
        for t in sa.get("tools", []):
            if isinstance(t, str) and t not in BUILTIN_TOOLS:
                fail(f"sub-agent {sa['name']}: unknown tool {t}")

    # --- single-model rule ---
    models = set()
    walk_models(cfg, models)
    for sa in sub_agents:
        walk_models(sa, models)
    if len(models) != 1:
        fail(f"single-model rule violated: {sorted(models)}")
    elif models != {ROOT_MODEL}:
        fail(f"wrong competition model: {sorted(models)}")
    else:
        notes.append(f"model: {ROOT_MODEL} (single, OK)")

    # --- generation constraints ---
    def check_gen(g, who):
        if g is None:
            return
        bad = set(g) - ALLOWED_GEN_FIELDS
        if bad:
            fail(f"{who}: disallowed generate_content_config fields: {sorted(bad)}")
        if g.get("max_output_tokens", 16384) > 32768:
            fail(f"{who}: max_output_tokens exceeds 32768")
        tc = g.get("thinking_config")
        if isinstance(tc, dict):
            if tc.get("thinking_budget", 4096) > 32768:
                fail(f"{who}: thinking_budget exceeds 32768")
            if "thinking_level" in tc:
                fail(f"{who}: thinking_level present (breaks under vLLM/LoRA)")

    check_gen(gc, "root")
    for sa in sub_agents:
        if isinstance(sa, dict):
            check_gen(sa.get("generate_content_config"), f"sub-agent {sa.get('name')}")

    # --- eval_config ---
    ec_path = os.path.join(root, "eval_config.yaml")
    if os.path.isfile(ec_path):
        with open(ec_path, "r", encoding="utf-8") as f:
            ec = yaml.safe_load(f)
        notes.append(f"eval budgets: {(ec or {}).get('evaluation')}")

    # --- output ---
    print("== local submission check ==")
    for n in notes:
        print("  " + n)
    if errors:
        print("\nFAIL:")
        for e in errors:
            print("  - " + e)
        sys.exit(1)
    print("\nPASS: structure, includes, single-model rule, tools, gen constraints all OK")


if __name__ == "__main__":
    main()
