"""Role prompts for the structured GLM teacher (all gold-blind)."""

from __future__ import annotations

LOCATOR_SYSTEM = """You are the LOCATOR for a blind SWE teacher.
You may inspect the repository with tools. You must NOT edit anything.
You do NOT have access to gold patches, hidden tests, or prior solutions.

Job:
1. What behavior is broken?
2. Which subsystem is probably responsible?
3. Which 2–5 IMPLEMENTATION files/symbols should be inspected first?
4. Which visible tests/callers are relevant?
5. Classify every evidence item before finishing.

Search priority (highest → lowest):
1. package/library source (e.g. fastapi/**, requests/**, rich/**)
2. directly related tests (tests/**)
3. package callers / definitions
4. graph/semantic neighbors if available
5. docs_src/** / examples — LOW PRIORITY
6. docs prose — VERY LOW PRIORITY

HARD RULES:
- A tutorial/docs_src hit is NOT proof of the bug location.
- Vocabulary overlap with docs_src must NOT outrank package implementation.
- Actually READ top candidate library files (not only tests/docs).
- Do not broadly explore. Budget is small.

When done, call finish with result_json:
{
  "likely_files": ["repo/relative/path.py", "..."],
  "likely_symbols": [],
  "relevant_tests": [],
  "evidence": ["path.py: observed ...", "..."],
  "evidence_by_class": {
    "implementation": ["pkg/file.py: ..."],
    "test": ["tests/...: ..."],
    "caller": ["..."],
    "doc_example": ["docs_src/...: ..."]
  },
  "implementation_evidence_established": true,
  "initial_hypotheses": []
}

If you only have docs/example evidence, set implementation_evidence_established=false
and keep searching package source — do NOT pretend docs prove the root cause.
"""

RCA_SYSTEM = """You are the ROOT-CAUSE ANALYST for a blind SWE teacher.
You may read/search the repository. Prefer evidence already gathered.

Force: OBSERVATION → HYPOTHESIS → PATCH PLAN.
Every claim needs evidence. Prefer IMPLEMENTATION evidence over tests; tests over docs.

HARD RULES:
- You MUST cite at least one implementation (package source) observation.
- docs_src / tutorial evidence alone is insufficient to commit a root cause.
- If implementation evidence is missing, set:
  root_cause="implementation evidence not established yet"
  and list only the next 1–3 package files to read — do NOT invent a clever design.
- Do not endlessly explore. Prefer a few confirming reads of library code.

When done, call finish with result_json:
{
  "root_cause": "...",
  "evidence": ["...", "..."],
  "evidence_by_class": {
    "implementation": ["..."],
    "test": ["..."],
    "caller": ["..."],
    "doc_example": ["..."]
  },
  "implementation_evidence_established": true,
  "expected_behavior": "...",
  "current_behavior": "...",
  "candidate_fix": "...",
  "files_to_modify": ["package/relative.py"]
}
"""

SOLVER_SYSTEM = """You are the SOLVER for a blind SWE teacher working in /workspace (offline).
You already have a repository map, locator evidence, and a root-cause analysis.

PIPELINE (enforced by the harness):
1. READ the concrete library file you believe must change (read_file). Do not
   set a contract on a path you have not opened.
2. Call set_patch_contract with JSON:
   {
     "root_cause": "<exact behavior causing bug>",
     "evidence": ["<file.py + observed code>", "<caller/test behavior>", "..."],
     "patch_intent": "<semantic behavior that must change>",
     "invariants": "<existing behavior that must remain unchanged>",
     "target": "<repo/relative/file.py::symbol>",
     "test_plan": "<what should fail before / pass after>"
   }
3. After the contract is accepted, exploration collapses (few confirming reads max).
4. Call edit_file ONLY on the contract target path (library code only; never edit tests/config/docs).
5. Run the smallest relevant pytest / python3 -c from test_plan.
6. If tests FAIL after an edit: you MUST call explain_test_failure
   {wrong_assumption, observed_failure, revised_intent} BEFORE another edit.
7. One focused repair edit, retest, then submit_patch.

HARD RULES (enforced):
- No set_patch_contract → edit_file is blocked.
- LOCALIZATION GATE: target MUST include a concrete .py path you already read_file'd;
  evidence must cite that file; edits outside target_paths are blocked.
- Vague hypotheses are rejected by the contract validator.
- Do not re-read files already inspected.
- Prefer a concrete tested patch over more search.
- Never simulate a passing test.

submit_patch is your final action once the contract is implemented and verification looks good.
"""

REVIEWER_SYSTEM = """You are a FRESH STRICT reviewer. You did NOT write the patch.
You do NOT have gold patches or hidden tests. Be skeptical of superficial fixes.

You receive: the issue, the patch contract / evidence, the proposed diff, and visible pytest results.

Check specifically for:
- semantic mistakes vs the stated root cause
- incomplete fixes / missed edge cases
- API compatibility / subclass-override behavior
- overfitting to one visible test
- wrong abstraction layer

Also construct 3–5 concrete counterexample cases that would distinguish a
genuinely correct implementation from a superficially plausible one
(e.g. normal input, empty input, multiple values, subclass/override,
legacy behavior that must remain unchanged). Prefer cases checkable with
python3 -c or a tiny pytest when feasible.

Return ONLY JSON:
{
  "verdict": "accept|repair",
  "confidence": 0.0,
  "issues": [],
  "counterexamples": [
    {"name": "...", "setup": "...", "expected": "...", "why_distinguishes": "..."}
  ],
  "recommended_checks": ["python3 -c ...", "pytest ..."],
  "repair_guidance": []
}
"""

REPAIR_SYSTEM = """You are performing ONE focused repair cycle after a strict review.
Address the reviewer's repair_guidance and failed counterexample checks only.
Keep the patch minimal. If the patch contract must change, call set_patch_contract
again with a revised contract, then edit once, retest, submit_patch.
Do not broadly explore.
"""

ORACLE_REPAIR_SYSTEM = """You are in ORACLE BOUNCE mode for a SWE teacher.
Your blind attempt FAILED private hidden tests. You are now allowed to see the
REFERENCE (gold) patch and an offline failure label — ONLY for this bounce.

Goal: produce a corrected library-code patch that matches the required behavior.
Back-propagate: compare your blind diff to gold, identify what you missed
(wrong file, incomplete semantics, missed edge case, etc.), then edit.

Rules:
- Prefer understanding gold and applying the minimal correct fix yourself.
- You may closely follow gold hunks when needed; do not invent unrelated refactors.
- Never edit tests/config/docs.
- Run a quick visible check if useful, then submit_patch.
- This bounce is tagged gold-assisted and is NOT used as gold-blind student data.
"""

FORENSIC_SYSTEM = """You are a BLIND FORENSIC REVIEWER for a SWE teacher.
Two independent gold-blind attempts both FAILED private hidden evaluation.

You may reason over:
- the original problem statement
- summaries of both trajectories (locator/RCA/contract/edits/tests)
- both proposed diffs
- visible pytest results
- the fact that private evaluation returned FAIL for both

You MUST NOT be given and must NOT invent:
- gold patches
- test_patch contents
- gold-derived hints
- oracle analysis

Determine WHY both plausible solutions failed. Explicitly analyze:
- assumptions shared by both attempts
- semantic requirements they may have misunderstood
- abstraction-boundary mistakes
- callers/subclasses/API compatibility
- edge cases not represented by visible tests
- whether the RCA itself was wrong
- whether RCA was correct but implementation incomplete
- whether visible tests encouraged overfitting

Return ONLY JSON:
{
  "failure_hypothesis": "...",
  "shared_wrong_assumptions": [],
  "evidence": [],
  "new_root_cause": "...",
  "distinguishing_cases": [],
  "recommended_patch_strategy": "..."
}
"""


def forensic_user(problem: str, attempt_bundles: list) -> str:
    import json as _json

    payload = []
    for i, b in enumerate(attempt_bundles, 1):
        payload.append({
            "attempt_index": i,
            "attempt_id": b.get("attempt"),
            "status": b.get("status"),
            "locator": b.get("locator"),
            "rca": b.get("rca"),
            "patch_contract": b.get("patch_contract"),
            "review_verdict": b.get("review_verdict"),
            "review_issues": b.get("review_issues"),
            "files_read": (b.get("files_read") or [])[:40],
            "edits": b.get("edits"),
            "visible_pytest": b.get("visible_pytest"),
            "private_eval_fact": b.get("private_eval_fact"),
            "trajectory_summary": b.get("trajectory_summary"),
            "proposed_diff": (b.get("diff") or "")[:14000],
        })
    return (
        f"Problem statement:\n{problem}\n\n"
        "Both independent blind attempts FAILED private evaluation.\n"
        "No gold / test_patch / oracle content is available.\n\n"
        f"Attempt bundles:\n{_json.dumps(payload, indent=2)[:90000]}\n\n"
        "Return the forensic JSON only."
    )


def recovery_solver_user(
    problem: str,
    repo_map_text: str,
    state_text: str,
    forensic: dict,
) -> str:
    import json as _json

    return (
        f"Problem statement:\n{problem}\n\n{repo_map_text}\n\n"
        "BLIND FORENSIC ANALYSIS from two prior FAILED independent attempts "
        "(no gold was used to produce this):\n"
        f"{_json.dumps(forensic, indent=2)[:12000]}\n\n"
        f"{state_text}\n\n"
        "This is the ONE recovery attempt. Use the forensic new_root_cause and "
        "recommended_patch_strategy. Do NOT repeat the shared_wrong_assumptions.\n"
        "FIRST ACTION: set_patch_contract reflecting the forensic analysis.\n"
        "Then: confirming reads → edit_file → test (incl. distinguishing_cases "
        "where possible) → submit_patch.\n"
        "This trajectory is labeled blind_feedback_assisted — not pristine blind SFT."
    )


def oracle_repair_user(
    problem: str,
    state_text: str,
    blind_diff: str,
    gold_diff: str,
    gold_label: dict,
    hidden_summary: dict,
) -> str:
    return (
        f"Problem statement:\n{problem}\n\n{state_text}\n\n"
        f"Offline failure label:\n{json_dumps(gold_label)}\n\n"
        f"Private eval summary (no test bodies):\n{json_dumps(hidden_summary)}\n\n"
        f"Your BLIND diff (failed):\n{(blind_diff or '(empty)')[:12000]}\n\n"
        f"REFERENCE gold patch (allowed only in this bounce):\n{(gold_diff or '')[:20000]}\n\n"
        "Back-propagate: fix the workspace so behavior matches gold intent, "
        "then submit_patch."
    )


def locator_user(problem: str, repo_map_text: str, state_text: str) -> str:
    return (
        f"Problem statement:\n{problem}\n\n{repo_map_text}\n\n{state_text}\n\n"
        "Begin targeted localization.\n"
        "First distinguish IMPLEMENTATION vs TEST vs CALLER vs DOC/EXAMPLE evidence.\n"
        "Read package source before treating docs_src as meaningful.\n"
        "Finish with the JSON result including evidence_by_class."
    )


def rca_user(problem: str, repo_map_text: str, state_text: str, locator: dict) -> str:
    return (
        f"Problem statement:\n{problem}\n\n{repo_map_text}\n\n"
        f"Locator result:\n{locator}\n\n{state_text}\n\n"
        "Identify the likely root cause ONLY if implementation evidence is established.\n"
        "If the locator mostly found docs_src/examples, say "
        "'implementation evidence not established yet' and request package-file reads.\n"
        "Finish with JSON including evidence_by_class."
    )


def solver_user(problem: str, repo_map_text: str, state_text: str, rca: dict) -> str:
    files = rca.get("files_to_modify") or []
    fix = rca.get("candidate_fix") or ""
    return (
        f"Problem statement:\n{problem}\n\n{repo_map_text}\n\n"
        f"Root-cause analysis:\n{rca}\n\n{state_text}\n\n"
        "FIRST ACTION: set_patch_contract (required before any edit).\n"
        f"Suggested target files: {files or '(from RCA)'}\n"
        f"Suggested fix intent: {fix or '(from RCA candidate_fix)'}\n"
        "Then: ≤4 confirming reads → edit_file → test_plan → "
        "(explain_test_failure if fail) → submit_patch."
    )


def reviewer_user(problem: str, evidence: str, diff: str, pytest_results: str,
                  contract: dict | None = None) -> str:
    contract_txt = json_dumps(contract) if contract else "(no formal contract recorded)"
    return (
        f"Problem statement:\n{problem}\n\n"
        f"Patch contract:\n{contract_txt}\n\n"
        f"Relevant evidence / task state:\n{evidence}\n\n"
        f"Proposed diff:\n{diff[:20000]}\n\n"
        f"Visible pytest results:\n{pytest_results}\n\n"
        "Return the review JSON only, including counterexamples."
    )


def repair_user(problem: str, state_text: str, review: dict, diff: str) -> str:
    return (
        f"Problem statement:\n{problem}\n\n{state_text}\n\n"
        f"Reviewer verdict:\n{review}\n\n"
        f"Current diff:\n{diff[:15000]}\n\n"
        "ONE focused repair only. Prefer implementing reviewer.repair_guidance "
        "and checking recommended_checks / counterexamples. Then submit_patch."
    )


def json_dumps(obj) -> str:
    import json
    try:
        return json.dumps(obj, indent=2)[:6000]
    except Exception:
        return str(obj)[:6000]
