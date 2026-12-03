"""Persistent compact task state for the structured GLM teacher."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class TaskState:
    problem: str = ""
    important_evidence: list[str] = field(default_factory=list)
    likely_relevant_files: list[str] = field(default_factory=list)
    likely_symbols: list[str] = field(default_factory=list)
    current_hypothesis: str = ""
    files_already_inspected: list[str] = field(default_factory=list)
    # path -> how many times read_file was called on it this attempt
    read_counts: dict[str, int] = field(default_factory=dict)
    # consecutive explore actions (read/search/shell) since last edit
    explore_since_edit: int = 0
    # Binding patch contract required before any edit in solver/repair.
    patch_contract: dict[str, Any] | None = None
    post_contract_reads: int = 0
    # After a failed pytest following an edit, require explain_test_failure
    # before another edit_file is allowed.
    needs_failure_explanation: bool = False
    last_failure_explanation: str = ""
    # When True, edit gates (contract / failure-explain) are bypassed for
    # post-eval gold-assisted oracle bounce only.
    oracle_mode: bool = False
    edits: list[str] = field(default_factory=list)
    tests_run: list[str] = field(default_factory=list)
    current_failures: list[str] = field(default_factory=list)
    next_objective: str = ""
    root_cause: str = ""
    phase: str = "init"
    updated_at: str = ""
    notes: list[str] = field(default_factory=list)

    def touch(self) -> None:
        self.updated_at = time.strftime("%Y-%m-%d %H:%M:%S")

    def add_evidence(self, item: str, limit: int = 30) -> None:
        item = (item or "").strip()
        if not item:
            return
        if item not in self.important_evidence:
            self.important_evidence.append(item)
        self.important_evidence = self.important_evidence[-limit:]

    def mark_inspected(self, path: str) -> None:
        path = (path or "").strip()
        if path and path not in self.files_already_inspected:
            self.files_already_inspected.append(path)

    @staticmethod
    def normalize_path(path: str) -> str:
        p = (path or "").strip().replace("\\", "/")
        for prefix in ("/workspace/", "workspace/"):
            if p.startswith(prefix):
                p = p[len(prefix):]
                break
        return p

    def bump_read(self, path: str) -> int:
        key = self.normalize_path(path)
        if not key:
            return 0
        self.read_counts[key] = int(self.read_counts.get(key) or 0) + 1
        self.mark_inspected(key)
        if self.phase in {"solver", "solver_feedback_recovery", "repair", "diagnosed"}:
            self.explore_since_edit += 1
            if self.patch_contract:
                self.post_contract_reads += 1
        return self.read_counts[key]

    def set_patch_contract(self, contract: dict[str, Any]) -> None:
        self.patch_contract = contract
        self.root_cause = str(contract.get("root_cause") or self.root_cause)
        self.current_hypothesis = str(contract.get("patch_intent") or self.current_hypothesis)
        target = str(contract.get("target") or "")
        if target and target not in self.likely_relevant_files:
            self.likely_relevant_files.insert(0, target)
        for e in contract.get("evidence") or []:
            self.add_evidence(str(e))
        self.post_contract_reads = 0
        self.next_objective = (
            f"Implement patch contract on {target}: {contract.get('patch_intent', '')[:200]}"
        )
        self.phase = "contracted"

    def record_edit(self, summary: str) -> None:
        summary = (summary or "").strip()
        if summary:
            self.edits.append(summary)
            self.edits = self.edits[-40:]
            self.explore_since_edit = 0
            # After an edit, any subsequent failed pytest must be explained
            # before another edit is allowed.
            self.needs_failure_explanation = False

    def record_test(self, command: str, result_summary: str) -> None:
        entry = f"{command} -> {result_summary}"
        self.tests_run.append(entry[:500])
        self.tests_run = self.tests_run[-40:]

    def to_dict(self) -> dict[str, Any]:
        self.touch()
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "TaskState":
        if not data:
            return cls()
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in known})

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "TaskState":
        path = Path(path)
        if not path.is_file():
            return cls()
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def format_block(self, max_chars: int = 6000) -> str:
        """Text restored after compaction / between roles."""
        d = self.to_dict()
        lines = [
            "TASK STATE",
            "",
            "Problem:",
            (d.get("problem") or "")[:1500],
            "",
            f"Phase: {d.get('phase')}",
            f"Current hypothesis: {d.get('current_hypothesis') or '(none)'}",
            f"Root cause: {d.get('root_cause') or '(none)'}",
            f"Next objective: {d.get('next_objective') or '(none)'}",
            "",
            "Important evidence:",
        ]
        for e in d.get("important_evidence") or []:
            lines.append(f"- {e}")
        lines.append("")
        lines.append("Likely relevant files:")
        for f in d.get("likely_relevant_files") or []:
            lines.append(f"- {f}")
        lines.append("")
        lines.append("Likely symbols:")
        for s in d.get("likely_symbols") or []:
            lines.append(f"- {s}")
        lines.append("")
        lines.append("Files already inspected (DO NOT re-read):")
        for f in d.get("files_already_inspected") or []:
            n = (d.get("read_counts") or {}).get(f) or (d.get("read_counts") or {}).get(
                self.normalize_path(f), 0
            )
            lines.append(f"- {f}" + (f" (reads={n})" if n else ""))
        if d.get("explore_since_edit"):
            lines.append(f"Explore actions since last edit: {d.get('explore_since_edit')}")
        lines.append("")
        if d.get("patch_contract"):
            from .patch_contract import format_contract
            lines.append(format_contract(d.get("patch_contract")))
            lines.append(f"Post-contract reads used: {d.get('post_contract_reads') or 0}/4")
        else:
            lines.append("PATCH CONTRACT: (missing — set_patch_contract BEFORE any edit)")
        if d.get("needs_failure_explanation"):
            lines.append(
                "BLOCKED: explain_test_failure required before another edit_file."
            )
        if d.get("last_failure_explanation"):
            lines.append(f"Last failure explanation: {d.get('last_failure_explanation')[:400]}")
        lines.append("")
        lines.append("Edits:")
        for e in d.get("edits") or []:
            lines.append(f"- {e}")
        lines.append("")
        lines.append("Tests run:")
        for t in d.get("tests_run") or []:
            lines.append(f"- {t}")
        lines.append("")
        lines.append("Current failures:")
        for f in d.get("current_failures") or []:
            lines.append(f"- {f}")
        text = "\n".join(lines)
        if len(text) > max_chars:
            text = text[: max_chars - 20] + "\n...[truncated]..."
        return text

    def merge_locator(self, locator: dict[str, Any]) -> None:
        for f in locator.get("likely_files") or []:
            if f not in self.likely_relevant_files:
                self.likely_relevant_files.append(str(f))
        for s in locator.get("likely_symbols") or []:
            if s not in self.likely_symbols:
                self.likely_symbols.append(str(s))
        for e in locator.get("evidence") or []:
            self.add_evidence(str(e))
        hyps = locator.get("initial_hypotheses") or []
        if hyps and not self.current_hypothesis:
            self.current_hypothesis = str(hyps[0])
        self.phase = "located"
        self.next_objective = "Perform root-cause analysis on the likely files/symbols."

    def merge_rca(self, rca: dict[str, Any]) -> None:
        self.root_cause = str(rca.get("root_cause") or self.root_cause)
        self.current_hypothesis = str(rca.get("candidate_fix") or self.current_hypothesis)
        for e in rca.get("evidence") or []:
            self.add_evidence(str(e))
        for f in rca.get("files_to_modify") or []:
            if f not in self.likely_relevant_files:
                self.likely_relevant_files.append(str(f))
        self.phase = "diagnosed"
        self.next_objective = "Apply the smallest fix and run targeted pytest."
