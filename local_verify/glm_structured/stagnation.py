"""Detect wandering / non-converging teacher behavior."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ActionRecord:
    kind: str  # search|read|edit|shell|pytest|other
    signature: str
    phase: str
    hypothesis: str = ""


@dataclass
class StagnationDetector:
    # Softer defaults: checkpoint more, terminate less. Hard stop only after
    # many repeated non-converging cycles so until_solved retries stay useful.
    explore_without_hypothesis_limit: int = 20
    # Re-reads of the same file are common while forming a fix; only trip
    # after a longer streak so checkpoints can push toward an edit.
    repeat_limit: int = 7
    identical_fail_limit: int = 5
    max_stagnation_events: int = 6
    history: list[ActionRecord] = field(default_factory=list)
    stagnation_events: int = 0
    last_pytest_fail_sig: str | None = None
    identical_fail_streak: int = 0
    edit_toggle: Counter = field(default_factory=Counter)

    def reset_phase(self, phase: str) -> None:
        """Start a fresh action window for a new role. Keep event count."""
        self.history = [a for a in self.history if a.phase == phase][-5:]
        self.last_pytest_fail_sig = None
        self.identical_fail_streak = 0
        self.edit_toggle = Counter()
        self._current_phase = phase
        self._phase_checkpoints = 0

    def record(self, kind: str, signature: str, phase: str, hypothesis: str = "") -> None:
        sig = (signature or "")[:400]
        self.history.append(ActionRecord(kind=kind, signature=sig, phase=phase, hypothesis=hypothesis))
        if kind == "edit":
            # Track near-reverts: same filepath edited many times.
            self.edit_toggle[sig] += 1

    def record_pytest_failure(self, failure_sig: str) -> None:
        failure_sig = (failure_sig or "")[:400]
        if failure_sig and failure_sig == self.last_pytest_fail_sig:
            self.identical_fail_streak += 1
        else:
            self.identical_fail_streak = 1 if failure_sig else 0
            self.last_pytest_fail_sig = failure_sig

    def record_pytest_pass(self) -> None:
        self.identical_fail_streak = 0
        self.last_pytest_fail_sig = None

    def check(self, has_hypothesis: bool, phase: str = "") -> dict[str, Any] | None:
        """Return a stagnation report if wandering is detected, else None.

        Locator/RCA are *supposed* to explore; only apply the
        explore-without-hypothesis rule during solver/repair.
        """
        reasons: list[str] = []
        phase = phase or getattr(self, "_current_phase", "")
        # Only consider actions from the active phase for streak logic.
        phase_hist = [a for a in self.history if (not phase) or a.phase == phase]
        recent = phase_hist[-20:]
        sig_counts = Counter(a.signature for a in recent if a.signature)
        for sig, n in sig_counts.items():
            if n >= self.repeat_limit and sig:
                reasons.append(f"repeated action x{n}: {sig[:120]}")
                break

        explore_kinds = {"search", "read", "shell"}
        if phase in {"solver", "solver_feedback_recovery", "repair"}:
            explore_streak = 0
            for a in reversed(phase_hist):
                if a.kind in explore_kinds and not (a.hypothesis or has_hypothesis):
                    explore_streak += 1
                else:
                    break
            if explore_streak >= self.explore_without_hypothesis_limit:
                reasons.append(
                    f">{self.explore_without_hypothesis_limit} exploration actions without a concrete hypothesis"
                )

        if self.identical_fail_streak >= self.identical_fail_limit:
            reasons.append(
                f"identical pytest failure repeated {self.identical_fail_streak} times without changed hypothesis"
            )

        for sig, n in self.edit_toggle.items():
            if n >= 4:
                reasons.append(f"file repeatedly edited ({n}x): {sig[:120]}")
                break

        # Unrelated shell spam (solver/repair only).
        if phase in {"solver", "solver_feedback_recovery", "repair"}:
            shells = [a for a in recent if a.kind == "shell"]
            if len(shells) >= 12 and not any(a.kind == "edit" for a in recent):
                reasons.append("excessive shell commands without edits")

        if not reasons:
            return None
        self.stagnation_events += 1
        self._phase_checkpoints = getattr(self, "_phase_checkpoints", 0) + 1
        # After a checkpoint, drop the hot repeated signatures so the next
        # few actions are not immediately flagged again before the model can
        # act on the checkpoint (usually: edit).
        hot = {r.split(": ", 1)[-1] for r in reasons if ": " in r}
        if hot:
            self.history = [
                a for a in self.history
                if a.signature not in hot
            ][-30:]
        # Prefer checkpointing over killing the attempt. Only hard-stop after
        # several solver/repair checkpoints so the agent can still recover.
        should_stop = (
            self.stagnation_events >= self.max_stagnation_events
            and phase in {"solver", "solver_feedback_recovery", "repair"}
            and self._phase_checkpoints >= 4
        )
        return {
            "stagnating": True,
            "event_number": self.stagnation_events,
            "reasons": reasons,
            "should_stop": should_stop,
            "checkpoint_prompt": (
                "You are not converging. Based only on evidence already gathered:\n"
                "1. summarize the strongest evidence,\n"
                "2. identify the top two root-cause hypotheses,\n"
                "3. explain what single observation would distinguish them,\n"
                "4. choose one next action — prefer a concrete edit_file if the "
                "fix is clear, otherwise one discriminating read/test.\n"
                "Do not re-read the same file again."
            ),
        }


CHECKPOINT_SYSTEM = (
    "Stagnation checkpoint. Be extremely concise. Output JSON with keys: "
    "strongest_evidence (list), hypotheses (list of 2 strings), "
    "discriminating_observation (string), next_action (string)."
)
