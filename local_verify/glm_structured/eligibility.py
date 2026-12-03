"""Hard eligibility invariants for the structured teacher.

Training contamination is prevented in CODE, not prompts.

State model:
  blind_resolved
  blind_feedback_resolved
  oracle_exposed
  oracle_resolved
  blind_replay_resolved
  solution_eligible
  end_to_end_eligible
  sweep_complete
  dataset_class ∈ {
      blind_independent,
      blind_feedback_assisted,
      oracle_assisted,
      unresolved,
  }

Critical invariants:
  if oracle_exposed: solution_eligible = False
  only dataset_class == blind_independent may be solution_eligible
  blind_feedback_assisted is preserved separately — never auto-mixed into pristine SFT
"""

from __future__ import annotations

from typing import Any

DATASET_BLIND_INDEPENDENT = "blind_independent"
DATASET_BLIND_FEEDBACK = "blind_feedback_assisted"
DATASET_ORACLE = "oracle_assisted"
DATASET_UNRESOLVED = "unresolved"


def build_eligibility(
    *,
    blind_resolved: bool = False,
    blind_feedback_resolved: bool = False,
    oracle_exposed: bool = False,
    oracle_resolved: bool = False,
    blind_replay_resolved: bool = False,
    reference_resolved: bool = False,
    submitted: bool = False,
    real_edit: bool = False,
    real_pytest: bool = False,
    gold_transmitted_to_external_api: bool = False,
    dataset_class: str | None = None,
    mode: str = "blind_independent",
) -> dict[str, Any]:
    """Compute eligibility flags with hard taint / dataset-class rules."""
    blind_resolved = bool(blind_resolved)
    blind_feedback_resolved = bool(blind_feedback_resolved)
    oracle_exposed = bool(oracle_exposed)
    oracle_resolved = bool(oracle_resolved)
    blind_replay_resolved = bool(blind_replay_resolved)

    # Infer dataset class when caller did not set it explicitly.
    if dataset_class is None:
        if mode == "blind_feedback_recovery" or blind_feedback_resolved:
            dataset_class = DATASET_BLIND_FEEDBACK
        elif oracle_resolved or (oracle_exposed and oracle_resolved):
            dataset_class = DATASET_ORACLE
        elif mode == "blind_independent" or blind_resolved:
            dataset_class = (
                DATASET_BLIND_INDEPENDENT
                if (blind_resolved or mode == "blind_independent")
                else DATASET_UNRESOLVED
            )
        else:
            dataset_class = DATASET_UNRESOLVED

    # Failed independent attempts still belong to the blind_independent class.
    if mode == "blind_independent":
        dataset_class = DATASET_BLIND_INDEPENDENT
    elif mode == "blind_feedback_recovery":
        dataset_class = DATASET_BLIND_FEEDBACK
    elif mode == "oracle_assisted" or oracle_resolved:
        dataset_class = DATASET_ORACLE

    # Only pristine independent blind wins are auto-eligible for SFT.
    solution_eligible = bool(
        blind_resolved
        and real_edit
        and not oracle_exposed
        and not blind_feedback_resolved
        and not blind_replay_resolved
        and not oracle_resolved
        and dataset_class == DATASET_BLIND_INDEPENDENT
    )
    if oracle_exposed:
        solution_eligible = False
    if blind_feedback_resolved:
        solution_eligible = False
    if dataset_class != DATASET_BLIND_INDEPENDENT:
        solution_eligible = False

    end_to_end_eligible = bool(solution_eligible and submitted)

    # Inventory: any success path (NOT a train signal).
    sweep_complete = bool(
        blind_resolved
        or blind_feedback_resolved
        or oracle_resolved
        or blind_replay_resolved
    )

    return {
        # Deprecated alias — equals sweep_complete. NEVER treat as train-eligible.
        "resolved": sweep_complete,
        "blind_resolved": blind_resolved,
        "blind_feedback_resolved": blind_feedback_resolved,
        "oracle_exposed": oracle_exposed,
        "oracle_resolved": oracle_resolved,
        "blind_replay_resolved": blind_replay_resolved,
        "reference_resolved": bool(reference_resolved),
        "dataset_class": dataset_class,
        "solution_eligible": solution_eligible,
        "end_to_end_eligible": end_to_end_eligible,
        "sweep_complete": sweep_complete,
        "oracle_assisted": bool(oracle_resolved or dataset_class == DATASET_ORACLE),
        "submitted": submitted,
        "real_edit": real_edit,
        "real_pytest": real_pytest,
        "no_gold_exposure": (not oracle_exposed),
        "gold_transmitted_to_external_api": bool(gold_transmitted_to_external_api),
        "no_hidden_test_exposure": True,
        "no_web": True,
    }


def assert_eligibility_invariants(el: dict[str, Any]) -> None:
    """Raise if a contaminated trajectory was marked train-eligible."""
    if el.get("oracle_exposed") and el.get("solution_eligible"):
        raise AssertionError(
            "INVARIANT VIOLATION: oracle_exposed=True but solution_eligible=True"
        )
    if el.get("blind_replay_resolved") and el.get("solution_eligible"):
        raise AssertionError(
            "INVARIANT VIOLATION: blind_replay_resolved must not be solution_eligible"
        )
    if el.get("oracle_resolved") and el.get("solution_eligible"):
        raise AssertionError(
            "INVARIANT VIOLATION: oracle_resolved cannot be solution_eligible"
        )
    if el.get("blind_feedback_resolved") and el.get("solution_eligible"):
        raise AssertionError(
            "INVARIANT VIOLATION: blind_feedback_assisted must not be "
            "auto-mixed into pristine blind SFT (solution_eligible)"
        )
    if el.get("solution_eligible") and el.get("dataset_class") != DATASET_BLIND_INDEPENDENT:
        raise AssertionError(
            "INVARIANT VIOLATION: solution_eligible requires "
            f"dataset_class={DATASET_BLIND_INDEPENDENT}"
        )
    if (
        el.get("dataset_class") == DATASET_BLIND_FEEDBACK
        and el.get("solution_eligible")
    ):
        raise AssertionError(
            "INVARIANT VIOLATION: blind_feedback_assisted cannot be solution_eligible"
        )
