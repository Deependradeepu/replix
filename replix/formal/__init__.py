"""
Formal mathematical models for the Replix PhD contributions.

Three contributions:
  C1 - Agent-Effect-Ledger (AEL) formal model
  C2 - Policy-governed execution formal model
  C3 - Empirical validation harness (Replix as proof-of-concept)
"""
from replix.formal.c1_ael_model import (
    AELState,
    AELEffect,
    AELLedger,
    AELTransition,
    AELReplayVerifier,
    ael_state_transition,
    verify_replay_correctness,
)
from replix.formal.c2_policy_model import (
    PolicyDomain,
    BudgetEnforcer,
    PermissionEnforcer,
    ResilienceEnforcer,
    PolicyEngine,
    PolicyViolation,
)
from replix.formal.c3_validation import (
    ValidationHarness,
    ValidationResult,
    run_all_validations,
)

__all__ = [
    # C1
    "AELState", "AELEffect", "AELLedger", "AELTransition",
    "AELReplayVerifier", "ael_state_transition", "verify_replay_correctness",
    # C2
    "PolicyDomain", "BudgetEnforcer", "PermissionEnforcer",
    "ResilienceEnforcer", "PolicyEngine", "PolicyViolation",
    # C3
    "ValidationHarness", "ValidationResult", "run_all_validations",
]
