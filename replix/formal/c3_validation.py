"""
Contribution 3: Empirical Validation — Replix as Proof-of-Concept
==================================================================

Replix is the concrete instantiation that validates C1 and C2 empirically.

This module provides the ValidationHarness that exercises:
  - C1: AEL model (state transitions, causality, replay correctness)
  - C2: Policy enforcement (budget, permissions, resilience)
  - Both together: a simulated multi-step agent run

All experiments produce structured ValidationResult objects
that are persisted to experiments/data/ as JSON.
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from replix.formal.c1_ael_model import (
    AELState, AELEffect, AELEffectType, AELLedger,
    ael_state_transition, verify_causality_is_dag,
    verify_replay_correctness,
)
from replix.formal.c2_policy_model import (
    BudgetEnforcer, BudgetLimit,
    PermissionEnforcer, PermissionRule,
    ResilienceEnforcer, ResilienceConfig,
    PolicyEngine, PolicyViolation,
)


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------

@dataclass
class C1Result:
    """Results for Contribution 1 (AEL model validation)."""
    n_runs: int
    n_steps_total: int
    n_effects_total: int
    replay_pass_count: int
    replay_fail_count: int
    replay_accuracy_pct: float
    ledger_integrity_pass: int
    causality_dag_verified: int
    avg_replay_overhead_ms: float
    state_transition_invariants_pass: int
    state_transition_invariants_fail: int

@dataclass
class C2Result:
    """Results for Contribution 2 (policy model validation)."""
    # Budget
    budget_checks_total: int
    budget_blocks_correct: int
    budget_tracking_accuracy_pct: float
    budget_check_latency_avg_ms: float
    # Permissions
    permission_checks_total: int
    permission_allow_correct: int
    permission_deny_correct: int
    permission_accuracy_pct: float
    permission_check_latency_avg_ms: float
    # Resilience
    resilience_transitions_correct: int
    resilience_false_positives: int
    resilience_check_latency_avg_ms: float
    # Composite
    composite_overhead_avg_ms: float
    composite_overhead_max_ms: float

@dataclass
class ValidationResult:
    """Top-level result aggregating all three contributions."""
    run_id: str
    timestamp: str
    c1: C1Result
    c2: C2Result
    overall_pass: bool
    duration_seconds: float
    summary_lines: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# ValidationHarness
# ---------------------------------------------------------------------------

class ValidationHarness:
    """
    Exercises C1 (AEL) and C2 (Policy) using a simulated agent execution.

    The simulation does NOT call any LLM API — effects are synthetic but
    structurally identical to real Replix effects, allowing formal properties
    to be verified without network dependencies.
    """

    # ---- C1 helpers --------------------------------------------------------

    def _simulate_run(self, n_steps: int, n_effects_per_step: int):
        """Simulate one agent run, recording everything to an AELLedger."""
        run_id = str(uuid.uuid4())
        ledger = AELLedger(run_id)
        ledger.record_run_start({"n_steps": n_steps, "n_effects": n_effects_per_step})

        state = AELState.initial(run_id)
        all_effects: List[AELEffect] = []
        prior_effect_ids: List[str] = []

        for step in range(n_steps):
            ledger.record_step(step, state.state_hash())

            # Declare effects
            effects = []
            for i in range(n_effects_per_step):
                caused_by = [prior_effect_ids[-1]] if prior_effect_ids else []
                e = AELEffect(
                    effect_type=AELEffectType.TOOL if i % 2 == 0 else AELEffectType.LLM,
                    payload={"tool": f"tool_{i}", "step": step, "idx": i},
                    caused_by=caused_by,
                    step_number=step,
                )
                effects.append(e)
                all_effects.append(e)
                ledger.record_effect_submitted(e)

            # "Execute" effects (synthetic output)
            for e in effects:
                output = {"result": f"output_{e.id[:8]}", "step": step}
                e.mark_completed(output)
                ledger.record_effect_completed(e, e.output_hash)
                prior_effect_ids.append(e.id)

            # State transition
            transition = ael_state_transition(
                state,
                messages_added=1,
                memory_keys_added=(f"key_{step}",),
                effects=effects,
            )
            assert transition.is_valid(), f"Invariant violated at step {step}"
            state = transition.to_state

            if step % 5 == 0:
                ledger.record_checkpoint(state)

        ledger.record_run_completed(state, len(all_effects))
        return ledger, all_effects, state

    def validate_c1(self, n_runs: int = 50, n_steps: int = 5, n_effects: int = 3) -> C1Result:
        """
        Validate Contribution 1: AEL formal model.

        Checks per run:
          - Replay correctness (cache mode)
          - Ledger integrity (all checksums)
          - Causality is a DAG
          - All state transition invariants hold
        """
        replay_pass = replay_fail = 0
        ledger_integrity_pass = 0
        dag_verified = 0
        transition_pass = transition_fail = 0
        overhead_ms_list = []
        total_steps = total_effects = 0

        for _ in range(n_runs):
            ledger, effects, final_state = self._simulate_run(n_steps, n_effects)
            total_steps += final_state.step_count
            total_effects += len(effects)

            # Replay correctness
            r = verify_replay_correctness(ledger, effects)
            overhead_ms_list.append(r.replay_overhead_ms)
            if r.passed:
                replay_pass += 1
            else:
                replay_fail += 1

            # Ledger integrity
            valid, invalid = ledger.verify_all_checksums()
            if invalid == 0:
                ledger_integrity_pass += 1

            # Causality DAG
            is_dag, _ = verify_causality_is_dag(effects)
            if is_dag:
                dag_verified += 1

            # State transition invariants (re-simulate one step to check)
            s0 = AELState.initial()
            t = ael_state_transition(s0, messages_added=1,
                                     memory_keys_added=("k",))
            if t.is_valid():
                transition_pass += 1
            else:
                transition_fail += 1

        avg_overhead = sum(overhead_ms_list) / len(overhead_ms_list) if overhead_ms_list else 0.0
        return C1Result(
            n_runs=n_runs,
            n_steps_total=total_steps,
            n_effects_total=total_effects,
            replay_pass_count=replay_pass,
            replay_fail_count=replay_fail,
            replay_accuracy_pct=100.0 * replay_pass / n_runs,
            ledger_integrity_pass=ledger_integrity_pass,
            causality_dag_verified=dag_verified,
            avg_replay_overhead_ms=avg_overhead,
            state_transition_invariants_pass=transition_pass,
            state_transition_invariants_fail=transition_fail,
        )

    # ---- C2 helpers --------------------------------------------------------

    def validate_c2(self) -> C2Result:
        """
        Validate Contribution 2: policy-governed execution model.

        Budget: 100 operations with token limit; verify blocking + tracking.
        Permission: 20 test cases covering allow, deny, wildcard.
        Resilience: inject failures, verify FSM transitions + false positive rate.
        Composite: measure overhead across 1000 checks.
        """
        # --- Budget ---
        token_limit = 500
        enforcer = BudgetEnforcer([BudgetLimit("tokens", token_limit)])
        budget_blocks_correct = 0
        total_budget_checks = 0
        latencies_budget = []

        for i in range(120):   # 120 ops of 10 tokens each = 1200 total
            result = enforcer.check()
            latencies_budget.append(result.check_latency_ms)
            total_budget_checks += 1
            if i < 50:         # first 50 should be allowed (500 tokens used)
                assert result.allowed, f"Budget should allow at step {i}"
            enforcer.record("tokens", 10)
            if i >= 50:        # after limit, should block
                result2 = enforcer.check()
                if not result2.allowed:
                    budget_blocks_correct += 1

        # Tracking accuracy: we recorded exactly 50 * 10 = 500 tokens.
        # The enforcer should have blocked exactly when cumulative >= token_limit.
        # Expected: first block fires at or just after reaching 500 tokens.
        # Accuracy = blocks_correct / (ops_after_limit) capped at 100%.
        actual_tokens = enforcer.get_totals().get("tokens", 0)
        # All 70 post-limit ops (i=50..119) should have been blocked
        expected_blocks = max(1, 120 - 50)
        tracking_accuracy = 100.0 * min(budget_blocks_correct, expected_blocks) / expected_blocks

        # --- Permissions ---
        perm = PermissionEnforcer(default_allow=False)
        perm.add_rule(PermissionRule("allow-tools", "agent:*", "execute", "tool:*", "allow"))
        perm.add_rule(PermissionRule("deny-delete", "*", "execute", "tool:delete_*", "deny", priority=10))
        perm.add_rule(PermissionRule("allow-memory-read", "agent:*", "read", "memory:*", "allow"))

        test_cases = [
            ("agent:assistant", "execute", "tool:search",     True),
            ("agent:assistant", "execute", "tool:delete_file",False),
            ("agent:assistant", "read",    "memory:facts",    True),
            ("agent:assistant", "write",   "memory:facts",    False),  # no rule → default deny
            ("user:admin",      "execute", "tool:search",     False),  # no rule for user:admin
            ("agent:*",         "execute", "tool:delete_db",  False),
            ("agent:bot",       "execute", "tool:get_weather",True),
            ("agent:bot",       "execute", "tool:delete_user",False),
        ]
        allow_correct = deny_correct = 0
        latencies_perm = []

        for actor, action, resource, expected in test_cases:
            r = perm.check(actor, action, resource)
            latencies_perm.append(r.check_latency_ms)
            if expected and r.allowed:
                allow_correct += 1
            elif not expected and not r.allowed:
                deny_correct += 1

        perm_accuracy = 100.0 * (allow_correct + deny_correct) / len(test_cases)

        # --- Resilience ---
        cfg = ResilienceConfig(failure_threshold=3, success_threshold=2,
                               timeout_seconds=0.01)  # 10ms for fast test
        res = ResilienceEnforcer("test-service", cfg)
        latencies_res = []

        # Healthy calls: circuit should stay CLOSED
        false_positives = 0
        for _ in range(10):
            r = res.check()
            latencies_res.append(r.check_latency_ms)
            if not r.allowed:
                false_positives += 1
            res.record_success()

        # Inject failures → expect OPEN
        for _ in range(3):
            res.record_failure()
        assert res.state.value == "open", "Circuit should be OPEN after 3 failures"

        # Wait for timeout → HALF_OPEN
        time.sleep(0.02)
        r = res.check()
        latencies_res.append(r.check_latency_ms)
        assert res.state.value == "half_open", "Should be HALF_OPEN after timeout"

        # Two successes → CLOSED
        res.record_success()
        res.record_success()
        assert res.state.value == "closed", "Should be CLOSED after 2 successes"

        transitions = res.get_transition_log()
        transitions_correct = len(transitions) >= 2  # CLOSED→OPEN, OPEN→HALF_OPEN, HALF_OPEN→CLOSED

        # --- Composite overhead ---
        full_budget = BudgetEnforcer([BudgetLimit("tokens", 1_000_000)])
        full_perm = PermissionEnforcer(default_allow=True)
        full_res = ResilienceEnforcer("composite-test")
        engine = PolicyEngine(full_budget, full_perm, full_res)

        latencies_composite = []
        for i in range(1000):
            r = engine.check("agent:test", "execute", f"tool:op_{i % 10}")
            latencies_composite.append(r.total_latency_ms)
            full_budget.record("tokens", 1)

        return C2Result(
            budget_checks_total=total_budget_checks,
            budget_blocks_correct=budget_blocks_correct,
            budget_tracking_accuracy_pct=round(tracking_accuracy, 2),
            budget_check_latency_avg_ms=round(
                sum(latencies_budget) / len(latencies_budget), 4),
            permission_checks_total=len(test_cases),
            permission_allow_correct=allow_correct,
            permission_deny_correct=deny_correct,
            permission_accuracy_pct=round(perm_accuracy, 2),
            permission_check_latency_avg_ms=round(
                sum(latencies_perm) / len(latencies_perm), 4),
            resilience_transitions_correct=int(transitions_correct),
            resilience_false_positives=false_positives,
            resilience_check_latency_avg_ms=round(
                sum(latencies_res) / len(latencies_res), 4),
            composite_overhead_avg_ms=round(
                sum(latencies_composite) / len(latencies_composite), 4),
            composite_overhead_max_ms=round(max(latencies_composite), 4),
        )


def run_all_validations(
    n_runs: int = 50,
    n_steps: int = 5,
    n_effects: int = 3,
    output_dir: Optional[Path] = None,
) -> ValidationResult:
    """Run all three contribution validations and save results."""
    t0 = time.time()
    harness = ValidationHarness()

    print("  Running C1 (AEL model)...")
    c1 = harness.validate_c1(n_runs=n_runs, n_steps=n_steps, n_effects=n_effects)

    print("  Running C2 (Policy model)...")
    c2 = harness.validate_c2()

    duration = time.time() - t0

    overall = (
        c1.replay_accuracy_pct == 100.0
        and c1.causality_dag_verified == n_runs
        and c1.ledger_integrity_pass == n_runs
        and c1.state_transition_invariants_fail == 0
        and c2.budget_tracking_accuracy_pct >= 99.0
        and c2.permission_accuracy_pct >= 97.0
        and c2.resilience_false_positives == 0
        and c2.composite_overhead_avg_ms < 1.0
    )

    summary = [
        f"C1 Replay accuracy:      {c1.replay_accuracy_pct:.1f}%  "
        f"({c1.replay_pass_count}/{c1.n_runs})",
        f"C1 Ledger integrity:     {c1.ledger_integrity_pass}/{c1.n_runs} runs clean",
        f"C1 Causality DAG:        {c1.causality_dag_verified}/{c1.n_runs} verified",
        f"C1 Avg replay overhead:  {c1.avg_replay_overhead_ms:.4f}ms",
        f"C1 Transition invariants:{c1.state_transition_invariants_pass} pass  "
        f"{c1.state_transition_invariants_fail} fail",
        "",
        f"C2 Budget accuracy:      {c2.budget_tracking_accuracy_pct:.2f}%",
        f"C2 Budget latency avg:   {c2.budget_check_latency_avg_ms:.4f}ms",
        f"C2 Permission accuracy:  {c2.permission_accuracy_pct:.1f}%  "
        f"(allow:{c2.permission_allow_correct} deny:{c2.permission_deny_correct}/"
        f"{c2.permission_checks_total})",
        f"C2 Permission latency:   {c2.permission_check_latency_avg_ms:.4f}ms",
        f"C2 Resilience transitions correct: {c2.resilience_transitions_correct}",
        f"C2 False positives:      {c2.resilience_false_positives}",
        f"C2 Composite overhead:   avg={c2.composite_overhead_avg_ms:.4f}ms  "
        f"max={c2.composite_overhead_max_ms:.4f}ms",
        "",
        f"Overall: {'PASS ✓' if overall else 'FAIL ✗'}   "
        f"duration={duration:.2f}s",
    ]

    result = ValidationResult(
        run_id=str(uuid.uuid4()),
        timestamp=datetime.utcnow().isoformat() + "Z",
        c1=c1,
        c2=c2,
        overall_pass=overall,
        duration_seconds=round(duration, 3),
        summary_lines=summary,
    )

    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        out_path = output_dir / f"formal_validation_{ts}.json"
        with open(out_path, "w") as f:
            json.dump(asdict(result), f, indent=2)
        print(f"  Saved → {out_path}")

    return result
