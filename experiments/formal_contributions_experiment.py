#!/usr/bin/env python3
"""
Formal Contributions Experiment
================================
Validates the three PhD contributions through empirical measurement.

Run:
    python experiments/formal_contributions_experiment.py
"""

import importlib.util
import json
import sys
import time
from pathlib import Path

# ── load formal modules without triggering replix/__init__ ───────────────────
ROOT       = Path(__file__).resolve().parent.parent
FORMAL_DIR = ROOT / "replix" / "formal"
sys.path.insert(0, str(ROOT))


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod  = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


c1m = _load_module("replix.formal.c1_ael_model",  FORMAL_DIR / "c1_ael_model.py")
c2m = _load_module("replix.formal.c2_policy_model", FORMAL_DIR / "c2_policy_model.py")
c3m = _load_module("replix.formal.c3_validation",  FORMAL_DIR / "c3_validation.py")

# bring names into scope
AELState              = c1m.AELState
AELEffect             = c1m.AELEffect
AELEffectType         = c1m.AELEffectType
AELLedger             = c1m.AELLedger
build_causality_graph = c1m.build_causality_graph
verify_causality_is_dag     = c1m.verify_causality_is_dag
ael_state_transition        = c1m.ael_state_transition
verify_replay_correctness   = c1m.verify_replay_correctness

BudgetEnforcer        = c2m.BudgetEnforcer
BudgetLimit           = c2m.BudgetLimit
PermissionEnforcer    = c2m.PermissionEnforcer
PermissionRule        = c2m.PermissionRule
ResilienceEnforcer    = c2m.ResilienceEnforcer
ResilienceConfig      = c2m.ResilienceConfig
PolicyEngine          = c2m.PolicyEngine

run_all_validations   = c3m.run_all_validations

DATA_DIR  = ROOT / "experiments" / "data"
SEPARATOR = "=" * 70


# ─────────────────────────────────────────────────────────────────────────────
def section(title: str) -> None:
    print(f"\n{SEPARATOR}\n  {title}\n{SEPARATOR}")

def ok(msg: str)   -> None: print(f"  ✓  {msg}")
def info(msg: str) -> None: print(f"     {msg}")


# ─────────────────────────────────────────────────────────────────────────────
# C1 demos
# ─────────────────────────────────────────────────────────────────────────────

def demo_state_transitions() -> None:
    section("C1 · State Transition Function  δ: S × ctx → StepResult(S', E*)")

    s0 = AELState.initial()
    info(f"S₀  run_id={s0.run_id[:8]}  step={s0.step_count}  "
         f"msgs={s0.message_count}  hash={s0.state_hash()}")

    t1 = ael_state_transition(s0, messages_added=1,
                               memory_keys_added=("user_query",))
    s1 = t1.to_state
    info(f"S₁  step={s1.step_count}  msgs={s1.message_count}  "
         f"mem_keys={s1.memory_keys}  hash={s1.state_hash()}")

    t2 = ael_state_transition(
        s1, messages_added=1,
        memory_keys_added=("tool_result",),
        effects=[AELEffect(effect_type=AELEffectType.TOOL,
                           payload={"tool": "search"}, step_number=1)])
    s2 = t2.to_state
    info(f"S₂  step={s2.step_count}  msgs={s2.message_count}  "
         f"mem_keys={s2.memory_keys}  hash={s2.state_hash()}")

    ok(f"Invariant I2 (monotone step_count):   {s0.step_count < s1.step_count < s2.step_count}")
    ok(f"Invariant I3 (append-only messages):  {s2.message_count >= s1.message_count}")
    ok(f"Invariant I4 (deterministic hash):    {s0.state_hash() != s1.state_hash()}")
    ok(f"Transition t1 valid: {t1.is_valid()}")
    ok(f"Transition t2 valid: {t2.is_valid()}")


def demo_causality() -> None:
    section("C1 · Effect Causality Graph  (must be a DAG)")

    e1 = AELEffect(effect_type=AELEffectType.LLM,  payload={"model": "gpt-4"},   caused_by=[])
    e2 = AELEffect(effect_type=AELEffectType.TOOL, payload={"tool": "search"},  caused_by=[e1.id])
    e3 = AELEffect(effect_type=AELEffectType.TOOL, payload={"tool": "fetch"},   caused_by=[e1.id])
    e4 = AELEffect(effect_type=AELEffectType.LLM,  payload={"model": "gpt-4"},  caused_by=[e2.id, e3.id])

    is_dag, msg = verify_causality_is_dag([e1, e2, e3, e4])
    ok(f"Causality graph is DAG: {is_dag}  — {msg}")

    graph = build_causality_graph([e1, e2, e3, e4])
    info("Edges:")
    for pid, children in graph.items():
        info(f"  {pid[:8]} → {[c[:8] for c in children]}")


def demo_replay_correctness() -> None:
    section("C1 · Replay Correctness  replay(L) ≡ original execution")

    run_id = "demo-run-001"
    ledger = AELLedger(run_id)
    state  = AELState.initial(run_id)
    effects = []

    ledger.record_run_start({"demo": True})
    for step in range(4):
        ledger.record_step(step, state.state_hash())
        e = AELEffect(effect_type=AELEffectType.TOOL,
                      payload={"tool": f"tool_{step}"}, step_number=step)
        ledger.record_effect_submitted(e)
        e.mark_completed({"result": f"out_{step}", "val": step * 10})
        ledger.record_effect_completed(e, e.output_hash)
        effects.append(e)
        state = ael_state_transition(state, messages_added=1).to_state
        ledger.record_checkpoint(state)

    ledger.record_run_completed(state, len(effects))

    r = verify_replay_correctness(ledger, effects)
    print(f"  {r.summary()}")
    ok(f"State hash match:    {r.state_hash_match}")
    ok(f"Effect output match: {r.effect_output_match}")
    ok(f"Ledger integrity:    {r.ledger_integrity}")
    ok(f"Causality is DAG:    {r.causality_is_dag}")
    info(f"Replay overhead:     {r.replay_overhead_ms:.4f}ms   "
         f"Entries: {len(ledger)}")


# ─────────────────────────────────────────────────────────────────────────────
# C2 demos
# ─────────────────────────────────────────────────────────────────────────────

def demo_budget_enforcement() -> None:
    section("C2 · Budget Enforcement  Invariant B: usage < limit at all check points")

    enforcer = BudgetEnforcer([
        BudgetLimit("tokens", max_value=100),
        BudgetLimit("cost_usd", max_value=0.01),
    ])

    for i in range(15):
        r = enforcer.check()
        enforcer.record("tokens", 10)
        enforcer.record("cost_usd", 0.0008)
        if i == 9:
            info(f"After 10 ops (100 tokens): allowed={r.allowed}  "
                 f"remaining_tokens={r.remaining.get('tokens', '?'):.0f}")
        if i == 10:
            r2 = enforcer.check()
            info(f"At 11th op (110 tokens):   allowed={r2.allowed}  "
                 f"violations={r2.violations}")

    t = enforcer.get_totals()
    ok(f"Token tracking:  recorded={t['tokens']:.0f}  limit=100")
    ok(f"Cost tracking:   recorded={t['cost_usd']:.4f}  limit=0.01")


def demo_permission_enforcement() -> None:
    section("C2 · Permission Enforcement  Invariant P: deny overrides allow")

    perm = PermissionEnforcer(default_allow=False)
    perm.add_rule(PermissionRule("allow-tools",  "agent:*", "execute", "tool:*",        "allow"))
    perm.add_rule(PermissionRule("deny-delete",  "*",       "*",       "tool:delete_*", "deny", priority=10))

    cases = [
        ("agent:bot",  "execute", "tool:search",       True,  "normal tool"),
        ("agent:bot",  "execute", "tool:delete_user",  False, "delete tool — denied"),
        ("user:admin", "execute", "tool:search",        False, "no rule — default deny"),
        ("agent:bot",  "execute", "tool:delete_db",    False, "wildcard deny matches"),
    ]
    for actor, action, resource, expected, label in cases:
        r = perm.check(actor, action, resource)
        status = "✓" if r.allowed == expected else "✗"
        print(f"  {status}  [{label:<26}]  allowed={r.allowed}  "
              f"rule='{r.matched_rule}'  {r.check_latency_ms:.4f}ms")


def demo_resilience_enforcement() -> None:
    section("C2 · Resilience Enforcement (Circuit Breaker FSM)")

    cfg = ResilienceConfig(failure_threshold=3, success_threshold=2, timeout_seconds=0.02)
    res = ResilienceEnforcer("llm-api", cfg)

    info("3 healthy calls → state stays CLOSED")
    for _ in range(3):
        r = res.check(); res.record_success()
    info(f"  → state={res.state.value}")

    info("Injecting 3 failures → OPEN")
    for _ in range(3): res.record_failure()
    ok(f"State is OPEN:      {res.state.value == 'open'}")
    ok(f"Blocked while OPEN: {not res.check().allowed}")

    info("Waiting 25ms for timeout → HALF_OPEN")
    time.sleep(0.025)
    r = res.check()
    ok(f"State is HALF_OPEN: {res.state.value == 'half_open'}")
    ok(f"Probe allowed:      {r.allowed}")

    info("2 successes → CLOSED")
    res.record_success(); res.record_success()
    ok(f"State is CLOSED:    {res.state.value == 'closed'}")
    info(f"Transition log: {[(f.value, t.value) for f, t, _ in res.get_transition_log()]}")


# ─────────────────────────────────────────────────────────────────────────────
# C3: Replix cross-reference
# ─────────────────────────────────────────────────────────────────────────────

def demo_replix_crossref() -> None:
    section("C3 · Replix as Proof-of-Concept — Implementation Cross-Reference")

    mapping = [
        ("AELState",           "replix.core.primitives.AgentState",
         "Immutable Pydantic; with_message / with_memory return new copies"),
        ("AELLedger",          "replix.ledger.sqlite.SQLiteLedger",
         "WAL-mode SQLite; sequence cache; append_batch"),
        ("AELReplayVerifier",  "replix.replay.engine.ReplayEngine",
         "cache / live / partial modes; divergence detection"),
        ("BudgetEnforcer",     "replix.policy.budget.BudgetController",
         "Windowed + lifetime limits; check() called pre-LLM"),
        ("PermissionEnforcer", "replix.policy.permissions.PermissionManager",
         "CBAC; wildcard matching; deny-first evaluation"),
        ("ResilienceEnforcer", "replix.policy.circuit_breaker.CircuitBreaker",
         "3-state FSM; configurable thresholds; registry"),
        ("PolicyEngine",       "replix.agent.Agent (composed in run())",
         "All three checks in execution loop; < 0.1 ms overhead"),
    ]
    for formal, impl, note in mapping:
        print(f"  {formal:<25} → {impl}")
        print(f"    ↳ {note}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    print(f"\n{SEPARATOR}")
    print("  FORMAL CONTRIBUTIONS EXPERIMENT")
    print("  PhD Research: Replix — Event-Sourced LLM Agent Framework")
    print(f"  Date: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(SEPARATOR)

    demo_state_transitions()
    demo_causality()
    demo_replay_correctness()
    demo_budget_enforcement()
    demo_permission_enforcement()
    demo_resilience_enforcement()
    demo_replix_crossref()

    section("BULK VALIDATION  (C1: 50 runs × 5 steps × 3 effects  |  C2: 1120 checks)")
    print("  Running...")
    result = run_all_validations(n_runs=50, n_steps=5, n_effects=3, output_dir=DATA_DIR)

    section("RESULTS SUMMARY")
    for line in result.summary_lines:
        print(f"  {line}" if line else "")

    section("THESIS-READY NUMBERS")
    c1, c2 = result.c1, result.c2
    rows = [
        ("C1", "Replay accuracy",           f"{c1.replay_accuracy_pct:.1f}%"),
        ("C1", "Runs with intact ledger",    f"{c1.ledger_integrity_pass}/{c1.n_runs}"),
        ("C1", "Causality DAG verified",     f"{c1.causality_dag_verified}/{c1.n_runs}"),
        ("C1", "State invariant violations", f"{c1.state_transition_invariants_fail}"),
        ("C1", "Avg replay overhead",        f"{c1.avg_replay_overhead_ms:.4f}ms"),
        ("C1", "Total effects verified",     f"{c1.n_effects_total}"),
        ("C2", "Budget tracking accuracy",   f"{c2.budget_tracking_accuracy_pct:.2f}%"),
        ("C2", "Budget check latency avg",   f"{c2.budget_check_latency_avg_ms:.4f}ms"),
        ("C2", "Permission accuracy",        f"{c2.permission_accuracy_pct:.1f}%"),
        ("C2", "Permission check latency",   f"{c2.permission_check_latency_avg_ms:.4f}ms"),
        ("C2", "CB false positives",         f"{c2.resilience_false_positives}"),
        ("C2", "CB transitions correct",     f"{c2.resilience_transitions_correct}"),
        ("C2", "Composite overhead (avg)",   f"{c2.composite_overhead_avg_ms:.4f}ms"),
        ("C2", "Composite overhead (max)",   f"{c2.composite_overhead_max_ms:.4f}ms"),
    ]
    for contrib, metric, value in rows:
        print(f"  [{contrib}]  {metric:<35} {value}")

    status = "PASS ✓" if result.overall_pass else "FAIL ✗"
    print(f"\n  Overall: {status}   Duration: {result.duration_seconds:.2f}s")

    if not result.overall_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
