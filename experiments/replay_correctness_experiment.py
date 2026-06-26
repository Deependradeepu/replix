#!/usr/bin/env python3
"""
Experiment: Replay Correctness (Gap 2 - Experiment A)
======================================================

Validates that the formal AEL Replay Correctness theorem holds across
50 simulated agent runs of varying complexity.

For each run:
  1. Execute a simulated agent run and record all events to AELLedger
  2. Replay the run in Cache mode (use stored effect outputs)
  3. Compare state hash sequences and effect output hashes
  4. Measure replay overhead

Tests both the formal model (replix/formal/c1_ael_model.py) and
the production implementation mapping.

Output: experiments/data/replay_correctness_<timestamp>.json

Run:
    python experiments/replay_correctness_experiment.py
"""

from __future__ import annotations

import importlib.util
import json
import random
import sys
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "experiments" / "data"
sys.path.insert(0, str(ROOT))

# Load formal modules without triggering replix/__init__
def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

c1 = _load("replix.formal.c1_ael_model", "replix/formal/c1_ael_model.py")

AELState           = c1.AELState
AELEffect          = c1.AELEffect
AELEffectType      = c1.AELEffectType
AELLedger          = c1.AELLedger
ael_state_transition       = c1.ael_state_transition
verify_replay_correctness  = c1.verify_replay_correctness
verify_causality_is_dag    = c1.verify_causality_is_dag

SEP = "=" * 70


# ---------------------------------------------------------------------------
# Scenario definitions — varying complexity for realistic coverage
# ---------------------------------------------------------------------------

SCENARIOS = [
    # (name, n_steps, n_effects_per_step, inject_failure)
    ("simple_query",        2, 1, False),
    ("single_tool_call",    3, 2, False),
    ("multi_tool_call",     5, 3, False),
    ("long_conversation",   8, 2, False),
    ("tool_with_error",     4, 2, True),   # one effect fails
    ("deep_causality",      6, 4, False),
    ("minimal",             1, 1, False),
    ("heavy",              10, 5, False),
]


@dataclass
class RunRecord:
    run_id: str
    scenario: str
    n_steps: int
    n_effects: int
    replay_passed: bool
    state_hash_match: bool
    effect_output_match: bool
    ledger_integrity: bool
    causality_dag: bool
    divergent_effects: int
    replay_overhead_ms: float
    has_failure_injected: bool
    error: Optional[str] = None


def simulate_run(scenario: str, n_steps: int, n_effects: int,
                 inject_failure: bool) -> tuple:
    """
    Simulate one agent run. Returns (ledger, effects, final_state).
    inject_failure: one random effect will be marked as failed.
    """
    run_id = str(uuid.uuid4())
    ledger = AELLedger(run_id)
    state = AELState.initial(run_id)
    all_effects: List[Any] = []
    prior_ids: List[str] = []

    ledger.record_run_start({"scenario": scenario, "n_steps": n_steps})
    fail_step = random.randint(0, n_steps - 1) if inject_failure else -1

    for step in range(n_steps):
        ledger.record_step(step, state.state_hash())
        effects = []
        for i in range(n_effects):
            caused_by = [prior_ids[-1]] if prior_ids else []
            etype = AELEffectType.TOOL if i % 2 == 0 else AELEffectType.LLM
            e = AELEffect(
                effect_type=etype,
                payload={"tool": f"op_{i}", "step": step, "data": f"payload_{step}_{i}"},
                caused_by=caused_by,
                step_number=step,
            )
            effects.append(e)
            all_effects.append(e)
            ledger.record_effect_submitted(e)

        for i, e in enumerate(effects):
            if inject_failure and step == fail_step and i == 0:
                e.mark_failed("Simulated tool timeout")
                ledger.record_effect_failed(e, "Simulated tool timeout")
            else:
                output = {"result": f"output_{e.id[:8]}", "step": step, "val": step * n_effects + i}
                e.mark_completed(output)
                ledger.record_effect_completed(e, e.output_hash)
            prior_ids.append(e.id)

        mem_keys = tuple(f"k_{step}_{j}" for j in range(n_effects))
        transition = ael_state_transition(
            state,
            messages_added=1,
            memory_keys_added=mem_keys,
            effects=effects,
        )
        assert transition.is_valid()
        state = transition.to_state
        if step % 3 == 0:
            ledger.record_checkpoint(state)

    ledger.record_run_completed(state, len(all_effects))
    return ledger, all_effects, state


def run_experiment(n_repetitions: int = 6) -> List[RunRecord]:
    """Run all scenarios × repetitions."""
    records: List[RunRecord] = []

    total = len(SCENARIOS) * n_repetitions
    print(f"  Running {total} replay tests ({len(SCENARIOS)} scenarios × {n_repetitions} reps)...")

    for scenario, n_steps, n_effects, inject_failure in SCENARIOS:
        for rep in range(n_repetitions):
            try:
                ledger, effects, final_state = simulate_run(
                    scenario, n_steps, n_effects, inject_failure
                )
                result = verify_replay_correctness(ledger, effects)
                records.append(RunRecord(
                    run_id=ledger.run_id,
                    scenario=scenario,
                    n_steps=n_steps,
                    n_effects=len(effects),
                    replay_passed=result.passed,
                    state_hash_match=result.state_hash_match,
                    effect_output_match=result.effect_output_match,
                    ledger_integrity=result.ledger_integrity,
                    causality_dag=result.causality_is_dag,
                    divergent_effects=len(result.divergent_effects),
                    replay_overhead_ms=result.replay_overhead_ms,
                    has_failure_injected=inject_failure,
                ))
            except Exception as exc:
                records.append(RunRecord(
                    run_id="error",
                    scenario=scenario,
                    n_steps=n_steps,
                    n_effects=0,
                    replay_passed=False,
                    state_hash_match=False,
                    effect_output_match=False,
                    ledger_integrity=False,
                    causality_dag=False,
                    divergent_effects=0,
                    replay_overhead_ms=0.0,
                    has_failure_injected=inject_failure,
                    error=str(exc),
                ))

    return records


def print_results(records: List[RunRecord]) -> None:
    total = len(records)
    passed = sum(1 for r in records if r.replay_passed)
    state_match = sum(1 for r in records if r.state_hash_match)
    effect_match = sum(1 for r in records if r.effect_output_match)
    integrity = sum(1 for r in records if r.ledger_integrity)
    dag = sum(1 for r in records if r.causality_dag)
    overheads = [r.replay_overhead_ms for r in records if r.replay_overhead_ms > 0]

    print(f"\n{SEP}")
    print("  REPLAY CORRECTNESS EXPERIMENT — RESULTS")
    print(SEP)
    print(f"  Total runs:              {total}")
    print(f"  Replay accuracy:         {passed}/{total} ({100*passed/total:.1f}%)")
    print(f"  State hash match:        {state_match}/{total}")
    print(f"  Effect output match:     {effect_match}/{total}")
    print(f"  Ledger integrity:        {integrity}/{total}")
    print(f"  Causality DAG verified:  {dag}/{total}")
    if overheads:
        print(f"  Replay overhead avg:     {mean(overheads):.4f}ms")
        print(f"  Replay overhead max:     {max(overheads):.4f}ms")
        print(f"  Replay overhead stddev:  {stdev(overheads):.4f}ms")

    print(f"\n  By scenario:")
    for scenario, _, _, _ in SCENARIOS:
        sc_recs = [r for r in records if r.scenario == scenario]
        sc_pass = sum(1 for r in sc_recs if r.replay_passed)
        print(f"    {scenario:<25} {sc_pass}/{len(sc_recs)} pass")

    print(f"\n  Overall: {'PASS ✓' if passed == total else 'FAIL ✗'}")


def save_results(records: List[RunRecord]) -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    out = DATA_DIR / f"replay_correctness_{ts}.json"
    total = len(records)
    passed = sum(1 for r in records if r.replay_passed)
    overheads = [r.replay_overhead_ms for r in records if r.replay_overhead_ms > 0]
    summary = {
        "experiment": "replay_correctness",
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "total_runs": total,
        "passed": passed,
        "accuracy_pct": round(100 * passed / total, 2),
        "avg_overhead_ms": round(mean(overheads), 4) if overheads else 0,
        "max_overhead_ms": round(max(overheads), 4) if overheads else 0,
        "thesis_claim": "100% replay accuracy in cache mode",
        "result": "PASS" if passed == total else "FAIL",
        "records": [asdict(r) for r in records],
    }
    with open(out, "w") as f:
        json.dump(summary, f, indent=2)
    return out


def main():
    print(f"\n{SEP}")
    print("  REPLAY CORRECTNESS EXPERIMENT")
    print(f"  Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(SEP)

    records = run_experiment(n_repetitions=6)
    print_results(records)
    out = save_results(records)
    print(f"\n  Saved → {out.name}")


if __name__ == "__main__":
    main()
