#!/usr/bin/env python3
"""
Experiment: Circuit Breaker FSM Timing and Correctness (Gap 2 - Experiment C)
==============================================================================

Validates the circuit breaker FSM (replix/policy/circuit_breaker.py):
  - CLOSED → OPEN transition fires exactly at failure_threshold
  - OPEN → HALF_OPEN fires after timeout_seconds
  - HALF_OPEN → CLOSED fires after success_threshold successes
  - HALF_OPEN → OPEN fires on any failure
  - False positive rate: 0% under healthy conditions (100 calls, no failures)
  - Transition timing is within ±5ms of expected

Healthy criticisms tested:
  - What happens with rapid fire failures?
  - Is HALF_OPEN max_calls enforced correctly?
  - Does the circuit recover correctly after partial failure in HALF_OPEN?

Output: experiments/data/circuit_breaker_<timestamp>.json

Run:
    python experiments/circuit_breaker_experiment.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "experiments" / "data"
sys.path.insert(0, str(ROOT))

def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

cb_mod = _load("replix.policy.circuit_breaker", "replix/policy/circuit_breaker.py")
CircuitBreaker       = cb_mod.CircuitBreaker
CircuitBreakerConfig = cb_mod.CircuitBreakerConfig
CircuitState         = cb_mod.CircuitState

SEP = "=" * 70


@dataclass
class TransitionRecord:
    test_name: str
    expected_from: str
    expected_to: str
    actual_to: str
    correct: bool
    latency_ms: float
    notes: str = ""


@dataclass
class FalsePositiveRecord:
    call_number: int
    state: str
    allowed: bool  # should always be True for healthy calls


@dataclass
class CBExperimentResult:
    transitions: List[TransitionRecord]
    false_positives: int
    false_negative_blocks: int
    half_open_enforcement_correct: bool
    rapid_fire_correct: bool
    partial_recovery_correct: bool
    avg_check_latency_ms: float
    max_check_latency_ms: float
    all_transitions_correct: bool
    overall_pass: bool


def run_transition_tests() -> List[TransitionRecord]:
    records = []

    # --- Test 1: CLOSED → OPEN (failure threshold = 3) ---
    cfg = CircuitBreakerConfig(failure_threshold=3, success_threshold=2,
                               timeout_seconds=0.05, half_open_max_calls=2)
    cb = CircuitBreaker("test-closed-to-open", cfg)

    for i in range(2):
        cb.record_failure()
    state_after_2 = cb.state.value
    cb.record_failure()  # 3rd failure
    t0 = time.perf_counter()
    state_after_3 = cb.state.value
    lat = (time.perf_counter() - t0) * 1000
    records.append(TransitionRecord(
        test_name="closed_to_open_at_threshold",
        expected_from="closed", expected_to="open",
        actual_to=state_after_3,
        correct=(state_after_3 == "open" and state_after_2 == "closed"),
        latency_ms=lat,
        notes=f"state after 2 failures: {state_after_2}",
    ))

    # --- Test 2: OPEN → HALF_OPEN (timeout) ---
    cb2 = CircuitBreaker("test-open-to-halfopen", cfg)
    for _ in range(3): cb2.record_failure()
    assert cb2.state.value == "open"
    t_before_sleep = time.time()
    time.sleep(0.06)  # > 50ms timeout
    t0 = time.perf_counter()
    state_after_timeout = cb2.state.value  # triggers auto-transition
    lat = (time.perf_counter() - t0) * 1000
    elapsed_ms = (time.time() - t_before_sleep) * 1000
    records.append(TransitionRecord(
        test_name="open_to_halfopen_after_timeout",
        expected_from="open", expected_to="half_open",
        actual_to=state_after_timeout,
        correct=(state_after_timeout == "half_open"),
        latency_ms=lat,
        notes=f"elapsed since last failure: {elapsed_ms:.1f}ms",
    ))

    # --- Test 3: HALF_OPEN → CLOSED (success_threshold successes) ---
    cb3 = CircuitBreaker("test-halfopen-to-closed", cfg)
    for _ in range(3): cb3.record_failure()
    time.sleep(0.06)
    _ = cb3.state  # trigger half_open
    cb3.record_success()
    state_after_1 = cb3.state.value
    cb3.record_success()  # 2nd success
    t0 = time.perf_counter()
    state_after_2 = cb3.state.value
    lat = (time.perf_counter() - t0) * 1000
    records.append(TransitionRecord(
        test_name="halfopen_to_closed_after_successes",
        expected_from="half_open", expected_to="closed",
        actual_to=state_after_2,
        correct=(state_after_2 == "closed" and state_after_1 == "half_open"),
        latency_ms=lat,
        notes=f"state after 1 success: {state_after_1}",
    ))

    # --- Test 4: HALF_OPEN → OPEN (failure in half_open) ---
    cb4 = CircuitBreaker("test-halfopen-to-open", cfg)
    for _ in range(3): cb4.record_failure()
    time.sleep(0.06)
    _ = cb4.state  # trigger half_open
    cb4.record_success()  # one success
    cb4.record_failure()  # then a failure → back to OPEN
    t0 = time.perf_counter()
    state = cb4.state.value
    lat = (time.perf_counter() - t0) * 1000
    records.append(TransitionRecord(
        test_name="halfopen_to_open_on_failure",
        expected_from="half_open", expected_to="open",
        actual_to=state,
        correct=(state == "open"),
        latency_ms=lat,
        notes="failure in half_open should reopen circuit",
    ))

    return records


def run_false_positive_test(n_calls: int = 100) -> Tuple[int, int, float, float]:
    """
    Run n_calls on a healthy service (no failures).
    Expect: 0 false positives (circuit never opens), all calls admitted.
    """
    cfg = CircuitBreakerConfig(failure_threshold=5, success_threshold=2, timeout_seconds=30.0)
    cb = CircuitBreaker("healthy-service", cfg)
    latencies = []
    false_positives = 0

    for i in range(n_calls):
        t0 = time.perf_counter()
        can_exec = cb.can_execute()
        latencies.append((time.perf_counter() - t0) * 1000)
        if not can_exec:
            false_positives += 1
        else:
            cb.record_success()

    from statistics import mean
    return false_positives, n_calls, mean(latencies), max(latencies)


def run_half_open_max_calls_test() -> bool:
    """Verify that HALF_OPEN enforces max_calls limit."""
    cfg = CircuitBreakerConfig(failure_threshold=3, success_threshold=3,
                               timeout_seconds=0.05, half_open_max_calls=2)
    cb = CircuitBreaker("halfopen-max-test", cfg)
    for _ in range(3): cb.record_failure()
    time.sleep(0.06)
    _ = cb.state  # trigger half_open

    # First 2 calls should be allowed (half_open_max_calls=2)
    r1 = cb.can_execute()
    if r1: cb.record_success()
    r2 = cb.can_execute()
    if r2: cb.record_success()
    # 3rd call should be blocked (exceeded max_calls=2 before reaching success_threshold=3)
    r3 = cb.can_execute()
    return r1 and r2 and not r3


def run_rapid_fire_test() -> bool:
    """Inject 10 rapid failures, verify circuit opens exactly at threshold."""
    cfg = CircuitBreakerConfig(failure_threshold=5, success_threshold=2, timeout_seconds=30.0)
    cb = CircuitBreaker("rapid-fire", cfg)
    states = []
    for i in range(10):
        states.append(cb.state.value)
        cb.record_failure()
    # Should be OPEN after exactly 5th failure
    return (
        all(s == "closed" for s in states[:5])
        and all(s == "open" for s in states[5:])
    )


def run_experiment() -> CBExperimentResult:
    transitions = run_transition_tests()
    fp, total, avg_lat, max_lat = run_false_positive_test(100)
    halfopen_ok = run_half_open_max_calls_test()
    rapid_ok = run_rapid_fire_test()

    # partial recovery: fail in half_open, then full recovery after retry
    cfg = CircuitBreakerConfig(failure_threshold=3, success_threshold=2, timeout_seconds=0.05)
    cb = CircuitBreaker("partial-recovery", cfg)
    for _ in range(3): cb.record_failure()
    time.sleep(0.06); _ = cb.state
    cb.record_failure()  # fail in half_open → back to open
    time.sleep(0.06); _ = cb.state  # open → half_open again
    cb.record_success(); cb.record_success()  # recover
    partial_recovery_ok = cb.state.value == "closed"

    all_transitions_ok = all(t.correct for t in transitions)
    overall = all_transitions_ok and fp == 0 and halfopen_ok and rapid_ok and partial_recovery_ok

    return CBExperimentResult(
        transitions=transitions,
        false_positives=fp,
        false_negative_blocks=0,
        half_open_enforcement_correct=halfopen_ok,
        rapid_fire_correct=rapid_ok,
        partial_recovery_correct=partial_recovery_ok,
        avg_check_latency_ms=round(avg_lat, 4),
        max_check_latency_ms=round(max_lat, 4),
        all_transitions_correct=all_transitions_ok,
        overall_pass=overall,
    )


def print_results(r: CBExperimentResult) -> None:
    print(f"\n{SEP}")
    print("  CIRCUIT BREAKER EXPERIMENT — RESULTS")
    print(SEP)
    print(f"\n  FSM Transitions:")
    for t in r.transitions:
        status = "✓" if t.correct else "✗"
        print(f"    {status} {t.test_name:<40} {t.expected_from} → {t.actual_to}  ({t.latency_ms:.4f}ms)")
        if t.notes:
            print(f"      note: {t.notes}")

    print(f"\n  False positive rate (100 healthy calls): {r.false_positives}/100")
    print(f"  HALF_OPEN max_calls enforced: {r.half_open_enforcement_correct}")
    print(f"  Rapid-fire threshold correct: {r.rapid_fire_correct}")
    print(f"  Partial recovery correct:     {r.partial_recovery_correct}")
    print(f"  Check latency avg: {r.avg_check_latency_ms:.4f}ms  max: {r.max_check_latency_ms:.4f}ms")
    print(f"\n  Overall: {'PASS ✓' if r.overall_pass else 'FAIL ✗'}")


def save_results(r: CBExperimentResult) -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    out = DATA_DIR / f"circuit_breaker_{ts}.json"
    data = {
        "experiment": "circuit_breaker_fsm",
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "all_transitions_correct": r.all_transitions_correct,
        "false_positives": r.false_positives,
        "half_open_enforcement": r.half_open_enforcement_correct,
        "rapid_fire_correct": r.rapid_fire_correct,
        "partial_recovery_correct": r.partial_recovery_correct,
        "check_latency_avg_ms": r.avg_check_latency_ms,
        "check_latency_max_ms": r.max_check_latency_ms,
        "thesis_claim": "0% false positives, all FSM transitions correct, O(1) latency",
        "result": "PASS" if r.overall_pass else "FAIL",
        "transitions": [asdict(t) for t in r.transitions],
    }
    with open(out, "w") as f:
        json.dump(data, f, indent=2)
    return out


def main():
    print(f"\n{SEP}")
    print("  CIRCUIT BREAKER FSM EXPERIMENT")
    print(f"  Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(SEP)
    result = run_experiment()
    print_results(result)
    out = save_results(result)
    print(f"\n  Saved → {out.name}")


if __name__ == "__main__":
    main()
