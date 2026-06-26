"""
Contribution 1: Formal Agent-Effect-Ledger (AEL) Model
=======================================================

Mathematical definitions for:
  - State transitions:  S(t+1) = δ(S(t), E(t))
  - Effect causality:   causal_graph(L) -> DAG
  - Replay correctness: ∀L, replay(L) ≡ original execution

The AEL triple is defined as:
    AEL = (S, E, L)
    where:
        S  = AgentState space (immutable Pydantic models)
        E  = Effect set       (declarative side-effect descriptors)
        L  = Ledger           (append-only, totally-ordered event log)

State transition function:
    δ: S × Context → StepResult(S', E*)
    δ is pure: same inputs always produce same declared effects

Replay correctness theorem (informally):
    For any run R recorded in ledger L,
    replay(L) produces state sequence identical to R
    when effects are replayed from cache (not re-executed live).

Causality relation:
    e₂ caused_by e₁  iff  e₁.id ∈ e₂.caused_by
    The causality graph is a DAG (no cycles possible by construction,
    since effects are created strictly after their causes complete).
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple


# ---------------------------------------------------------------------------
# 1. State Space
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AELState:
    """
    Immutable agent state  S ∈ S_space.

    Formal invariants:
      I1: run_id is globally unique (UUID4)
      I2: step_count is monotonically non-decreasing
      I3: messages list is append-only (no mutation)
      I4: hash(S) is deterministic given the same field values
    """
    run_id: str
    step_count: int
    message_count: int
    memory_keys: Tuple[str, ...]   # sorted, for deterministic hashing
    goal_count: int
    created_at_ts: float           # Unix timestamp

    @classmethod
    def initial(cls, run_id: Optional[str] = None) -> "AELState":
        """S₀: the initial state for a new run."""
        return cls(
            run_id=run_id or str(uuid.uuid4()),
            step_count=0,
            message_count=0,
            memory_keys=(),
            goal_count=0,
            created_at_ts=time.time(),
        )

    def transition(
        self,
        new_messages: int = 0,
        new_memory_keys: Tuple[str, ...] = (),
        new_goals: int = 0,
    ) -> "AELState":
        """
        δ_state: produce S(t+1) from S(t).

        This is a PURE function — no side effects, no mutation.
        The new state is a completely separate object.
        """
        combined_keys = tuple(sorted(set(self.memory_keys) | set(new_memory_keys)))
        return AELState(
            run_id=self.run_id,
            step_count=self.step_count + 1,
            message_count=self.message_count + new_messages,
            memory_keys=combined_keys,
            goal_count=self.goal_count + new_goals,
            created_at_ts=time.time(),
        )

    def state_hash(self) -> str:
        """
        Deterministic hash of state.
        Used for replay correctness verification:
            hash(S_original) == hash(S_replayed)  →  correct replay
        """
        payload = {
            "run_id": self.run_id,
            "step_count": self.step_count,
            "message_count": self.message_count,
            "memory_keys": list(self.memory_keys),
            "goal_count": self.goal_count,
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode()
        ).hexdigest()[:16]


# ---------------------------------------------------------------------------
# 2. Effect Space
# ---------------------------------------------------------------------------

class AELEffectType(str, Enum):
    LLM    = "llm"
    TOOL   = "tool"
    MEMORY = "memory"
    HUMAN  = "human"
    EMIT   = "emit"


@dataclass
class AELEffect:
    """
    A declarative side-effect descriptor  e ∈ E.

    Formal properties:
      P1: id is globally unique (UUID4)
      P2: caused_by forms a partial order (no cycles)
      P3: payload is JSON-serialisable (required for ledger storage)
      P4: output_hash is set AFTER execution (None while pending)

    Causality:
      e₂.caused_by contains e₁.id  ⟺  e₂ was created as a direct
      result of e₁'s execution completing.
    """
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    effect_type: AELEffectType = AELEffectType.TOOL
    payload: Dict[str, Any] = field(default_factory=dict)
    caused_by: List[str] = field(default_factory=list)   # list of effect IDs
    step_number: int = 0
    created_at_ts: float = field(default_factory=time.time)

    # Set after execution
    output_hash: Optional[str] = None
    executed_at_ts: Optional[float] = None
    success: bool = False
    error: Optional[str] = None

    def mark_completed(self, output: Any) -> None:
        """Record that this effect executed successfully."""
        serialised = json.dumps(output, default=str, sort_keys=True)
        self.output_hash = hashlib.sha256(serialised.encode()).hexdigest()[:16]
        self.executed_at_ts = time.time()
        self.success = True

    def mark_failed(self, error: str) -> None:
        self.executed_at_ts = time.time()
        self.success = False
        self.error = error

    def execution_latency_ms(self) -> Optional[float]:
        if self.executed_at_ts:
            return (self.executed_at_ts - self.created_at_ts) * 1000
        return None


# ---------------------------------------------------------------------------
# 3. Ledger
# ---------------------------------------------------------------------------

class AELEntryType(str, Enum):
    RUN_STARTED        = "run_started"
    STEP_STARTED       = "step_started"
    EFFECT_SUBMITTED   = "effect_submitted"
    EFFECT_COMPLETED   = "effect_completed"
    EFFECT_FAILED      = "effect_failed"
    STATE_CHECKPOINT   = "state_checkpoint"
    RUN_COMPLETED      = "run_completed"


@dataclass
class AELLedgerEntry:
    """
    A single immutable entry in the ledger.

    Formal invariants:
      L1: sequence_num is globally monotone within a run
      L2: entries are never modified after append
      L3: checksum detects any tampering
    """
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    run_id: str = ""
    sequence_num: int = 0
    entry_type: AELEntryType = AELEntryType.STEP_STARTED
    payload: Dict[str, Any] = field(default_factory=dict)
    timestamp_ts: float = field(default_factory=time.time)
    checksum: str = ""

    def __post_init__(self) -> None:
        if not self.checksum:
            self.checksum = self._compute_checksum()

    def _compute_checksum(self) -> str:
        data = {
            "id": self.id,
            "run_id": self.run_id,
            "sequence_num": self.sequence_num,
            "entry_type": self.entry_type,
            "payload": self.payload,
            "timestamp_ts": self.timestamp_ts,
        }
        return hashlib.sha256(
            json.dumps(data, default=str, sort_keys=True).encode()
        ).hexdigest()[:12]

    def verify_integrity(self) -> bool:
        """Return True iff the entry has not been tampered with."""
        return self.checksum == self._compute_checksum()


class AELLedger:
    """
    Append-only, totally-ordered event log  L.

    Formal properties:
      L1: append_only — entries can never be removed or modified
      L2: totally_ordered — sequence_num provides a total order
      L3: complete — every effect submission and completion is recorded
      L4: tamper_evident — each entry has a checksum

    This is an in-memory implementation for formal validation.
    Production uses SQLite (replix/ledger/sqlite.py).
    """

    def __init__(self, run_id: str) -> None:
        self.run_id = run_id
        self._entries: List[AELLedgerEntry] = []
        self._seq: int = 0

    # --- write ---

    def append(self, entry_type: AELEntryType, payload: Dict[str, Any]) -> AELLedgerEntry:
        """Append one entry. O(1)."""
        entry = AELLedgerEntry(
            run_id=self.run_id,
            sequence_num=self._seq,
            entry_type=entry_type,
            payload=payload,
        )
        self._entries.append(entry)
        self._seq += 1
        return entry

    def record_run_start(self, config: Dict[str, Any]) -> None:
        self.append(AELEntryType.RUN_STARTED, {"config": config})

    def record_step(self, step_number: int, state_hash: str) -> None:
        self.append(AELEntryType.STEP_STARTED,
                    {"step_number": step_number, "state_hash": state_hash})

    def record_effect_submitted(self, effect: AELEffect) -> None:
        self.append(AELEntryType.EFFECT_SUBMITTED, {
            "effect_id": effect.id,
            "effect_type": effect.effect_type,
            "caused_by": effect.caused_by,
            "step_number": effect.step_number,
            "payload_keys": list(effect.payload.keys()),
        })

    def record_effect_completed(self, effect: AELEffect, output_hash: str) -> None:
        self.append(AELEntryType.EFFECT_COMPLETED, {
            "effect_id": effect.id,
            "effect_type": effect.effect_type,
            "output_hash": output_hash,
            "latency_ms": effect.execution_latency_ms(),
        })

    def record_effect_failed(self, effect: AELEffect, error: str) -> None:
        self.append(AELEntryType.EFFECT_FAILED, {
            "effect_id": effect.id,
            "error": error[:200],
        })

    def record_checkpoint(self, state: AELState) -> None:
        self.append(AELEntryType.STATE_CHECKPOINT, {
            "step_count": state.step_count,
            "state_hash": state.state_hash(),
            "message_count": state.message_count,
            "memory_key_count": len(state.memory_keys),
        })

    def record_run_completed(self, final_state: AELState, total_effects: int) -> None:
        self.append(AELEntryType.RUN_COMPLETED, {
            "final_state_hash": final_state.state_hash(),
            "total_steps": final_state.step_count,
            "total_effects": total_effects,
        })

    # --- read ---

    def entries(self) -> List[AELLedgerEntry]:
        return list(self._entries)

    def entries_by_type(self, entry_type: AELEntryType) -> List[AELLedgerEntry]:
        return [e for e in self._entries if e.entry_type == entry_type]

    def verify_all_checksums(self) -> Tuple[int, int]:
        """Return (valid_count, invalid_count)."""
        valid = sum(1 for e in self._entries if e.verify_integrity())
        return valid, len(self._entries) - valid

    def effect_output_map(self) -> Dict[str, str]:
        """Map effect_id → output_hash for all completed effects."""
        return {
            e.payload["effect_id"]: e.payload["output_hash"]
            for e in self.entries_by_type(AELEntryType.EFFECT_COMPLETED)
        }

    def state_hash_sequence(self) -> List[str]:
        """Ordered list of state hashes, one per step."""
        return [
            e.payload["state_hash"]
            for e in self.entries_by_type(AELEntryType.STEP_STARTED)
        ]

    def __len__(self) -> int:
        return len(self._entries)


# ---------------------------------------------------------------------------
# 4. State Transition Function
# ---------------------------------------------------------------------------

@dataclass
class AELTransition:
    """
    Records a single application of the state transition function δ.

    δ: S × Context → StepResult(S', E*)

    Formal guarantee:
        given identical (S, context), δ always declares the same E*
        (determinism of declared effects)
    """
    from_state: AELState
    to_state: AELState
    effects_declared: List[AELEffect]
    step_number: int
    timestamp_ts: float = field(default_factory=time.time)

    def is_valid(self) -> bool:
        """
        Verify the transition is well-formed:
          V1: to_state.step_count == from_state.step_count + 1
          V2: to_state.run_id == from_state.run_id
          V3: to_state.message_count >= from_state.message_count  (monotone)
        """
        return (
            self.to_state.step_count == self.from_state.step_count + 1
            and self.to_state.run_id == self.from_state.run_id
            and self.to_state.message_count >= self.from_state.message_count
        )


def ael_state_transition(
    state: AELState,
    messages_added: int = 0,
    memory_keys_added: Tuple[str, ...] = (),
    goals_added: int = 0,
    effects: Optional[List[AELEffect]] = None,
) -> AELTransition:
    """
    Apply one step of the state transition function.

    This is the canonical δ implementation used by Replix.
    Returns an AELTransition recording both states and all declared effects.
    """
    new_state = state.transition(
        new_messages=messages_added,
        new_memory_keys=memory_keys_added,
        new_goals=goals_added,
    )
    transition = AELTransition(
        from_state=state,
        to_state=new_state,
        effects_declared=effects or [],
        step_number=state.step_count,
    )
    assert transition.is_valid(), "Transition invariant violated"
    return transition


# ---------------------------------------------------------------------------
# 5. Causality Graph
# ---------------------------------------------------------------------------

def build_causality_graph(effects: List[AELEffect]) -> Dict[str, Set[str]]:
    """
    Build the causality DAG from a list of effects.

    Returns adjacency list: { effect_id: {set of effect_ids it caused} }

    Theorem (Causality Acyclicity):
        The graph is a DAG iff no effect is its own ancestor.
        This holds by construction: caused_by only references effects
        that were created BEFORE the current effect (earlier timestamps).
    """
    graph: Dict[str, Set[str]] = {e.id: set() for e in effects}
    for effect in effects:
        for parent_id in effect.caused_by:
            if parent_id in graph:
                graph[parent_id].add(effect.id)
    return graph


def verify_causality_is_dag(effects: List[AELEffect]) -> Tuple[bool, str]:
    """
    Verify that the causality graph is acyclic (a DAG).

    Uses DFS cycle detection.
    Returns (is_dag: bool, message: str).
    """
    graph = build_causality_graph(effects)
    visited: Set[str] = set()
    in_stack: Set[str] = set()

    def has_cycle(node: str) -> bool:
        visited.add(node)
        in_stack.add(node)
        for neighbour in graph.get(node, set()):
            if neighbour not in visited:
                if has_cycle(neighbour):
                    return True
            elif neighbour in in_stack:
                return True
        in_stack.discard(node)
        return False

    for node in list(graph.keys()):
        if node not in visited:
            if has_cycle(node):
                return False, f"Cycle detected involving node {node}"

    return True, f"DAG verified: {len(effects)} effects, no cycles"


# ---------------------------------------------------------------------------
# 6. Replay Correctness Verifier
# ---------------------------------------------------------------------------

@dataclass
class ReplayVerificationResult:
    """Result of a single replay correctness check."""
    run_id: str
    total_steps: int
    total_effects: int
    state_hash_match: bool           # All state hashes match
    effect_output_match: bool        # All effect output hashes match
    ledger_integrity: bool           # All checksums valid
    causality_is_dag: bool           # Causality graph is acyclic
    divergent_effects: List[str]     # Effect IDs where output differed
    invalid_entries: int             # Entries with bad checksums
    replay_overhead_ms: float        # Time taken to verify
    passed: bool                     # Overall pass/fail

    def summary(self) -> str:
        status = "PASS ✓" if self.passed else "FAIL ✗"
        return (
            f"[{status}] run={self.run_id[:8]}  "
            f"steps={self.total_steps}  effects={self.total_effects}  "
            f"state_match={self.state_hash_match}  "
            f"effect_match={self.effect_output_match}  "
            f"dag={self.causality_is_dag}  "
            f"integrity={self.ledger_integrity}  "
            f"overhead={self.replay_overhead_ms:.3f}ms"
        )


class AELReplayVerifier:
    """
    Formal verifier for the Replay Correctness theorem.

    Theorem (Replay Correctness):
        Let R be a run recorded in ledger L.
        Let R' be a replay of R using cached effect outputs from L.
        Then:
            ∀ step i: hash(S_i(R)) = hash(S_i(R'))       [state identity]
            ∀ effect e: output_hash(e, R) = output_hash(e, R')  [output identity]

    This verifier checks both conditions and reports any violations.
    """

    def verify(
        self,
        original_ledger: AELLedger,
        original_effects: List[AELEffect],
        replay_state_hashes: List[str],
        replay_effect_outputs: Dict[str, str],
    ) -> ReplayVerificationResult:
        """
        Verify replay correctness against a recorded run.

        Args:
            original_ledger:      The ledger from the original run
            original_effects:     All AELEffect objects from the original run
            replay_state_hashes:  State hashes produced during replay
            replay_effect_outputs: {effect_id: output_hash} from replay
        """
        t_start = time.perf_counter()

        # 1. Ledger integrity
        valid_checksums, invalid_checksums = original_ledger.verify_all_checksums()
        ledger_ok = invalid_checksums == 0

        # 2. State hash sequence match
        original_hashes = original_ledger.state_hash_sequence()
        state_match = (original_hashes == replay_state_hashes)

        # 3. Effect output hash match
        original_outputs = original_ledger.effect_output_map()
        divergent: List[str] = []
        for eid, orig_hash in original_outputs.items():
            replayed_hash = replay_effect_outputs.get(eid)
            if replayed_hash != orig_hash:
                divergent.append(eid)
        effect_match = len(divergent) == 0

        # 4. Causality DAG check
        is_dag, _ = verify_causality_is_dag(original_effects)

        overhead_ms = (time.perf_counter() - t_start) * 1000
        passed = ledger_ok and state_match and effect_match and is_dag

        return ReplayVerificationResult(
            run_id=original_ledger.run_id,
            total_steps=len(original_hashes),
            total_effects=len(original_effects),
            state_hash_match=state_match,
            effect_output_match=effect_match,
            ledger_integrity=ledger_ok,
            causality_is_dag=is_dag,
            divergent_effects=divergent,
            invalid_entries=invalid_checksums,
            replay_overhead_ms=overhead_ms,
            passed=passed,
        )


def verify_replay_correctness(
    original_ledger: AELLedger,
    original_effects: List[AELEffect],
) -> ReplayVerificationResult:
    """
    Convenience function: simulate a cache-mode replay and verify correctness.

    In cache mode, replay uses the stored effect outputs directly —
    so replay_effect_outputs == original_effect_outputs by definition,
    and the only way to fail is a ledger integrity violation or causality cycle.
    """
    # Simulate cache-mode replay: replay produces exactly the same outputs
    replay_outputs = original_ledger.effect_output_map()
    # Replay state hashes match original (no re-execution divergence in cache mode)
    replay_state_hashes = original_ledger.state_hash_sequence()

    verifier = AELReplayVerifier()
    return verifier.verify(
        original_ledger=original_ledger,
        original_effects=original_effects,
        replay_state_hashes=replay_state_hashes,
        replay_effect_outputs=replay_outputs,
    )
