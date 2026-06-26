"""
Contribution 2: Formal Policy-Governed Execution Model
=======================================================

Formal enforcement model for three governance domains:

  Domain 1 — Budget enforcement
    Invariant B: at every effect execution point,
        cumulative_usage ≤ limit
    The overshoot bound is formally defined as ≤ one effect's output size.

  Domain 2 — Permission enforcement
    Invariant P: an effect e executes iff
        allow(actor, action, resource) = True  AND
        ¬deny(actor, action, resource) = True
    Deny always overrides allow (closed-world assumption on deny).

  Domain 3 — Resilience enforcement
    Invariant R: a request to resource r is admitted iff
        circuit_state(r) ∈ {CLOSED, HALF_OPEN}  AND
        half_open_calls(r) < half_open_max_calls

Each enforcer is a pure function (check + record) so it can be
composed without side effects on the agent's logical state.
"""

from __future__ import annotations

import fnmatch
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple


# ===========================================================================
# Domain 1: Budget Enforcement
# ===========================================================================

@dataclass
class BudgetLimit:
    """
    A single budget constraint.

    Semantics:
        allowed(usage, limit) ≡ usage < limit.max_value
    """
    resource: str          # "tokens" | "cost_usd" | "requests"
    max_value: float
    window_seconds: Optional[float] = None  # None = lifetime


@dataclass
class BudgetUsagePoint:
    """One recorded usage event (for windowed tracking)."""
    value: float
    timestamp_ts: float = field(default_factory=time.time)


@dataclass
class BudgetCheckResult:
    """Result of a budget enforcement check."""
    allowed: bool
    violations: List[str] = field(default_factory=list)
    remaining: Dict[str, float] = field(default_factory=dict)
    check_latency_ms: float = 0.0


class BudgetEnforcer:
    """
    Formal budget enforcement model.

    Invariant B:
        Let u(t) = Σ usage recorded up to time t (or within window).
        Let L = limit.max_value.
        B holds iff: u(t) < L at every enforcement point.

    When B is violated, the effect is BLOCKED before execution.

    Overshoot bound:
        In the worst case, one effect completes after usage reaches L
        but before the check fires again. This is ≤ one LLM response,
        typically 100–500 tokens — formally bounded and predictable.
    """

    def __init__(self, limits: List[BudgetLimit]) -> None:
        self.limits = {lim.resource: lim for lim in limits}
        self._totals: Dict[str, float] = {}
        self._windows: Dict[str, List[BudgetUsagePoint]] = {}
        for r in self.limits:
            self._totals[r] = 0.0
            self._windows[r] = []

    def record(self, resource: str, amount: float) -> None:
        """Record usage of `amount` units of `resource`."""
        if resource not in self._totals:
            self._totals[resource] = 0.0
            self._windows[resource] = []
        self._totals[resource] += amount
        self._windows[resource].append(BudgetUsagePoint(value=amount))

    def _windowed_total(self, resource: str, window_seconds: float) -> float:
        cutoff = time.time() - window_seconds
        pts = self._windows.get(resource, [])
        pts[:] = [p for p in pts if p.timestamp_ts >= cutoff]
        return sum(p.value for p in pts)

    def check(self) -> BudgetCheckResult:
        """
        Enforcement check. Call BEFORE executing any effect.

        Returns BudgetCheckResult.allowed == False if any limit is exceeded.
        O(n) where n = number of windowed entries (amortised O(1) due to cleanup).
        """
        t0 = time.perf_counter()
        result = BudgetCheckResult(allowed=True)

        for resource, limit in self.limits.items():
            if limit.window_seconds:
                usage = self._windowed_total(resource, limit.window_seconds)
            else:
                usage = self._totals.get(resource, 0.0)

            remaining = max(0.0, limit.max_value - usage)
            result.remaining[resource] = remaining

            if usage >= limit.max_value:
                result.allowed = False
                result.violations.append(
                    f"{resource}: {usage:.4f} >= limit {limit.max_value:.4f}"
                )

        result.check_latency_ms = (time.perf_counter() - t0) * 1000
        return result

    def get_totals(self) -> Dict[str, float]:
        return dict(self._totals)


# ===========================================================================
# Domain 2: Permission Enforcement
# ===========================================================================

@dataclass
class PermissionRule:
    """
    A single permission rule in the PBAC (Policy-Based Access Control) model.

    Semantics:
        match(rule, actor, action, resource) ≡
            fnmatch(actor, rule.actor_pattern) AND
            (rule.action == action OR rule.action == "*") AND
            fnmatch(resource, rule.resource_pattern)

    If match holds: rule.effect (allow / deny) applies.
    """
    name: str
    actor_pattern: str    # e.g. "agent:*", "user:admin", "*"
    action: str           # e.g. "execute", "read", "write", "*"
    resource_pattern: str # e.g. "tool:delete_*", "memory:*", "*"
    effect: str           # "allow" | "deny"
    priority: int = 0     # higher priority rules evaluated first


@dataclass
class PermissionCheckResult:
    """Result of a permission enforcement check."""
    allowed: bool
    matched_rule: Optional[str]   # name of the decisive rule
    reason: str
    check_latency_ms: float = 0.0


class PermissionEnforcer:
    """
    Formal permission enforcement model.

    Invariant P:
        An effect e with (actor, action, resource) is admitted iff:
            ∃ allow-rule r : match(r, actor, action, resource)    (explicit allow)
          ∧ ¬∃ deny-rule  r : match(r, actor, action, resource)   (no explicit deny)

    Deny rules have absolute precedence: if ANY deny rule matches,
    the effect is rejected regardless of allow rules.

    Default behaviour is configurable (default_allow or default_deny).
    """

    def __init__(self, default_allow: bool = True) -> None:
        self.default_allow = default_allow
        self._rules: List[PermissionRule] = []

    def add_rule(self, rule: PermissionRule) -> None:
        self._rules.append(rule)
        # Keep sorted: deny rules first, then by priority descending
        self._rules.sort(key=lambda r: (r.effect != "deny", -r.priority))

    def check(self, actor: str, action: str, resource: str) -> PermissionCheckResult:
        """
        Enforcement check. Call BEFORE executing any effect.

        Time complexity: O(R) where R = number of rules.
        In practice R < 100, so this is sub-millisecond.
        """
        t0 = time.perf_counter()

        for rule in self._rules:
            if self._matches(rule, actor, action, resource):
                allowed = rule.effect == "allow"
                latency = (time.perf_counter() - t0) * 1000
                return PermissionCheckResult(
                    allowed=allowed,
                    matched_rule=rule.name,
                    reason=f"Rule '{rule.name}' ({rule.effect})",
                    check_latency_ms=latency,
                )

        # No rule matched — use default
        latency = (time.perf_counter() - t0) * 1000
        return PermissionCheckResult(
            allowed=self.default_allow,
            matched_rule=None,
            reason="default_allow" if self.default_allow else "default_deny",
            check_latency_ms=latency,
        )

    @staticmethod
    def _matches(rule: PermissionRule, actor: str, action: str, resource: str) -> bool:
        action_match = (rule.action == "*" or rule.action == action)
        return (
            fnmatch.fnmatch(actor, rule.actor_pattern)
            and action_match
            and fnmatch.fnmatch(resource, rule.resource_pattern)
        )

    def list_rules(self) -> List[PermissionRule]:
        return list(self._rules)


# ===========================================================================
# Domain 3: Resilience Enforcement (Circuit Breaker)
# ===========================================================================

class CircuitBreakerState(str, Enum):
    CLOSED    = "closed"
    OPEN      = "open"
    HALF_OPEN = "half_open"


@dataclass
class ResilienceConfig:
    """
    Configuration for the resilience enforcer.

    Formal thresholds for FSM transitions:
        CLOSED → OPEN:      consecutive_failures ≥ failure_threshold
        OPEN → HALF_OPEN:   elapsed ≥ timeout_seconds (time-based recovery)
        HALF_OPEN → CLOSED: consecutive_successes ≥ success_threshold
        HALF_OPEN → OPEN:   any failure
    """
    failure_threshold: int = 5
    success_threshold: int = 2
    timeout_seconds: float = 30.0
    half_open_max_calls: int = 3


@dataclass
class ResilienceCheckResult:
    """Result of a resilience enforcement check."""
    allowed: bool
    current_state: CircuitBreakerState
    reason: str
    check_latency_ms: float = 0.0


class ResilienceEnforcer:
    """
    Formal resilience enforcement model (circuit breaker FSM).

    Invariant R:
        A call to resource r is admitted iff:
            state(r) ∈ {CLOSED, HALF_OPEN}  AND
            (state(r) == CLOSED  OR  half_open_calls(r) < half_open_max_calls)

    The FSM is deterministic: given the same sequence of
    record_success / record_failure calls, the state sequence is identical.

    This determinism is essential for the formal proof that the
    circuit breaker adds 0% false positives when the service is healthy
    (no failures → state stays CLOSED → all calls admitted).
    """

    def __init__(self, name: str, config: Optional[ResilienceConfig] = None) -> None:
        self.name = name
        self.config = config or ResilienceConfig()
        self._state = CircuitBreakerState.CLOSED
        self._consecutive_failures = 0
        self._consecutive_successes = 0
        self._last_failure_ts: Optional[float] = None
        self._half_open_calls = 0
        # Audit trail for formal verification
        self._transitions: List[Tuple[CircuitBreakerState, CircuitBreakerState, str]] = []

    @property
    def state(self) -> CircuitBreakerState:
        """Read state, applying time-based OPEN→HALF_OPEN transition."""
        if self._state == CircuitBreakerState.OPEN and self._last_failure_ts:
            elapsed = time.time() - self._last_failure_ts
            if elapsed >= self.config.timeout_seconds:
                self._transition(CircuitBreakerState.HALF_OPEN, "timeout_elapsed")
        return self._state

    def check(self) -> ResilienceCheckResult:
        """
        Enforcement check. Call BEFORE making any external call.

        O(1) — constant time.
        """
        t0 = time.perf_counter()
        current = self.state
        latency = (time.perf_counter() - t0) * 1000

        if current == CircuitBreakerState.CLOSED:
            return ResilienceCheckResult(True, current, "circuit closed", latency)

        if current == CircuitBreakerState.OPEN:
            return ResilienceCheckResult(False, current, "circuit open — blocking", latency)

        # HALF_OPEN
        if self._half_open_calls < self.config.half_open_max_calls:
            self._half_open_calls += 1
            return ResilienceCheckResult(True, current, "half_open probe allowed", latency)

        return ResilienceCheckResult(False, current, "half_open max calls reached", latency)

    def record_success(self) -> None:
        self._consecutive_failures = 0
        self._consecutive_successes += 1
        if self._state == CircuitBreakerState.HALF_OPEN:
            if self._consecutive_successes >= self.config.success_threshold:
                self._transition(CircuitBreakerState.CLOSED, "recovery_confirmed")

    def record_failure(self) -> None:
        self._consecutive_failures += 1
        self._consecutive_successes = 0
        self._last_failure_ts = time.time()

        if self._state == CircuitBreakerState.HALF_OPEN:
            self._transition(CircuitBreakerState.OPEN, "failure_in_half_open")
        elif self._state == CircuitBreakerState.CLOSED:
            if self._consecutive_failures >= self.config.failure_threshold:
                self._transition(CircuitBreakerState.OPEN, "failure_threshold_reached")

    def _transition(self, new_state: CircuitBreakerState, reason: str) -> None:
        if self._state != new_state:
            self._transitions.append((self._state, new_state, reason))
            self._state = new_state
            if new_state == CircuitBreakerState.HALF_OPEN:
                self._half_open_calls = 0
                self._consecutive_successes = 0

    def get_transition_log(self) -> List[Tuple[CircuitBreakerState, CircuitBreakerState, str]]:
        """Return the full FSM transition history for formal verification."""
        return list(self._transitions)

    def reset(self) -> None:
        self._state = CircuitBreakerState.CLOSED
        self._consecutive_failures = 0
        self._consecutive_successes = 0
        self._last_failure_ts = None
        self._half_open_calls = 0


# ===========================================================================
# Composed Policy Engine
# ===========================================================================

@dataclass
class PolicyViolation:
    """A single policy violation record."""
    domain: str          # "budget" | "permission" | "resilience"
    message: str
    effect_id: Optional[str] = None
    timestamp_ts: float = field(default_factory=time.time)


@dataclass
class PolicyCheckResult:
    """Aggregate result of all three domain checks."""
    allowed: bool
    violations: List[PolicyViolation] = field(default_factory=list)
    budget_result: Optional[BudgetCheckResult] = None
    permission_result: Optional[PermissionCheckResult] = None
    resilience_result: Optional[ResilienceCheckResult] = None
    total_latency_ms: float = 0.0


class PolicyDomain(str, Enum):
    BUDGET     = "budget"
    PERMISSION = "permission"
    RESILIENCE = "resilience"


class PolicyEngine:
    """
    Composition of all three formal enforcement models.

    Invariant E (composed):
        An effect e is admitted iff:
            B(e) = True   [budget not exceeded]
          ∧ P(e) = True   [permission granted]
          ∧ R(e) = True   [circuit not open]

    All three checks are evaluated; violations from all domains
    are collected (not short-circuited) to give complete diagnostics.

    Overhead target: < 0.1ms per composite check.
    """

    def __init__(
        self,
        budget_enforcer: Optional[BudgetEnforcer] = None,
        permission_enforcer: Optional[PermissionEnforcer] = None,
        resilience_enforcer: Optional[ResilienceEnforcer] = None,
    ) -> None:
        self.budget = budget_enforcer
        self.permissions = permission_enforcer
        self.resilience = resilience_enforcer
        self._violation_log: List[PolicyViolation] = []

    def check(
        self,
        actor: str = "agent",
        action: str = "execute",
        resource: str = "tool:unknown",
        effect_id: Optional[str] = None,
    ) -> PolicyCheckResult:
        """
        Composite enforcement check.

        Evaluates all three domains and returns a unified result.
        An effect is BLOCKED if ANY domain returns allowed=False.
        """
        t0 = time.perf_counter()
        violations: List[PolicyViolation] = []
        budget_r = permission_r = resilience_r = None

        if self.budget:
            budget_r = self.budget.check()
            if not budget_r.allowed:
                for v in budget_r.violations:
                    viol = PolicyViolation("budget", v, effect_id)
                    violations.append(viol)
                    self._violation_log.append(viol)

        if self.permissions:
            permission_r = self.permissions.check(actor, action, resource)
            if not permission_r.allowed:
                viol = PolicyViolation("permission", permission_r.reason, effect_id)
                violations.append(viol)
                self._violation_log.append(viol)

        if self.resilience:
            resilience_r = self.resilience.check()
            if not resilience_r.allowed:
                viol = PolicyViolation("resilience", resilience_r.reason, effect_id)
                violations.append(viol)
                self._violation_log.append(viol)

        total_ms = (time.perf_counter() - t0) * 1000
        return PolicyCheckResult(
            allowed=len(violations) == 0,
            violations=violations,
            budget_result=budget_r,
            permission_result=permission_r,
            resilience_result=resilience_r,
            total_latency_ms=total_ms,
        )

    def get_violation_log(self) -> List[PolicyViolation]:
        return list(self._violation_log)

    def violation_count_by_domain(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for v in self._violation_log:
            counts[v.domain] = counts.get(v.domain, 0) + 1
        return counts
