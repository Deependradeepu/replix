"""
Policy Engine - central policy enforcement.

Coordinates budget, permissions, and rate limiting.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Any

from replix.core.exceptions import (
    BudgetExceededError,
    CapabilityDeniedError,
    CircuitBreakerOpenError,
    PolicyError,
)
from replix.core.primitives import Effect, ExecutionContext


@dataclass
class PolicyConfig:
    """Configuration for policy enforcement."""
    enable_budget: bool = True
    enable_permissions: bool = True
    enable_circuit_breaker: bool = True
    enable_rate_limiting: bool = False
    strict_mode: bool = False  # Fail on any policy violation


@dataclass
class PolicyCheckResult:
    """Result of a policy check."""
    allowed: bool
    violations: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    
    @property
    def has_violations(self) -> bool:
        return len(self.violations) > 0
    
    @property
    def has_warnings(self) -> bool:
        return len(self.warnings) > 0


class PolicyEngine:
    """
    Central policy enforcement engine.
    
    Coordinates multiple policy components:
    - Budget control
    - Permission management
    - Circuit breakers
    - Rate limiting
    """
    
    def __init__(self, config: Optional[PolicyConfig] = None):
        self.config = config or PolicyConfig()
        
        self._budget_controller: Any = None
        self._permission_manager: Any = None
        self._circuit_breakers: dict[str, Any] = {}
        self._rate_limiters: dict[str, Any] = {}
    
    def set_budget_controller(self, controller: Any) -> None:
        """Set the budget controller."""
        self._budget_controller = controller
    
    def set_permission_manager(self, manager: Any) -> None:
        """Set the permission manager."""
        self._permission_manager = manager
    
    def add_circuit_breaker(self, name: str, breaker: Any) -> None:
        """Add a circuit breaker."""
        self._circuit_breakers[name] = breaker
    
    async def check_pre_execution(
        self,
        effect: Effect,
        context: ExecutionContext,
    ) -> PolicyCheckResult:
        """
        Check policies before executing an effect.
        
        Args:
            effect: The effect to check
            context: Execution context
        
        Returns:
            PolicyCheckResult indicating if execution is allowed
        """
        result = PolicyCheckResult(allowed=True)
        
        # Budget check
        if self.config.enable_budget and self._budget_controller:
            budget_check = await self._budget_controller.check(context)
            if not budget_check.allowed:
                result.allowed = False
                result.violations.extend(budget_check.violations)
        
        # Permission check
        if self.config.enable_permissions and self._permission_manager:
            perm_check = await self._permission_manager.check_effect(effect, context)
            if not perm_check.allowed:
                result.allowed = False
                result.violations.extend(perm_check.violations)
        
        # Circuit breaker check
        if self.config.enable_circuit_breaker:
            for name, breaker in self._circuit_breakers.items():
                if breaker.is_open:
                    result.allowed = False
                    result.violations.append(f"Circuit breaker '{name}' is open")
        
        return result
    
    async def check_post_execution(
        self,
        effect: Effect,
        context: ExecutionContext,
        success: bool,
        error: Optional[str] = None,
    ) -> None:
        """
        Update policies after execution.
        
        Args:
            effect: The executed effect
            context: Execution context
            success: Whether execution succeeded
            error: Error message if failed
        """
        # Update circuit breakers
        if self.config.enable_circuit_breaker:
            effect_key = f"effect:{effect.effect_type.value}"
            if effect_key in self._circuit_breakers:
                breaker = self._circuit_breakers[effect_key]
                if success:
                    breaker.record_success()
                else:
                    breaker.record_failure()
    
    def enforce(
        self,
        result: PolicyCheckResult,
        raise_on_warning: bool = False,
    ) -> None:
        """
        Enforce policy check result.
        
        Args:
            result: The policy check result
            raise_on_warning: Also raise for warnings
        
        Raises:
            PolicyError: If policy is violated
        """
        if not result.allowed:
            raise PolicyError(
                f"Policy violation: {', '.join(result.violations)}",
                {"violations": result.violations},
            )
        
        if raise_on_warning and result.has_warnings:
            raise PolicyError(
                f"Policy warning: {', '.join(result.warnings)}",
                {"warnings": result.warnings},
            )
    
    async def with_policy(
        self,
        effect: Effect,
        context: ExecutionContext,
        executor: Any,  # Callable that executes the effect
    ) -> Any:
        """
        Execute an effect with policy enforcement.
        
        Args:
            effect: Effect to execute
            context: Execution context
            executor: Function to execute the effect
        
        Returns:
            Effect result
        """
        # Pre-execution check
        check = await self.check_pre_execution(effect, context)
        self.enforce(check, raise_on_warning=self.config.strict_mode)
        
        # Execute
        success = False
        error = None
        try:
            result = await executor(effect)
            success = True
            return result
        except Exception as e:
            error = str(e)
            raise
        finally:
            await self.check_post_execution(effect, context, success, error)


# Global policy engine
_policy_engine: PolicyEngine | None = None


def get_policy_engine() -> PolicyEngine:
    """Get the global policy engine."""
    global _policy_engine
    if _policy_engine is None:
        _policy_engine = PolicyEngine()
    return _policy_engine


def configure_policy(config: PolicyConfig) -> PolicyEngine:
    """Configure and return the global policy engine."""
    global _policy_engine
    _policy_engine = PolicyEngine(config)
    return _policy_engine
