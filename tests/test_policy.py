"""
Tests for the policy system.
"""

import pytest
import asyncio
import time

from replix.policy.budget import BudgetController, BudgetLimit, BudgetCheckResult
from replix.policy.permissions import (
    PermissionManager,
    PermissionPolicy,
    Permission,
    create_full_access_policy,
    create_readonly_policy,
)
from replix.policy.circuit_breaker import (
    CircuitBreaker,
    CircuitBreakerConfig,
    CircuitState,
    CircuitBreakerRegistry,
)
from replix.policy.engine import PolicyEngine, PolicyConfig


class TestBudgetController:
    """Tests for BudgetController."""
    
    def setup_method(self):
        """Set up budget controller."""
        self.controller = BudgetController(
            token_limit=BudgetLimit(1000),
            cost_limit=BudgetLimit(1.0),
            request_limit=BudgetLimit(100),
        )
    
    @pytest.mark.asyncio
    async def test_initial_state(self):
        """Test initial budget state."""
        check = await self.controller.check()
        
        assert check.allowed
        assert check.remaining["tokens"] == 1000
        assert check.remaining["cost"] == 1.0
    
    @pytest.mark.asyncio
    async def test_record_usage(self):
        """Test recording usage."""
        self.controller.record_usage(tokens=100, cost=0.1)
        
        check = await self.controller.check()
        
        assert check.allowed
        assert check.remaining["tokens"] == 900
        assert check.remaining["cost"] == pytest.approx(0.9, rel=0.01)
    
    @pytest.mark.asyncio
    async def test_exceed_token_limit(self):
        """Test exceeding token limit."""
        self.controller.record_usage(tokens=1000)
        
        check = await self.controller.check()
        
        assert not check.allowed
        assert any("token" in v.lower() for v in check.violations)
    
    @pytest.mark.asyncio
    async def test_exceed_cost_limit(self):
        """Test exceeding cost limit."""
        self.controller.record_usage(cost=1.0)
        
        check = await self.controller.check()
        
        assert not check.allowed
        assert any("cost" in v.lower() for v in check.violations)
    
    def test_reset(self):
        """Test resetting budget."""
        self.controller.record_usage(tokens=500, cost=0.5)
        self.controller.reset()
        
        assert self.controller.usage.tokens == 0
        assert self.controller.usage.cost_usd == 0
    
    def test_get_summary(self):
        """Test getting budget summary."""
        self.controller.record_usage(tokens=200, cost=0.2)
        
        summary = self.controller.get_summary()
        
        assert summary["usage"]["tokens"] == 200
        assert summary["limits"]["tokens"] == 1000
        assert summary["remaining"]["tokens"] == 800


class TestPermissionManager:
    """Tests for PermissionManager."""
    
    def setup_method(self):
        """Set up permission manager."""
        self.manager = PermissionManager()
    
    def test_default_permissions(self):
        """Test default permissions."""
        result = self.manager.check_permission(Permission.LLM_CHAT.value)
        
        assert result.allowed
    
    def test_add_policy(self):
        """Test adding a policy."""
        policy = PermissionPolicy(
            name="admin",
            granted={Permission.ADMIN_ALL.value},
        )
        self.manager.add_policy(policy)
        
        result = self.manager.check_permission(
            Permission.ADMIN_ALL.value,
            policy_names=["admin"],
        )
        
        assert result.allowed
    
    def test_denied_permission(self):
        """Test denied permissions."""
        policy = PermissionPolicy(
            name="restricted",
            denied={Permission.FILESYSTEM_WRITE.value},
        )
        self.manager.add_policy(policy)
        self.manager.set_default_policy(policy)
        
        result = self.manager.check_permission(Permission.FILESYSTEM_WRITE.value)
        
        assert not result.allowed
    
    def test_wildcard_grant(self):
        """Test wildcard permission grant."""
        policy = PermissionPolicy(
            name="tools_all",
            granted={Permission.TOOLS_ALL.value},
        )
        self.manager.add_policy(policy)
        
        result = self.manager.check_permission(
            Permission.TOOLS_EXECUTE.value,
            policy_names=["tools_all"],
        )
        
        assert result.allowed
    
    def test_grant_and_revoke(self):
        """Test granting and revoking permissions."""
        self.manager.grant("test_policy", [Permission.NETWORK_HTTP.value])
        
        result = self.manager.check_permission(
            Permission.NETWORK_HTTP.value,
            policy_names=["test_policy"],
        )
        assert result.allowed
        
        self.manager.revoke("test_policy", [Permission.NETWORK_HTTP.value])
        
        result = self.manager.check_permission(
            Permission.NETWORK_HTTP.value,
            policy_names=["test_policy"],
        )
        assert not result.allowed


class TestCircuitBreaker:
    """Tests for CircuitBreaker."""
    
    def setup_method(self):
        """Set up circuit breaker."""
        self.config = CircuitBreakerConfig(
            failure_threshold=3,
            success_threshold=2,
            timeout_seconds=0.1,
        )
        self.breaker = CircuitBreaker("test", self.config)
    
    def test_initial_state(self):
        """Test initial state is closed."""
        assert self.breaker.is_closed
        assert self.breaker.state == CircuitState.CLOSED
    
    def test_open_after_failures(self):
        """Test circuit opens after failure threshold."""
        for _ in range(3):
            self.breaker.record_failure()
        
        assert self.breaker.is_open
        assert self.breaker.state == CircuitState.OPEN
    
    def test_half_open_after_timeout(self):
        """Test circuit goes half-open after timeout."""
        for _ in range(3):
            self.breaker.record_failure()
        
        assert self.breaker.is_open
        
        # Wait for timeout
        time.sleep(0.15)
        
        assert self.breaker.state == CircuitState.HALF_OPEN
    
    def test_reopen_on_half_open_failure(self):
        """Test circuit reopens on failure in half-open."""
        # Open the circuit
        for _ in range(3):
            self.breaker.record_failure()
        
        # Wait for timeout
        time.sleep(0.15)
        
        assert self.breaker.state == CircuitState.HALF_OPEN
        
        # Fail again
        self.breaker.record_failure()
        
        assert self.breaker.is_open
    
    def test_can_execute(self):
        """Test can_execute check."""
        assert self.breaker.can_execute()
        
        for _ in range(3):
            self.breaker.record_failure()
        
        assert not self.breaker.can_execute()
    
    def test_stats(self):
        """Test statistics tracking."""
        self.breaker.record_success()
        self.breaker.record_success()
        self.breaker.record_failure()
        
        assert self.breaker.stats.total_calls == 3
        assert self.breaker.stats.successful_calls == 2
        assert self.breaker.stats.failed_calls == 1
    
    def test_reset(self):
        """Test reset."""
        for _ in range(3):
            self.breaker.record_failure()
        
        assert self.breaker.is_open
        
        self.breaker.reset()
        
        assert self.breaker.is_closed
        assert self.breaker.stats.total_calls == 0


class TestCircuitBreakerRegistry:
    """Tests for CircuitBreakerRegistry."""
    
    def test_get_or_create(self):
        """Test get or create breaker."""
        registry = CircuitBreakerRegistry()
        
        breaker1 = registry.get_or_create("service_a")
        breaker2 = registry.get_or_create("service_a")
        
        assert breaker1 is breaker2
    
    def test_get_all_summaries(self):
        """Test getting all summaries."""
        registry = CircuitBreakerRegistry()
        
        registry.get_or_create("service_a")
        registry.get_or_create("service_b")
        
        summaries = registry.get_all_summaries()
        
        assert "service_a" in summaries
        assert "service_b" in summaries


class TestPolicyEngine:
    """Tests for PolicyEngine."""
    
    def test_default_config(self):
        """Test default configuration."""
        engine = PolicyEngine()
        
        assert engine.config.enable_budget
        assert engine.config.enable_permissions
        assert engine.config.enable_circuit_breaker
