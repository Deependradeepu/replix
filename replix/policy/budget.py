"""
Budget Controller - token and cost budget management.

Tracks and enforces budget limits for agent execution.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from typing import Optional, Any


@dataclass
class BudgetLimit:
    """A budget limit configuration."""
    max_value: float
    window_seconds: Optional[float] = None  # None = lifetime
    
    @classmethod
    def unlimited(cls) -> "BudgetLimit":
        return cls(max_value=float("inf"))


@dataclass
class BudgetUsage:
    """Current budget usage."""
    tokens: int = 0
    cost_usd: float = 0.0
    requests: int = 0
    last_reset: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass
class BudgetCheckResult:
    """Result of a budget check."""
    allowed: bool
    violations: list[str] = field(default_factory=list)
    remaining: dict[str, float] = field(default_factory=dict)


class BudgetController:
    """
    Controls budget usage for agent execution.
    
    Tracks:
    - Token usage
    - Cost in USD
    - Request count
    - Time-windowed limits
    """
    
    def __init__(
        self,
        token_limit: Optional[BudgetLimit] = None,
        cost_limit: Optional[BudgetLimit] = None,
        request_limit: Optional[BudgetLimit] = None,
    ):
        self.token_limit = token_limit or BudgetLimit.unlimited()
        self.cost_limit = cost_limit or BudgetLimit.unlimited()
        self.request_limit = request_limit or BudgetLimit.unlimited()
        
        self._usage = BudgetUsage()
        self._window_usage: dict[str, list[tuple[datetime, float]]] = {
            "tokens": [],
            "cost": [],
            "requests": [],
        }
    
    @property
    def usage(self) -> BudgetUsage:
        """Get current usage."""
        return self._usage
    
    def _get_window_usage(self, key: str, window_seconds: float) -> float:
        """Get usage within a time window."""
        cutoff = datetime.now(timezone.utc) - timedelta(seconds=window_seconds)
        entries = self._window_usage[key]
        
        # Clean old entries
        entries[:] = [(t, v) for t, v in entries if t > cutoff]
        
        return sum(v for _, v in entries)
    
    def record_usage(
        self,
        tokens: int = 0,
        cost: float = 0.0,
        requests: int = 1,
    ) -> None:
        """Record usage."""
        now = datetime.now(timezone.utc)
        
        self._usage.tokens += tokens
        self._usage.cost_usd += cost
        self._usage.requests += requests
        
        # Record for windowed tracking
        if tokens > 0:
            self._window_usage["tokens"].append((now, tokens))
        if cost > 0:
            self._window_usage["cost"].append((now, cost))
        if requests > 0:
            self._window_usage["requests"].append((now, requests))
    
    async def check(self, context: Any = None) -> BudgetCheckResult:
        """Check if within budget."""
        result = BudgetCheckResult(allowed=True)
        
        # Token limit
        if self.token_limit.window_seconds:
            window_tokens = self._get_window_usage(
                "tokens", self.token_limit.window_seconds
            )
            if window_tokens >= self.token_limit.max_value:
                result.allowed = False
                result.violations.append(
                    f"Token limit exceeded: {window_tokens}/{self.token_limit.max_value}"
                )
            result.remaining["tokens"] = self.token_limit.max_value - window_tokens
        else:
            if self._usage.tokens >= self.token_limit.max_value:
                result.allowed = False
                result.violations.append(
                    f"Token limit exceeded: {self._usage.tokens}/{self.token_limit.max_value}"
                )
            result.remaining["tokens"] = self.token_limit.max_value - self._usage.tokens
        
        # Cost limit
        if self.cost_limit.window_seconds:
            window_cost = self._get_window_usage(
                "cost", self.cost_limit.window_seconds
            )
            if window_cost >= self.cost_limit.max_value:
                result.allowed = False
                result.violations.append(
                    f"Cost limit exceeded: ${window_cost:.4f}/${self.cost_limit.max_value}"
                )
            result.remaining["cost"] = self.cost_limit.max_value - window_cost
        else:
            if self._usage.cost_usd >= self.cost_limit.max_value:
                result.allowed = False
                result.violations.append(
                    f"Cost limit exceeded: ${self._usage.cost_usd:.4f}/${self.cost_limit.max_value}"
                )
            result.remaining["cost"] = self.cost_limit.max_value - self._usage.cost_usd
        
        # Request limit
        if self.request_limit.window_seconds:
            window_requests = self._get_window_usage(
                "requests", self.request_limit.window_seconds
            )
            if window_requests >= self.request_limit.max_value:
                result.allowed = False
                result.violations.append(
                    f"Request limit exceeded: {window_requests}/{self.request_limit.max_value}"
                )
        
        return result
    
    def reset(self) -> None:
        """Reset all usage counters."""
        self._usage = BudgetUsage()
        self._window_usage = {"tokens": [], "cost": [], "requests": []}
    
    def get_summary(self) -> dict[str, Any]:
        """Get budget summary."""
        return {
            "usage": {
                "tokens": self._usage.tokens,
                "cost_usd": self._usage.cost_usd,
                "requests": self._usage.requests,
            },
            "limits": {
                "tokens": self.token_limit.max_value,
                "cost_usd": self.cost_limit.max_value,
                "requests": self.request_limit.max_value,
            },
            "remaining": {
                "tokens": max(0, self.token_limit.max_value - self._usage.tokens),
                "cost_usd": max(0, self.cost_limit.max_value - self._usage.cost_usd),
            },
        }
