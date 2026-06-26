"""
Core primitives for the Replix agent framework.

This module defines the fundamental data structures that form the kernel:
- AgentState: Immutable agent context
- Effect: Declarative side effects
- StepResult: Step execution output
- ExecutionContext: Runtime context with tracing and budget
"""

from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, Generic, List, Literal, Optional, Set, TypeVar, Union

from pydantic import BaseModel, Field


# =============================================================================
# Enums
# =============================================================================

class EffectType(str, Enum):
    """Types of effects that can be produced by steps."""
    LLM = "llm"
    TOOL = "tool"
    HUMAN = "human"
    MEMORY = "memory"
    EMIT = "emit"


class EffectStatus(str, Enum):
    """Status of effect execution."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


# =============================================================================
# Base Effect and Result Types
# =============================================================================

class Effect(BaseModel, ABC):
    """
    Base class for all effects.
    
    Effects are declarative descriptions of side effects that steps want
    to perform. They are executed by drivers and logged to the ledger.
    """
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    effect_type: EffectType
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: Dict[str, Any] = Field(default_factory=dict)
    
    @abstractmethod
    def get_description(self) -> str:
        """Human-readable description of the effect."""
        pass


T = TypeVar("T")


class EffectResult(BaseModel, Generic[T]):
    """Result of executing an effect."""
    effect_id: str
    status: EffectStatus
    output: Optional[T] = None
    error: Optional[str] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    
    @property
    def is_success(self) -> bool:
        return self.status == EffectStatus.COMPLETED and self.error is None
    
    @property
    def duration_ms(self) -> Optional[float]:
        if self.started_at and self.completed_at:
            return (self.completed_at - self.started_at).total_seconds() * 1000
        return None


# =============================================================================
# Specific Effect Types
# =============================================================================

class LLMMessage(BaseModel):
    """A message in an LLM conversation."""
    role: Literal["system", "user", "assistant", "tool"]
    content: str
    name: Optional[str] = None
    tool_call_id: Optional[str] = None


class LLMEffect(Effect):
    """
    Effect to call an LLM provider.
    
    Stores all parameters needed for deterministic replay.
    """
    effect_type: EffectType = EffectType.LLM
    model: str
    messages: List[LLMMessage]
    temperature: float = 0.7
    max_tokens: Optional[int] = None
    tools: Optional[List[Dict[str, Any]]] = None
    tool_choice: Optional[Union[str, Dict[str, Any]]] = None
    response_format: Optional[Dict[str, Any]] = None
    
    def get_description(self) -> str:
        return f"LLM call to {self.model} with {len(self.messages)} messages"


class ToolEffect(Effect):
    """Effect to call a registered tool."""
    effect_type: EffectType = EffectType.TOOL
    tool_name: str
    arguments: Dict[str, Any]
    tool_schema: Optional[Dict[str, Any]] = None  # Renamed from 'schema' to avoid shadowing
    
    def get_description(self) -> str:
        return f"Tool call: {self.tool_name}"


class HumanEffect(Effect):
    """Effect to wait for human input."""
    effect_type: EffectType = EffectType.HUMAN
    question: str
    options: Optional[List[str]] = None
    timeout_seconds: Optional[float] = None
    default: Optional[str] = None
    
    def get_description(self) -> str:
        return f"Human input: {self.question[:50]}..."


class MemoryOperation(str, Enum):
    """Types of memory operations."""
    STORE = "store"
    RETRIEVE = "retrieve"
    DELETE = "delete"
    SEARCH = "search"


class MemoryEffect(Effect):
    """Effect for memory operations."""
    effect_type: EffectType = EffectType.MEMORY
    operation: MemoryOperation
    key: Optional[str] = None
    value: Any = None
    query: Optional[str] = None
    
    def get_description(self) -> str:
        return f"Memory {self.operation.value}: {self.key or self.query}"


class EmitEffect(Effect):
    """Effect to emit an event for external consumption."""
    effect_type: EffectType = EffectType.EMIT
    event_name: str
    payload: Dict[str, Any]
    
    def get_description(self) -> str:
        return f"Emit event: {self.event_name}"


# =============================================================================
# Agent State
# =============================================================================

class AgentState(BaseModel):
    """
    Immutable agent state.
    
    Contains all context needed for an agent step to execute.
    State transitions are always explicit and logged.
    """
    run_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    step_count: int = 0
    messages: List[LLMMessage] = Field(default_factory=list)
    memory: Dict[str, Any] = Field(default_factory=dict)
    goals: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    
    def with_message(self, message: LLMMessage) -> "AgentState":
        """Return new state with an added message."""
        return self.model_copy(update={
            "messages": [*self.messages, message],
            "step_count": self.step_count + 1,
        })
    
    def with_memory(self, key: str, value: Any) -> "AgentState":
        """Return new state with updated memory."""
        return self.model_copy(update={
            "memory": {**self.memory, key: value},
        })
    
    def with_goal(self, goal: str) -> "AgentState":
        """Return new state with an added goal."""
        return self.model_copy(update={
            "goals": [*self.goals, goal],
        })


# =============================================================================
# Step Result
# =============================================================================

class StepResult(BaseModel):
    """
    Result of executing a step.
    
    Contains the new state and any effects to execute.
    This is the fundamental unit of the agent execution model.
    """
    new_state: AgentState
    effects: List[Effect] = Field(default_factory=list)
    should_continue: bool = True
    final_output: Any = None
    
    @classmethod
    def done(cls, state: AgentState, output: Any = None) -> "StepResult":
        """Create a final step result that stops execution."""
        return cls(
            new_state=state,
            effects=[],
            should_continue=False,
            final_output=output,
        )
    
    @classmethod
    def continue_with(
        cls, 
        state: AgentState, 
        effects: Optional[List[Effect]] = None
    ) -> "StepResult":
        """Create a step result that continues execution."""
        return cls(
            new_state=state,
            effects=effects or [],
            should_continue=True,
        )


# =============================================================================
# Execution Context
# =============================================================================

@dataclass
class BudgetConfig:
    """Budget configuration for execution."""
    max_tokens: Optional[int] = None
    max_cost_usd: Optional[float] = None
    max_steps: int = 100
    max_duration_seconds: Optional[float] = None


@dataclass
class BudgetUsage:
    """Current budget usage."""
    tokens_used: int = 0
    cost_usd: float = 0.0
    steps_taken: int = 0
    duration_seconds: float = 0.0


class ExecutionContext(BaseModel):
    """
    Runtime context for agent execution.
    
    Provides tracing, budget tracking, and capability control.
    """
    trace_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    parent_span_id: Optional[str] = None
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    usage: BudgetUsage = Field(default_factory=BudgetUsage)
    capabilities: Set[str] = Field(default_factory=set)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    
    model_config = {"arbitrary_types_allowed": True}
    
    def is_within_budget(self) -> bool:
        """Check if execution is within budget limits."""
        if self.budget.max_tokens and self.usage.tokens_used >= self.budget.max_tokens:
            return False
        if self.budget.max_cost_usd and self.usage.cost_usd >= self.budget.max_cost_usd:
            return False
        if self.usage.steps_taken >= self.budget.max_steps:
            return False
        if (self.budget.max_duration_seconds and 
            self.usage.duration_seconds >= self.budget.max_duration_seconds):
            return False
        return True
    
    def has_capability(self, capability: str) -> bool:
        """Check if a capability is granted."""
        return capability in self.capabilities or "*" in self.capabilities
    
    def add_tokens(self, count: int, cost: float = 0.0) -> None:
        """Record token usage."""
        self.usage.tokens_used += count
        self.usage.cost_usd += cost
    
    def add_step(self) -> None:
        """Record a step taken."""
        self.usage.steps_taken += 1
