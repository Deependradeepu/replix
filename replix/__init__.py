"""
Replix - Production-grade Event-Sourced Agent Framework.

A minimal yet powerful framework for building LLM agents with:
- Deterministic replay and debugging
- Strong observability and tracing
- Strict tool contracts with validation
- Pluggable providers (LLM, Memory, Ledger)
- Production-ready defaults
"""

__version__ = "0.1.0"

# Core primitives
from replix.core.primitives import (
    AgentState,
    Effect,
    EffectType,
    EffectResult,
    EffectStatus,
    LLMEffect,
    ToolEffect,
    HumanEffect,
    MemoryEffect,
    EmitEffect,
    StepResult,
    ExecutionContext,
    BudgetConfig,
    BudgetUsage,
)

# Core runtime
from replix.core.runtime import (
    AgentRuntime,
    StreamingRuntime,
    RuntimeConfig,
    RunResult,
    RunMetrics,
)

# Step abstraction
from replix.core.step import (
    step,
    Step,
    StepChain,
    ReActStep,
)

# Plugin system
from replix.core.plugin import (
    Plugin,
    PluginType,
    PluginRegistry,
    Provider,
    ProviderConfig,
    Middleware,
    MiddlewareChain,
)

# Exceptions
from replix.core.exceptions import (
    ReplixError,
    ProviderError,
    LLMError,
    ToolError,
    MemoryError,
    PolicyError,
    RuntimeError,
    LedgerError,
    MCPError,
)

# High-level API
from replix.agent import (
    Agent,
    AgentBuilder,
    AgentConfig,
    create_agent,
)

# Tools
from replix.tools import (
    tool,
    Tool,
    ToolParameter,
    ToolRegistry,
    ToolExecutor,
)

# All exports
__all__ = [
    # Version
    "__version__",
    # Primitives
    "AgentState",
    "Effect",
    "EffectType",
    "EffectResult",
    "EffectStatus",
    "LLMEffect",
    "ToolEffect",
    "HumanEffect",
    "MemoryEffect",
    "EmitEffect",
    "StepResult",
    "ExecutionContext",
    "BudgetConfig",
    "BudgetUsage",
    # Runtime
    "AgentRuntime",
    "StreamingRuntime",
    "RuntimeConfig",
    "RunResult",
    "RunMetrics",
    # Steps
    "step",
    "Step",
    "StepChain",
    "ReActStep",
    # Plugins
    "Plugin",
    "PluginType",
    "PluginRegistry",
    "Provider",
    "ProviderConfig",
    "Middleware",
    "MiddlewareChain",
    # Exceptions
    "ReplixError",
    "ProviderError",
    "LLMError",
    "ToolError",
    "MemoryError",
    "PolicyError",
    "RuntimeError",
    "LedgerError",
    "MCPError",
    # High-level API
    "Agent",
    "AgentBuilder",
    "AgentConfig",
    "create_agent",
    # Tools
    "tool",
    "Tool",
    "ToolParameter",
    "ToolRegistry",
    "ToolExecutor",
]
