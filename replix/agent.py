"""
Agent - High-level API for creating and running agents.

This is the main user-facing interface for the Replix framework.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Optional, Any, AsyncIterator, Callable, TypeVar

from replix.core.primitives import AgentState, Effect, ExecutionContext, StepResult
from replix.core.runtime import AgentRuntime, RuntimeConfig, RunResult
from replix.core.step import step, StepChain
from replix.core.plugin import PluginRegistry
from replix.core.resilience import RetryConfig, resilient_call, NetworkCircuitBreaker, CircuitConfig
from replix.ledger.base import Ledger
from replix.ledger.sqlite import SQLiteLedger
from replix.observe.tracer import Tracer
from replix.observe.metrics import MetricsCollector
from replix.policy.engine import PolicyEngine, PolicyConfig
from replix.policy.budget import BudgetController, BudgetLimit
from replix.providers.llm.base import LLMProvider, LLMConfig, LLMMessage, StreamChunk
from replix.providers.llm.registry import get_llm_provider
from replix.tools.registry import ToolRegistry
from replix.tools.executor import ToolExecutor
from replix.memory.base import ConversationMemory
from replix.memory.sqlite import SQLiteMemory


T = TypeVar("T")


@dataclass
class AgentConfig:
    """High-level agent configuration."""
    # Identity
    name: str = "replix-agent"
    description: str = ""
    
    # LLM Configuration
    llm_provider: str = "openai"
    llm_model: str = "gpt-4"
    llm_temperature: float = 0.7
    llm_max_tokens: int = 4096
    
    # Execution limits
    max_steps: int = 100
    max_tokens: Optional[int] = None
    max_cost_usd: Optional[float] = None
    timeout_seconds: float = 300.0
    
    # Features
    enable_tools: bool = True
    enable_memory: bool = False
    enable_tracing: bool = True
    enable_metrics: bool = True
    enable_ledger: bool = True
    enable_policy: bool = True
    
    # Paths
    ledger_path: str = "replix_ledger.db"
    memory_path: str = "replix_memory.db"
    
    # System prompt
    system_prompt: str = "You are a helpful AI assistant."
    
    # Network resilience
    retry_max_attempts: int = 3
    retry_base_delay: float = 1.0
    retry_max_delay: float = 30.0
    llm_timeout_seconds: float = 60.0
    enable_circuit_breaker: bool = True
    circuit_failure_threshold: int = 5


class Agent:
    """
    High-level agent interface.
    
    This is the main entry point for creating and using agents.
    
    Example:
        agent = Agent(
            name="my-agent",
            llm_provider="openai",
            llm_model="gpt-4",
        )
        
        @agent.tool
        async def search(query: str) -> str:
            '''Search for information.'''
            return f"Results for: {query}"
        
        result = await agent.run("What is the weather?")
    """
    
    def __init__(
        self,
        config: Optional[AgentConfig] = None,
        **kwargs: Any,
    ):
        # Build config from kwargs if not provided
        if config is None:
            config = AgentConfig(**kwargs)
        self.config = config
        
        # Initialize components
        self._llm: LLMProvider | None = None
        self._tool_registry = ToolRegistry()
        self._tool_executor = ToolExecutor(self._tool_registry)
        self._ledger: Ledger | None = None
        self._tracer: Tracer | None = None
        self._metrics: MetricsCollector | None = None
        self._policy_engine: PolicyEngine | None = None
        self._runtime: AgentRuntime | None = None
        self._memory: ConversationMemory | None = None
        
        # State
        self._initialized = False
        self._conversation_history: list[LLMMessage] = []
        self._conversation_id: str | None = None
            
        # Resilience
        self._retry_config = RetryConfig(
            max_retries=self.config.retry_max_attempts,
            base_delay=self.config.retry_base_delay,
            max_delay=self.config.retry_max_delay,
        )
        self._circuit_breaker: NetworkCircuitBreaker | None = None
        if self.config.enable_circuit_breaker:
            self._circuit_breaker = NetworkCircuitBreaker(
                "llm",
                CircuitConfig(failure_threshold=self.config.circuit_failure_threshold),
            )
    
    @property
    def name(self) -> str:
        return self.config.name
    
    @property
    def tools(self) -> ToolRegistry:
        """Access the tool registry."""
        return self._tool_registry
    
    async def initialize(self) -> None:
        """Initialize all agent components."""
        if self._initialized:
            return
        
        # Initialize LLM provider
        llm_config = LLMConfig(
            provider=self.config.llm_provider,
            model=self.config.llm_model,
            temperature=self.config.llm_temperature,
            max_tokens=self.config.llm_max_tokens,
        )
        self._llm = await get_llm_provider(llm_config)
        
        # Initialize ledger
        if self.config.enable_ledger:
            self._ledger = SQLiteLedger(self.config.ledger_path)
            await self._ledger.initialize()
        
        # Initialize tracing
        if self.config.enable_tracing:
            self._tracer = Tracer(self.config.name)
        
        # Initialize metrics
        if self.config.enable_metrics:
            self._metrics = MetricsCollector.get_instance()
            
        # Initialize memory
        if self.config.enable_memory and self._memory is None:
            self._memory = SQLiteMemory(self.config.memory_path)
        
        # Initialize policy engine
        if self.config.enable_policy:
            self._policy_engine = PolicyEngine(PolicyConfig())
            
            if self.config.max_tokens or self.config.max_cost_usd:
                budget_controller = BudgetController(
                    token_limit=BudgetLimit(self.config.max_tokens or float("inf")),
                    cost_limit=BudgetLimit(self.config.max_cost_usd or float("inf")),
                )
                self._policy_engine.set_budget_controller(budget_controller)
        
        # Initialize runtime
        runtime_config = RuntimeConfig(
            max_steps=self.config.max_steps,
            timeout_seconds=self.config.timeout_seconds,
            enable_checkpoints=self.config.enable_ledger,
        )
        self._runtime = AgentRuntime(config=runtime_config)
        
        self._initialized = True
    
    async def shutdown(self) -> None:
        """Cleanup all agent resources."""
        # NOTE: Don't shutdown _llm - it's cached in LLMProviderRegistry
        # and shared across Agent instances. Closing it corrupts the httpx client.
        if self._ledger:
            await self._ledger.shutdown()
        self._initialized = False
    
    async def __aenter__(self) -> "Agent":
        """Async context manager entry."""
        await self.initialize()
        return self
    
    async def __aexit__(self, *args: Any) -> None:
        """Async context manager exit."""
        await self.shutdown()
    
    def tool(
        self,
        name: Optional[str] = None,
        description: Optional[str] = None,
        **kwargs: Any,
    ) -> Callable[[Callable[..., T]], Any]:
        """
        Decorator to register a tool.
        
        Example:
            @agent.tool
            async def my_tool(x: int) -> int:
                return x * 2
        """
        return self._tool_registry.tool(name=name, description=description, **kwargs)
    
    async def run(
        self,
        message: str,
        context: Optional[dict[str, Any]] = None,
    ) -> str:
        """
        Run the agent with a message.
        
        Args:
            message: User message
            context: Optional context dict
        
        Returns:
            Agent response
        """
        if not self._initialized:
            await self.initialize()
        
        # Add to conversation history
        self._conversation_history.append(
            LLMMessage(role="user", content=message)
        )
        
        # Build messages
        messages = [
            LLMMessage(role="system", content=self.config.system_prompt),
            *self._conversation_history,
        ]
        
        # Get tool schemas
        tools = None
        if self.config.enable_tools and self._tool_registry.list_names():
            tools = self._tool_registry.get_schemas(format="openai")
        
        # Run LLM with network resilience
        response = await resilient_call(
            self._llm.complete,
            messages,
            tools=tools,
            retry_config=self._retry_config,
            timeout_seconds=self.config.llm_timeout_seconds,
            circuit_breaker=self._circuit_breaker,
        )
        
        # Handle tool calls
        while response.tool_calls:
            # Execute tools
            tool_results = []
            for tool_call in response.tool_calls:
                result = await self._tool_executor.execute(
                    tool_call.name,
                    tool_call.arguments,
                )
                tool_results.append({
                    "tool_call_id": tool_call.id,
                    "output": str(result.output) if result.output else str(result.error),
                })
            
            # Add assistant message with tool calls
            self._conversation_history.append(
                LLMMessage(
                    role="assistant",
                    content=response.content or "",
                    tool_calls=response.tool_calls,
                )
            )
            
            # Add tool results
            for result in tool_results:
                self._conversation_history.append(
                    LLMMessage(
                        role="tool",
                        content=result["output"],
                        tool_call_id=result["tool_call_id"],
                    )
                )
            
            # Get next response
            messages = [
                LLMMessage(role="system", content=self.config.system_prompt),
                *self._conversation_history,
            ]
            response = await resilient_call(
                self._llm.complete,
                messages,
                tools=tools,
                retry_config=self._retry_config,
                timeout_seconds=self.config.llm_timeout_seconds,
                circuit_breaker=self._circuit_breaker,
            )
        
        # Add final response to history
        assistant_response = response.content or ""
        self._conversation_history.append(
            LLMMessage(role="assistant", content=assistant_response)
        )
        
        return assistant_response
    
    async def stream_events(
        self,
        message: str,
        context: Optional[dict[str, Any]] = None,
        conversation_id: Optional[str] = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """
        Stream events from the agent execution (tokens, tool calls, etc).
        
        Yields:
            Events as dicts (type: content|tool_start|tool_end)
        """
        if not self._initialized:
            await self.initialize()
            
        # Use provided Conversation ID or internal one
        cid = conversation_id or self._conversation_id or str(uuid.uuid4())
        self._conversation_id = cid
        
        # Load history if memory enabled and history empty
        if self._memory and not self._conversation_history:
            msgs = self._memory.get_messages(cid)
            for m in msgs:
                self._conversation_history.append(LLMMessage(
                    role=m["role"],
                    content=m["content"]
                ))
        
        # Add to history
        self._conversation_history.append(
            LLMMessage(role="user", content=message)
        )
        if self._memory:
            self._memory.add_message(cid, "user", message)
        
        messages = [
            LLMMessage(role="system", content=self.config.system_prompt),
            *self._conversation_history,
        ]
        
        # Get tools
        tools = None
        if self.config.enable_tools and self._tool_registry.list_names():
            tools = self._tool_registry.get_schemas(format="openai")
            
        full_response = ""
        
        # Execution Loop
        MAX_TURNS = 5
        
        for turn in range(MAX_TURNS):
            stream_gen = self._llm.stream(messages, tools=tools)
            
            turn_response = ""
            current_tool_calls = []
            
            async for chunk in stream_gen:
                if chunk.delta:
                    turn_response += chunk.delta
                    yield {"type": "content", "delta": chunk.delta}
                
                if chunk.tool_calls:
                    current_tool_calls = chunk.tool_calls
            
            # Append assistant content/tools to history
            if turn_response or current_tool_calls:
                msg = LLMMessage(
                    role="assistant", 
                    content=turn_response if turn_response else None,
                    tool_calls=current_tool_calls
                )
                self._conversation_history.append(msg)
                messages.append(msg)
                
                full_response += turn_response
            
            # If no tools, done
            if not current_tool_calls:
                break
                
            # Execute tools
            for tc in current_tool_calls:
                yield {"type": "tool_start", "tool": tc.name, "input": tc.arguments}
                
                try:
                    result = await self._tool_executor.execute(tc.name, tc.arguments)
                    output = str(result.output) if result.output else str(result.error)
                except Exception as e:
                    output = f"Error: {e}"
                
                yield {"type": "tool_end", "tool": tc.name, "output": output, "input": tc.arguments}
                
                # Append tool result
                result_msg = LLMMessage.tool_result(tc.id, output)
                self._conversation_history.append(result_msg)
                messages.append(result_msg)
                
                if self._memory:
                    self._memory.add_event(cid, "tool_call", {
                        "tool": tc.name, "input": tc.arguments, "output": output
                    })
        
        # Save final assistant response
        if self._memory:
            self._memory.add_message(cid, "assistant", full_response)

    async def stream(
        self,
        message: str,
        context: Optional[dict[str, Any]] = None,
    ) -> AsyncIterator[str]:
        """
        Stream the agent response (content only).
        
        This is a convenience wrapper around stream_events() that only yields text.
        """
        async for event in self.stream_events(message, context):
            if event["type"] == "content":
                yield event["delta"]
    
    def clear_history(self) -> None:
        """Clear conversation history."""
        self._conversation_history.clear()
    
    def get_history(self) -> list[LLMMessage]:
        """Get conversation history."""
        return self._conversation_history.copy()


# =============================================================================
# Builder Pattern
# =============================================================================

class AgentBuilder:
    """
    Builder for creating agents with fluent interface.
    
    Example:
        agent = (
            AgentBuilder()
            .name("my-agent")
            .model("gpt-4")
            .with_tools()
            .with_memory()
            .build()
        )
    """
    
    def __init__(self):
        self._config = AgentConfig()
        self._tools: list[Any] = []
    
    def name(self, name: str) -> "AgentBuilder":
        """Set agent name."""
        self._config.name = name
        return self
    
    def description(self, desc: str) -> "AgentBuilder":
        """Set agent description."""
        self._config.description = desc
        return self
    
    def provider(self, provider: str) -> "AgentBuilder":
        """Set LLM provider."""
        self._config.llm_provider = provider
        return self
    
    def model(self, model: str) -> "AgentBuilder":
        """Set LLM model."""
        self._config.llm_model = model
        return self
    
    def temperature(self, temp: float) -> "AgentBuilder":
        """Set temperature."""
        self._config.llm_temperature = temp
        return self
    
    def max_tokens(self, tokens: int) -> "AgentBuilder":
        """Set max tokens per request."""
        self._config.llm_max_tokens = tokens
        return self
    
    def max_steps(self, steps: int) -> "AgentBuilder":
        """Set max execution steps."""
        self._config.max_steps = steps
        return self
    
    def budget(
        self,
        max_tokens: Optional[int] = None,
        max_cost_usd: Optional[float] = None,
    ) -> "AgentBuilder":
        """Set budget limits."""
        self._config.max_tokens = max_tokens
        self._config.max_cost_usd = max_cost_usd
        return self
    
    def system_prompt(self, prompt: str) -> "AgentBuilder":
        """Set system prompt."""
        self._config.system_prompt = prompt
        return self
    
    def with_tools(self, enable: bool = True) -> "AgentBuilder":
        """Enable/disable tools."""
        self._config.enable_tools = enable
        return self
    
    def with_memory(self, enable: bool = True) -> "AgentBuilder":
        """Enable/disable memory."""
        self._config.enable_memory = enable
        return self
    
    def with_tracing(self, enable: bool = True) -> "AgentBuilder":
        """Enable/disable tracing."""
        self._config.enable_tracing = enable
        return self
    
    def with_ledger(
        self,
        enable: bool = True,
        path: str = "replix_ledger.db",
    ) -> "AgentBuilder":
        """Enable/disable ledger."""
        self._config.enable_ledger = enable
        self._config.ledger_path = path
        return self
    
    def add_tool(self, tool: Any) -> "AgentBuilder":
        """Add a tool to register after build."""
        self._tools.append(tool)
        return self
    
    def build(self) -> Agent:
        """Build the agent."""
        agent = Agent(self._config)
        
        # Register tools
        for tool in self._tools:
            agent.tools.register(tool)
        
        return agent


def create_agent(**kwargs: Any) -> Agent:
    """
    Convenience function to create an agent.
    
    Example:
        agent = create_agent(
            name="my-agent",
            llm_model="gpt-4",
        )
    """
    return Agent(**kwargs)
