"""
Agent runtime - the main execution engine.

Orchestrates state management, effect execution, and observability.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, AsyncGenerator, Callable, Optional, TypeVar

from pydantic import BaseModel

from replix.core.exceptions import (
    BudgetExceededError,
    MaxStepsExceededError,
    ReplixError,
    StepError,
)
from replix.core.plugin import MiddlewareChain, MiddlewareContext, ProviderConfig
from replix.core.primitives import (
    AgentState,
    BudgetConfig,
    BudgetUsage,
    Effect,
    EffectResult,
    EffectStatus,
    EffectType,
    ExecutionContext,
    LLMMessage,
    StepResult,
)
from replix.core.step import Step


T = TypeVar("T")


# =============================================================================
# Runtime Configuration
# =============================================================================

class RuntimeConfig(BaseModel):
    """Configuration for the agent runtime."""
    
    # Execution limits
    max_steps: int = 100
    max_concurrent_effects: int = 10
    step_timeout_seconds: Optional[float] = None
    
    # Budget configuration
    budget: BudgetConfig = BudgetConfig()
    
    # Retry configuration
    retry_count: int = 3
    retry_delay_seconds: float = 1.0
    retry_exponential_backoff: bool = True
    
    # Observability
    enable_tracing: bool = True
    enable_metrics: bool = True
    trace_effects: bool = True
    
    # Checkpointing
    checkpoint_interval: int = 5  # Checkpoint every N steps
    
    class Config:
        """Pydantic model configuration."""
        arbitrary_types_allowed = True


# =============================================================================
# Driver Interface
# =============================================================================

class Driver:
    """
    Base class for effect drivers.
    
    Drivers execute effects and return results.
    Each effect type has a corresponding driver.
    """
    
    def __init__(self, config: Optional[ProviderConfig] = None):
        self.config = config or ProviderConfig(name=self.__class__.__name__)
        self._initialized = False
    
    @property
    def supports(self) -> list[EffectType]:
        """Effect types this driver can handle."""
        return []
    
    async def initialize(self) -> None:
        """Initialize the driver."""
        self._initialized = True
    
    async def shutdown(self) -> None:
        """Cleanup driver resources."""
        pass
    
    async def execute(
        self,
        effect: Effect,
        context: ExecutionContext,
    ) -> EffectResult[Any]:
        """Execute an effect and return the result."""
        raise NotImplementedError
    
    def can_handle(self, effect: Effect) -> bool:
        """Check if this driver can handle the effect."""
        return effect.effect_type in self.supports


class DriverRegistry:
    """Registry for effect drivers."""
    
    def __init__(self):
        self._drivers: dict[EffectType, list[Driver]] = {
            effect_type: [] for effect_type in EffectType
        }
    
    def register(self, driver: Driver) -> None:
        """Register a driver."""
        for effect_type in driver.supports:
            self._drivers[effect_type].append(driver)
    
    def get_driver(self, effect: Effect) -> Optional[Driver]:
        """Get a driver that can handle the effect."""
        drivers = self._drivers.get(effect.effect_type, [])
        for driver in drivers:
            if driver.can_handle(effect):
                return driver
        return None
    
    async def initialize_all(self) -> None:
        """Initialize all registered drivers."""
        for drivers in self._drivers.values():
            for driver in drivers:
                if not driver._initialized:
                    await driver.initialize()
    
    async def shutdown_all(self) -> None:
        """Shutdown all drivers."""
        for drivers in self._drivers.values():
            for driver in drivers:
                await driver.shutdown()


# =============================================================================
# Run Result
# =============================================================================

@dataclass
class RunMetrics:
    """Metrics collected during a run."""
    total_steps: int = 0
    total_effects: int = 0
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    total_duration_seconds: float = 0.0
    failed_effects: int = 0
    retried_effects: int = 0


@dataclass
class RunResult:
    """Result of an agent run."""
    run_id: str
    success: bool
    output: Any = None
    error: Optional[ReplixError] = None
    final_state: Optional[AgentState] = None
    metrics: RunMetrics = field(default_factory=RunMetrics)
    traces: list[dict[str, Any]] = field(default_factory=list)


# =============================================================================
# Agent Runtime
# =============================================================================

class AgentRuntime:
    """
    Main runtime engine for executing agents.
    
    Handles:
    - State management and transitions
    - Effect dispatching to drivers
    - Budget and policy enforcement
    - Observability and tracing
    - Checkpointing and recovery
    """
    
    def __init__(
        self,
        config: Optional[RuntimeConfig] = None,
        driver_registry: Optional[DriverRegistry] = None,
    ):
        self.config = config or RuntimeConfig()
        self.drivers = driver_registry or DriverRegistry()
        self.middleware = MiddlewareChain()
        
        self._ledger: Any = None  # Injected ledger
        self._observers: list[Callable[[str, dict[str, Any]], None]] = []
        self._checkpoints: dict[str, list[AgentState]] = {}
    
    async def initialize(self) -> None:
        """Initialize the runtime and all drivers."""
        await self.drivers.initialize_all()
    
    async def shutdown(self) -> None:
        """Shutdown the runtime and all drivers."""
        await self.drivers.shutdown_all()
    
    def set_ledger(self, ledger: Any) -> None:
        """Set the ledger for event persistence."""
        self._ledger = ledger
    
    def add_observer(
        self,
        callback: Callable[[str, dict[str, Any]], None],
    ) -> None:
        """Add an observer for runtime events."""
        self._observers.append(callback)
    
    def _emit(self, event: str, data: dict[str, Any]) -> None:
        """Emit an event to all observers."""
        for observer in self._observers:
            try:
                observer(event, data)
            except Exception:
                pass  # Don't let observers break execution
    
    async def run(
        self,
        step_fn: Step | Callable[..., StepResult],
        initial_state: Optional[AgentState] = None,
        initial_input: Any = None,
        context: Optional[ExecutionContext] = None,
    ) -> RunResult:
        """
        Execute an agent run.
        
        Args:
            step_fn: The step function to execute
            initial_state: Starting state (or create new)
            initial_input: Initial input to the step
            context: Execution context (or create new)
        
        Returns:
            RunResult with success status, output, and metrics
        """
        # Initialize state and context
        state = initial_state or AgentState()
        ctx = context or ExecutionContext(
            budget=self.config.budget,
        )
        
        run_id = state.run_id
        metrics = RunMetrics()
        traces: list[dict[str, Any]] = []
        start_time = time.time()
        
        self._emit("run.started", {"run_id": run_id})
        
        try:
            current_input = initial_input
            
            while True:
                # Check budget
                if not ctx.is_within_budget():
                    raise BudgetExceededError(
                        "combined",
                        self.config.max_steps,
                        ctx.usage.steps_taken,
                    )
                
                # Check max steps
                if state.step_count >= self.config.max_steps:
                    raise MaxStepsExceededError(self.config.max_steps)
                
                # Execute step
                self._emit("step.started", {
                    "run_id": run_id,
                    "step": state.step_count,
                })
                
                try:
                    result = await self._execute_step(
                        step_fn, state, current_input, ctx
                    )
                except Exception as e:
                    raise StepError(state.step_count, e)
                
                metrics.total_steps += 1
                ctx.add_step()
                
                # Log step to ledger
                if self._ledger:
                    await self._log_step(run_id, state, result)
                
                # Checkpoint if needed
                if state.step_count % self.config.checkpoint_interval == 0:
                    await self._checkpoint(run_id, result.new_state)
                
                # Execute effects
                effect_results = await self._execute_effects(
                    result.effects, ctx, metrics
                )
                
                # Update state
                state = result.new_state
                
                # Determine next input from effect results
                if effect_results:
                    last_result = effect_results[-1]
                    if last_result.is_success:
                        current_input = last_result.output
                
                self._emit("step.completed", {
                    "run_id": run_id,
                    "step": state.step_count,
                    "effects": len(result.effects),
                })
                
                # Check if we should continue
                if not result.should_continue:
                    metrics.total_duration_seconds = time.time() - start_time
                    
                    self._emit("run.completed", {
                        "run_id": run_id,
                        "output": result.final_output,
                        "metrics": metrics,
                    })
                    
                    return RunResult(
                        run_id=run_id,
                        success=True,
                        output=result.final_output,
                        final_state=state,
                        metrics=metrics,
                        traces=traces,
                    )
        
        except ReplixError as e:
            metrics.total_duration_seconds = time.time() - start_time
            
            self._emit("run.failed", {
                "run_id": run_id,
                "error": str(e),
            })
            
            return RunResult(
                run_id=run_id,
                success=False,
                error=e,
                final_state=state,
                metrics=metrics,
                traces=traces,
            )
        
        except Exception as e:
            metrics.total_duration_seconds = time.time() - start_time
            
            self._emit("run.failed", {
                "run_id": run_id,
                "error": str(e),
            })
            
            return RunResult(
                run_id=run_id,
                success=False,
                error=ReplixError(str(e)),
                final_state=state,
                metrics=metrics,
                traces=traces,
            )
    
    async def _execute_step(
        self,
        step_fn: Step | Callable[..., StepResult],
        state: AgentState,
        input_data: Any,
        context: ExecutionContext,
    ) -> StepResult:
        """Execute a single step with middleware."""
        
        async def final_handler(ctx: MiddlewareContext) -> StepResult:
            if isinstance(step_fn, Step):
                return await step_fn(state, ctx.request, context)
            else:
                result = step_fn(state, ctx.request, context)
                if asyncio.iscoroutine(result):
                    return await result
                return result
        
        middleware_ctx = MiddlewareContext(
            request=input_data,
            metadata={"state": state, "context": context},
        )
        
        return await self.middleware.execute(middleware_ctx, final_handler)
    
    async def _execute_effects(
        self,
        effects: list[Effect],
        context: ExecutionContext,
        metrics: RunMetrics,
    ) -> list[EffectResult[Any]]:
        """Execute a list of effects."""
        results: list[EffectResult[Any]] = []
        
        # Execute effects with concurrency limit
        semaphore = asyncio.Semaphore(self.config.max_concurrent_effects)
        
        async def execute_one(effect: Effect) -> EffectResult[Any]:
            async with semaphore:
                return await self._execute_single_effect(effect, context, metrics)
        
        tasks = [execute_one(effect) for effect in effects]
        results = await asyncio.gather(*tasks, return_exceptions=False)
        
        return results
    
    async def _execute_single_effect(
        self,
        effect: Effect,
        context: ExecutionContext,
        metrics: RunMetrics,
    ) -> EffectResult[Any]:
        """Execute a single effect with retry logic."""
        driver = self.drivers.get_driver(effect)
        
        if driver is None:
            return EffectResult(
                effect_id=effect.id,
                status=EffectStatus.FAILED,
                error=f"No driver found for effect type: {effect.effect_type}",
            )
        
        metrics.total_effects += 1
        last_error: Optional[str] = None
        
        for attempt in range(self.config.retry_count + 1):
            try:
                result = await driver.execute(effect, context)
                
                # Update metrics from result
                if result.metadata:
                    if "tokens" in result.metadata:
                        metrics.total_tokens += result.metadata["tokens"]
                        context.add_tokens(result.metadata["tokens"])
                    if "cost" in result.metadata:
                        metrics.total_cost_usd += result.metadata["cost"]
                
                # Log to ledger
                if self._ledger:
                    await self._log_effect(effect, result)
                
                return result
            
            except Exception as e:
                last_error = str(e)
                metrics.retried_effects += 1
                
                if attempt < self.config.retry_count:
                    delay = self.config.retry_delay_seconds
                    if self.config.retry_exponential_backoff:
                        delay *= 2 ** attempt
                    await asyncio.sleep(delay)
        
        metrics.failed_effects += 1
        return EffectResult(
            effect_id=effect.id,
            status=EffectStatus.FAILED,
            error=last_error,
        )
    
    async def _checkpoint(self, run_id: str, state: AgentState) -> None:
        """Create a checkpoint of the current state."""
        if run_id not in self._checkpoints:
            self._checkpoints[run_id] = []
        self._checkpoints[run_id].append(state)
        
        if self._ledger:
            await self._ledger.checkpoint(run_id, state)
        
        self._emit("checkpoint.created", {
            "run_id": run_id,
            "step": state.step_count,
        })
    
    async def resume(
        self,
        run_id: str,
        step_fn: Step | Callable[..., StepResult],
        from_checkpoint: Optional[int] = None,
    ) -> RunResult:
        """
        Resume a run from a checkpoint.
        
        Args:
            run_id: The run ID to resume
            step_fn: The step function to execute
            from_checkpoint: Checkpoint index (None = latest)
        
        Returns:
            RunResult from the resumed run
        """
        checkpoints = self._checkpoints.get(run_id, [])
        
        if not checkpoints and self._ledger:
            checkpoints = await self._ledger.get_checkpoints(run_id)
        
        if not checkpoints:
            raise ValueError(f"No checkpoints found for run: {run_id}")
        
        idx = from_checkpoint if from_checkpoint is not None else -1
        state = checkpoints[idx]
        
        self._emit("run.resumed", {
            "run_id": run_id,
            "from_step": state.step_count,
        })
        
        return await self.run(step_fn, initial_state=state)
    
    async def _log_step(
        self,
        run_id: str,
        state: AgentState,
        result: StepResult,
    ) -> None:
        """Log a step to the ledger."""
        if self._ledger:
            await self._ledger.append({
                "type": "step",
                "run_id": run_id,
                "step": state.step_count,
                "effects": [e.model_dump() for e in result.effects],
                "should_continue": result.should_continue,
            })
    
    async def _log_effect(
        self,
        effect: Effect,
        result: EffectResult[Any],
    ) -> None:
        """Log an effect execution to the ledger."""
        if self._ledger:
            await self._ledger.append({
                "type": "effect",
                "effect_id": effect.id,
                "effect_type": effect.effect_type.value,
                "status": result.status.value,
                "output": result.output,
                "error": result.error,
                "duration_ms": result.duration_ms,
            })
    
    @asynccontextmanager
    async def managed_run(
        self,
        step_fn: Step | Callable[..., StepResult],
        **kwargs: Any,
    ) -> AsyncGenerator[RunResult, None]:
        """
        Context manager for a managed run.
        
        Ensures proper cleanup even on errors.
        """
        await self.initialize()
        try:
            result = await self.run(step_fn, **kwargs)
            yield result
        finally:
            await self.shutdown()


# =============================================================================
# Streaming Runtime
# =============================================================================

@dataclass
class StreamEvent:
    """An event emitted during streaming execution."""
    event_type: str
    data: dict[str, Any]
    timestamp: float = field(default_factory=time.time)


class StreamingRuntime(AgentRuntime):
    """
    Runtime that supports streaming of events during execution.
    
    Useful for real-time UI updates and monitoring.
    """
    
    async def stream(
        self,
        step_fn: Step | Callable[..., StepResult],
        initial_state: Optional[AgentState] = None,
        initial_input: Any = None,
        context: Optional[ExecutionContext] = None,
    ) -> AsyncGenerator[StreamEvent, None]:
        """
        Stream events during execution.
        
        Yields StreamEvent objects as the run progresses.
        """
        event_queue: asyncio.Queue[StreamEvent] = asyncio.Queue()
        
        def emit_to_queue(event: str, data: dict[str, Any]) -> None:
            event_queue.put_nowait(StreamEvent(
                event_type=event,
                data=data,
            ))
        
        self.add_observer(emit_to_queue)
        
        # Start run in background
        run_task = asyncio.create_task(
            self.run(step_fn, initial_state, initial_input, context)
        )
        
        try:
            while not run_task.done():
                try:
                    event = await asyncio.wait_for(
                        event_queue.get(),
                        timeout=0.1,
                    )
                    yield event
                except asyncio.TimeoutError:
                    continue
            
            # Drain remaining events
            while not event_queue.empty():
                yield event_queue.get_nowait()
            
            # Yield final result
            result = await run_task
            yield StreamEvent(
                event_type="run.result",
                data={"result": result},
            )
        
        finally:
            if not run_task.done():
                run_task.cancel()
