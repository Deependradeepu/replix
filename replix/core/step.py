"""
Step executor - the heart of the agent execution model.

A step is a pure function: (state, input) -> (new_state, effects[])
This module provides the @step decorator and execution utilities.
"""

from __future__ import annotations

import asyncio
import functools
import inspect
import time
from typing import Any, Awaitable, Callable, List, Optional, Tuple, TypeVar

try:
    from typing import ParamSpec
except ImportError:
    from typing_extensions import ParamSpec

from pydantic import BaseModel

from replix.core.primitives import (
    AgentState,
    Effect,
    EffectResult,
    ExecutionContext,
    StepResult,
)


P = ParamSpec("P")
T = TypeVar("T")


class StepMetadata(BaseModel):
    """Metadata about a step for tracing and debugging."""
    name: str
    description: Optional[str] = None
    version: str = "1.0.0"
    tags: List[str] = []
    timeout_seconds: Optional[float] = None
    retry_count: int = 0
    

class StepTrace(BaseModel):
    """Trace information for a step execution."""
    step_name: str
    step_number: int
    started_at: float
    completed_at: Optional[float] = None
    duration_ms: Optional[float] = None
    input_summary: Optional[str] = None
    output_summary: Optional[str] = None
    effects_count: int = 0
    error: Optional[str] = None


StepFunction = Callable[[AgentState, Any, ExecutionContext], Awaitable[StepResult]]


class Step:
    """
    Wrapper around a step function with metadata and execution utilities.
    
    Steps are the fundamental building blocks of agent behavior.
    Each step transforms state and produces effects.
    """
    
    def __init__(
        self,
        func: StepFunction,
        metadata: StepMetadata,
    ):
        self.func = func
        self.metadata = metadata
        self._traces: List[StepTrace] = []
        functools.update_wrapper(self, func)
    
    async def __call__(
        self,
        state: AgentState,
        input_data: Any,
        context: ExecutionContext,
    ) -> StepResult:
        """Execute the step with tracing."""
        trace = StepTrace(
            step_name=self.metadata.name,
            step_number=state.step_count,
            started_at=time.time(),
            input_summary=self._summarize(input_data),
        )
        
        try:
            # Apply timeout if configured
            if self.metadata.timeout_seconds:
                result = await asyncio.wait_for(
                    self.func(state, input_data, context),
                    timeout=self.metadata.timeout_seconds,
                )
            else:
                result = await self.func(state, input_data, context)
            
            trace.completed_at = time.time()
            trace.duration_ms = (trace.completed_at - trace.started_at) * 1000
            trace.effects_count = len(result.effects)
            trace.output_summary = self._summarize(result.final_output)
            
            return result
            
        except Exception as e:
            trace.completed_at = time.time()
            trace.duration_ms = (trace.completed_at - trace.started_at) * 1000
            trace.error = str(e)
            raise
        finally:
            self._traces.append(trace)
    
    def _summarize(self, data: Any, max_length: int = 100) -> Optional[str]:
        """Create a short summary of data for tracing."""
        if data is None:
            return None
        s = str(data)
        return s[:max_length] + "..." if len(s) > max_length else s
    
    @property
    def traces(self) -> List[StepTrace]:
        """Get all traces for this step."""
        return self._traces.copy()
    
    def clear_traces(self) -> None:
        """Clear accumulated traces."""
        self._traces.clear()


def step(
    name: Optional[str] = None,
    description: Optional[str] = None,
    version: str = "1.0.0",
    tags: Optional[List[str]] = None,
    timeout: Optional[float] = None,
    retries: int = 0,
) -> Callable[[StepFunction], Step]:
    """
    Decorator to define a step function.
    
    Example:
        @step(name="process_query", description="Process user query")
        async def process_query(
            state: AgentState,
            query: str,
            context: ExecutionContext,
        ) -> StepResult:
            # Process the query
            effects = [LLMEffect(...)]
            return StepResult.continue_with(state, effects)
    """
    def decorator(func: StepFunction) -> Step:
        metadata = StepMetadata(
            name=name or func.__name__,
            description=description or func.__doc__,
            version=version,
            tags=tags or [],
            timeout_seconds=timeout,
            retry_count=retries,
        )
        return Step(func, metadata)
    
    return decorator


class StepChain:
    """
    Chain of steps that execute in sequence.
    
    Useful for defining reusable workflows.
    """
    
    def __init__(self, name: str, steps: Optional[List[Step]] = None):
        self.name = name
        self.steps: List[Step] = steps or []
    
    def add(self, step_instance: Step) -> "StepChain":
        """Add a step to the chain."""
        self.steps.append(step_instance)
        return self
    
    async def execute(
        self,
        initial_state: AgentState,
        initial_input: Any,
        context: ExecutionContext,
        effect_executor: Callable[[Effect], Awaitable[EffectResult[Any]]],
    ) -> Tuple[AgentState, Any]:
        """
        Execute all steps in the chain.
        
        Returns the final state and output.
        """
        state = initial_state
        current_input = initial_input
        
        for step_instance in self.steps:
            result = await step_instance(state, current_input, context)
            
            # Execute effects
            for effect in result.effects:
                effect_result = await effect_executor(effect)
                if effect_result.is_success:
                    current_input = effect_result.output
            
            state = result.new_state
            
            if not result.should_continue:
                return state, result.final_output
        
        return state, current_input


# =============================================================================
# Common Step Patterns
# =============================================================================

class ReActStep(Step):
    """
    Step implementing the ReAct (Reason + Act) pattern.
    
    This is a common pattern where the agent:
    1. Reasons about what to do
    2. Decides on an action
    3. Observes the result
    """
    
    def __init__(
        self,
        reasoning_step: Step,
        action_step: Step,
        observation_step: Step,
        max_iterations: int = 10,
    ):
        self.reasoning_step = reasoning_step
        self.action_step = action_step
        self.observation_step = observation_step
        self.max_iterations = max_iterations
        
        # Create wrapper metadata
        metadata = StepMetadata(
            name=f"react_{reasoning_step.metadata.name}",
            description="ReAct reasoning loop",
            tags=["react", "reasoning"],
        )
        
        super().__init__(self._execute, metadata)
    
    async def _execute(
        self,
        state: AgentState,
        input_data: Any,
        context: ExecutionContext,
    ) -> StepResult:
        """Execute the ReAct loop."""
        current_state = state
        current_input = input_data
        
        for i in range(self.max_iterations):
            # Reasoning
            reason_result = await self.reasoning_step(
                current_state, current_input, context
            )
            current_state = reason_result.new_state
            
            if not reason_result.should_continue:
                return reason_result
            
            # Action
            action_result = await self.action_step(
                current_state, reason_result.effects, context
            )
            current_state = action_result.new_state
            
            if not action_result.should_continue:
                return action_result
            
            # Observation
            obs_result = await self.observation_step(
                current_state, action_result.effects, context
            )
            current_state = obs_result.new_state
            current_input = obs_result.final_output
            
            if not obs_result.should_continue:
                return obs_result
        
        # Max iterations reached
        return StepResult.done(current_state, "Max ReAct iterations reached")
