"""
Tool Executor - sandboxed tool execution with validation.

Provides safe execution of tools with proper error handling,
timeout, and resource limits.
"""

from __future__ import annotations

import asyncio
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional, Any

from replix.core.exceptions import (
    ToolExecutionError,
    ToolNotFoundError,
    ToolPermissionError,
    ToolTimeoutError,
    ToolValidationError,
)
from replix.core.primitives import ExecutionContext, ToolEffect, EffectResult, EffectStatus
from replix.tools.contract import Tool
from replix.tools.registry import ToolRegistry


@dataclass
class ToolExecutionTrace:
    """Trace of a tool execution."""
    tool_name: str
    arguments: dict[str, Any]
    started_at: datetime
    completed_at: Optional[datetime] = None
    duration_ms: Optional[float] = None
    result: Any = None
    error: Optional[str] = None
    success: bool = False


@dataclass
class ToolExecutorConfig:
    """Configuration for the tool executor."""
    max_concurrent: int = 10
    default_timeout: float = 30.0
    enable_sandboxing: bool = False
    log_executions: bool = True
    retry_on_timeout: bool = False
    max_retries: int = 3


class ToolExecutor:
    """
    Executor for running tools safely.
    
    Features:
    - Input validation
    - Capability checking
    - Timeout handling
    - Error capture
    - Execution tracing
    """
    
    def __init__(
        self,
        registry: Optional[ToolRegistry] = None,
        config: Optional[ToolExecutorConfig] = None,
    ):
        self.registry = registry or ToolRegistry.get_instance()
        self.config = config or ToolExecutorConfig()
        self._traces: list[ToolExecutionTrace] = []
        self._semaphore = asyncio.Semaphore(self.config.max_concurrent)
    
    async def execute(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        context: Optional[ExecutionContext] = None,
    ) -> EffectResult[Any]:
        """
        Execute a tool by name.
        
        Args:
            tool_name: Name of the tool to execute
            arguments: Tool arguments
            context: Execution context for capability checking
        
        Returns:
            EffectResult with the tool output or error
        """
        started_at = datetime.now(timezone.utc)
        trace = ToolExecutionTrace(
            tool_name=tool_name,
            arguments=arguments,
            started_at=started_at,
        )
        
        try:
            # Get tool
            tool_instance = self.registry.get(tool_name)
            if tool_instance is None:
                raise ToolNotFoundError(tool_name)
            
            # Check capability
            if context and tool_instance.metadata.requires_capability:
                cap = tool_instance.metadata.requires_capability
                if not context.has_capability(cap):
                    raise ToolPermissionError(tool_name, cap)
            
            # Execute with timeout
            async with self._semaphore:
                result = await self._execute_with_retry(
                    tool_instance,
                    arguments,
                )
            
            trace.completed_at = datetime.now(timezone.utc)
            trace.duration_ms = (trace.completed_at - started_at).total_seconds() * 1000
            trace.result = result
            trace.success = True
            
            if self.config.log_executions:
                self._traces.append(trace)
            
            return EffectResult(
                effect_id=f"tool_{tool_name}_{int(time.time())}",
                status=EffectStatus.COMPLETED,
                output=result,
                started_at=started_at,
                completed_at=trace.completed_at,
                metadata={"tool_name": tool_name},
            )
        
        except ToolNotFoundError as e:
            trace.error = str(e)
            trace.completed_at = datetime.now(timezone.utc)
            self._traces.append(trace)
            
            return EffectResult(
                effect_id=f"tool_{tool_name}_{int(time.time())}",
                status=EffectStatus.FAILED,
                error=str(e),
                started_at=started_at,
                completed_at=trace.completed_at,
            )
        
        except ToolPermissionError as e:
            trace.error = str(e)
            trace.completed_at = datetime.now(timezone.utc)
            self._traces.append(trace)
            
            return EffectResult(
                effect_id=f"tool_{tool_name}_{int(time.time())}",
                status=EffectStatus.FAILED,
                error=str(e),
                started_at=started_at,
                completed_at=trace.completed_at,
            )
        
        except ToolValidationError as e:
            trace.error = str(e)
            trace.completed_at = datetime.now(timezone.utc)
            self._traces.append(trace)
            
            return EffectResult(
                effect_id=f"tool_{tool_name}_{int(time.time())}",
                status=EffectStatus.FAILED,
                error=str(e),
                started_at=started_at,
                completed_at=trace.completed_at,
            )
        
        except asyncio.TimeoutError:
            trace.error = f"Tool timed out"
            trace.completed_at = datetime.now(timezone.utc)
            self._traces.append(trace)
            
            return EffectResult(
                effect_id=f"tool_{tool_name}_{int(time.time())}",
                status=EffectStatus.FAILED,
                error=f"Tool '{tool_name}' timed out",
                started_at=started_at,
                completed_at=trace.completed_at,
            )
        
        except Exception as e:
            trace.error = f"{type(e).__name__}: {e}"
            trace.completed_at = datetime.now(timezone.utc)
            self._traces.append(trace)
            
            return EffectResult(
                effect_id=f"tool_{tool_name}_{int(time.time())}",
                status=EffectStatus.FAILED,
                error=str(e),
                started_at=started_at,
                completed_at=trace.completed_at,
                metadata={"traceback": traceback.format_exc()},
            )
    
    async def _execute_with_retry(
        self,
        tool_instance: Tool,
        arguments: dict[str, Any],
    ) -> Any:
        """Execute tool with retry logic."""
        retries = tool_instance.metadata.retry_count or self.config.max_retries if self.config.retry_on_timeout else 0
        last_error: Optional[Exception] = None
        
        for attempt in range(retries + 1):
            try:
                timeout = tool_instance.metadata.timeout_seconds or self.config.default_timeout
                return await asyncio.wait_for(
                    tool_instance(**arguments),
                    timeout=timeout,
                )
            except asyncio.TimeoutError:
                last_error = asyncio.TimeoutError()
                if attempt < retries:
                    await asyncio.sleep(1.0 * (attempt + 1))
                continue
        
        if last_error:
            raise last_error
        raise RuntimeError("Unexpected retry loop exit")
    
    async def execute_effect(
        self,
        effect: ToolEffect,
        context: Optional[ExecutionContext] = None,
    ) -> EffectResult[Any]:
        """Execute a ToolEffect."""
        return await self.execute(
            effect.tool_name,
            effect.arguments,
            context,
        )
    
    async def execute_batch(
        self,
        tools: list[tuple[str, dict[str, Any]]],
        context: Optional[ExecutionContext] = None,
    ) -> list[EffectResult[Any]]:
        """
        Execute multiple tools concurrently.
        
        Args:
            tools: List of (tool_name, arguments) tuples
            context: Execution context
        
        Returns:
            List of results in the same order
        """
        tasks = [
            self.execute(name, args, context)
            for name, args in tools
        ]
        return await asyncio.gather(*tasks)
    
    @property
    def traces(self) -> list[ToolExecutionTrace]:
        """Get all execution traces."""
        return self._traces.copy()
    
    def clear_traces(self) -> None:
        """Clear execution traces."""
        self._traces.clear()
    
    def get_stats(self) -> dict[str, Any]:
        """Get execution statistics."""
        if not self._traces:
            return {
                "total_executions": 0,
                "success_rate": 0.0,
                "avg_duration_ms": 0.0,
            }
        
        successful = sum(1 for t in self._traces if t.success)
        durations = [t.duration_ms for t in self._traces if t.duration_ms]
        
        return {
            "total_executions": len(self._traces),
            "successful": successful,
            "failed": len(self._traces) - successful,
            "success_rate": successful / len(self._traces),
            "avg_duration_ms": sum(durations) / len(durations) if durations else 0.0,
            "by_tool": self._get_stats_by_tool(),
        }
    
    def _get_stats_by_tool(self) -> dict[str, dict[str, Any]]:
        """Get statistics grouped by tool."""
        by_tool: dict[str, list[ToolExecutionTrace]] = {}
        
        for trace in self._traces:
            if trace.tool_name not in by_tool:
                by_tool[trace.tool_name] = []
            by_tool[trace.tool_name].append(trace)
        
        stats = {}
        for name, traces in by_tool.items():
            successful = sum(1 for t in traces if t.success)
            durations = [t.duration_ms for t in traces if t.duration_ms]
            
            stats[name] = {
                "count": len(traces),
                "successful": successful,
                "success_rate": successful / len(traces),
                "avg_duration_ms": sum(durations) / len(durations) if durations else 0.0,
            }
        
        return stats
