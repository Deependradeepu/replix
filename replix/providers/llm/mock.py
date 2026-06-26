"""
Mock LLM Provider for testing.

Provides deterministic responses for unit and integration testing.
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Optional, Any, AsyncIterator, Callable

from replix.providers.llm.base import (
    FinishReason,
    LLMConfig,
    LLMMessage,
    LLMProvider,
    LLMResponse,
    StreamChunk,
    ToolCall,
    ToolSchema,
    Usage,
)


class MockProvider(LLMProvider):
    """
    Mock LLM Provider for testing.
    
    Supports:
    - Static responses
    - Response sequences
    - Custom response functions
    - Simulated latency
    - Token counting simulation
    """
    
    @property
    def name(self) -> str:
        return "mock"
    
    @property
    def supported_models(self) -> list[str]:
        return ["mock", "mock-fast", "mock-slow"]
    
    def __init__(self, config: LLMConfig):
        super().__init__(config)
        self._responses: list[str | LLMResponse | Callable[..., LLMResponse]] = []
        self._response_index = 0
        self._call_history: list[dict[str, Any]] = []
        self._latency_ms = 10.0
        self._tool_responses: dict[str, Any] = {}
    
    async def initialize(self) -> None:
        """Initialize mock provider."""
        self._initialized = True
    
    async def shutdown(self) -> None:
        """Cleanup mock provider."""
        self._initialized = False
    
    def set_responses(
        self,
        responses: list[str | LLMResponse | Callable[..., LLMResponse]],
    ) -> None:
        """Set the list of responses to return."""
        self._responses = responses
        self._response_index = 0
    
    def add_response(
        self,
        response: str | LLMResponse | Callable[..., LLMResponse],
    ) -> None:
        """Add a response to the queue."""
        self._responses.append(response)
    
    def set_tool_response(self, tool_name: str, response: Any) -> None:
        """Set a mock response for a specific tool."""
        self._tool_responses[tool_name] = response
    
    def set_latency(self, latency_ms: float) -> None:
        """Set simulated latency."""
        self._latency_ms = latency_ms
    
    @property
    def call_history(self) -> list[dict[str, Any]]:
        """Get history of all calls made."""
        return self._call_history.copy()
    
    def clear_history(self) -> None:
        """Clear call history."""
        self._call_history.clear()
    
    def _get_next_response(
        self,
        messages: list[LLMMessage],
        tools: Optional[list[ToolSchema]] = None,
    ) -> LLMResponse:
        """Get the next response from the queue."""
        if not self._responses:
            # Default response
            return LLMResponse(
                id=str(uuid.uuid4()),
                model="mock",
                content="Mock response",
                finish_reason=FinishReason.STOP,
                usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            )
        
        response = self._responses[self._response_index % len(self._responses)]
        self._response_index += 1
        
        if callable(response):
            return response(messages, tools)
        elif isinstance(response, str):
            # Check if it looks like tool call
            if tools and response.startswith("{"):
                try:
                    data = json.loads(response)
                    if "tool" in data:
                        return LLMResponse(
                            id=str(uuid.uuid4()),
                            model="mock",
                            content=None,
                            tool_calls=[ToolCall(
                                id=str(uuid.uuid4()),
                                name=data["tool"],
                                arguments=data.get("args", {}),
                            )],
                            finish_reason=FinishReason.TOOL_CALLS,
                            usage=Usage(prompt_tokens=10, completion_tokens=20, total_tokens=30),
                        )
                except json.JSONDecodeError:
                    pass
            
            return LLMResponse(
                id=str(uuid.uuid4()),
                model="mock",
                content=response,
                finish_reason=FinishReason.STOP,
                usage=Usage(
                    prompt_tokens=sum(len((m.content or "").split()) for m in messages),
                    completion_tokens=len(response.split()),
                    total_tokens=0,  # Will be calculated
                ),
            )
        else:
            return response
    
    async def complete(
        self,
        messages: list[LLMMessage],
        tools: Optional[list[ToolSchema]] = None,
        tool_choice: str | dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Generate a mock completion."""
        import asyncio
        
        start_time = time.time()
        
        # Record the call
        self._call_history.append({
            "messages": [m.model_dump() for m in messages],
            "tools": [t.model_dump() for t in tools] if tools else None,
            "tool_choice": tool_choice,
            "kwargs": kwargs,
            "timestamp": start_time,
        })
        
        # Simulate latency
        await asyncio.sleep(self._latency_ms / 1000)
        
        response = self._get_next_response(messages, tools)
        response.latency_ms = (time.time() - start_time) * 1000
        
        return response
    
    async def stream(
        self,
        messages: list[LLMMessage],
        tools: Optional[list[ToolSchema]] = None,
        tool_choice: str | dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamChunk]:
        """Stream mock completions."""
        import asyncio
        
        response = self._get_next_response(messages, tools)
        
        if response.content:
            # Stream word by word
            words = response.content.split()
            for i, word in enumerate(words):
                await asyncio.sleep(self._latency_ms / 1000 / len(words))
                yield StreamChunk(
                    id=response.id,
                    delta=word + (" " if i < len(words) - 1 else ""),
                )
        
        # Final chunk
        yield StreamChunk(
            id=response.id,
            tool_calls=response.tool_calls,
            finish_reason=response.finish_reason,
            usage=response.usage,
        )


class RecordingProvider(LLMProvider):
    """
    Provider that records all calls and delegates to another provider.
    
    Useful for creating replay fixtures.
    """
    
    def __init__(self, config: LLMConfig, delegate: LLMProvider):
        super().__init__(config)
        self._delegate = delegate
        self._recordings: list[dict[str, Any]] = []
    
    @property
    def name(self) -> str:
        return f"recording:{self._delegate.name}"
    
    @property
    def supported_models(self) -> list[str]:
        return self._delegate.supported_models
    
    async def initialize(self) -> None:
        await self._delegate.initialize()
        self._initialized = True
    
    async def shutdown(self) -> None:
        await self._delegate.shutdown()
        self._initialized = False
    
    @property
    def recordings(self) -> list[dict[str, Any]]:
        """Get all recordings."""
        return self._recordings.copy()
    
    def export_recordings(self) -> str:
        """Export recordings as JSON."""
        return json.dumps(self._recordings, indent=2, default=str)
    
    async def complete(
        self,
        messages: list[LLMMessage],
        tools: Optional[list[ToolSchema]] = None,
        tool_choice: str | dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Record and delegate completion."""
        response = await self._delegate.complete(messages, tools, tool_choice, **kwargs)
        
        self._recordings.append({
            "type": "complete",
            "request": {
                "messages": [m.model_dump() for m in messages],
                "tools": [t.model_dump() for t in tools] if tools else None,
                "tool_choice": tool_choice,
                "kwargs": kwargs,
            },
            "response": response.model_dump(),
        })
        
        return response
    
    async def stream(
        self,
        messages: list[LLMMessage],
        tools: Optional[list[ToolSchema]] = None,
        tool_choice: str | dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamChunk]:
        """Record and delegate streaming."""
        chunks: list[dict[str, Any]] = []
        
        async for chunk in self._delegate.stream(messages, tools, tool_choice, **kwargs):
            chunks.append(chunk.model_dump())
            yield chunk
        
        self._recordings.append({
            "type": "stream",
            "request": {
                "messages": [m.model_dump() for m in messages],
                "tools": [t.model_dump() for t in tools] if tools else None,
            },
            "chunks": chunks,
        })
