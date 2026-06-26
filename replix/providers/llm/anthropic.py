"""
Anthropic LLM Provider.

Full implementation of the Anthropic Claude API with streaming support.
"""

from __future__ import annotations

import time
from typing import Optional, Any, AsyncIterator

from replix.providers.llm.base import (
    FinishReason,
    LLMConfig,
    LLMMessage,
    LLMProvider,
    LLMResponse,
    MessageRole,
    StreamChunk,
    ToolCall,
    ToolSchema,
    Usage,
)


class AnthropicProvider(LLMProvider):
    """
    Anthropic LLM Provider.
    
    Supports Claude 3 family models.
    Uses ModelMetadataManager for dynamic model info and pricing.
    """
    
    @property
    def name(self) -> str:
        return "anthropic"
    
    @property
    def supported_models(self) -> list[str]:
        """Get supported models from metadata manager."""
        try:
            from replix.providers.llm.model_metadata import get_model_manager
            manager = get_model_manager()
            meta = manager.get_provider("anthropic")
            if meta:
                return list(meta.models.keys())
        except Exception:
            pass
        # Fallback to common models
        return ["claude-3-5-sonnet-20241022", "claude-3-opus-20240229", "claude-3-haiku-20240307"]
    
    def get_pricing(self, model: str) -> dict[str, float]:
        """Get pricing for a model from metadata manager."""
        try:
            from replix.providers.llm.model_metadata import get_model_manager
            manager = get_model_manager()
            info = manager.get_model("anthropic", model)
            if info:
                return {"input": info.input_price_per_1k, "output": info.output_price_per_1k}
        except Exception:
            pass
        return {"input": 0.0, "output": 0.0}
    
    async def initialize(self) -> None:
        """Initialize the Anthropic client."""
        try:
            from anthropic import AsyncAnthropic
        except ImportError:
            raise ImportError(
                "anthropic package is required. Install with: pip install anthropic"
            )
        
        self._client = AsyncAnthropic(
            api_key=self.config.api_key,
            base_url=self.config.api_base,
            timeout=self.config.timeout_seconds,
            max_retries=self.config.max_retries,
        )
        self._initialized = True
    
    async def shutdown(self) -> None:
        """Cleanup Anthropic client."""
        if self._client:
            await self._client.close()
        self._initialized = False
    
    def _extract_system_message(
        self,
        messages: list[LLMMessage],
    ) -> tuple[str | None, list[LLMMessage]]:
        """Extract system message (Anthropic handles it separately)."""
        system = None
        filtered = []
        
        for msg in messages:
            if msg.role == MessageRole.SYSTEM:
                system = msg.content
            else:
                filtered.append(msg)
        
        return system, filtered
    
    def _format_messages_anthropic(
        self,
        messages: list[LLMMessage],
    ) -> list[dict[str, Any]]:
        """Format messages for Anthropic API."""
        formatted = []
        
        for msg in messages:
            if msg.role == MessageRole.TOOL:
                # Tool results in Anthropic format
                formatted.append({
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": msg.tool_call_id,
                            "content": msg.content,
                        }
                    ],
                })
            elif msg.role == MessageRole.ASSISTANT and msg.tool_calls:
                # Assistant message with tool use
                content: list[dict[str, Any]] = []
                if msg.content:
                    content.append({"type": "text", "text": msg.content})
                for tc in msg.tool_calls:
                    content.append({
                        "type": "tool_use",
                        "id": tc.id,
                        "name": tc.name,
                        "input": tc.arguments,
                    })
                formatted.append({
                    "role": "assistant",
                    "content": content,
                })
            else:
                # Regular message
                role = "assistant" if msg.role == MessageRole.ASSISTANT else "user"
                formatted.append({
                    "role": role,
                    "content": msg.content or "",
                })
        
        return formatted
    
    def _format_tools(
        self,
        tools: Optional[list[ToolSchema]],
    ) -> Optional[list[dict[str, Any]]]:
        """Format tools for Anthropic API."""
        if not tools:
            return None
        return [tool.to_anthropic_format() for tool in tools]
    
    def _parse_stop_reason(self, reason: Optional[str]) -> FinishReason:
        """Parse Anthropic stop reason."""
        if reason == "end_turn":
            return FinishReason.STOP
        elif reason == "max_tokens":
            return FinishReason.LENGTH
        elif reason == "tool_use":
            return FinishReason.TOOL_CALLS
        return FinishReason.STOP
    
    async def complete(
        self,
        messages: list[LLMMessage],
        tools: Optional[list[ToolSchema]] = None,
        tool_choice: str | dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Generate a completion using Anthropic."""
        start_time = time.time()
        
        system, filtered_messages = self._extract_system_message(messages)
        
        request_params: dict[str, Any] = {
            "model": self.config.model,
            "messages": self._format_messages_anthropic(filtered_messages),
            "max_tokens": self.config.max_tokens or 4096,
            "temperature": kwargs.get("temperature", self.config.temperature),
            "top_p": kwargs.get("top_p", self.config.top_p),
        }
        
        if system:
            request_params["system"] = system
        
        if tools:
            request_params["tools"] = self._format_tools(tools)
            if tool_choice:
                if tool_choice == "auto":
                    request_params["tool_choice"] = {"type": "auto"}
                elif tool_choice == "any":
                    request_params["tool_choice"] = {"type": "any"}
                elif isinstance(tool_choice, dict):
                    request_params["tool_choice"] = tool_choice
        
        if self.config.stop:
            request_params["stop_sequences"] = self.config.stop
        
        response = await self._client.messages.create(**request_params)
        
        latency_ms = (time.time() - start_time) * 1000
        
        # Parse content and tool calls
        content = None
        tool_calls = []
        
        for block in response.content:
            if block.type == "text":
                content = block.text
            elif block.type == "tool_use":
                tool_calls.append(ToolCall(
                    id=block.id,
                    name=block.name,
                    arguments=block.input,
                ))
        
        return LLMResponse(
            id=response.id,
            model=response.model,
            content=content,
            tool_calls=tool_calls if tool_calls else None,
            finish_reason=self._parse_stop_reason(response.stop_reason),
            usage=Usage(
                prompt_tokens=response.usage.input_tokens,
                completion_tokens=response.usage.output_tokens,
                total_tokens=response.usage.input_tokens + response.usage.output_tokens,
            ),
            latency_ms=latency_ms,
            raw=response.model_dump(),
        )
    
    async def stream(
        self,
        messages: list[LLMMessage],
        tools: Optional[list[ToolSchema]] = None,
        tool_choice: str | dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamChunk]:
        """Stream a completion from Anthropic."""
        system, filtered_messages = self._extract_system_message(messages)
        
        request_params: dict[str, Any] = {
            "model": self.config.model,
            "messages": self._format_messages_anthropic(filtered_messages),
            "max_tokens": self.config.max_tokens or 4096,
            "temperature": kwargs.get("temperature", self.config.temperature),
        }
        
        if system:
            request_params["system"] = system
        
        if tools:
            request_params["tools"] = self._format_tools(tools)
        
        accumulated_tool_calls: dict[str, dict[str, Any]] = {}
        current_tool_id: Optional[str] = None
        
        async with self._client.messages.stream(**request_params) as stream:
            async for event in stream:
                if event.type == "content_block_start":
                    if event.content_block.type == "tool_use":
                        current_tool_id = event.content_block.id
                        accumulated_tool_calls[current_tool_id] = {
                            "id": event.content_block.id,
                            "name": event.content_block.name,
                            "arguments": "",
                        }
                
                elif event.type == "content_block_delta":
                    if event.delta.type == "text_delta":
                        yield StreamChunk(
                            id="stream",
                            delta=event.delta.text,
                        )
                    elif event.delta.type == "input_json_delta":
                        if current_tool_id:
                            accumulated_tool_calls[current_tool_id]["arguments"] += event.delta.partial_json
                
                elif event.type == "message_stop":
                    # Emit accumulated tool calls
                    tool_calls = None
                    if accumulated_tool_calls:
                        import json
                        tool_calls = [
                            ToolCall(
                                id=tc["id"],
                                name=tc["name"],
                                arguments=json.loads(tc["arguments"]) if tc["arguments"] else {},
                            )
                            for tc in accumulated_tool_calls.values()
                        ]
                    
                    yield StreamChunk(
                        id="stream",
                        tool_calls=tool_calls,
                        finish_reason=FinishReason.TOOL_CALLS if tool_calls else FinishReason.STOP,
                    )
                
                elif event.type == "message_delta":
                    if hasattr(event, "usage") and event.usage:
                        yield StreamChunk(
                            id="stream",
                            usage=Usage(
                                prompt_tokens=0,  # Not available in delta
                                completion_tokens=event.usage.output_tokens,
                            ),
                        )
