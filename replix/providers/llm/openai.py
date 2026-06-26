"""
OpenAI LLM Provider.

Full implementation of the OpenAI API with streaming support.
"""

from __future__ import annotations

import json
import time
from typing import Optional, Any, AsyncIterator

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


class OpenAIProvider(LLMProvider):
    """
    OpenAI LLM Provider.
    
    Supports GPT-4, GPT-3.5-turbo, and other OpenAI models.
    Uses ModelMetadataManager for dynamic model info and pricing.
    """
    
    @property
    def name(self) -> str:
        return "openai"
    
    @property
    def supported_models(self) -> list[str]:
        """Get supported models from metadata manager."""
        try:
            from replix.providers.llm.model_metadata import get_model_manager
            manager = get_model_manager()
            meta = manager.get_provider("openai")
            if meta:
                return list(meta.models.keys())
        except Exception:
            pass
        # Fallback to common models
        return ["gpt-4o", "gpt-4o-mini", "gpt-4-turbo", "gpt-4", "gpt-3.5-turbo"]
    
    def get_pricing(self, model: str) -> dict[str, float]:
        """Get pricing for a model from metadata manager."""
        try:
            from replix.providers.llm.model_metadata import get_model_manager
            manager = get_model_manager()
            info = manager.get_model("openai", model)
            if info:
                return {"input": info.input_price_per_1k, "output": info.output_price_per_1k}
        except Exception:
            pass
        return {"input": 0.0, "output": 0.0}
    
    async def initialize(self) -> None:
        """Initialize the OpenAI client."""
        try:
            from openai import AsyncOpenAI
            import httpx
        except ImportError:
            raise ImportError(
                "openai package is required. Install with: pip install openai"
            )
        
        # Use a generous timeout - external APIs can be slow
        # connect=60s: time to establish connection
        # read=300s: time to read response (LLMs can be slow)
        # write=60s: time to send request
        # pool=60s: time to acquire a connection from pool
        timeout = httpx.Timeout(
            connect=60.0,
            read=max(self.config.timeout_seconds, 300.0),
            write=60.0,
            pool=60.0,
        )
        
        self._client = AsyncOpenAI(
            api_key=self.config.api_key,
            base_url=self.config.api_base,
            organization=self.config.organization,
            timeout=timeout,
            max_retries=0,  # Let resilience layer handle retries
        )
        self._initialized = True
    
    async def shutdown(self) -> None:
        """Cleanup OpenAI client."""
        if self._client:
            await self._client.close()
        self._initialized = False
    
    def _format_tools(
        self,
        tools: list[ToolSchema] | list[dict[str, Any]] | None,
    ) -> Optional[list[dict[str, Any]]]:
        """Format tools for OpenAI API."""
        if not tools:
            return None
        # Handle both ToolSchema objects and pre-formatted dicts
        formatted = []
        for tool in tools:
            if isinstance(tool, dict):
                # Already formatted dict
                formatted.append(tool)
            else:
                # ToolSchema object
                formatted.append(tool.to_openai_format())
        return formatted
    
    def _format_messages_openai(
        self,
        messages: list[LLMMessage],
    ) -> list[dict[str, Any]]:
        """Format messages for OpenAI API."""
        formatted = []
        for msg in messages:
            m: dict[str, Any] = {"role": msg.role.value}
            
            if msg.content is not None:
                m["content"] = msg.content
            
            if msg.name and msg.role.value != "tool":
                m["name"] = msg.name
            
            if msg.tool_call_id:
                m["tool_call_id"] = msg.tool_call_id
            
            if msg.tool_calls:
                m["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments),
                        },
                    }
                    for tc in msg.tool_calls
                ]
            
            formatted.append(m)
        return formatted
    
    def _parse_finish_reason(self, reason: Optional[str]) -> FinishReason:
        """Parse OpenAI finish reason."""
        if reason == "stop":
            return FinishReason.STOP
        elif reason == "length":
            return FinishReason.LENGTH
        elif reason == "tool_calls":
            return FinishReason.TOOL_CALLS
        elif reason == "content_filter":
            return FinishReason.CONTENT_FILTER
        return FinishReason.STOP
    
    async def complete(
        self,
        messages: list[LLMMessage],
        tools: Optional[list[ToolSchema]] = None,
        tool_choice: str | dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Generate a completion using OpenAI."""
        start_time = time.time()
        
        request_params: dict[str, Any] = {
            "model": self.config.model,
            "messages": self._format_messages_openai(messages),
            "temperature": kwargs.get("temperature", self.config.temperature),
            "top_p": kwargs.get("top_p", self.config.top_p),
            "frequency_penalty": kwargs.get("frequency_penalty", self.config.frequency_penalty),
            "presence_penalty": kwargs.get("presence_penalty", self.config.presence_penalty),
        }
        
        if self.config.max_tokens:
            request_params["max_tokens"] = self.config.max_tokens
        
        if self.config.stop:
            request_params["stop"] = self.config.stop
        
        if tools:
            request_params["tools"] = self._format_tools(tools)
            # Always set tool_choice when tools are provided
            # Mistral requires explicit tool_choice, OpenAI defaults to "auto"
            request_params["tool_choice"] = tool_choice if tool_choice else "auto"
        
        # Handle response format
        if "response_format" in kwargs:
            request_params["response_format"] = kwargs["response_format"]
        
        response = await self._client.chat.completions.create(**request_params)
        
        latency_ms = (time.time() - start_time) * 1000
        
        choice = response.choices[0]
        message = choice.message
        
        # Parse tool calls
        tool_calls = None
        if message.tool_calls:
            tool_calls = [
                ToolCall.from_openai({
                    "id": tc.id,
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                })
                for tc in message.tool_calls
            ]
        
        return LLMResponse(
            id=response.id,
            model=response.model,
            content=message.content,
            tool_calls=tool_calls,
            finish_reason=self._parse_finish_reason(choice.finish_reason),
            usage=Usage(
                prompt_tokens=response.usage.prompt_tokens if response.usage else 0,
                completion_tokens=response.usage.completion_tokens if response.usage else 0,
                total_tokens=response.usage.total_tokens if response.usage else 0,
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
        """Stream a completion from OpenAI."""
        request_params: dict[str, Any] = {
            "model": self.config.model,
            "messages": self._format_messages_openai(messages),
            "temperature": kwargs.get("temperature", self.config.temperature),
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        
        if self.config.max_tokens:
            request_params["max_tokens"] = self.config.max_tokens
        
        if tools:
            request_params["tools"] = self._format_tools(tools)
            # Always set tool_choice when tools are provided
            # Mistral requires explicit tool_choice, OpenAI defaults to "auto"
            request_params["tool_choice"] = tool_choice if tool_choice else "auto"
        
        stream = await self._client.chat.completions.create(**request_params)
        
        accumulated_tool_calls: dict[int, dict[str, Any]] = {}
        
        async for chunk in stream:
            if not chunk.choices:
                # Final chunk with usage
                if chunk.usage:
                    yield StreamChunk(
                        id=chunk.id,
                        usage=Usage(
                            prompt_tokens=chunk.usage.prompt_tokens,
                            completion_tokens=chunk.usage.completion_tokens,
                            total_tokens=chunk.usage.total_tokens,
                        ),
                    )
                continue
            
            choice = chunk.choices[0]
            delta = choice.delta
            
            # Handle content
            content_delta = delta.content if delta else None
            
            # Handle tool calls
            tool_calls = None
            if delta and delta.tool_calls:
                for tc in delta.tool_calls:
                    idx = tc.index
                    if idx not in accumulated_tool_calls:
                        accumulated_tool_calls[idx] = {
                            "id": tc.id or "",
                            "name": "",
                            "arguments": "",
                        }
                    
                    if tc.id:
                        accumulated_tool_calls[idx]["id"] = tc.id
                    if tc.function:
                        if tc.function.name:
                            accumulated_tool_calls[idx]["name"] = tc.function.name
                        if tc.function.arguments:
                            accumulated_tool_calls[idx]["arguments"] += tc.function.arguments
            
            # Check if finished
            finish_reason = None
            if choice.finish_reason:
                finish_reason = self._parse_finish_reason(choice.finish_reason)
                
                # Emit completed tool calls
                if accumulated_tool_calls and finish_reason == FinishReason.TOOL_CALLS:
                    tool_calls = [
                        ToolCall(
                            id=tc["id"],
                            name=tc["name"],
                            arguments=json.loads(tc["arguments"]) if tc["arguments"] else {},
                        )
                        for tc in accumulated_tool_calls.values()
                    ]
            
            yield StreamChunk(
                id=chunk.id,
                delta=content_delta,
                tool_calls=tool_calls,
                finish_reason=finish_reason,
            )
