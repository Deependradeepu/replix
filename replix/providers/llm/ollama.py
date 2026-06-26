"""
Ollama LLM Provider for local models.

Supports running local LLMs via Ollama.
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
    MessageRole,
    StreamChunk,
    ToolCall,
    ToolSchema,
    Usage,
)


class OllamaProvider(LLMProvider):
    """
    Ollama LLM Provider for local models.
    
    Supports Llama, Mistral, and other Ollama-compatible models.
    """
    
    @property
    def name(self) -> str:
        return "ollama"
    
    @property
    def supported_models(self) -> list[str]:
        return [
            "llama3.2", "llama3.1", "llama3",
            "mistral", "mixtral",
            "phi3", "phi",
            "codellama", "deepseek-coder",
            "qwen2.5", "qwen2",
        ]
    
    async def initialize(self) -> None:
        """Initialize Ollama client."""
        try:
            import httpx
        except ImportError:
            raise ImportError(
                "httpx package is required. Install with: pip install httpx"
            )
        
        self._base_url = self.config.api_base or "http://localhost:11434"
        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            timeout=self.config.timeout_seconds,
        )
        self._initialized = True
    
    async def shutdown(self) -> None:
        """Cleanup Ollama client."""
        if self._client:
            await self._client.aclose()
        self._initialized = False
    
    def _format_messages_ollama(
        self,
        messages: list[LLMMessage],
    ) -> list[dict[str, Any]]:
        """Format messages for Ollama API."""
        formatted = []
        for msg in messages:
            role = msg.role.value
            if role == "tool":
                role = "assistant"  # Ollama doesn't have tool role
            
            content = msg.content or ""
            if msg.tool_calls:
                # Format tool calls as text
                for tc in msg.tool_calls:
                    content += f"\n<tool_call>{json.dumps({'name': tc.name, 'arguments': tc.arguments})}</tool_call>"
            
            formatted.append({
                "role": role,
                "content": content,
            })
        return formatted
    
    def _build_tool_prompt(self, tools: list[ToolSchema]) -> str:
        """Build a tool description prompt for models without native tool support."""
        if not tools:
            return ""
        
        prompt = "\n\nYou have access to the following tools:\n\n"
        for tool in tools:
            prompt += f"- {tool.name}: {tool.description}\n"
            if tool.parameters:
                prompt += "  Parameters:\n"
                for param in tool.parameters:
                    req = "required" if param.required else "optional"
                    prompt += f"    - {param.name} ({param.type}, {req}): {param.description}\n"
        
        prompt += "\nTo use a tool, respond with a JSON object in this exact format:\n"
        prompt += '{"tool": "tool_name", "args": {"param1": "value1"}}\n'
        prompt += "If you don't need to use a tool, respond normally.\n"
        
        return prompt
    
    def _parse_tool_calls(self, content: str) -> tuple[str | None, list[ToolCall]]:
        """Parse tool calls from response content."""
        tool_calls = []
        remaining_content = content
        
        # Try to find JSON tool calls
        import re
        pattern = r'\{"tool":\s*"([^"]+)",\s*"args":\s*(\{[^}]+\})\}'
        matches = re.findall(pattern, content)
        
        for tool_name, args_str in matches:
            try:
                args = json.loads(args_str)
                tool_calls.append(ToolCall(
                    id=f"call_{len(tool_calls)}",
                    name=tool_name,
                    arguments=args,
                ))
                remaining_content = remaining_content.replace(
                    f'{{"tool": "{tool_name}", "args": {args_str}}}', ""
                ).strip()
            except json.JSONDecodeError:
                pass
        
        return remaining_content if remaining_content else None, tool_calls
    
    async def complete(
        self,
        messages: list[LLMMessage],
        tools: Optional[list[ToolSchema]] = None,
        tool_choice: str | dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Generate a completion using Ollama."""
        start_time = time.time()
        
        formatted_messages = self._format_messages_ollama(messages)
        
        # Add tool descriptions to system message if tools provided
        if tools:
            tool_prompt = self._build_tool_prompt(tools)
            if formatted_messages and formatted_messages[0]["role"] == "system":
                formatted_messages[0]["content"] += tool_prompt
            else:
                formatted_messages.insert(0, {
                    "role": "system",
                    "content": tool_prompt.strip(),
                })
        
        request_data = {
            "model": self.config.model,
            "messages": formatted_messages,
            "stream": False,
            "options": {
                "temperature": kwargs.get("temperature", self.config.temperature),
                "top_p": kwargs.get("top_p", self.config.top_p),
            },
        }
        
        if self.config.max_tokens:
            request_data["options"]["num_predict"] = self.config.max_tokens
        
        response = await self._client.post("/api/chat", json=request_data)
        response.raise_for_status()
        
        data = response.json()
        latency_ms = (time.time() - start_time) * 1000
        
        content = data.get("message", {}).get("content", "")
        
        # Parse potential tool calls
        parsed_content, tool_calls = self._parse_tool_calls(content)
        
        finish_reason = FinishReason.STOP
        if tool_calls:
            finish_reason = FinishReason.TOOL_CALLS
        elif data.get("done_reason") == "length":
            finish_reason = FinishReason.LENGTH
        
        return LLMResponse(
            id=f"ollama-{int(time.time())}",
            model=data.get("model", self.config.model),
            content=parsed_content,
            tool_calls=tool_calls if tool_calls else None,
            finish_reason=finish_reason,
            usage=Usage(
                prompt_tokens=data.get("prompt_eval_count", 0),
                completion_tokens=data.get("eval_count", 0),
                total_tokens=data.get("prompt_eval_count", 0) + data.get("eval_count", 0),
            ),
            latency_ms=latency_ms,
            raw=data,
        )
    
    async def stream(
        self,
        messages: list[LLMMessage],
        tools: Optional[list[ToolSchema]] = None,
        tool_choice: str | dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamChunk]:
        """Stream a completion from Ollama."""
        formatted_messages = self._format_messages_ollama(messages)
        
        if tools:
            tool_prompt = self._build_tool_prompt(tools)
            if formatted_messages and formatted_messages[0]["role"] == "system":
                formatted_messages[0]["content"] += tool_prompt
            else:
                formatted_messages.insert(0, {
                    "role": "system",
                    "content": tool_prompt.strip(),
                })
        
        request_data = {
            "model": self.config.model,
            "messages": formatted_messages,
            "stream": True,
            "options": {
                "temperature": kwargs.get("temperature", self.config.temperature),
            },
        }
        
        accumulated_content = ""
        
        async with self._client.stream("POST", "/api/chat", json=request_data) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line:
                    continue
                
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue
                
                content = data.get("message", {}).get("content", "")
                if content:
                    accumulated_content += content
                    yield StreamChunk(
                        id="ollama-stream",
                        delta=content,
                    )
                
                if data.get("done"):
                    # Parse tool calls from accumulated content
                    _, tool_calls = self._parse_tool_calls(accumulated_content)
                    
                    finish_reason = FinishReason.STOP
                    if tool_calls:
                        finish_reason = FinishReason.TOOL_CALLS
                    
                    yield StreamChunk(
                        id="ollama-stream",
                        tool_calls=tool_calls if tool_calls else None,
                        finish_reason=finish_reason,
                        usage=Usage(
                            prompt_tokens=data.get("prompt_eval_count", 0),
                            completion_tokens=data.get("eval_count", 0),
                        ),
                    )
