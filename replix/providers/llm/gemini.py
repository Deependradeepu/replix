"""
Google Gemini LLM Provider.

Implementation of the Google AI Gemini API.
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


class GeminiProvider(LLMProvider):
    """
    Google Gemini LLM Provider.
    
    Supports Gemini Pro and Ultra models.
    Uses ModelMetadataManager for dynamic model info and pricing.
    """
    
    @property
    def name(self) -> str:
        return "gemini"
    
    @property
    def supported_models(self) -> list[str]:
        """Get supported models from metadata manager."""
        try:
            from replix.providers.llm.model_metadata import get_model_manager
            manager = get_model_manager()
            meta = manager.get_provider("gemini")
            if meta:
                return list(meta.models.keys())
        except Exception:
            pass
        # Fallback to common models
        return ["gemini-2.0-flash-exp", "gemini-1.5-pro", "gemini-1.5-flash"]
    
    def get_pricing(self, model: str) -> dict[str, float]:
        """Get pricing for a model from metadata manager."""
        try:
            from replix.providers.llm.model_metadata import get_model_manager
            manager = get_model_manager()
            info = manager.get_model("gemini", model)
            if info:
                return {"input": info.input_price_per_1k, "output": info.output_price_per_1k}
        except Exception:
            pass
        return {"input": 0.0, "output": 0.0}
    
    async def initialize(self) -> None:
        """Initialize the Gemini client."""
        try:
            import google.generativeai as genai
        except ImportError:
            raise ImportError(
                "google-generativeai package is required. "
                "Install with: pip install google-generativeai"
            )
        
        genai.configure(api_key=self.config.api_key)
        
        generation_config = genai.GenerationConfig(
            temperature=self.config.temperature,
            top_p=self.config.top_p,
            max_output_tokens=self.config.max_tokens,
        )
        
        self._model = genai.GenerativeModel(
            model_name=self.config.model,
            generation_config=generation_config,
        )
        self._genai = genai
        self._initialized = True
    
    async def shutdown(self) -> None:
        """Cleanup Gemini resources."""
        self._model = None
        self._initialized = False
    
    def _format_messages_gemini(
        self,
        messages: list[LLMMessage],
    ) -> tuple[list[dict[str, Any]], str | None]:
        """Format messages for Gemini API."""
        history = []
        system_instruction = None
        
        for msg in messages:
            if msg.role == MessageRole.SYSTEM:
                system_instruction = msg.content
            elif msg.role == MessageRole.USER:
                history.append({
                    "role": "user",
                    "parts": [{"text": msg.content or ""}],
                })
            elif msg.role == MessageRole.ASSISTANT:
                parts = []
                if msg.content:
                    parts.append({"text": msg.content})
                if msg.tool_calls:
                    for tc in msg.tool_calls:
                        parts.append({
                            "functionCall": {
                                "name": tc.name,
                                "args": tc.arguments,
                            }
                        })
                history.append({
                    "role": "model",
                    "parts": parts,
                })
            elif msg.role == MessageRole.TOOL:
                history.append({
                    "role": "user",
                    "parts": [{
                        "functionResponse": {
                            "name": msg.name or "unknown",
                            "response": {"result": msg.content},
                        }
                    }],
                })
        
        return history, system_instruction
    
    def _format_tools_gemini(
        self,
        tools: Optional[list[ToolSchema]],
    ) -> Optional[list[dict[str, Any]]]:
        """Format tools for Gemini API."""
        if not tools:
            return None
        
        functions = []
        for tool in tools:
            properties = {}
            required = []
            
            for param in tool.parameters:
                prop: dict[str, Any] = {"type": param.type.upper()}
                if param.description:
                    prop["description"] = param.description
                if param.enum:
                    prop["enum"] = param.enum
                properties[param.name] = prop
                
                if param.required:
                    required.append(param.name)
            
            functions.append({
                "name": tool.name,
                "description": tool.description,
                "parameters": {
                    "type": "OBJECT",
                    "properties": properties,
                    "required": required,
                },
            })
        
        return [{"function_declarations": functions}]
    
    async def complete(
        self,
        messages: list[LLMMessage],
        tools: Optional[list[ToolSchema]] = None,
        tool_choice: str | dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Generate a completion using Gemini."""
        start_time = time.time()
        
        history, system_instruction = self._format_messages_gemini(messages)
        
        # Recreate model with system instruction if needed
        model = self._model
        if system_instruction:
            model = self._genai.GenerativeModel(
                model_name=self.config.model,
                generation_config=self._model.generation_config,
                system_instruction=system_instruction,
            )
        
        # Set up tools
        gemini_tools = self._format_tools_gemini(tools)
        
        # Create chat and get response
        chat = model.start_chat(history=history[:-1] if history else [])
        
        last_message = history[-1] if history else {"parts": [{"text": ""}]}
        last_content = last_message.get("parts", [{}])[0].get("text", "")
        
        response = await chat.send_message_async(
            last_content,
            tools=gemini_tools,
        )
        
        latency_ms = (time.time() - start_time) * 1000
        
        # Parse response
        content = None
        tool_calls = []
        
        for part in response.parts:
            if hasattr(part, "text") and part.text:
                content = part.text
            elif hasattr(part, "function_call"):
                fc = part.function_call
                tool_calls.append(ToolCall(
                    id=f"call_{len(tool_calls)}",
                    name=fc.name,
                    arguments=dict(fc.args),
                ))
        
        # Determine finish reason
        finish_reason = FinishReason.STOP
        if tool_calls:
            finish_reason = FinishReason.TOOL_CALLS
        elif response.candidates[0].finish_reason.name == "MAX_TOKENS":
            finish_reason = FinishReason.LENGTH
        
        # Get usage (Gemini API may not always provide this)
        usage = Usage()
        if hasattr(response, "usage_metadata") and response.usage_metadata:
            usage = Usage(
                prompt_tokens=response.usage_metadata.prompt_token_count,
                completion_tokens=response.usage_metadata.candidates_token_count,
                total_tokens=response.usage_metadata.total_token_count,
            )
        
        return LLMResponse(
            id=f"gemini-{int(time.time())}",
            model=self.config.model,
            content=content,
            tool_calls=tool_calls if tool_calls else None,
            finish_reason=finish_reason,
            usage=usage,
            latency_ms=latency_ms,
        )
    
    async def stream(
        self,
        messages: list[LLMMessage],
        tools: Optional[list[ToolSchema]] = None,
        tool_choice: str | dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamChunk]:
        """Stream a completion from Gemini."""
        history, system_instruction = self._format_messages_gemini(messages)
        
        model = self._model
        if system_instruction:
            model = self._genai.GenerativeModel(
                model_name=self.config.model,
                generation_config=self._model.generation_config,
                system_instruction=system_instruction,
            )
        
        gemini_tools = self._format_tools_gemini(tools)
        chat = model.start_chat(history=history[:-1] if history else [])
        
        last_message = history[-1] if history else {"parts": [{"text": ""}]}
        last_content = last_message.get("parts", [{}])[0].get("text", "")
        
        response = await chat.send_message_async(
            last_content,
            tools=gemini_tools,
            stream=True,
        )
        
        accumulated_tool_calls: list[ToolCall] = []
        
        async for chunk in response:
            for part in chunk.parts:
                if hasattr(part, "text") and part.text:
                    yield StreamChunk(
                        id="gemini-stream",
                        delta=part.text,
                    )
                elif hasattr(part, "function_call"):
                    fc = part.function_call
                    accumulated_tool_calls.append(ToolCall(
                        id=f"call_{len(accumulated_tool_calls)}",
                        name=fc.name,
                        arguments=dict(fc.args),
                    ))
        
        # Final chunk
        finish_reason = FinishReason.TOOL_CALLS if accumulated_tool_calls else FinishReason.STOP
        yield StreamChunk(
            id="gemini-stream",
            tool_calls=accumulated_tool_calls if accumulated_tool_calls else None,
            finish_reason=finish_reason,
        )
