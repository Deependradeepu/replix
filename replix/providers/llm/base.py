"""
Base LLM provider interface.

Defines the abstract interface that all LLM providers must implement,
ensuring consistent behavior across different providers.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Optional, Any, AsyncIterator, Literal

from pydantic import BaseModel, Field


# =============================================================================
# Message Types
# =============================================================================

class MessageRole(str, Enum):
    """Role of a message in a conversation."""
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class ToolCall(BaseModel):
    """A tool call made by the LLM."""
    id: str
    name: str
    arguments: dict[str, Any]
    
    @classmethod
    def from_openai(cls, tool_call: dict[str, Any]) -> "ToolCall":
        """Create from OpenAI format."""
        import json
        return cls(
            id=tool_call["id"],
            name=tool_call["function"]["name"],
            arguments=json.loads(tool_call["function"]["arguments"]),
        )
    
    @classmethod
    def from_anthropic(cls, tool_use: dict[str, Any]) -> "ToolCall":
        """Create from Anthropic format."""
        return cls(
            id=tool_use["id"],
            name=tool_use["name"],
            arguments=tool_use["input"],
        )


class LLMMessage(BaseModel):
    """A message in an LLM conversation."""
    role: MessageRole
    content: Optional[str] = None
    name: Optional[str] = None
    tool_call_id: Optional[str] = None
    tool_calls: Optional[list[ToolCall]] = None
    
    @classmethod
    def system(cls, content: str) -> "LLMMessage":
        """Create a system message."""
        return cls(role=MessageRole.SYSTEM, content=content)
    
    @classmethod
    def user(cls, content: str, name: Optional[str] = None) -> "LLMMessage":
        """Create a user message."""
        return cls(role=MessageRole.USER, content=content, name=name)
    
    @classmethod
    def assistant(
        cls,
        content: Optional[str] = None,
        tool_calls: Optional[list[ToolCall]] = None,
    ) -> "LLMMessage":
        """Create an assistant message."""
        return cls(
            role=MessageRole.ASSISTANT,
            content=content,
            tool_calls=tool_calls,
        )
    
    @classmethod
    def tool_result(cls, tool_call_id: str, content: str) -> "LLMMessage":
        """Create a tool result message."""
        return cls(
            role=MessageRole.TOOL,
            content=content,
            tool_call_id=tool_call_id,
        )


# =============================================================================
# Tool Schema
# =============================================================================

class ToolParameter(BaseModel):
    """A parameter in a tool schema."""
    name: str
    type: str
    description: str = ""
    required: bool = True
    enum: Optional[list[str]] = None
    default: Any = None


class ToolSchema(BaseModel):
    """Schema for a tool that can be called by the LLM."""
    name: str
    description: str
    parameters: list[ToolParameter] = []
    
    def to_openai_format(self) -> dict[str, Any]:
        """Convert to OpenAI function calling format."""
        properties = {}
        required = []
        
        for param in self.parameters:
            prop: dict[str, Any] = {"type": param.type}
            if param.description:
                prop["description"] = param.description
            if param.enum:
                prop["enum"] = param.enum
            properties[param.name] = prop
            
            if param.required:
                required.append(param.name)
        
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                },
            },
        }
    
    def to_anthropic_format(self) -> dict[str, Any]:
        """Convert to Anthropic tool format."""
        properties = {}
        required = []
        
        for param in self.parameters:
            prop: dict[str, Any] = {"type": param.type}
            if param.description:
                prop["description"] = param.description
            if param.enum:
                prop["enum"] = param.enum
            properties[param.name] = prop
            
            if param.required:
                required.append(param.name)
        
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        }


# =============================================================================
# Configuration
# =============================================================================

class LLMConfig(BaseModel):
    """Configuration for an LLM provider."""
    provider: str
    model: str
    api_key: Optional[str] = None
    api_base: Optional[str] = None
    organization: Optional[str] = None
    
    # Generation parameters
    temperature: float = 0.7
    max_tokens: Optional[int] = None
    top_p: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    stop: Optional[list[str]] = None
    
    # Timeouts
    timeout_seconds: float = 60.0
    max_retries: int = 3
    
    # Cost tracking
    input_cost_per_1k: float = 0.0
    output_cost_per_1k: float = 0.0
    
    # Extra options
    extra: dict[str, Any] = {}
    
    class Config:
        """Pydantic model configuration - allow extra fields for provider-specific options."""
        extra = "allow"


# =============================================================================
# Response Types
# =============================================================================

class Usage(BaseModel):
    """Token usage information."""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    
    @property
    def total(self) -> int:
        return self.total_tokens or (self.prompt_tokens + self.completion_tokens)


class FinishReason(str, Enum):
    """Reason why generation finished."""
    STOP = "stop"
    LENGTH = "length"
    TOOL_CALLS = "tool_calls"
    CONTENT_FILTER = "content_filter"
    ERROR = "error"


class LLMResponse(BaseModel):
    """Response from an LLM provider."""
    id: str
    model: str
    content: Optional[str] = None
    tool_calls: Optional[list[ToolCall]] = None
    finish_reason: FinishReason = FinishReason.STOP
    usage: Usage = Usage()
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    latency_ms: Optional[float] = None
    
    # Raw response for debugging
    raw: Optional[dict[str, Any]] = None
    
    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)
    
    def get_cost(self, config: LLMConfig) -> float:
        """Calculate cost based on config pricing."""
        input_cost = (self.usage.prompt_tokens / 1000) * config.input_cost_per_1k
        output_cost = (self.usage.completion_tokens / 1000) * config.output_cost_per_1k
        return input_cost + output_cost


class StreamChunk(BaseModel):
    """A chunk from a streaming response."""
    id: str
    delta: Optional[str] = None
    tool_calls: Optional[list[ToolCall]] = None
    finish_reason: Optional[FinishReason] = None
    usage: Optional[Usage] = None


# =============================================================================
# Provider Interface
# =============================================================================

class LLMProvider(ABC):
    """
    Abstract base class for LLM providers.
    
    All LLM implementations must inherit from this class
    and implement the required methods.
    """
    
    def __init__(self, config: LLMConfig):
        self.config = config
        self._client: Any = None
        self._initialized = False
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Provider name (e.g., 'openai', 'anthropic')."""
        pass
    
    @property
    @abstractmethod  
    def supported_models(self) -> list[str]:
        """List of supported model names."""
        pass
    
    @abstractmethod
    async def initialize(self) -> None:
        """Initialize the provider client."""
        pass
    
    @abstractmethod
    async def shutdown(self) -> None:
        """Cleanup provider resources."""
        pass
    
    @abstractmethod
    async def complete(
        self,
        messages: list[LLMMessage],
        tools: Optional[list[ToolSchema]] = None,
        tool_choice: str | dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """
        Generate a completion.
        
        Args:
            messages: Conversation history
            tools: Available tools
            tool_choice: Tool selection strategy
            **kwargs: Additional provider-specific options
        
        Returns:
            LLMResponse with generated content
        """
        pass
    
    @abstractmethod
    async def stream(
        self,
        messages: list[LLMMessage],
        tools: Optional[list[ToolSchema]] = None,
        tool_choice: str | dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamChunk]:
        """
        Stream a completion.
        
        Args:
            messages: Conversation history
            tools: Available tools
            tool_choice: Tool selection strategy
            **kwargs: Additional provider-specific options
        
        Yields:
            StreamChunk objects as they arrive
        """
        pass
    
    async def health_check(self) -> bool:
        """Check if provider is healthy."""
        try:
            # Simple completion to verify connectivity
            response = await self.complete([
                LLMMessage.user("Say 'ok'")
            ])
            return response.content is not None
        except Exception:
            return False
    
    def supports_model(self, model: str) -> bool:
        """Check if a model is supported."""
        return model in self.supported_models or model.startswith(self.name)
    
    def _format_messages(
        self,
        messages: list[LLMMessage],
    ) -> list[dict[str, Any]]:
        """Format messages for the provider API."""
        formatted = []
        for msg in messages:
            m: dict[str, Any] = {"role": msg.role.value}
            if msg.content is not None:
                m["content"] = msg.content
            if msg.name:
                m["name"] = msg.name
            if msg.tool_call_id:
                m["tool_call_id"] = msg.tool_call_id
            if msg.tool_calls:
                m["tool_calls"] = [tc.model_dump() for tc in msg.tool_calls]
            formatted.append(m)
        return formatted
