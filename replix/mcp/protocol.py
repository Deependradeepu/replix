"""
MCP Protocol - Message types for the Model Context Protocol.

Implements JSON-RPC 2.0 based message format.
"""

from __future__ import annotations

import uuid
from typing import Optional, Any, Literal

from pydantic import BaseModel, Field


# =============================================================================
# Base Types
# =============================================================================

class MCPMessage(BaseModel):
    """Base class for all MCP messages."""
    jsonrpc: Literal["2.0"] = "2.0"


class MCPRequest(MCPMessage):
    """A request message that expects a response."""
    id: str | int = Field(default_factory=lambda: str(uuid.uuid4()))
    method: str
    params: dict[str, Any] | list[Any] | None = None


class MCPResponse(MCPMessage):
    """A response to a request."""
    id: str | int
    result: Optional[Any] = None
    error: Optional["MCPError"] = None


class MCPNotification(MCPMessage):
    """A notification that doesn't expect a response."""
    method: str
    params: dict[str, Any] | list[Any] | None = None


class MCPError(BaseModel):
    """Error information in a response."""
    code: int
    message: str
    data: Optional[Any] = None


# Standard error codes (JSON-RPC 2.0)
class ErrorCode:
    PARSE_ERROR = -32700
    INVALID_REQUEST = -32600
    METHOD_NOT_FOUND = -32601
    INVALID_PARAMS = -32602
    INTERNAL_ERROR = -32603
    
    # MCP-specific errors
    TOOL_NOT_FOUND = -32000
    RESOURCE_NOT_FOUND = -32001
    PERMISSION_DENIED = -32002
    RATE_LIMITED = -32003
    EXECUTION_ERROR = -32004


# =============================================================================
# Capability Types
# =============================================================================

class ServerCapabilities(BaseModel):
    """Capabilities that an MCP server supports."""
    tools: bool = False
    resources: bool = False
    prompts: bool = False
    logging: bool = False
    experimental: dict[str, Any] = Field(default_factory=dict)


class ClientCapabilities(BaseModel):
    """Capabilities that an MCP client supports."""
    sampling: bool = False
    experimental: dict[str, Any] = Field(default_factory=dict)


# =============================================================================
# Tool Types
# =============================================================================

class ToolInfo(BaseModel):
    """Information about a tool."""
    name: str
    description: str = ""
    inputSchema: dict[str, Any] = Field(default_factory=dict)


class ToolListResult(BaseModel):
    """Result of tools/list request."""
    tools: list[ToolInfo]


class ToolCallParams(BaseModel):
    """Parameters for tools/call request."""
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolCallResult(BaseModel):
    """Result of a tool call."""
    content: list[dict[str, Any]]
    isError: bool = False


# =============================================================================
# Resource Types
# =============================================================================

class ResourceInfo(BaseModel):
    """Information about a resource."""
    uri: str
    name: str
    description: str = ""
    mimeType: str = "text/plain"


class ResourceListResult(BaseModel):
    """Result of resources/list request."""
    resources: list[ResourceInfo]


class ResourceReadParams(BaseModel):
    """Parameters for resources/read request."""
    uri: str


class ResourceContent(BaseModel):
    """Content of a resource."""
    uri: str
    mimeType: str = "text/plain"
    text: Optional[str] = None
    blob: Optional[str] = None  # Base64 encoded


class ResourceReadResult(BaseModel):
    """Result of resources/read request."""
    contents: list[ResourceContent]


# =============================================================================
# Prompt Types
# =============================================================================

class PromptArgument(BaseModel):
    """An argument for a prompt."""
    name: str
    description: str = ""
    required: bool = False


class PromptInfo(BaseModel):
    """Information about a prompt template."""
    name: str
    description: str = ""
    arguments: list[PromptArgument] = Field(default_factory=list)


class PromptListResult(BaseModel):
    """Result of prompts/list request."""
    prompts: list[PromptInfo]


class PromptGetParams(BaseModel):
    """Parameters for prompts/get request."""
    name: str
    arguments: dict[str, str] = Field(default_factory=dict)


class PromptMessage(BaseModel):
    """A message in a prompt."""
    role: Literal["user", "assistant"]
    content: dict[str, Any]


class PromptGetResult(BaseModel):
    """Result of prompts/get request."""
    description: str = ""
    messages: list[PromptMessage]


# =============================================================================
# Initialize Types
# =============================================================================

class InitializeParams(BaseModel):
    """Parameters for initialize request."""
    protocolVersion: str = "2024-11-05"
    capabilities: ClientCapabilities = ClientCapabilities()
    clientInfo: dict[str, str] = Field(default_factory=dict)


class InitializeResult(BaseModel):
    """Result of initialize request."""
    protocolVersion: str = "2024-11-05"
    capabilities: ServerCapabilities = ServerCapabilities()
    serverInfo: dict[str, str] = Field(default_factory=dict)


# =============================================================================
# Logging Types
# =============================================================================

class LogLevel(str):
    DEBUG = "debug"
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


class LogEntry(BaseModel):
    """A log entry."""
    level: str
    logger: str = ""
    data: Any = None


# =============================================================================
# Message Helpers
# =============================================================================

def create_request(
    method: str,
    params: Optional[dict[str, Any]] = None,
    id: str | int | None = None,
) -> MCPRequest:
    """Create an MCP request."""
    request = MCPRequest(
        method=method,
        params=params,
    )
    if id is not None:
        request.id = id
    return request


def create_response(
    id: str | int,
    result: Any = None,
    error: Optional[MCPError] = None,
) -> MCPResponse:
    """Create an MCP response."""
    return MCPResponse(
        id=id,
        result=result,
        error=error,
    )


def create_notification(
    method: str,
    params: Optional[dict[str, Any]] = None,
) -> MCPNotification:
    """Create an MCP notification."""
    return MCPNotification(
        method=method,
        params=params,
    )


def create_error(
    code: int,
    message: str,
    data: Any = None,
) -> MCPError:
    """Create an MCP error."""
    return MCPError(
        code=code,
        message=message,
        data=data,
    )
