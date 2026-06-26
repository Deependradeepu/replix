"""
Built-in Tools - common tools for agents.

Ready-to-use tools for common operations.
"""
from __future__ import annotations

import asyncio
import json
import os
from datetime import datetime, timezone
from typing import Optional, Any

from replix.tools.contract import tool


# =============================================================================
# System Tools
# =============================================================================

@tool(
    name="get_current_time",
    description="Get the current date and time in ISO format",
)
async def get_current_time() -> str:
    """Get current UTC time."""
    return datetime.now(timezone.utc).isoformat()


@tool(
    name="sleep",
    description="Pause execution for a specified number of seconds",
    requires_capability="system",
)
async def sleep(seconds: float) -> str:
    """Sleep for specified seconds."""
    await asyncio.sleep(seconds)
    return f"Slept for {seconds} seconds"


@tool(
    name="get_environment",
    description="Get the value of an environment variable",
    requires_capability="system",
)
async def get_environment(name: str, default: str = "") -> str:
    """Get environment variable."""
    return os.environ.get(name, default)


# =============================================================================
# Math Tools
# =============================================================================

@tool(
    name="calculate",
    description="Evaluate a mathematical expression safely",
)
async def calculate(expression: str) -> str:
    """
    Evaluate a math expression.
    
    Args:
        expression: A mathematical expression like "2 + 2" or "sqrt(16)"
    
    Returns:
        The result as a string
    """
    import math
    
    # Safe evaluation with limited builtins
    allowed_names = {
        "abs": abs,
        "round": round,
        "min": min,
        "max": max,
        "sum": sum,
        "pow": pow,
        "sqrt": math.sqrt,
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "log": math.log,
        "log10": math.log10,
        "exp": math.exp,
        "pi": math.pi,
        "e": math.e,
    }
    
    try:
        result = eval(expression, {"__builtins__": {}}, allowed_names)
        return str(result)
    except Exception as e:
        return f"Error: {e}"


# =============================================================================
# JSON Tools
# =============================================================================

@tool(
    name="parse_json",
    description="Parse a JSON string into a structured object",
)
async def parse_json(json_string: str) -> dict[str, Any]:
    """Parse JSON string."""
    return json.loads(json_string)


@tool(
    name="format_json",
    description="Format data as a pretty-printed JSON string",
)
async def format_json(data: dict[str, Any], indent: int = 2) -> str:
    """Format as pretty JSON."""
    return json.dumps(data, indent=indent)


# =============================================================================
# String Tools
# =============================================================================

@tool(
    name="string_length",
    description="Get the length of a string",
)
async def string_length(text: str) -> int:
    """Get string length."""
    return len(text)


@tool(
    name="string_split",
    description="Split a string by a delimiter",
)
async def string_split(text: str, delimiter: str = " ") -> list[str]:
    """Split string."""
    return text.split(delimiter)


@tool(
    name="string_replace",
    description="Replace occurrences of a substring",
)
async def string_replace(text: str, old: str, new: str) -> str:
    """Replace in string."""
    return text.replace(old, new)


# =============================================================================
# List Tools
# =============================================================================

@tool(
    name="list_length",
    description="Get the length of a list",
)
async def list_length(items: list[Any]) -> int:
    """Get list length."""
    return len(items)


@tool(
    name="list_sort",
    description="Sort a list of items",
)
async def list_sort(items: list[Any], reverse: bool = False) -> list[Any]:
    """Sort list."""
    return sorted(items, reverse=reverse)


@tool(
    name="list_filter",
    description="Filter items in a list that contain a substring (for string lists)",
)
async def list_filter(items: list[str], contains: str) -> list[str]:
    """Filter list items."""
    return [item for item in items if contains in str(item)]


# =============================================================================
# HTTP Tools
# =============================================================================

@tool(
    name="http_get",
    description="Make an HTTP GET request to a URL",
    requires_capability="network",
    timeout=30.0,
)
async def http_get(url: str, headers: Optional[dict[str, str]] = None) -> dict[str, Any]:
    """
    Make HTTP GET request.
    
    Args:
        url: The URL to request
        headers: Optional HTTP headers
    
    Returns:
        Response with status, headers, and body
    """
    import httpx
    
    async with httpx.AsyncClient() as client:
        response = await client.get(url, headers=headers or {})
        
        return {
            "status_code": response.status_code,
            "headers": dict(response.headers),
            "body": response.text[:10000],  # Limit response size
        }


@tool(
    name="http_post",
    description="Make an HTTP POST request to a URL",
    requires_capability="network",
    timeout=30.0,
)
async def http_post(
    url: str,
    data: Optional[dict[str, Any]] = None,
    json_body: Optional[dict[str, Any]] = None,
    headers: Optional[dict[str, str]] = None,
) -> dict[str, Any]:
    """
    Make HTTP POST request.
    
    Args:
        url: The URL to request
        data: Form data to send
        json_body: JSON body to send
        headers: Optional HTTP headers
    
    Returns:
        Response with status, headers, and body
    """
    import httpx
    
    async with httpx.AsyncClient() as client:
        response = await client.post(
            url,
            data=data,
            json=json_body,
            headers=headers or {},
        )
        
        return {
            "status_code": response.status_code,
            "headers": dict(response.headers),
            "body": response.text[:10000],
        }


# =============================================================================
# Agent Introspection Tools
# =============================================================================

@tool(
    name="think",
    description="Record a thought or reasoning step (for chain-of-thought)",
)
async def think(thought: str) -> str:
    """
    Record a thought.
    
    Use this to articulate your reasoning process before taking action.
    
    Args:
        thought: Your reasoning or thought process
    
    Returns:
        Confirmation
    """
    return f"Thought recorded: {thought[:200]}..."


@tool(
    name="ask_human",
    description="Ask the human user a question and wait for their response",
    requires_capability="human_interaction",
)
async def ask_human(question: str) -> str:
    """
    Ask the human a question.
    
    This tool pauses agent execution until the human responds.
    
    Args:
        question: The question to ask
    
    Returns:
        The human's response
    """
    # In a real implementation, this would integrate with
    # the HumanEffect handling in the runtime
    return f"[Waiting for human response to: {question}]"


# =============================================================================
# Tool Registration Helper
# =============================================================================

def get_builtin_tools() -> list[Any]:
    """Get all built-in tools."""
    return [
        get_current_time,
        sleep,
        get_environment,
        calculate,
        parse_json,
        format_json,
        string_length,
        string_split,
        string_replace,
        list_length,
        list_sort,
        list_filter,
        http_get,
        http_post,
        think,
        ask_human,
    ]


def register_builtin_tools(registry: Any) -> None:
    """Register all built-in tools with a registry."""
    for tool_instance in get_builtin_tools():
        registry.register(tool_instance)
