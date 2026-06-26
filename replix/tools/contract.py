"""
Tool Contract - typed tool definitions with schema generation.

Provides the @tool decorator and Tool class for defining
strongly-typed, validated tools.
"""

from __future__ import annotations

import asyncio
import functools
import inspect
import json
from dataclasses import dataclass, field
from typing import (
    Any,
    Awaitable,
    Callable,
    Dict,
    List,
    Optional,
    TypeVar,
    Union,
    get_type_hints,
)

try:
    from typing import ParamSpec
except ImportError:
    from typing_extensions import ParamSpec

from pydantic import BaseModel, Field, create_model


P = ParamSpec("P")
T = TypeVar("T")


@dataclass
class ToolParameter:
    """Definition of a tool parameter."""
    name: str
    type: str
    description: str = ""
    required: bool = True
    default: Any = None
    enum: Optional[list[str]] = None
    
    def to_json_schema(self) -> dict[str, Any]:
        """Convert to JSON Schema format."""
        schema: dict[str, Any] = {"type": self.type}
        if self.description:
            schema["description"] = self.description
        if self.enum:
            schema["enum"] = self.enum
        if self.default is not None:
            schema["default"] = self.default
        return schema


@dataclass
class ToolMetadata:
    """Metadata about a tool."""
    name: str
    description: str
    parameters: list[ToolParameter] = field(default_factory=list)
    return_type: str = "string"
    return_description: str = ""
    tags: list[str] = field(default_factory=list)
    requires_capability: Optional[str] = None
    timeout_seconds: float = 30.0
    retry_count: int = 0
    
    def to_openai_schema(self) -> dict[str, Any]:
        """Convert to OpenAI function calling schema."""
        properties = {}
        required = []
        
        for param in self.parameters:
            properties[param.name] = param.to_json_schema()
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
    
    def to_anthropic_schema(self) -> dict[str, Any]:
        """Convert to Anthropic tool schema."""
        properties = {}
        required = []
        
        for param in self.parameters:
            properties[param.name] = param.to_json_schema()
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


class Tool:
    """
    Wrapper for a tool function with metadata and validation.
    
    Tools are callable functions that agents can use to interact
    with the world. Each tool has:
    - Typed parameters with validation
    - JSON Schema for LLM integration
    - Execution with timeout and retry
    """
    
    def __init__(
        self,
        func: Callable[P, T | Awaitable[T]],
        metadata: ToolMetadata,
        input_model: Optional[type[BaseModel]] = None,
        output_model: Optional[type[BaseModel]] = None,
    ):
        self.func = func
        self.metadata = metadata
        self.input_model = input_model
        self.output_model = output_model
        self._is_async = asyncio.iscoroutinefunction(func)
        
        functools.update_wrapper(self, func)
    
    @property
    def name(self) -> str:
        return self.metadata.name
    
    @property
    def description(self) -> str:
        return self.metadata.description
    
    def validate_input(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Validate input arguments against the schema."""
        if self.input_model:
            # Pydantic validation
            validated = self.input_model(**arguments)
            return validated.model_dump()
        
        # Manual validation
        validated = {}
        for param in self.metadata.parameters:
            if param.name in arguments:
                validated[param.name] = arguments[param.name]
            elif param.required:
                raise ValueError(f"Missing required parameter: {param.name}")
            elif param.default is not None:
                validated[param.name] = param.default
        
        return validated
    
    def validate_output(self, result: Any) -> Any:
        """Validate output against the schema."""
        if self.output_model and result is not None:
            if isinstance(result, dict):
                validated = self.output_model(**result)
                return validated.model_dump()
        return result
    
    async def __call__(self, **kwargs: Any) -> Any:
        """Execute the tool with validation."""
        # Validate input
        validated_args = self.validate_input(kwargs)
        
        # Execute with timeout
        if self._is_async:
            if self.metadata.timeout_seconds:
                result = await asyncio.wait_for(
                    self.func(**validated_args),
                    timeout=self.metadata.timeout_seconds,
                )
            else:
                result = await self.func(**validated_args)
        else:
            # Run sync function in executor
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                None,
                lambda: self.func(**validated_args),
            )
        
        # Validate output
        return self.validate_output(result)
    
    def sync_call(self, **kwargs: Any) -> Any:
        """Synchronous call for non-async contexts."""
        validated_args = self.validate_input(kwargs)
        
        if self._is_async:
            raise RuntimeError("Cannot call async tool synchronously")
        
        result = self.func(**validated_args)
        return self.validate_output(result)
    
    def to_schema(self, format: str = "openai") -> dict[str, Any]:
        """Get tool schema in specified format."""
        if format == "openai":
            return self.metadata.to_openai_schema()
        elif format == "anthropic":
            return self.metadata.to_anthropic_schema()
        else:
            raise ValueError(f"Unknown format: {format}")


def _python_type_to_json(python_type: Any) -> str:
    """Convert Python type to JSON Schema type."""
    type_map = {
        str: "string",
        int: "integer",
        float: "number",
        bool: "boolean",
        list: "array",
        dict: "object",
        type(None): "null",
    }
    
    # Handle string type hints
    if isinstance(python_type, str):
        return python_type.lower()
    
    # Get origin for generics
    origin = getattr(python_type, "__origin__", None)
    if origin is not None:
        if origin is list:
            return "array"
        if origin is dict:
            return "object"
    
    return type_map.get(python_type, "string")


def _extract_parameters(func: Callable[..., Any]) -> list[ToolParameter]:
    """Extract parameters from function signature."""
    sig = inspect.signature(func)
    hints = get_type_hints(func) if hasattr(func, "__annotations__") else {}
    
    parameters = []
    for name, param in sig.parameters.items():
        if name in ("self", "cls"):
            continue
        
        # Get type
        python_type = hints.get(name, str)
        json_type = _python_type_to_json(python_type)
        
        # Get default
        has_default = param.default is not inspect.Parameter.empty
        default = param.default if has_default else None
        
        # Extract description from docstring if possible
        description = ""
        
        parameters.append(ToolParameter(
            name=name,
            type=json_type,
            description=description,
            required=not has_default,
            default=default,
        ))
    
    return parameters


def _extract_docstring_params(docstring: str) -> dict[str, str]:
    """Extract parameter descriptions from docstring."""
    params = {}
    if not docstring:
        return params
    
    lines = docstring.split("\n")
    current_param = None
    
    for line in lines:
        line = line.strip()
        
        # Google-style: param_name: description
        if line.startswith(":param "):
            parts = line[7:].split(":", 1)
            if len(parts) == 2:
                params[parts[0].strip()] = parts[1].strip()
        
        # NumPy/Google style: param_name : type
        elif ": " in line and not line.startswith(":"):
            parts = line.split(":", 1)
            name = parts[0].strip()
            if name and not name[0].isupper():
                current_param = name
                if len(parts) > 1:
                    params[name] = parts[1].strip()
    
    return params


def tool(
    name: Optional[str] = None,
    description: Optional[str] = None,
    tags: Optional[list[str]] = None,
    requires_capability: Optional[str] = None,
    timeout: float = 30.0,
    retries: int = 0,
) -> Callable[[Callable[P, T]], Tool]:
    """
    Decorator to define a tool function.
    
    Example:
        @tool(
            name="search_web",
            description="Search the web for information",
            requires_capability="web_access",
        )
        async def search_web(query: str, limit: int = 10) -> list[dict]:
            '''Search the web.
            
            Args:
                query: Search query string
                limit: Maximum results to return
            '''
            # Implementation
            pass
    """
    def decorator(func: Callable[P, T]) -> Tool:
        # Extract metadata from function
        func_name = name or func.__name__
        func_description = description or (func.__doc__ or "").split("\n")[0].strip()
        
        # Extract parameters
        parameters = _extract_parameters(func)
        
        # Try to get descriptions from docstring
        if func.__doc__:
            param_docs = _extract_docstring_params(func.__doc__)
            for param in parameters:
                if param.name in param_docs:
                    param.description = param_docs[param.name]
        
        metadata = ToolMetadata(
            name=func_name,
            description=func_description,
            parameters=parameters,
            tags=tags or [],
            requires_capability=requires_capability,
            timeout_seconds=timeout,
            retry_count=retries,
        )
        
        # Create input model for validation
        fields: dict[str, Any] = {}
        for param in parameters:
            field_type = str  # Default
            if param.type == "integer":
                field_type = int
            elif param.type == "number":
                field_type = float
            elif param.type == "boolean":
                field_type = bool
            elif param.type == "array":
                field_type = list
            elif param.type == "object":
                field_type = dict
            
            if param.required:
                fields[param.name] = (field_type, ...)
            else:
                fields[param.name] = (field_type, param.default)
        
        input_model = None
        if fields:
            input_model = create_model(f"{func_name}Input", **fields)
        
        return Tool(func, metadata, input_model)
    
    return decorator


# =============================================================================
# Built-in Tool Utilities
# =============================================================================

def create_tool_from_function(
    func: Callable[..., Any],
    name: Optional[str] = None,
    description: Optional[str] = None,
) -> Tool:
    """Create a Tool from an existing function."""
    return tool(name=name, description=description)(func)


def create_structured_tool(
    name: str,
    description: str,
    args_schema: type[BaseModel],
    func: Callable[..., Any],
) -> Tool:
    """Create a Tool with an explicit Pydantic schema."""
    parameters = []
    for field_name, field_info in args_schema.model_fields.items():
        param = ToolParameter(
            name=field_name,
            type=_python_type_to_json(field_info.annotation),
            description=str(field_info.description or ""),
            required=field_info.is_required(),
            default=field_info.default if not field_info.is_required() else None,
        )
        parameters.append(param)
    
    metadata = ToolMetadata(
        name=name,
        description=description,
        parameters=parameters,
    )
    
    return Tool(func, metadata, args_schema)
