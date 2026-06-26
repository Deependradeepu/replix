"""
Tests for the tool system.
"""

import pytest
import asyncio
from typing import Any

from replix.tools.contract import (
    tool,
    Tool,
    ToolParameter,
    ToolMetadata,
    create_tool_from_function,
)
from replix.tools.registry import ToolRegistry
from replix.tools.executor import ToolExecutor, ToolExecutorConfig


class TestToolDecorator:
    """Tests for the @tool decorator."""
    
    def test_basic_tool(self):
        """Test basic tool definition."""
        @tool(name="greet", description="Greet someone")
        async def greet(name: str) -> str:
            return f"Hello, {name}!"
        
        assert isinstance(greet, Tool)
        assert greet.name == "greet"
        assert greet.description == "Greet someone"
    
    def test_tool_with_defaults(self):
        """Test tool with default parameters."""
        @tool()
        async def add(a: int, b: int = 0) -> int:
            return a + b
        
        # Check metadata
        assert add.name == "add"
        params = add.metadata.parameters
        assert len(params) == 2
        assert params[0].required
        assert not params[1].required
    
    def test_tool_schema_generation(self):
        """Test OpenAI schema generation."""
        @tool(name="search", description="Search for items")
        async def search(query: str, limit: int = 10) -> list:
            return []
        
        schema = search.to_schema("openai")
        
        assert schema["type"] == "function"
        assert schema["function"]["name"] == "search"
        assert "query" in schema["function"]["parameters"]["properties"]
        assert "query" in schema["function"]["parameters"]["required"]
    
    @pytest.mark.asyncio
    async def test_tool_execution(self):
        """Test tool execution."""
        @tool()
        async def multiply(a: int, b: int) -> int:
            return a * b
        
        result = await multiply(a=3, b=4)
        assert result == 12
    
    @pytest.mark.asyncio
    async def test_sync_tool(self):
        """Test synchronous tool."""
        @tool()
        def sync_add(a: int, b: int) -> int:
            return a + b
        
        result = await sync_add(a=2, b=3)
        assert result == 5


class TestToolRegistry:
    """Tests for ToolRegistry."""
    
    def setup_method(self):
        """Create fresh registry for each test."""
        self.registry = ToolRegistry()
    
    def test_register_tool(self):
        """Test registering a tool."""
        @tool(name="test_tool")
        async def test_func() -> str:
            return "test"
        
        self.registry.register(test_func)
        
        assert "test_tool" in self.registry.list_names()
        assert self.registry.get("test_tool") is test_func
    
    def test_decorator_registration(self):
        """Test using registry decorator."""
        @self.registry.tool(name="registered_tool")
        async def my_tool() -> str:
            return "result"
        
        assert "registered_tool" in self.registry.list_names()
    
    def test_get_schemas(self):
        """Test getting schemas."""
        @self.registry.tool(name="tool1", description="First tool")
        async def tool1(x: int) -> int:
            return x
        
        @self.registry.tool(name="tool2", description="Second tool")
        async def tool2(y: str) -> str:
            return y
        
        schemas = self.registry.get_schemas(format="openai")
        
        assert len(schemas) == 2
        names = [s["function"]["name"] for s in schemas]
        assert "tool1" in names
        assert "tool2" in names
    
    def test_unregister(self):
        """Test unregistering a tool."""
        @self.registry.tool(name="temp_tool")
        async def temp() -> None:
            pass
        
        assert "temp_tool" in self.registry.list_names()
        
        self.registry.unregister("temp_tool")
        
        assert "temp_tool" not in self.registry.list_names()


class TestToolExecutor:
    """Tests for ToolExecutor."""
    
    def setup_method(self):
        """Set up executor with registry."""
        self.registry = ToolRegistry()
        self.executor = ToolExecutor(self.registry)
        
        # Register test tools
        @self.registry.tool(name="echo")
        async def echo(message: str) -> str:
            return message
        
        @self.registry.tool(name="divide")
        async def divide(a: float, b: float) -> float:
            return a / b
        
        @self.registry.tool(name="slow_task")
        async def slow_task() -> str:
            await asyncio.sleep(0.1)
            return "done"
    
    @pytest.mark.asyncio
    async def test_execute_tool(self):
        """Test executing a tool."""
        result = await self.executor.execute("echo", {"message": "hello"})
        
        assert result.is_success
        assert result.output == "hello"
    
    @pytest.mark.asyncio
    async def test_execute_with_error(self):
        """Test handling execution errors."""
        result = await self.executor.execute("divide", {"a": 10, "b": 0})
        
        assert not result.is_success
        assert result.error is not None
        assert "division" in result.error.lower()
    
    @pytest.mark.asyncio
    async def test_execute_unknown_tool(self):
        """Test executing unknown tool."""
        result = await self.executor.execute("nonexistent", {})
        
        assert not result.is_success
        assert "not found" in result.error.lower()
    
    @pytest.mark.asyncio
    async def test_execution_tracing(self):
        """Test that executions are traced."""
        await self.executor.execute("echo", {"message": "test"})
        
        traces = self.executor.traces
        assert len(traces) == 1
        assert traces[0].tool_name == "echo"
        assert traces[0].success
    
    @pytest.mark.asyncio
    async def test_batch_execution(self):
        """Test batch tool execution."""
        calls = [
            ("echo", {"message": "one"}),
            ("echo", {"message": "two"}),
            ("echo", {"message": "three"}),
        ]
        
        results = await self.executor.execute_batch(calls)
        
        assert len(results) == 3
        assert all(r.is_success for r in results)
        outputs = [r.output for r in results]
        assert "one" in outputs
        assert "two" in outputs
        assert "three" in outputs


class TestToolParameter:
    """Tests for ToolParameter."""
    
    def test_to_json_schema(self):
        """Test JSON schema conversion."""
        param = ToolParameter(
            name="query",
            type="string",
            description="Search query",
            required=True,
        )
        
        schema = param.to_json_schema()
        
        assert schema["type"] == "string"
        assert schema["description"] == "Search query"
    
    def test_enum_parameter(self):
        """Test enum parameter."""
        param = ToolParameter(
            name="color",
            type="string",
            enum=["red", "green", "blue"],
        )
        
        schema = param.to_json_schema()
        
        assert schema["enum"] == ["red", "green", "blue"]
