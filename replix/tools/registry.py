"""
Tool Registry - central registry for tool management.

Provides tool discovery, registration, and capability-based access.
"""

from __future__ import annotations

from typing import Optional, Any, Callable

from replix.tools.contract import Tool, tool as tool_decorator


class ToolRegistry:
    """
    Central registry for all registered tools.
    
    Features:
    - Tool registration and discovery
    - Capability-based access control
    - Schema export for LLM integration
    - Tag-based filtering
    """
    
    _instance: Optional["ToolRegistry"] = None
    
    def __init__(self):
        self._tools: dict[str, Tool] = {}
        self._capabilities: dict[str, set[str]] = {}  # capability -> tool names
        self._tags: dict[str, set[str]] = {}  # tag -> tool names
    
    @classmethod
    def get_instance(cls) -> "ToolRegistry":
        """Get or create the singleton registry."""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance
    
    @classmethod
    def reset(cls) -> None:
        """Reset the singleton (for testing)."""
        cls._instance = None
    
    def register(self, tool_instance: Tool) -> None:
        """
        Register a tool.
        
        Args:
            tool_instance: The tool to register
        """
        self._tools[tool_instance.name] = tool_instance
        
        # Index by capability
        if tool_instance.metadata.requires_capability:
            cap = tool_instance.metadata.requires_capability
            if cap not in self._capabilities:
                self._capabilities[cap] = set()
            self._capabilities[cap].add(tool_instance.name)
        
        # Index by tags
        for tag in tool_instance.metadata.tags:
            if tag not in self._tags:
                self._tags[tag] = set()
            self._tags[tag].add(tool_instance.name)
    
    def unregister(self, name: str) -> bool:
        """
        Unregister a tool.
        
        Args:
            name: Tool name
        
        Returns:
            True if removed, False if not found
        """
        if name not in self._tools:
            return False
        
        tool_instance = self._tools[name]
        
        # Remove from capability index
        if tool_instance.metadata.requires_capability:
            cap = tool_instance.metadata.requires_capability
            if cap in self._capabilities:
                self._capabilities[cap].discard(name)
        
        # Remove from tag index
        for tag in tool_instance.metadata.tags:
            if tag in self._tags:
                self._tags[tag].discard(name)
        
        del self._tools[name]
        return True
    
    def get(self, name: str) -> Optional[Tool]:
        """Get a tool by name."""
        return self._tools.get(name)
    
    def get_all(self) -> list[Tool]:
        """Get all registered tools."""
        return list(self._tools.values())
    
    def list_names(self) -> list[str]:
        """List all tool names."""
        return list(self._tools.keys())
    
    def find_by_tag(self, tag: str) -> list[Tool]:
        """Find tools by tag."""
        names = self._tags.get(tag, set())
        return [self._tools[name] for name in names if name in self._tools]
    
    def find_by_capability(self, capability: str) -> list[Tool]:
        """Find tools requiring a specific capability."""
        names = self._capabilities.get(capability, set())
        return [self._tools[name] for name in names if name in self._tools]
    
    def filter_by_capabilities(
        self,
        granted_capabilities: set[str],
    ) -> list[Tool]:
        """
        Get tools accessible with given capabilities.
        
        Args:
            granted_capabilities: Set of granted capabilities
        
        Returns:
            List of accessible tools
        """
        accessible = []
        for tool_instance in self._tools.values():
            cap = tool_instance.metadata.requires_capability
            if cap is None or cap in granted_capabilities or "*" in granted_capabilities:
                accessible.append(tool_instance)
        return accessible
    
    def get_schemas(
        self,
        format: str = "openai",
        capabilities: Optional[set[str]] = None,
        tags: Optional[list[str]] = None,
    ) -> list[dict[str, Any]]:
        """
        Get tool schemas for LLM integration.
        
        Args:
            format: Schema format ('openai' or 'anthropic')
            capabilities: Filter by capabilities (None = all tools)
            tags: Filter by tags (None = all tools)
        
        Returns:
            List of tool schemas
        """
        tools = self._tools.values()
        
        # Filter by capabilities
        if capabilities is not None:
            tools = [
                t for t in tools
                if t.metadata.requires_capability is None
                or t.metadata.requires_capability in capabilities
                or "*" in capabilities
            ]
        
        # Filter by tags
        if tags:
            tag_set = set(tags)
            tools = [
                t for t in tools
                if tag_set.intersection(t.metadata.tags)
            ]
        
        return [t.to_schema(format) for t in tools]
    
    def tool(
        self,
        name: Optional[str] = None,
        description: Optional[str] = None,
        **kwargs: Any,
    ) -> Callable[[Callable[..., Any]], Tool]:
        """
        Decorator that registers a tool.
        
        Example:
            registry = ToolRegistry.get_instance()
            
            @registry.tool(name="my_tool")
            def my_tool(x: int) -> int:
                return x * 2
        """
        def decorator(func: Callable[..., Any]) -> Tool:
            tool_instance = tool_decorator(
                name=name,
                description=description,
                **kwargs,
            )(func)
            self.register(tool_instance)
            return tool_instance
        
        return decorator


# =============================================================================
# Global Registry Shortcuts
# =============================================================================

def get_registry() -> ToolRegistry:
    """Get the global tool registry."""
    return ToolRegistry.get_instance()


def register_tool(tool_instance: Tool) -> None:
    """Register a tool in the global registry."""
    get_registry().register(tool_instance)


def get_tool(name: str) -> Optional[Tool]:
    """Get a tool from the global registry."""
    return get_registry().get(name)


def list_tools() -> list[str]:
    """List all tools in the global registry."""
    return get_registry().list_names()
