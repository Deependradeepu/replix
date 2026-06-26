"""
Plugin system for Replix.

Provides a unified interface for registering and discovering plugins
including providers, tools, and extensions.
"""

from __future__ import annotations

import importlib
import importlib.metadata
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Any, Callable, Generic, TypeVar

from pydantic import BaseModel


class PluginType(str, Enum):
    """Types of plugins that can be registered."""
    LLM_PROVIDER = "llm_provider"
    MEMORY_PROVIDER = "memory_provider"
    LEDGER_PROVIDER = "ledger_provider"
    TOOL = "tool"
    MIDDLEWARE = "middleware"
    OBSERVER = "observer"
    POLICY = "policy"
    MCP_SERVER = "mcp_server"


@dataclass
class PluginMetadata:
    """Metadata about a plugin."""
    name: str
    version: str
    plugin_type: PluginType
    description: str = ""
    author: str = ""
    homepage: str = ""
    requires: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)


T = TypeVar("T")


class Plugin(ABC, Generic[T]):
    """
    Base class for all Replix plugins.
    
    Plugins provide a standardized way to extend framework functionality.
    """
    
    @property
    @abstractmethod
    def metadata(self) -> PluginMetadata:
        """Plugin metadata."""
        pass
    
    @abstractmethod
    async def initialize(self, config: dict[str, Any]) -> None:
        """Initialize the plugin with configuration."""
        pass
    
    @abstractmethod
    async def shutdown(self) -> None:
        """Clean up plugin resources."""
        pass
    
    @abstractmethod
    def get_instance(self) -> T:
        """Get the plugin instance."""
        pass


class PluginRegistry:
    """
    Central registry for all plugins.
    
    Supports automatic discovery via entry points.
    """
    
    _instance: Optional["PluginRegistry"] = None
    
    def __init__(self):
        self._plugins: dict[PluginType, dict[str, Plugin[Any]]] = {
            plugin_type: {} for plugin_type in PluginType
        }
        self._initialized: set[str] = set()
    
    @classmethod
    def get_instance(cls) -> "PluginRegistry":
        """Get or create the singleton registry instance."""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance
    
    @classmethod
    def reset(cls) -> None:
        """Reset the singleton instance (for testing)."""
        cls._instance = None
    
    def register(self, plugin: Plugin[Any]) -> None:
        """Register a plugin."""
        meta = plugin.metadata
        self._plugins[meta.plugin_type][meta.name] = plugin
    
    def unregister(self, plugin_type: PluginType, name: str) -> None:
        """Unregister a plugin."""
        if name in self._plugins[plugin_type]:
            del self._plugins[plugin_type][name]
            self._initialized.discard(f"{plugin_type.value}:{name}")
    
    def get(self, plugin_type: PluginType, name: str) -> Optional[Plugin[Any]]:
        """Get a registered plugin."""
        return self._plugins[plugin_type].get(name)
    
    def get_all(self, plugin_type: PluginType) -> list[Plugin[Any]]:
        """Get all plugins of a specific type."""
        return list(self._plugins[plugin_type].values())
    
    def list_names(self, plugin_type: PluginType) -> list[str]:
        """List all registered plugin names of a type."""
        return list(self._plugins[plugin_type].keys())
    
    async def initialize_plugin(
        self,
        plugin_type: PluginType,
        name: str,
        config: Optional[dict[str, Any]] = None,
    ) -> Plugin[Any]:
        """Initialize a specific plugin."""
        plugin = self.get(plugin_type, name)
        if plugin is None:
            raise ValueError(f"Plugin not found: {plugin_type.value}:{name}")
        
        key = f"{plugin_type.value}:{name}"
        if key not in self._initialized:
            await plugin.initialize(config or {})
            self._initialized.add(key)
        
        return plugin
    
    async def shutdown_all(self) -> None:
        """Shutdown all initialized plugins."""
        for plugin_type in self._plugins.values():
            for plugin in plugin_type.values():
                key = f"{plugin.metadata.plugin_type.value}:{plugin.metadata.name}"
                if key in self._initialized:
                    await plugin.shutdown()
        self._initialized.clear()
    
    def discover_entrypoints(self, group: str = "replix.plugins") -> int:
        """
        Discover and register plugins from entry points.
        
        Returns the number of plugins discovered.
        """
        count = 0
        try:
            eps = importlib.metadata.entry_points(group=group)
            for ep in eps:
                try:
                    plugin_class = ep.load()
                    if isinstance(plugin_class, type) and issubclass(plugin_class, Plugin):
                        self.register(plugin_class())
                        count += 1
                except Exception:
                    pass  # Skip failed plugin loads
        except Exception:
            pass
        return count


# =============================================================================
# Provider Base Classes
# =============================================================================

class ProviderConfig(BaseModel):
    """Base configuration for providers."""
    name: str
    enabled: bool = True
    priority: int = 0
    options: dict[str, Any] = {}
    
    class Config:
        """Pydantic model configuration - allow extra fields."""
        extra = "allow"


class Provider(ABC, Generic[T]):
    """
    Base class for all providers (LLM, Memory, Ledger, etc.)
    
    Providers are pluggable implementations of core interfaces.
    """
    
    def __init__(self, config: ProviderConfig):
        self.config = config
        self._initialized = False
    
    @property
    def name(self) -> str:
        return self.config.name
    
    @property
    def is_initialized(self) -> bool:
        return self._initialized
    
    @abstractmethod
    async def initialize(self) -> None:
        """Initialize the provider."""
        pass
    
    @abstractmethod
    async def shutdown(self) -> None:
        """Cleanup provider resources."""
        pass
    
    @abstractmethod
    async def health_check(self) -> bool:
        """Check if provider is healthy."""
        pass
    
    def _mark_initialized(self) -> None:
        self._initialized = True


class ProviderFactory(Generic[T]):
    """
    Factory for creating provider instances.
    
    Supports registration of provider classes and creation by name.
    """
    
    def __init__(self):
        self._providers: dict[str, type[Provider[T]]] = {}
        self._instances: dict[str, Provider[T]] = {}
    
    def register(
        self, 
        name: str, 
        provider_class: type[Provider[T]],
    ) -> None:
        """Register a provider class."""
        self._providers[name] = provider_class
    
    def create(
        self, 
        name: str, 
        config: Optional[ProviderConfig] = None,
    ) -> Provider[T]:
        """Create a provider instance."""
        if name not in self._providers:
            available = list(self._providers.keys())
            raise ValueError(
                f"Unknown provider: {name}. Available: {available}"
            )
        
        provider_class = self._providers[name]
        actual_config = config or ProviderConfig(name=name)
        return provider_class(actual_config)
    
    async def get_or_create(
        self,
        name: str,
        config: Optional[ProviderConfig] = None,
    ) -> Provider[T]:
        """Get existing instance or create new one."""
        if name in self._instances:
            return self._instances[name]
        
        instance = self.create(name, config)
        await instance.initialize()
        self._instances[name] = instance
        return instance
    
    def list_providers(self) -> list[str]:
        """List all registered provider names."""
        return list(self._providers.keys())
    
    async def shutdown_all(self) -> None:
        """Shutdown all created instances."""
        for instance in self._instances.values():
            await instance.shutdown()
        self._instances.clear()


# =============================================================================
# Middleware System
# =============================================================================

class MiddlewareContext(BaseModel):
    """Context passed through middleware chain."""
    request: Any
    metadata: dict[str, Any] = {}
    
    class Config:
        """Pydantic model configuration - allow arbitrary types."""
        arbitrary_types_allowed = True


MiddlewareHandler = Callable[[MiddlewareContext], Any]


class Middleware(ABC):
    """
    Base class for middleware.
    
    Middleware can intercept and modify requests/responses.
    """
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Middleware name."""
        pass
    
    @property
    def order(self) -> int:
        """Execution order (lower = earlier)."""
        return 100
    
    @abstractmethod
    async def __call__(
        self,
        context: MiddlewareContext,
        next_handler: MiddlewareHandler,
    ) -> Any:
        """Execute middleware logic."""
        pass


class MiddlewareChain:
    """Chain of middleware that processes requests."""
    
    def __init__(self):
        self._middleware: list[Middleware] = []
    
    def add(self, middleware: Middleware) -> "MiddlewareChain":
        """Add middleware to the chain."""
        self._middleware.append(middleware)
        self._middleware.sort(key=lambda m: m.order)
        return self
    
    def remove(self, name: str) -> bool:
        """Remove middleware by name."""
        for i, m in enumerate(self._middleware):
            if m.name == name:
                del self._middleware[i]
                return True
        return False
    
    async def execute(
        self,
        context: MiddlewareContext,
        final_handler: MiddlewareHandler,
    ) -> Any:
        """Execute the middleware chain."""
        
        async def build_chain(index: int) -> MiddlewareHandler:
            if index >= len(self._middleware):
                return final_handler
            
            middleware = self._middleware[index]
            next_handler = await build_chain(index + 1)
            
            async def handler(ctx: MiddlewareContext) -> Any:
                return await middleware(ctx, next_handler)
            
            return handler
        
        chain = await build_chain(0)
        return await chain(context)
