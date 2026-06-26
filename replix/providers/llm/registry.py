"""
LLM Provider Registry.

Central registry for discovering and creating LLM providers.
Supports automatic discovery via entry points.
"""

from __future__ import annotations

import importlib
from typing import Optional, Any, Type

from replix.providers.llm.base import LLMConfig, LLMProvider


class LLMProviderRegistry:
    """
    Registry for LLM providers.
    
    Supports:
    - Manual registration
    - Lazy loading of built-in providers
    - Extension via entry points
    """
    
    _instance: Optional["LLMProviderRegistry"] = None
    _providers: dict[str, Type[LLMProvider]] = {}
    _builtin_providers: dict[str, str] = {
        "openai": "replix.providers.llm.openai:OpenAIProvider",
        "anthropic": "replix.providers.llm.anthropic:AnthropicProvider",
        "gemini": "replix.providers.llm.gemini:GeminiProvider",
        "mock": "replix.providers.llm.mock:MockProvider",
        "ollama": "replix.providers.llm.ollama:OllamaProvider",
    }
    
    def __init__(self):
        self._instances: dict[str, LLMProvider] = {}
    
    @classmethod
    def get_instance(cls) -> "LLMProviderRegistry":
        """Get or create the singleton registry instance."""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance
    
    @classmethod
    def reset(cls) -> None:
        """Reset the singleton instance (for testing)."""
        cls._instance = None
        cls._providers.clear()
    
    @classmethod
    def register(cls, name: str, provider_class: Type[LLMProvider]) -> None:
        """Register a provider class."""
        cls._providers[name] = provider_class
    
    @classmethod
    def _load_builtin(cls, name: str) -> Optional[Type[LLMProvider]]:
        """Lazy load a built-in provider."""
        if name in cls._providers:
            return cls._providers[name]
        
        if name not in cls._builtin_providers:
            return None
        
        try:
            module_path, class_name = cls._builtin_providers[name].rsplit(":", 1)
            module = importlib.import_module(module_path)
            provider_class = getattr(module, class_name)
            cls._providers[name] = provider_class
            return provider_class
        except (ImportError, AttributeError):
            return None
    
    @classmethod
    def get_provider_class(cls, name: str) -> Optional[Type[LLMProvider]]:
        """Get a provider class by name."""
        if name in cls._providers:
            return cls._providers[name]
        return cls._load_builtin(name)
    
    @classmethod
    def list_providers(cls) -> list[str]:
        """List all available provider names."""
        available = set(cls._providers.keys())
        available.update(cls._builtin_providers.keys())
        return sorted(available)
    
    async def create(
        self,
        config: LLMConfig,
        initialize: bool = True,
    ) -> LLMProvider:
        """
        Create a provider instance from config.
        
        Args:
            config: Provider configuration
            initialize: Whether to initialize the provider
        
        Returns:
            Initialized LLMProvider instance
        """
        provider_class = self.get_provider_class(config.provider)
        if provider_class is None:
            available = self.list_providers()
            raise ValueError(
                f"Unknown provider: {config.provider}. "
                f"Available: {available}"
            )
        
        provider = provider_class(config)
        
        if initialize:
            await provider.initialize()
        
        return provider
    
    async def get_or_create(
        self,
        config: LLMConfig,
    ) -> LLMProvider:
        """
        Get existing provider or create new one.
        
        Caches providers by config hash.
        """
        key = f"{config.provider}:{config.model}"
        
        if key in self._instances:
            return self._instances[key]
        
        provider = await self.create(config)
        self._instances[key] = provider
        return provider
    
    async def shutdown_all(self) -> None:
        """Shutdown all cached provider instances."""
        for provider in self._instances.values():
            await provider.shutdown()
        self._instances.clear()


# Convenience function
async def get_llm_provider(
    provider: str | LLMConfig,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    **kwargs: Any,
) -> LLMProvider:
    """
    Convenience function to get an LLM provider.
    
    Examples:
        # Simple usage
        provider = await get_llm_provider("openai", model="gpt-4")
        
        # With config
        config = LLMConfig(provider="anthropic", model="claude-3-opus")
        provider = await get_llm_provider(config)
    """
    if isinstance(provider, LLMConfig):
        config = provider
    else:
        config = LLMConfig(
            provider=provider,
            model=model or "default",
            api_key=api_key,
            **kwargs,
        )
    
    registry = LLMProviderRegistry.get_instance()
    return await registry.get_or_create(config)
