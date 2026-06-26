"""
Dynamic Model Metadata System

Fetches and caches model information (supported models, pricing, context windows)
from provider APIs and maintains a local cache that can be updated periodically.
"""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class ModelInfo:
    """Information about a single model."""
    id: str
    provider: str
    name: str
    context_window: int = 0
    max_output_tokens: int = 0
    input_price_per_1k: float = 0.0
    output_price_per_1k: float = 0.0
    supports_tools: bool = True
    supports_vision: bool = False
    supports_streaming: bool = True
    deprecated: bool = False
    description: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelInfo":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class ProviderMetadata:
    """Metadata for a provider including all models."""
    provider: str
    models: Dict[str, ModelInfo] = field(default_factory=dict)
    last_updated: Optional[str] = None
    fetch_error: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "provider": self.provider,
            "models": {k: v.to_dict() for k, v in self.models.items()},
            "last_updated": self.last_updated,
            "fetch_error": self.fetch_error,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ProviderMetadata":
        models = {
            k: ModelInfo.from_dict(v) 
            for k, v in data.get("models", {}).items()
        }
        return cls(
            provider=data["provider"],
            models=models,
            last_updated=data.get("last_updated"),
            fetch_error=data.get("fetch_error"),
        )


class ModelMetadataManager:
    """
    Manages dynamic model metadata across providers.
    
    Features:
    - Fetch models from provider APIs
    - Cache metadata locally
    - Periodic updates
    - Fallback to static data
    """
    
    DEFAULT_CACHE_PATH = Path(__file__).parent / "model_cache.json"
    CACHE_TTL_HOURS = 24  # Update cache every 24 hours
    
    # Static fallback data (used if API fetch fails)
    STATIC_MODELS: Dict[str, Dict[str, ModelInfo]] = {
        "openai": {
            "gpt-4o": ModelInfo(
                id="gpt-4o", provider="openai", name="GPT-4o",
                context_window=128000, max_output_tokens=4096,
                input_price_per_1k=0.005, output_price_per_1k=0.015,
                supports_tools=True, supports_vision=True,
            ),
            "gpt-4o-mini": ModelInfo(
                id="gpt-4o-mini", provider="openai", name="GPT-4o Mini",
                context_window=128000, max_output_tokens=16384,
                input_price_per_1k=0.00015, output_price_per_1k=0.0006,
                supports_tools=True, supports_vision=True,
            ),
            "gpt-4-turbo": ModelInfo(
                id="gpt-4-turbo", provider="openai", name="GPT-4 Turbo",
                context_window=128000, max_output_tokens=4096,
                input_price_per_1k=0.01, output_price_per_1k=0.03,
                supports_tools=True, supports_vision=True,
            ),
            "gpt-4": ModelInfo(
                id="gpt-4", provider="openai", name="GPT-4",
                context_window=8192, max_output_tokens=4096,
                input_price_per_1k=0.03, output_price_per_1k=0.06,
                supports_tools=True, supports_vision=False,
            ),
            "gpt-3.5-turbo": ModelInfo(
                id="gpt-3.5-turbo", provider="openai", name="GPT-3.5 Turbo",
                context_window=16385, max_output_tokens=4096,
                input_price_per_1k=0.0005, output_price_per_1k=0.0015,
                supports_tools=True, supports_vision=False,
            ),
            "o1": ModelInfo(
                id="o1", provider="openai", name="o1",
                context_window=200000, max_output_tokens=100000,
                input_price_per_1k=0.015, output_price_per_1k=0.06,
                supports_tools=False, supports_vision=True,
            ),
            "o1-mini": ModelInfo(
                id="o1-mini", provider="openai", name="o1-mini",
                context_window=128000, max_output_tokens=65536,
                input_price_per_1k=0.003, output_price_per_1k=0.012,
                supports_tools=False, supports_vision=False,
            ),
        },
        "anthropic": {
            "claude-3-5-sonnet-20241022": ModelInfo(
                id="claude-3-5-sonnet-20241022", provider="anthropic", name="Claude 3.5 Sonnet",
                context_window=200000, max_output_tokens=8192,
                input_price_per_1k=0.003, output_price_per_1k=0.015,
                supports_tools=True, supports_vision=True,
            ),
            "claude-3-5-haiku-20241022": ModelInfo(
                id="claude-3-5-haiku-20241022", provider="anthropic", name="Claude 3.5 Haiku",
                context_window=200000, max_output_tokens=8192,
                input_price_per_1k=0.0008, output_price_per_1k=0.004,
                supports_tools=True, supports_vision=True,
            ),
            "claude-3-opus-20240229": ModelInfo(
                id="claude-3-opus-20240229", provider="anthropic", name="Claude 3 Opus",
                context_window=200000, max_output_tokens=4096,
                input_price_per_1k=0.015, output_price_per_1k=0.075,
                supports_tools=True, supports_vision=True,
            ),
            "claude-3-sonnet-20240229": ModelInfo(
                id="claude-3-sonnet-20240229", provider="anthropic", name="Claude 3 Sonnet",
                context_window=200000, max_output_tokens=4096,
                input_price_per_1k=0.003, output_price_per_1k=0.015,
                supports_tools=True, supports_vision=True,
            ),
            "claude-3-haiku-20240307": ModelInfo(
                id="claude-3-haiku-20240307", provider="anthropic", name="Claude 3 Haiku",
                context_window=200000, max_output_tokens=4096,
                input_price_per_1k=0.00025, output_price_per_1k=0.00125,
                supports_tools=True, supports_vision=True,
            ),
        },
        "gemini": {
            "gemini-2.0-flash-exp": ModelInfo(
                id="gemini-2.0-flash-exp", provider="gemini", name="Gemini 2.0 Flash",
                context_window=1000000, max_output_tokens=8192,
                input_price_per_1k=0.0001, output_price_per_1k=0.0004,
                supports_tools=True, supports_vision=True,
            ),
            "gemini-1.5-pro": ModelInfo(
                id="gemini-1.5-pro", provider="gemini", name="Gemini 1.5 Pro",
                context_window=2000000, max_output_tokens=8192,
                input_price_per_1k=0.00125, output_price_per_1k=0.005,
                supports_tools=True, supports_vision=True,
            ),
            "gemini-1.5-flash": ModelInfo(
                id="gemini-1.5-flash", provider="gemini", name="Gemini 1.5 Flash",
                context_window=1000000, max_output_tokens=8192,
                input_price_per_1k=0.000075, output_price_per_1k=0.0003,
                supports_tools=True, supports_vision=True,
            ),
            "gemini-1.0-pro": ModelInfo(
                id="gemini-1.0-pro", provider="gemini", name="Gemini 1.0 Pro",
                context_window=32760, max_output_tokens=8192,
                input_price_per_1k=0.0005, output_price_per_1k=0.0015,
                supports_tools=True, supports_vision=False,
            ),
        },
        "ollama": {
            "llama3.2": ModelInfo(
                id="llama3.2", provider="ollama", name="Llama 3.2",
                context_window=128000, max_output_tokens=8192,
                input_price_per_1k=0.0, output_price_per_1k=0.0,
                supports_tools=True,
            ),
            "mistral": ModelInfo(
                id="mistral", provider="ollama", name="Mistral 7B",
                context_window=32000, max_output_tokens=8192,
                input_price_per_1k=0.0, output_price_per_1k=0.0,
                supports_tools=False,
            ),
            "codellama": ModelInfo(
                id="codellama", provider="ollama", name="CodeLlama",
                context_window=16000, max_output_tokens=4096,
                input_price_per_1k=0.0, output_price_per_1k=0.0,
                supports_tools=False,
            ),
        },
    }
    
    def __init__(self, cache_path: Optional[Path] = None):
        self.cache_path = cache_path or self.DEFAULT_CACHE_PATH
        self._metadata: Dict[str, ProviderMetadata] = {}
        self._loaded = False
    
    def _load_cache(self) -> bool:
        """Load metadata from cache file."""
        if not self.cache_path.exists():
            return False
        
        try:
            with open(self.cache_path, "r") as f:
                data = json.load(f)
            
            for provider, meta_dict in data.items():
                self._metadata[provider] = ProviderMetadata.from_dict(meta_dict)
            
            return True
        except Exception:
            return False
    
    def _save_cache(self) -> None:
        """Save metadata to cache file."""
        data = {k: v.to_dict() for k, v in self._metadata.items()}
        
        # Ensure directory exists
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(self.cache_path, "w") as f:
            json.dump(data, f, indent=2)
    
    def _load_static(self) -> None:
        """Load static fallback data."""
        for provider, models in self.STATIC_MODELS.items():
            self._metadata[provider] = ProviderMetadata(
                provider=provider,
                models=dict(models),
                last_updated=datetime.now().isoformat(),
            )
    
    async def initialize(self) -> None:
        """Initialize metadata manager."""
        if self._loaded:
            return
        
        # Try loading from cache first
        if not self._load_cache():
            # Fall back to static data
            self._load_static()
            self._save_cache()
        
        self._loaded = True
    
    async def fetch_openai_models(self) -> Dict[str, ModelInfo]:
        """Fetch models from OpenAI API."""
        try:
            from openai import AsyncOpenAI
            
            api_key = os.environ.get("OPENAI_API_KEY")
            base_url = os.environ.get("OPENAI_BASE_URL")
            
            if not api_key:
                raise ValueError("OPENAI_API_KEY not set")
            
            client = AsyncOpenAI(api_key=api_key, base_url=base_url)
            
            models_response = await client.models.list()
            
            models = {}
            for model in models_response.data:
                model_id = model.id
                
                # Get pricing from static data or defaults
                static = self.STATIC_MODELS.get("openai", {}).get(model_id)
                
                models[model_id] = ModelInfo(
                    id=model_id,
                    provider="openai",
                    name=model_id,
                    context_window=static.context_window if static else 8192,
                    max_output_tokens=static.max_output_tokens if static else 4096,
                    input_price_per_1k=static.input_price_per_1k if static else 0.0,
                    output_price_per_1k=static.output_price_per_1k if static else 0.0,
                    supports_tools=True,
                )
            
            await client.close()
            return models
            
        except Exception as e:
            raise RuntimeError(f"Failed to fetch OpenAI models: {e}")
    
    async def fetch_ollama_models(self) -> Dict[str, ModelInfo]:
        """Fetch models from local Ollama instance."""
        try:
            import httpx
            
            async with httpx.AsyncClient() as client:
                response = await client.get("http://localhost:11434/api/tags", timeout=5.0)
                
                if response.status_code != 200:
                    raise ValueError(f"Ollama returned {response.status_code}")
                
                data = response.json()
                
                models = {}
                for model in data.get("models", []):
                    model_id = model["name"]
                    models[model_id] = ModelInfo(
                        id=model_id,
                        provider="ollama",
                        name=model_id,
                        context_window=32000,  # Default
                        max_output_tokens=8192,
                        input_price_per_1k=0.0,  # Local = free
                        output_price_per_1k=0.0,
                        supports_tools=False,
                    )
                
                return models
                
        except Exception as e:
            raise RuntimeError(f"Failed to fetch Ollama models: {e}")
    
    async def refresh_provider(self, provider: str) -> ProviderMetadata:
        """Refresh metadata for a specific provider."""
        fetch_funcs = {
            "openai": self.fetch_openai_models,
            "ollama": self.fetch_ollama_models,
        }
        
        if provider in fetch_funcs:
            try:
                models = await fetch_funcs[provider]()
                self._metadata[provider] = ProviderMetadata(
                    provider=provider,
                    models=models,
                    last_updated=datetime.now().isoformat(),
                )
            except Exception as e:
                # Keep existing data but update error
                if provider not in self._metadata:
                    self._metadata[provider] = ProviderMetadata(
                        provider=provider,
                        models=dict(self.STATIC_MODELS.get(provider, {})),
                        last_updated=datetime.now().isoformat(),
                        fetch_error=str(e),
                    )
                else:
                    self._metadata[provider].fetch_error = str(e)
        else:
            # Use static data for providers without API
            self._metadata[provider] = ProviderMetadata(
                provider=provider,
                models=dict(self.STATIC_MODELS.get(provider, {})),
                last_updated=datetime.now().isoformat(),
            )
        
        self._save_cache()
        return self._metadata[provider]
    
    async def refresh_all(self) -> Dict[str, ProviderMetadata]:
        """Refresh metadata for all providers."""
        for provider in ["openai", "anthropic", "gemini", "ollama"]:
            await self.refresh_provider(provider)
        return self._metadata
    
    def get_provider(self, provider: str) -> Optional[ProviderMetadata]:
        """Get metadata for a provider."""
        return self._metadata.get(provider)
    
    def get_model(self, provider: str, model_id: str) -> Optional[ModelInfo]:
        """Get info for a specific model."""
        meta = self._metadata.get(provider)
        if meta:
            return meta.models.get(model_id)
        return None
    
    def get_all_models(self) -> List[ModelInfo]:
        """Get all models across all providers."""
        models = []
        for meta in self._metadata.values():
            models.extend(meta.models.values())
        return models
    
    def list_providers(self) -> List[str]:
        """List all available providers."""
        return list(self._metadata.keys())
    
    def get_pricing(self, provider: str, model_id: str) -> Optional[Dict[str, float]]:
        """Get pricing for a model."""
        model = self.get_model(provider, model_id)
        if model:
            return {
                "input_per_1k": model.input_price_per_1k,
                "output_per_1k": model.output_price_per_1k,
            }
        return None
    
    def calculate_cost(
        self,
        provider: str,
        model_id: str,
        input_tokens: int,
        output_tokens: int,
    ) -> float:
        """Calculate cost for a given usage."""
        pricing = self.get_pricing(provider, model_id)
        if pricing:
            input_cost = (input_tokens / 1000) * pricing["input_per_1k"]
            output_cost = (output_tokens / 1000) * pricing["output_per_1k"]
            return input_cost + output_cost
        return 0.0
    
    def is_cache_stale(self, provider: str) -> bool:
        """Check if cache is stale for a provider."""
        meta = self._metadata.get(provider)
        if not meta or not meta.last_updated:
            return True
        
        try:
            last_updated = datetime.fromisoformat(meta.last_updated)
            age = datetime.now() - last_updated
            return age > timedelta(hours=self.CACHE_TTL_HOURS)
        except Exception:
            return True


# Global instance
_manager: Optional[ModelMetadataManager] = None


def get_model_manager() -> ModelMetadataManager:
    """Get the global model metadata manager."""
    global _manager
    if _manager is None:
        _manager = ModelMetadataManager()
    return _manager


async def refresh_model_metadata() -> Dict[str, ProviderMetadata]:
    """Refresh model metadata for all providers."""
    manager = get_model_manager()
    await manager.initialize()
    return await manager.refresh_all()


# CLI for manual updates
if __name__ == "__main__":
    import sys
    
    async def main():
        print("=" * 60)
        print("📊 REPLIX MODEL METADATA MANAGER")
        print("=" * 60)
        
        manager = get_model_manager()
        await manager.initialize()
        
        if len(sys.argv) > 1 and sys.argv[1] == "--refresh":
            print("\nRefreshing model metadata...")
            await manager.refresh_all()
            print("✅ Metadata refreshed and cached")
        
        print("\n📋 Available Providers and Models:")
        for provider in manager.list_providers():
            meta = manager.get_provider(provider)
            if meta:
                print(f"\n  {provider.upper()} ({len(meta.models)} models)")
                if meta.fetch_error:
                    print(f"    ⚠️ Last fetch error: {meta.fetch_error}")
                for model_id, info in sorted(meta.models.items()):
                    price = f"${info.input_price_per_1k:.4f}/${info.output_price_per_1k:.4f}"
                    ctx = f"{info.context_window:,}" if info.context_window else "N/A"
                    print(f"    - {model_id}: {price} per 1K, ctx={ctx}")
        
        print(f"\n📁 Cache: {manager.cache_path}")
        print("=" * 60)
    
    asyncio.run(main())
