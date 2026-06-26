"""
In-memory provider for development and testing.

Fast, ephemeral storage using Python data structures.
"""

from __future__ import annotations

import asyncio
import heapq
from collections import defaultdict
from datetime import datetime, timezone, timedelta
from typing import Optional, Any

from replix.providers.memory.base import (
    MemoryConfig,
    MemoryItem,
    MemoryProvider,
    MemoryType,
    SearchResult,
)


class LocalMemoryProvider(MemoryProvider):
    """
    In-memory provider using Python dictionaries.
    
    Features:
    - Fast key-value operations
    - Simple text-based search (no vectors)
    - TTL support
    - Namespace isolation
    """
    
    # Class-level storage for persistence across instances
    _stores: dict[str, dict[str, MemoryItem]] = defaultdict(dict)
    
    @property
    def name(self) -> str:
        return "local"
    
    def __init__(self, config: MemoryConfig):
        super().__init__(config)
        self._store_key = f"{config.namespace}"
    
    @property
    def _store(self) -> dict[str, MemoryItem]:
        return self._stores[self._store_key]
    
    async def initialize(self) -> None:
        """Initialize the local store."""
        self._initialized = True
    
    async def shutdown(self) -> None:
        """Cleanup (no-op for local)."""
        self._initialized = False
    
    async def health_check(self) -> bool:
        """Always healthy."""
        return True
    
    async def store(
        self,
        key: str,
        content: str,
        memory_type: MemoryType = MemoryType.EPISODIC,
        metadata: Optional[dict[str, Any]] = None,
        importance: float = 0.5,
        ttl_seconds: Optional[int] = None,
    ) -> MemoryItem:
        """Store a memory item."""
        expires_at = None
        if ttl_seconds or self.config.ttl_seconds:
            ttl = ttl_seconds or self.config.ttl_seconds
            expires_at = datetime.now(timezone.utc) + timedelta(seconds=ttl)
        
        item = MemoryItem(
            id=key,
            content=content,
            memory_type=memory_type,
            metadata=metadata or {},
            importance=importance,
            expires_at=expires_at,
        )
        
        self._store[key] = item
        
        # Enforce max items
        if self.config.max_items and len(self._store) > self.config.max_items:
            await self._evict_oldest()
        
        return item
    
    async def get(self, key: str) -> Optional[MemoryItem]:
        """Get a memory by key."""
        item = self._store.get(key)
        if item is None:
            return None
        
        if item.is_expired:
            del self._store[key]
            return None
        
        item.touch()
        return item
    
    async def update(
        self,
        key: str,
        content: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
        importance: Optional[float] = None,
    ) -> Optional[MemoryItem]:
        """Update an existing memory."""
        item = self._store.get(key)
        if item is None:
            return None
        
        if content is not None:
            item.content = content
        if metadata is not None:
            item.metadata = {**item.metadata, **metadata}
        if importance is not None:
            item.importance = importance
        
        item.updated_at = datetime.now(timezone.utc)
        return item
    
    async def delete(self, key: str) -> bool:
        """Delete a memory."""
        if key in self._store:
            del self._store[key]
            return True
        return False
    
    async def exists(self, key: str) -> bool:
        """Check if a memory exists."""
        item = self._store.get(key)
        if item and item.is_expired:
            del self._store[key]
            return False
        return key in self._store
    
    async def search(
        self,
        query: str,
        limit: int = 10,
        memory_type: Optional[MemoryType] = None,
        metadata_filter: Optional[dict[str, Any]] = None,
        min_score: Optional[float] = None,
    ) -> list[SearchResult]:
        """Search using simple text matching."""
        results: list[tuple[float, MemoryItem]] = []
        query_lower = query.lower()
        query_words = set(query_lower.split())
        
        for item in self._store.values():
            if item.is_expired:
                continue
            
            if memory_type and item.memory_type != memory_type:
                continue
            
            if metadata_filter:
                match = all(
                    item.metadata.get(k) == v
                    for k, v in metadata_filter.items()
                )
                if not match:
                    continue
            
            # Simple word overlap scoring
            content_lower = item.content.lower()
            content_words = set(content_lower.split())
            
            # Calculate similarity
            overlap = len(query_words & content_words)
            if overlap == 0 and query_lower not in content_lower:
                continue
            
            # Score based on word overlap and importance
            score = (overlap / max(len(query_words), 1)) * 0.7 + item.importance * 0.3
            
            if min_score and score < min_score:
                continue
            
            results.append((score, item))
        
        # Sort by score descending
        results.sort(key=lambda x: x[0], reverse=True)
        
        return [
            SearchResult(item=item, score=score)
            for score, item in results[:limit]
        ]
    
    async def list(
        self,
        prefix: Optional[str] = None,
        memory_type: Optional[MemoryType] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[MemoryItem]:
        """List memories with filtering."""
        items = []
        
        for key, item in self._store.items():
            if item.is_expired:
                continue
            
            if prefix and not key.startswith(prefix):
                continue
            
            if memory_type and item.memory_type != memory_type:
                continue
            
            items.append(item)
        
        # Sort by created_at descending
        items.sort(key=lambda x: x.created_at, reverse=True)
        
        return items[offset:offset + limit]
    
    async def clear(self) -> int:
        """Clear all memories."""
        count = len(self._store)
        self._store.clear()
        return count
    
    async def count(self) -> int:
        """Count non-expired memories."""
        return sum(1 for item in self._store.values() if not item.is_expired)
    
    async def _evict_oldest(self) -> None:
        """Evict oldest items to stay under max_items."""
        if not self.config.max_items:
            return
        
        while len(self._store) > self.config.max_items:
            # Find oldest item
            oldest_key = min(
                self._store.keys(),
                key=lambda k: self._store[k].updated_at,
            )
            del self._store[oldest_key]
    
    @classmethod
    def reset_all(cls) -> None:
        """Reset all stores (for testing)."""
        cls._stores.clear()


class VectorMemoryProvider(MemoryProvider):
    """
    In-memory provider with vector similarity search.
    
    Uses numpy for efficient vector operations.
    Requires an embedding function to be provided.
    """
    
    @property
    def name(self) -> str:
        return "vector"
    
    def __init__(
        self,
        config: MemoryConfig,
        embedding_fn: Any = None,  # Callable[[str], list[float]]
    ):
        super().__init__(config)
        self._items: dict[str, MemoryItem] = {}
        self._embeddings: dict[str, list[float]] = {}
        self._embedding_fn = embedding_fn
    
    async def initialize(self) -> None:
        """Initialize the vector store."""
        try:
            import numpy as np
            self._np = np
        except ImportError:
            raise ImportError(
                "numpy is required for VectorMemoryProvider. "
                "Install with: pip install numpy"
            )
        self._initialized = True
    
    async def shutdown(self) -> None:
        """Cleanup resources."""
        self._items.clear()
        self._embeddings.clear()
        self._initialized = False
    
    async def health_check(self) -> bool:
        return self._initialized
    
    async def get_embedding(self, text: str) -> list[float]:
        """Get embedding using configured function."""
        if self._embedding_fn is None:
            raise ValueError("No embedding function configured")
        
        result = self._embedding_fn(text)
        if asyncio.iscoroutine(result):
            return await result
        return result
    
    async def store(
        self,
        key: str,
        content: str,
        memory_type: MemoryType = MemoryType.EPISODIC,
        metadata: Optional[dict[str, Any]] = None,
        importance: float = 0.5,
        ttl_seconds: Optional[int] = None,
    ) -> MemoryItem:
        """Store with embedding."""
        expires_at = None
        if ttl_seconds:
            expires_at = datetime.now(timezone.utc) + timedelta(seconds=ttl_seconds)
        
        # Generate embedding
        embedding = await self.get_embedding(content)
        
        item = MemoryItem(
            id=key,
            content=content,
            memory_type=memory_type,
            metadata=metadata or {},
            embedding=embedding,
            importance=importance,
            expires_at=expires_at,
        )
        
        self._items[key] = item
        self._embeddings[key] = embedding
        
        return item
    
    async def get(self, key: str) -> Optional[MemoryItem]:
        item = self._items.get(key)
        if item and not item.is_expired:
            item.touch()
            return item
        return None
    
    async def update(
        self,
        key: str,
        content: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
        importance: Optional[float] = None,
    ) -> Optional[MemoryItem]:
        item = self._items.get(key)
        if item is None:
            return None
        
        if content is not None:
            item.content = content
            # Re-embed
            embedding = await self.get_embedding(content)
            item.embedding = embedding
            self._embeddings[key] = embedding
        
        if metadata is not None:
            item.metadata = {**item.metadata, **metadata}
        if importance is not None:
            item.importance = importance
        
        item.updated_at = datetime.now(timezone.utc)
        return item
    
    async def delete(self, key: str) -> bool:
        if key in self._items:
            del self._items[key]
            del self._embeddings[key]
            return True
        return False
    
    async def exists(self, key: str) -> bool:
        return key in self._items
    
    async def search(
        self,
        query: str,
        limit: int = 10,
        memory_type: Optional[MemoryType] = None,
        metadata_filter: Optional[dict[str, Any]] = None,
        min_score: Optional[float] = None,
    ) -> list[SearchResult]:
        """Search using cosine similarity."""
        if not self._embeddings:
            return []
        
        query_embedding = await self.get_embedding(query)
        query_vec = self._np.array(query_embedding)
        query_norm = self._np.linalg.norm(query_vec)
        
        results: list[SearchResult] = []
        
        for key, embedding in self._embeddings.items():
            item = self._items[key]
            
            if item.is_expired:
                continue
            
            if memory_type and item.memory_type != memory_type:
                continue
            
            if metadata_filter:
                match = all(
                    item.metadata.get(k) == v
                    for k, v in metadata_filter.items()
                )
                if not match:
                    continue
            
            # Cosine similarity
            item_vec = self._np.array(embedding)
            item_norm = self._np.linalg.norm(item_vec)
            
            if query_norm == 0 or item_norm == 0:
                continue
            
            similarity = float(self._np.dot(query_vec, item_vec) / (query_norm * item_norm))
            
            threshold = min_score or self.config.similarity_threshold
            if similarity < threshold:
                continue
            
            results.append(SearchResult(
                item=item,
                score=similarity,
                distance=1 - similarity,
            ))
        
        results.sort(key=lambda x: x.score, reverse=True)
        return results[:limit]
    
    async def list(
        self,
        prefix: Optional[str] = None,
        memory_type: Optional[MemoryType] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[MemoryItem]:
        items = []
        for key, item in self._items.items():
            if item.is_expired:
                continue
            if prefix and not key.startswith(prefix):
                continue
            if memory_type and item.memory_type != memory_type:
                continue
            items.append(item)
        
        items.sort(key=lambda x: x.created_at, reverse=True)
        return items[offset:offset + limit]
    
    async def clear(self) -> int:
        count = len(self._items)
        self._items.clear()
        self._embeddings.clear()
        return count
    
    async def count(self) -> int:
        return len(self._items)
