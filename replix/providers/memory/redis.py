"""
Redis Memory Provider.

Persistent memory storage using Redis with optional RediSearch.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone, timedelta
from typing import Optional, Any

from replix.providers.memory.base import (
    MemoryConfig,
    MemoryItem,
    MemoryProvider,
    MemoryType,
    SearchResult,
)


class RedisMemoryProvider(MemoryProvider):
    """
    Redis-based memory provider.
    
    Features:
    - Persistent storage
    - TTL support
    - Optional vector search with RediSearch
    - Namespace isolation via key prefixes
    """
    
    @property
    def name(self) -> str:
        return "redis"
    
    def __init__(self, config: MemoryConfig):
        super().__init__(config)
        self._redis: Any = None
        self._key_prefix = f"replix:{config.namespace}:"
        
        # Redis connection params from config
        self._host = config.extra.get("host", "localhost")
        self._port = config.extra.get("port", 6379)
        self._db = config.extra.get("db", 0)
        self._password = config.extra.get("password")
        self._use_vector = config.extra.get("use_vector", False)
    
    def _key(self, key: str) -> str:
        """Generate namespaced key."""
        return f"{self._key_prefix}{key}"
    
    async def initialize(self) -> None:
        """Initialize Redis connection."""
        try:
            import redis.asyncio as redis
        except ImportError:
            raise ImportError(
                "redis package is required. Install with: pip install redis"
            )
        
        self._redis = redis.Redis(
            host=self._host,
            port=self._port,
            db=self._db,
            password=self._password,
            decode_responses=True,
        )
        
        # Test connection
        await self._redis.ping()
        self._initialized = True
    
    async def shutdown(self) -> None:
        """Close Redis connection."""
        if self._redis:
            await self._redis.close()
        self._initialized = False
    
    async def health_check(self) -> bool:
        """Check Redis connection."""
        try:
            await self._redis.ping()
            return True
        except Exception:
            return False
    
    def _serialize_item(self, item: MemoryItem) -> str:
        """Serialize item to JSON."""
        data = item.model_dump()
        data["created_at"] = item.created_at.isoformat()
        data["updated_at"] = item.updated_at.isoformat()
        if item.expires_at:
            data["expires_at"] = item.expires_at.isoformat()
        return json.dumps(data)
    
    def _deserialize_item(self, data: str) -> MemoryItem:
        """Deserialize item from JSON."""
        parsed = json.loads(data)
        parsed["created_at"] = datetime.fromisoformat(parsed["created_at"])
        parsed["updated_at"] = datetime.fromisoformat(parsed["updated_at"])
        if parsed.get("expires_at"):
            parsed["expires_at"] = datetime.fromisoformat(parsed["expires_at"])
        parsed["memory_type"] = MemoryType(parsed["memory_type"])
        return MemoryItem(**parsed)
    
    async def store(
        self,
        key: str,
        content: str,
        memory_type: MemoryType = MemoryType.EPISODIC,
        metadata: Optional[dict[str, Any]] = None,
        importance: float = 0.5,
        ttl_seconds: Optional[int] = None,
    ) -> MemoryItem:
        """Store memory in Redis."""
        expires_at = None
        ttl = ttl_seconds or self.config.ttl_seconds
        if ttl:
            expires_at = datetime.now(timezone.utc) + timedelta(seconds=ttl)
        
        item = MemoryItem(
            id=key,
            content=content,
            memory_type=memory_type,
            metadata=metadata or {},
            importance=importance,
            expires_at=expires_at,
        )
        
        redis_key = self._key(key)
        await self._redis.set(redis_key, self._serialize_item(item))
        
        if ttl:
            await self._redis.expire(redis_key, ttl)
        
        return item
    
    async def get(self, key: str) -> Optional[MemoryItem]:
        """Get memory from Redis."""
        data = await self._redis.get(self._key(key))
        if data is None:
            return None
        
        item = self._deserialize_item(data)
        item.touch()
        
        # Update access info
        await self._redis.set(self._key(key), self._serialize_item(item))
        
        return item
    
    async def update(
        self,
        key: str,
        content: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
        importance: Optional[float] = None,
    ) -> Optional[MemoryItem]:
        """Update memory in Redis."""
        item = await self.get(key)
        if item is None:
            return None
        
        if content is not None:
            item.content = content
        if metadata is not None:
            item.metadata = {**item.metadata, **metadata}
        if importance is not None:
            item.importance = importance
        
        item.updated_at = datetime.now(timezone.utc)
        
        await self._redis.set(self._key(key), self._serialize_item(item))
        
        return item
    
    async def delete(self, key: str) -> bool:
        """Delete memory from Redis."""
        result = await self._redis.delete(self._key(key))
        return result > 0
    
    async def exists(self, key: str) -> bool:
        """Check if key exists."""
        return await self._redis.exists(self._key(key)) > 0
    
    async def search(
        self,
        query: str,
        limit: int = 10,
        memory_type: Optional[MemoryType] = None,
        metadata_filter: Optional[dict[str, Any]] = None,
        min_score: Optional[float] = None,
    ) -> list[SearchResult]:
        """
        Search memories.
        
        Uses simple text matching unless RediSearch is available.
        """
        # Get all keys with prefix
        pattern = f"{self._key_prefix}*"
        keys = []
        
        async for key in self._redis.scan_iter(match=pattern, count=1000):
            keys.append(key)
        
        query_lower = query.lower()
        query_words = set(query_lower.split())
        results: list[SearchResult] = []
        
        for key in keys:
            data = await self._redis.get(key)
            if data is None:
                continue
            
            item = self._deserialize_item(data)
            
            if memory_type and item.memory_type != memory_type:
                continue
            
            if metadata_filter:
                match = all(
                    item.metadata.get(k) == v
                    for k, v in metadata_filter.items()
                )
                if not match:
                    continue
            
            # Text matching
            content_lower = item.content.lower()
            content_words = set(content_lower.split())
            
            overlap = len(query_words & content_words)
            if overlap == 0 and query_lower not in content_lower:
                continue
            
            score = (overlap / max(len(query_words), 1)) * 0.7 + item.importance * 0.3
            
            if min_score and score < min_score:
                continue
            
            results.append(SearchResult(item=item, score=score))
        
        results.sort(key=lambda x: x.score, reverse=True)
        return results[:limit]
    
    async def list(
        self,
        prefix: Optional[str] = None,
        memory_type: Optional[MemoryType] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[MemoryItem]:
        """List memories from Redis."""
        pattern = f"{self._key_prefix}{prefix or ''}*"
        items: list[MemoryItem] = []
        
        async for key in self._redis.scan_iter(match=pattern, count=1000):
            data = await self._redis.get(key)
            if data is None:
                continue
            
            item = self._deserialize_item(data)
            
            if memory_type and item.memory_type != memory_type:
                continue
            
            items.append(item)
        
        items.sort(key=lambda x: x.created_at, reverse=True)
        return items[offset:offset + limit]
    
    async def clear(self) -> int:
        """Clear all memories in namespace."""
        pattern = f"{self._key_prefix}*"
        count = 0
        
        async for key in self._redis.scan_iter(match=pattern, count=1000):
            await self._redis.delete(key)
            count += 1
        
        return count
    
    async def count(self) -> int:
        """Count memories in namespace."""
        pattern = f"{self._key_prefix}*"
        count = 0
        
        async for _ in self._redis.scan_iter(match=pattern, count=1000):
            count += 1
        
        return count
