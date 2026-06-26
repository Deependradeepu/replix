"""
Base Memory Provider interface.

Defines the abstract interface for all memory providers.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Optional, Any
from uuid import uuid4

from pydantic import BaseModel, Field


class MemoryType(str, Enum):
    """Types of memory storage."""
    EPISODIC = "episodic"      # Specific events/conversations
    SEMANTIC = "semantic"      # Facts and knowledge
    PROCEDURAL = "procedural"  # Skills and procedures
    WORKING = "working"        # Short-term active memory


class MemoryItem(BaseModel):
    """A single memory item."""
    id: str = Field(default_factory=lambda: str(uuid4()))
    content: str
    memory_type: MemoryType = MemoryType.EPISODIC
    metadata: dict[str, Any] = Field(default_factory=dict)
    embedding: Optional[list[float]] = None
    importance: float = 0.5
    access_count: int = 0
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    expires_at: Optional[datetime] = None
    
    @property
    def is_expired(self) -> bool:
        if self.expires_at is None:
            return False
        return datetime.now(timezone.utc) > self.expires_at
    
    def touch(self) -> None:
        """Update access time and count."""
        self.access_count += 1
        self.updated_at = datetime.now(timezone.utc)


class SearchResult(BaseModel):
    """Result from a memory search."""
    item: MemoryItem
    score: float  # Similarity/relevance score
    distance: Optional[float] = None  # Vector distance if applicable


class MemoryConfig(BaseModel):
    """Configuration for memory providers."""
    provider: str
    namespace: str = "default"
    max_items: Optional[int] = None
    ttl_seconds: Optional[int] = None
    embedding_model: Optional[str] = None
    embedding_dimensions: int = 1536
    similarity_threshold: float = 0.7
    extra: dict[str, Any] = Field(default_factory=dict)
    
    class Config:
        """Pydantic model configuration - allow extra fields for provider-specific options."""
        extra = "allow"


class MemoryProvider(ABC):
    """
    Abstract base class for memory providers.
    
    Provides a unified interface for:
    - Key-value storage
    - Vector similarity search
    - Memory lifecycle management
    """
    
    def __init__(self, config: MemoryConfig):
        self.config = config
        self._initialized = False
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Provider name."""
        pass
    
    @property
    def namespace(self) -> str:
        """Current namespace."""
        return self.config.namespace
    
    @abstractmethod
    async def initialize(self) -> None:
        """Initialize the provider."""
        pass
    
    @abstractmethod
    async def shutdown(self) -> None:
        """Cleanup resources."""
        pass
    
    @abstractmethod
    async def health_check(self) -> bool:
        """Check if provider is healthy."""
        pass
    
    # =========================================================================
    # CRUD Operations
    # =========================================================================
    
    @abstractmethod
    async def store(
        self,
        key: str,
        content: str,
        memory_type: MemoryType = MemoryType.EPISODIC,
        metadata: Optional[dict[str, Any]] = None,
        importance: float = 0.5,
        ttl_seconds: Optional[int] = None,
    ) -> MemoryItem:
        """
        Store a memory item.
        
        Args:
            key: Unique key for the memory
            content: Text content to store
            memory_type: Type of memory
            metadata: Additional metadata
            importance: Importance score (0-1)
            ttl_seconds: Time to live in seconds
        
        Returns:
            The stored MemoryItem
        """
        pass
    
    @abstractmethod
    async def get(self, key: str) -> Optional[MemoryItem]:
        """
        Retrieve a memory by key.
        
        Args:
            key: Memory key
        
        Returns:
            MemoryItem or None if not found
        """
        pass
    
    @abstractmethod
    async def update(
        self,
        key: str,
        content: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
        importance: Optional[float] = None,
    ) -> Optional[MemoryItem]:
        """
        Update an existing memory.
        
        Args:
            key: Memory key
            content: New content (if provided)
            metadata: New metadata (if provided)
            importance: New importance (if provided)
        
        Returns:
            Updated MemoryItem or None if not found
        """
        pass
    
    @abstractmethod
    async def delete(self, key: str) -> bool:
        """
        Delete a memory.
        
        Args:
            key: Memory key
        
        Returns:
            True if deleted, False if not found
        """
        pass
    
    @abstractmethod
    async def exists(self, key: str) -> bool:
        """Check if a memory exists."""
        pass
    
    # =========================================================================
    # Search Operations
    # =========================================================================
    
    @abstractmethod
    async def search(
        self,
        query: str,
        limit: int = 10,
        memory_type: Optional[MemoryType] = None,
        metadata_filter: Optional[dict[str, Any]] = None,
        min_score: Optional[float] = None,
    ) -> list[SearchResult]:
        """
        Search memories by semantic similarity.
        
        Args:
            query: Search query
            limit: Maximum results
            memory_type: Filter by memory type
            metadata_filter: Filter by metadata
            min_score: Minimum similarity score
        
        Returns:
            List of SearchResults
        """
        pass
    
    @abstractmethod
    async def list(
        self,
        prefix: Optional[str] = None,
        memory_type: Optional[MemoryType] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[MemoryItem]:
        """
        List memories with optional filtering.
        
        Args:
            prefix: Key prefix filter
            memory_type: Filter by type
            limit: Maximum results
            offset: Pagination offset
        
        Returns:
            List of MemoryItems
        """
        pass
    
    # =========================================================================
    # Batch Operations
    # =========================================================================
    
    async def store_batch(
        self,
        items: Optional[list[tuple[str, str, dict[str, Any]]]],
    ) -> list[MemoryItem]:
        """
        Store multiple memories at once.
        
        Args:
            items: List of (key, content, metadata) tuples
        
        Returns:
            List of stored MemoryItems
        """
        results = []
        for key, content, metadata in items:
            item = await self.store(key, content, metadata=metadata)
            results.append(item)
        return results
    
    async def delete_batch(self, keys: list[str]) -> int:
        """
        Delete multiple memories.
        
        Args:
            keys: List of keys to delete
        
        Returns:
            Number of items deleted
        """
        count = 0
        for key in keys:
            if await self.delete(key):
                count += 1
        return count
    
    # =========================================================================
    # Lifecycle Operations
    # =========================================================================
    
    @abstractmethod
    async def clear(self) -> int:
        """
        Clear all memories in the namespace.
        
        Returns:
            Number of items cleared
        """
        pass
    
    async def cleanup_expired(self) -> int:
        """
        Remove expired memories.
        
        Returns:
            Number of items removed
        """
        # Default implementation - providers can override
        items = await self.list(limit=10000)
        count = 0
        for item in items:
            if item.is_expired:
                if await self.delete(item.id):
                    count += 1
        return count
    
    @abstractmethod
    async def count(self) -> int:
        """Get total number of memories."""
        pass
    
    # =========================================================================
    # Embedding Operations
    # =========================================================================
    
    async def get_embedding(self, text: str) -> list[float]:
        """
        Get embedding for text.
        
        Override this method to use custom embedding providers.
        """
        raise NotImplementedError(
            "Embedding not implemented. Override get_embedding or use a provider with embeddings."
        )
