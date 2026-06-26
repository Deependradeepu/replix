"""
Tests for memory providers.
"""

import pytest
import asyncio
from datetime import datetime, timezone, timedelta

from replix.providers.memory.base import (
    MemoryProvider,
    MemoryItem,
    MemoryType,
    MemoryConfig,
    SearchResult,
)
from replix.providers.memory.local import LocalMemoryProvider


class TestMemoryItem:
    """Tests for MemoryItem."""
    
    def test_create_item(self):
        """Test creating a memory item."""
        item = MemoryItem(
            id="test-1",
            content="Test content",
            memory_type=MemoryType.EPISODIC,
        )
        
        assert item.id == "test-1"
        assert item.content == "Test content"
        assert item.memory_type == MemoryType.EPISODIC
        assert not item.is_expired
    
    def test_expired_item(self):
        """Test expired item detection."""
        past = datetime.now(timezone.utc) - timedelta(hours=1)
        item = MemoryItem(
            id="test-1",
            content="Test",
            memory_type=MemoryType.WORKING,
            expires_at=past,
        )
        
        assert item.is_expired
    
    def test_touch(self):
        """Test touching an item updates access count."""
        item = MemoryItem(
            id="test-1",
            content="Test",
            memory_type=MemoryType.EPISODIC,
        )
        
        original_count = item.access_count
        item.touch()
        
        assert item.access_count == original_count + 1


class TestLocalMemoryProvider:
    """Tests for LocalMemoryProvider."""
    
    @pytest.fixture
    def provider(self):
        """Create provider for tests."""
        LocalMemoryProvider.reset_all()
        config = MemoryConfig(
            provider="local",
            namespace="test",
            max_items=100,
        )
        return LocalMemoryProvider(config)
    
    @pytest.mark.asyncio
    async def test_store_and_get(self, provider):
        """Test storing and retrieving."""
        await provider.initialize()
        
        item = await provider.store(
            key="key1",
            content="value1",
            memory_type=MemoryType.EPISODIC,
        )
        
        retrieved = await provider.get("key1")
        
        assert retrieved is not None
        assert retrieved.content == "value1"
        
        await provider.shutdown()
    
    @pytest.mark.asyncio
    async def test_update(self, provider):
        """Test updating an item."""
        await provider.initialize()
        
        await provider.store(
            key="key1",
            content="original",
            memory_type=MemoryType.EPISODIC,
        )
        
        await provider.update("key1", content="updated")
        retrieved = await provider.get("key1")
        
        assert retrieved.content == "updated"
        
        await provider.shutdown()
    
    @pytest.mark.asyncio
    async def test_delete(self, provider):
        """Test deleting an item."""
        await provider.initialize()
        
        await provider.store(
            key="key1",
            content="value",
            memory_type=MemoryType.EPISODIC,
        )
        
        assert await provider.exists("key1")
        
        await provider.delete("key1")
        
        assert not await provider.exists("key1")
        
        await provider.shutdown()
    
    @pytest.mark.asyncio
    async def test_search(self, provider):
        """Test searching items."""
        await provider.initialize()
        
        for i in range(5):
            await provider.store(
                key=f"item-{i}",
                content=f"Test content {i}",
                memory_type=MemoryType.SEMANTIC,
            )
        
        results = await provider.search("content 2", limit=10)
        
        assert len(results) > 0
        assert any("content 2" in r.item.content for r in results)
        
        await provider.shutdown()
    
    @pytest.mark.asyncio
    async def test_list(self, provider):
        """Test listing items."""
        await provider.initialize()
        
        for i in range(3):
            await provider.store(
                key=f"item-{i}",
                content=f"Content {i}",
                memory_type=MemoryType.EPISODIC,
            )
        
        items = await provider.list(limit=10)
        
        assert len(items) == 3
        
        await provider.shutdown()
    
    @pytest.mark.asyncio
    async def test_clear(self, provider):
        """Test clearing all items."""
        await provider.initialize()
        
        for i in range(5):
            await provider.store(
                key=f"item-{i}",
                content=f"Content {i}",
                memory_type=MemoryType.EPISODIC,
            )
        
        assert await provider.count() == 5
        
        await provider.clear()
        
        assert await provider.count() == 0
        
        await provider.shutdown()
    
    @pytest.mark.asyncio
    async def test_health_check(self, provider):
        """Test health check."""
        await provider.initialize()
        
        healthy = await provider.health_check()
        
        assert healthy
        
        await provider.shutdown()
    
    @pytest.mark.asyncio
    async def test_max_items_eviction(self):
        """Test eviction when max items exceeded."""
        LocalMemoryProvider.reset_all()
        config = MemoryConfig(
            provider="local",
            namespace="test_evict",
            max_items=3,
        )
        provider = LocalMemoryProvider(config)
        await provider.initialize()
        
        # Store more than max
        for i in range(5):
            await provider.store(
                key=f"item-{i}",
                content=f"Content {i}",
                memory_type=MemoryType.EPISODIC,
            )
            await asyncio.sleep(0.01)  # Ensure different timestamps
        
        count = await provider.count()
        assert count <= 3
        
        await provider.shutdown()
