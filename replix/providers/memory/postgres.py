"""
PostgreSQL Memory Provider with pgvector.

Production-grade vector storage using PostgreSQL.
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


class PostgresMemoryProvider(MemoryProvider):
    """
    PostgreSQL-based memory provider with pgvector support.
    
    Features:
    - ACID-compliant storage
    - Vector similarity search (requires pgvector extension)
    - Full-text search
    - Efficient indexing
    """
    
    @property
    def name(self) -> str:
        return "postgres"
    
    def __init__(self, config: MemoryConfig):
        super().__init__(config)
        self._pool: Any = None
        self._table_name = f"replix_memories_{config.namespace}"
        
        # PostgreSQL connection params
        self._dsn = config.extra.get(
            "dsn",
            "postgresql://localhost/replix"
        )
        self._use_vector = config.extra.get("use_vector", True)
        self._vector_dimensions = config.embedding_dimensions
    
    async def initialize(self) -> None:
        """Initialize PostgreSQL connection pool."""
        try:
            import asyncpg
        except ImportError:
            raise ImportError(
                "asyncpg is required. Install with: pip install asyncpg"
            )
        
        self._pool = await asyncpg.create_pool(self._dsn)
        
        # Create table if not exists
        await self._create_table()
        self._initialized = True
    
    async def _create_table(self) -> None:
        """Create the memories table."""
        async with self._pool.acquire() as conn:
            # Enable pgvector if available
            if self._use_vector:
                try:
                    await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
                except Exception:
                    self._use_vector = False
            
            vector_column = ""
            if self._use_vector:
                vector_column = f", embedding vector({self._vector_dimensions})"
            
            await conn.execute(f"""
                CREATE TABLE IF NOT EXISTS {self._table_name} (
                    id TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    memory_type TEXT NOT NULL,
                    metadata JSONB DEFAULT '{{}}',
                    importance FLOAT DEFAULT 0.5,
                    access_count INTEGER DEFAULT 0,
                    created_at TIMESTAMPTZ DEFAULT NOW(),
                    updated_at TIMESTAMPTZ DEFAULT NOW(),
                    expires_at TIMESTAMPTZ
                    {vector_column}
                )
            """)
            
            # Create indexes
            await conn.execute(f"""
                CREATE INDEX IF NOT EXISTS idx_{self._table_name}_type
                ON {self._table_name} (memory_type)
            """)
            
            await conn.execute(f"""
                CREATE INDEX IF NOT EXISTS idx_{self._table_name}_created
                ON {self._table_name} (created_at DESC)
            """)
            
            if self._use_vector:
                await conn.execute(f"""
                    CREATE INDEX IF NOT EXISTS idx_{self._table_name}_embedding
                    ON {self._table_name} 
                    USING ivfflat (embedding vector_cosine_ops)
                    WITH (lists = 100)
                """)
    
    async def shutdown(self) -> None:
        """Close PostgreSQL connection pool."""
        if self._pool:
            await self._pool.close()
        self._initialized = False
    
    async def health_check(self) -> bool:
        """Check PostgreSQL connection."""
        try:
            async with self._pool.acquire() as conn:
                await conn.execute("SELECT 1")
            return True
        except Exception:
            return False
    
    async def store(
        self,
        key: str,
        content: str,
        memory_type: MemoryType = MemoryType.EPISODIC,
        metadata: Optional[dict[str, Any]] = None,
        importance: float = 0.5,
        ttl_seconds: Optional[int] = None,
    ) -> MemoryItem:
        """Store memory in PostgreSQL."""
        expires_at = None
        if ttl_seconds:
            expires_at = datetime.now(timezone.utc) + timedelta(seconds=ttl_seconds)
        
        item = MemoryItem(
            id=key,
            content=content,
            memory_type=memory_type,
            metadata=metadata or {},
            importance=importance,
            expires_at=expires_at,
        )
        
        async with self._pool.acquire() as conn:
            if self._use_vector and hasattr(self, '_embedding_fn'):
                embedding = await self.get_embedding(content)
                await conn.execute(f"""
                    INSERT INTO {self._table_name}
                    (id, content, memory_type, metadata, importance, expires_at, embedding)
                    VALUES ($1, $2, $3, $4, $5, $6, $7)
                    ON CONFLICT (id) DO UPDATE SET
                        content = EXCLUDED.content,
                        memory_type = EXCLUDED.memory_type,
                        metadata = EXCLUDED.metadata,
                        importance = EXCLUDED.importance,
                        expires_at = EXCLUDED.expires_at,
                        embedding = EXCLUDED.embedding,
                        updated_at = NOW()
                """, key, content, memory_type.value, json.dumps(metadata or {}),
                     importance, expires_at, str(embedding))
            else:
                await conn.execute(f"""
                    INSERT INTO {self._table_name}
                    (id, content, memory_type, metadata, importance, expires_at)
                    VALUES ($1, $2, $3, $4, $5, $6)
                    ON CONFLICT (id) DO UPDATE SET
                        content = EXCLUDED.content,
                        memory_type = EXCLUDED.memory_type,
                        metadata = EXCLUDED.metadata,
                        importance = EXCLUDED.importance,
                        expires_at = EXCLUDED.expires_at,
                        updated_at = NOW()
                """, key, content, memory_type.value, json.dumps(metadata or {}),
                     importance, expires_at)
        
        return item
    
    async def get(self, key: str) -> Optional[MemoryItem]:
        """Get memory from PostgreSQL."""
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(f"""
                SELECT * FROM {self._table_name}
                WHERE id = $1
                AND (expires_at IS NULL OR expires_at > NOW())
            """, key)
            
            if row is None:
                return None
            
            # Update access count
            await conn.execute(f"""
                UPDATE {self._table_name}
                SET access_count = access_count + 1, updated_at = NOW()
                WHERE id = $1
            """, key)
            
            return self._row_to_item(row)
    
    def _row_to_item(self, row: Any) -> MemoryItem:
        """Convert database row to MemoryItem."""
        return MemoryItem(
            id=row["id"],
            content=row["content"],
            memory_type=MemoryType(row["memory_type"]),
            metadata=json.loads(row["metadata"]) if isinstance(row["metadata"], str) else row["metadata"],
            importance=row["importance"],
            access_count=row["access_count"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            expires_at=row["expires_at"],
        )
    
    async def update(
        self,
        key: str,
        content: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
        importance: Optional[float] = None,
    ) -> Optional[MemoryItem]:
        """Update memory in PostgreSQL."""
        async with self._pool.acquire() as conn:
            # Build dynamic update
            updates = ["updated_at = NOW()"]
            values: list[Any] = []
            param_count = 1
            
            if content is not None:
                updates.append(f"content = ${param_count}")
                values.append(content)
                param_count += 1
            
            if metadata is not None:
                updates.append(f"metadata = ${param_count}")
                values.append(json.dumps(metadata))
                param_count += 1
            
            if importance is not None:
                updates.append(f"importance = ${param_count}")
                values.append(importance)
                param_count += 1
            
            values.append(key)
            
            result = await conn.fetchrow(f"""
                UPDATE {self._table_name}
                SET {', '.join(updates)}
                WHERE id = ${param_count}
                RETURNING *
            """, *values)
            
            if result is None:
                return None
            
            return self._row_to_item(result)
    
    async def delete(self, key: str) -> bool:
        """Delete memory from PostgreSQL."""
        async with self._pool.acquire() as conn:
            result = await conn.execute(f"""
                DELETE FROM {self._table_name} WHERE id = $1
            """, key)
            return "DELETE 1" in result
    
    async def exists(self, key: str) -> bool:
        """Check if key exists."""
        async with self._pool.acquire() as conn:
            result = await conn.fetchval(f"""
                SELECT EXISTS(
                    SELECT 1 FROM {self._table_name}
                    WHERE id = $1
                    AND (expires_at IS NULL OR expires_at > NOW())
                )
            """, key)
            return result
    
    async def search(
        self,
        query: str,
        limit: int = 10,
        memory_type: Optional[MemoryType] = None,
        metadata_filter: Optional[dict[str, Any]] = None,
        min_score: Optional[float] = None,
    ) -> list[SearchResult]:
        """Search using vector similarity or full-text."""
        async with self._pool.acquire() as conn:
            # Build WHERE clause
            conditions = ["(expires_at IS NULL OR expires_at > NOW())"]
            values: list[Any] = []
            param_count = 1
            
            if memory_type:
                conditions.append(f"memory_type = ${param_count}")
                values.append(memory_type.value)
                param_count += 1
            
            if metadata_filter:
                for key, value in metadata_filter.items():
                    conditions.append(f"metadata->>'{key}' = ${param_count}")
                    values.append(str(value))
                    param_count += 1
            
            where_clause = " AND ".join(conditions)
            
            # Use vector search if available
            if self._use_vector and hasattr(self, '_embedding_fn'):
                embedding = await self.get_embedding(query)
                
                values.append(str(embedding))
                param_count_embed = param_count
                param_count += 1
                
                values.append(limit)
                
                rows = await conn.fetch(f"""
                    SELECT *,
                           1 - (embedding <=> ${param_count_embed}::vector) as similarity
                    FROM {self._table_name}
                    WHERE {where_clause}
                    ORDER BY embedding <=> ${param_count_embed}::vector
                    LIMIT ${param_count}
                """, *values)
                
                results = []
                for row in rows:
                    score = row["similarity"]
                    if min_score and score < min_score:
                        continue
                    results.append(SearchResult(
                        item=self._row_to_item(row),
                        score=score,
                        distance=1 - score,
                    ))
                return results
            
            else:
                # Full-text search fallback
                values.append(f"%{query}%")
                values.append(limit)
                
                rows = await conn.fetch(f"""
                    SELECT *,
                           similarity(content, ${param_count}) as score
                    FROM {self._table_name}
                    WHERE {where_clause}
                    AND content ILIKE ${param_count}
                    ORDER BY score DESC
                    LIMIT ${param_count + 1}
                """, *values)
                
                return [
                    SearchResult(
                        item=self._row_to_item(row),
                        score=row.get("score", 0.5),
                    )
                    for row in rows
                ]
    
    async def list(
        self,
        prefix: Optional[str] = None,
        memory_type: Optional[MemoryType] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[MemoryItem]:
        """List memories from PostgreSQL."""
        async with self._pool.acquire() as conn:
            conditions = ["(expires_at IS NULL OR expires_at > NOW())"]
            values: list[Any] = []
            param_count = 1
            
            if prefix:
                conditions.append(f"id LIKE ${param_count}")
                values.append(f"{prefix}%")
                param_count += 1
            
            if memory_type:
                conditions.append(f"memory_type = ${param_count}")
                values.append(memory_type.value)
                param_count += 1
            
            values.extend([limit, offset])
            
            rows = await conn.fetch(f"""
                SELECT * FROM {self._table_name}
                WHERE {' AND '.join(conditions)}
                ORDER BY created_at DESC
                LIMIT ${param_count} OFFSET ${param_count + 1}
            """, *values)
            
            return [self._row_to_item(row) for row in rows]
    
    async def clear(self) -> int:
        """Clear all memories."""
        async with self._pool.acquire() as conn:
            result = await conn.execute(f"DELETE FROM {self._table_name}")
            # Parse "DELETE N" to get count
            return int(result.split()[-1])
    
    async def count(self) -> int:
        """Count memories."""
        async with self._pool.acquire() as conn:
            return await conn.fetchval(f"""
                SELECT COUNT(*) FROM {self._table_name}
                WHERE expires_at IS NULL OR expires_at > NOW()
            """)
    
    async def cleanup_expired(self) -> int:
        """Remove expired memories."""
        async with self._pool.acquire() as conn:
            result = await conn.execute(f"""
                DELETE FROM {self._table_name}
                WHERE expires_at IS NOT NULL AND expires_at <= NOW()
            """)
            return int(result.split()[-1])
