"""
SQLite Ledger Implementation.

Persistent ledger using SQLite for development and single-node deployments.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Any

from replix.core.primitives import AgentState
from replix.ledger.base import Ledger
from replix.ledger.models import (
    CheckpointEntry,
    EntryType,
    LedgerEntry,
)


class SQLiteLedger(Ledger):
    """
    SQLite-based ledger implementation.
    
    Features:
    - Single-file persistence
    - Efficient indexing
    - WAL mode for concurrent access
    - JSON storage for flexible schema
    """
    
    def __init__(
        self,
        path: str | Path = "replix_ledger.db",
        wal_mode: bool = True,
    ):
        self.path = Path(path)
        self.wal_mode = wal_mode
        self._conn: Any = None
        self._sequence_cache: dict[str, int] = {}
    
    async def initialize(self) -> None:
        """Initialize SQLite database."""
        import aiosqlite
        
        self._conn = await aiosqlite.connect(str(self.path))
        
        if self.wal_mode:
            await self._conn.execute("PRAGMA journal_mode=WAL")
        
        await self._conn.execute("PRAGMA foreign_keys=ON")
        
        # Create tables
        await self._conn.execute("""
            CREATE TABLE IF NOT EXISTS entries (
                id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                entry_type TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                sequence INTEGER NOT NULL,
                data TEXT NOT NULL
            )
        """)
        
        await self._conn.execute("""
            CREATE TABLE IF NOT EXISTS checkpoints (
                id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                step_number INTEGER NOT NULL,
                timestamp TEXT NOT NULL,
                state TEXT NOT NULL
            )
        """)
        
        # Create indexes
        await self._conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_entries_run_id
            ON entries (run_id, sequence)
        """)
        
        await self._conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_entries_type
            ON entries (run_id, entry_type)
        """)
        
        await self._conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_entries_timestamp
            ON entries (timestamp DESC)
        """)
        
        await self._conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_checkpoints_run
            ON checkpoints (run_id, step_number)
        """)
        
        await self._conn.commit()
    
    async def shutdown(self) -> None:
        """Close database connection."""
        if self._conn:
            await self._conn.close()
            self._conn = None
    
    async def _get_next_sequence(self, run_id: str) -> int:
        """Get next sequence number for a run."""
        if run_id not in self._sequence_cache:
            async with self._conn.execute(
                "SELECT MAX(sequence) FROM entries WHERE run_id = ?",
                (run_id,)
            ) as cursor:
                row = await cursor.fetchone()
                self._sequence_cache[run_id] = (row[0] or -1) + 1
        else:
            self._sequence_cache[run_id] += 1
        
        return self._sequence_cache[run_id]
    
    def _entry_to_dict(self, entry: LedgerEntry | dict[str, Any]) -> dict[str, Any]:
        """Convert entry to dict for storage."""
        if isinstance(entry, LedgerEntry):
            return entry.model_dump_json_safe()
        return entry
    
    async def append(self, entry: LedgerEntry | dict[str, Any]) -> None:
        """Append an entry to the ledger."""
        data = self._entry_to_dict(entry)
        
        run_id = data["run_id"]
        sequence = await self._get_next_sequence(run_id)
        
        await self._conn.execute("""
            INSERT INTO entries (id, run_id, entry_type, timestamp, sequence, data)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            data["id"],
            run_id,
            data["entry_type"],
            data["timestamp"],
            sequence,
            json.dumps(data),
        ))
        
        await self._conn.commit()
    
    async def append_batch(self, entries: list[LedgerEntry | dict[str, Any]]) -> None:
        """Append multiple entries atomically."""
        if not entries:
            return
        
        rows = []
        for entry in entries:
            data = self._entry_to_dict(entry)
            sequence = await self._get_next_sequence(data["run_id"])
            rows.append((
                data["id"],
                data["run_id"],
                data["entry_type"],
                data["timestamp"],
                sequence,
                json.dumps(data),
            ))
        
        await self._conn.executemany("""
            INSERT INTO entries (id, run_id, entry_type, timestamp, sequence, data)
            VALUES (?, ?, ?, ?, ?, ?)
        """, rows)
        
        await self._conn.commit()
    
    async def checkpoint(self, run_id: str, state: AgentState) -> None:
        """Create a checkpoint."""
        import uuid
        
        checkpoint_id = str(uuid.uuid4())
        timestamp = datetime.now(timezone.utc).isoformat()
        state_data = state.model_dump()
        state_data["created_at"] = state.created_at.isoformat()
        
        await self._conn.execute("""
            INSERT INTO checkpoints (id, run_id, step_number, timestamp, state)
            VALUES (?, ?, ?, ?, ?)
        """, (
            checkpoint_id,
            run_id,
            state.step_count,
            timestamp,
            json.dumps(state_data),
        ))
        
        # Also append as entry
        entry = CheckpointEntry(
            id=checkpoint_id,
            run_id=run_id,
            step_number=state.step_count,
            state=state_data,
        )
        await self.append(entry)
    
    async def get_run(self, run_id: str) -> list[LedgerEntry]:
        """Get all entries for a run."""
        async with self._conn.execute("""
            SELECT data FROM entries
            WHERE run_id = ?
            ORDER BY sequence
        """, (run_id,)) as cursor:
            rows = await cursor.fetchall()
        
        return [self._parse_entry(json.loads(row[0])) for row in rows]
    
    def _parse_entry(self, data: dict[str, Any]) -> LedgerEntry:
        """Parse entry data to appropriate model."""
        entry_type = data.get("entry_type")
        data["entry_type"] = EntryType(entry_type)
        data["timestamp"] = datetime.fromisoformat(data["timestamp"])
        return LedgerEntry(**data)
    
    async def get_runs(
        self,
        limit: int = 100,
        offset: int = 0,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
    ) -> list[dict[str, Any]]:
        """List runs with summaries."""
        conditions = ["entry_type = ?"]
        params: list[Any] = [EntryType.RUN_STARTED.value]
        
        if start_time:
            conditions.append("timestamp >= ?")
            params.append(start_time.isoformat())
        
        if end_time:
            conditions.append("timestamp <= ?")
            params.append(end_time.isoformat())
        
        where = " AND ".join(conditions)
        params.extend([limit, offset])
        
        async with self._conn.execute(f"""
            SELECT DISTINCT run_id, MIN(timestamp) as started_at, data
            FROM entries
            WHERE {where}
            GROUP BY run_id
            ORDER BY started_at DESC
            LIMIT ? OFFSET ?
        """, params) as cursor:
            rows = await cursor.fetchall()
        
        runs = []
        for row in rows:
            data = json.loads(row[2])
            runs.append({
                "run_id": row[0],
                "started_at": row[1],
                "config": data.get("config", {}),
            })
        
        return runs
    
    async def get_checkpoints(self, run_id: str) -> list[AgentState]:
        """Get all checkpoints for a run."""
        async with self._conn.execute("""
            SELECT state FROM checkpoints
            WHERE run_id = ?
            ORDER BY step_number
        """, (run_id,)) as cursor:
            rows = await cursor.fetchall()
        
        states = []
        for row in rows:
            data = json.loads(row[0])
            data["created_at"] = datetime.fromisoformat(data["created_at"])
            states.append(AgentState(**data))
        
        return states
    
    async def get_latest_checkpoint(self, run_id: str) -> Optional[AgentState]:
        """Get the latest checkpoint."""
        async with self._conn.execute("""
            SELECT state FROM checkpoints
            WHERE run_id = ?
            ORDER BY step_number DESC
            LIMIT 1
        """, (run_id,)) as cursor:
            row = await cursor.fetchone()
        
        if row is None:
            return None
        
        data = json.loads(row[0])
        data["created_at"] = datetime.fromisoformat(data["created_at"])
        return AgentState(**data)
    
    async def get_entries_by_type(
        self,
        run_id: str,
        entry_type: EntryType,
    ) -> list[LedgerEntry]:
        """Get entries of a specific type."""
        async with self._conn.execute("""
            SELECT data FROM entries
            WHERE run_id = ? AND entry_type = ?
            ORDER BY sequence
        """, (run_id, entry_type.value)) as cursor:
            rows = await cursor.fetchall()
        
        return [self._parse_entry(json.loads(row[0])) for row in rows]
    
    async def get_replay_sequence(
        self,
        run_id: str,
        from_step: int = 0,
        to_step: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        """Get entries for replay."""
        conditions = ["run_id = ?"]
        params: list[Any] = [run_id]
        
        # Filter effect entries with step info
        conditions.append("entry_type IN (?, ?, ?)")
        params.extend([
            EntryType.EFFECT_SUBMITTED.value,
            EntryType.EFFECT_COMPLETED.value,
            EntryType.EFFECT_FAILED.value,
        ])
        
        async with self._conn.execute(f"""
            SELECT data FROM entries
            WHERE {" AND ".join(conditions)}
            ORDER BY sequence
        """, params) as cursor:
            rows = await cursor.fetchall()
        
        return [json.loads(row[0]) for row in rows]
    
    async def get_run_metrics(self, run_id: str) -> dict[str, Any]:
        """Get aggregated metrics for a run."""
        entries = await self.get_run(run_id)
        
        metrics = {
            "total_entries": len(entries),
            "total_tokens": 0,
            "total_cost": 0.0,
            "total_duration_ms": 0.0,
            "step_count": 0,
            "effect_count": 0,
            "failed_effects": 0,
        }
        
        for entry in entries:
            data = entry.model_dump()
            
            if entry.entry_type == EntryType.RUN_COMPLETED:
                metrics["total_tokens"] = data.get("total_tokens", 0)
                metrics["total_cost"] = data.get("total_cost", 0.0)
                metrics["total_duration_ms"] = data.get("duration_ms", 0.0)
                metrics["step_count"] = data.get("total_steps", 0)
            
            elif entry.entry_type == EntryType.EFFECT_COMPLETED:
                metrics["effect_count"] += 1
            
            elif entry.entry_type == EntryType.EFFECT_FAILED:
                metrics["failed_effects"] += 1
        
        return metrics
    
    async def get_effect_stats(
        self,
        run_id: Optional[str] = None,
        effect_type: Optional[str] = None,
    ) -> dict[str, Any]:
        """Get effect statistics."""
        conditions = ["entry_type IN (?, ?)"]
        params: list[Any] = [
            EntryType.EFFECT_COMPLETED.value,
            EntryType.EFFECT_FAILED.value,
        ]
        
        if run_id:
            conditions.append("run_id = ?")
            params.append(run_id)
        
        async with self._conn.execute(f"""
            SELECT data FROM entries
            WHERE {" AND ".join(conditions)}
        """, params) as cursor:
            rows = await cursor.fetchall()
        
        stats: dict[str, Any] = {
            "total": 0,
            "completed": 0,
            "failed": 0,
            "by_type": {},
        }
        
        for row in rows:
            data = json.loads(row[0])
            et = data.get("effect_type", "unknown")
            
            if effect_type and et != effect_type:
                continue
            
            stats["total"] += 1
            
            if data["entry_type"] == EntryType.EFFECT_COMPLETED.value:
                stats["completed"] += 1
            else:
                stats["failed"] += 1
            
            if et not in stats["by_type"]:
                stats["by_type"][et] = {"completed": 0, "failed": 0}
            
            if data["entry_type"] == EntryType.EFFECT_COMPLETED.value:
                stats["by_type"][et]["completed"] += 1
            else:
                stats["by_type"][et]["failed"] += 1
        
        return stats
    
    async def delete_run(self, run_id: str) -> bool:
        """Delete all entries for a run."""
        result = await self._conn.execute(
            "DELETE FROM entries WHERE run_id = ?",
            (run_id,)
        )
        await self._conn.execute(
            "DELETE FROM checkpoints WHERE run_id = ?",
            (run_id,)
        )
        await self._conn.commit()
        
        self._sequence_cache.pop(run_id, None)
        
        return result.rowcount > 0
    
    async def cleanup_old_runs(
        self,
        older_than: datetime,
        keep_checkpoints: bool = True,
    ) -> int:
        """Delete old runs."""
        timestamp = older_than.isoformat()
        
        # Get run IDs to delete
        async with self._conn.execute("""
            SELECT DISTINCT run_id FROM entries
            WHERE timestamp < ?
        """, (timestamp,)) as cursor:
            rows = await cursor.fetchall()
        
        run_ids = [row[0] for row in rows]
        
        if not run_ids:
            return 0
        
        placeholders = ",".join("?" * len(run_ids))
        
        if keep_checkpoints:
            await self._conn.execute(f"""
                DELETE FROM entries
                WHERE run_id IN ({placeholders})
                AND entry_type != ?
            """, (*run_ids, EntryType.CHECKPOINT.value))
        else:
            await self._conn.execute(f"""
                DELETE FROM entries
                WHERE run_id IN ({placeholders})
            """, run_ids)
            
            await self._conn.execute(f"""
                DELETE FROM checkpoints
                WHERE run_id IN ({placeholders})
            """, run_ids)
        
        await self._conn.commit()
        
        for run_id in run_ids:
            self._sequence_cache.pop(run_id, None)
        
        return len(run_ids)
