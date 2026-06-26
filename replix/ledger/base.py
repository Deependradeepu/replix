"""
Base Ledger Interface.

Abstract interface for ledger implementations.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime
from typing import Optional, Any, Iterator

from replix.core.primitives import AgentState
from replix.ledger.models import (
    CheckpointEntry,
    EntryType,
    LedgerEntry,
)


class Ledger(ABC):
    """
    Abstract base class for ledger implementations.
    
    The ledger is an append-only log that stores all events
    during agent execution. It enables:
    - Audit trails
    - Debugging
    - Deterministic replay
    - Metrics aggregation
    """
    
    @abstractmethod
    async def initialize(self) -> None:
        """Initialize the ledger storage."""
        pass
    
    @abstractmethod
    async def shutdown(self) -> None:
        """Cleanup ledger resources."""
        pass
    
    # =========================================================================
    # Write Operations
    # =========================================================================
    
    @abstractmethod
    async def append(self, entry: LedgerEntry | dict[str, Any]) -> None:
        """
        Append an entry to the ledger.
        
        Args:
            entry: The entry to append
        """
        pass
    
    @abstractmethod
    async def append_batch(self, entries: list[LedgerEntry | dict[str, Any]]) -> None:
        """
        Append multiple entries atomically.
        
        Args:
            entries: List of entries to append
        """
        pass
    
    @abstractmethod
    async def checkpoint(self, run_id: str, state: AgentState) -> None:
        """
        Create a checkpoint with full state snapshot.
        
        Args:
            run_id: The run ID
            state: The current agent state
        """
        pass
    
    # =========================================================================
    # Read Operations
    # =========================================================================
    
    @abstractmethod
    async def get_run(self, run_id: str) -> list[LedgerEntry]:
        """
        Get all entries for a run.
        
        Args:
            run_id: The run ID
        
        Returns:
            List of entries in chronological order
        """
        pass
    
    @abstractmethod
    async def get_runs(
        self,
        limit: int = 100,
        offset: int = 0,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
    ) -> list[dict[str, Any]]:
        """
        List runs with optional filtering.
        
        Args:
            limit: Maximum results
            offset: Pagination offset
            start_time: Filter by start time
            end_time: Filter by end time
        
        Returns:
            List of run summaries
        """
        pass
    
    @abstractmethod
    async def get_checkpoints(self, run_id: str) -> list[AgentState]:
        """
        Get all checkpoints for a run.
        
        Args:
            run_id: The run ID
        
        Returns:
            List of states in chronological order
        """
        pass
    
    @abstractmethod
    async def get_latest_checkpoint(self, run_id: str) -> Optional[AgentState]:
        """
        Get the latest checkpoint for a run.
        
        Args:
            run_id: The run ID
        
        Returns:
            The latest state or None
        """
        pass
    
    @abstractmethod
    async def get_entries_by_type(
        self,
        run_id: str,
        entry_type: EntryType,
    ) -> list[LedgerEntry]:
        """
        Get entries of a specific type.
        
        Args:
            run_id: The run ID
            entry_type: Type of entries to retrieve
        
        Returns:
            List of matching entries
        """
        pass
    
    # =========================================================================
    # Replay Support
    # =========================================================================
    
    @abstractmethod
    async def get_replay_sequence(
        self,
        run_id: str,
        from_step: int = 0,
        to_step: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        """
        Get entries needed for replay.
        
        Args:
            run_id: The run ID
            from_step: Starting step
            to_step: Ending step (None = all)
        
        Returns:
            List of entries with inputs and outputs
        """
        pass
    
    # =========================================================================
    # Metrics and Analytics
    # =========================================================================
    
    @abstractmethod
    async def get_run_metrics(self, run_id: str) -> dict[str, Any]:
        """
        Get aggregated metrics for a run.
        
        Args:
            run_id: The run ID
        
        Returns:
            Dict with metrics (tokens, cost, duration, etc.)
        """
        pass
    
    @abstractmethod
    async def get_effect_stats(
        self,
        run_id: Optional[str] = None,
        effect_type: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Get statistics about effects.
        
        Args:
            run_id: Filter by run (None = all runs)
            effect_type: Filter by effect type
        
        Returns:
            Statistics dict
        """
        pass
    
    # =========================================================================
    # Cleanup
    # =========================================================================
    
    @abstractmethod
    async def delete_run(self, run_id: str) -> bool:
        """
        Delete all entries for a run.
        
        Args:
            run_id: The run ID
        
        Returns:
            True if deleted
        """
        pass
    
    @abstractmethod
    async def cleanup_old_runs(
        self,
        older_than: datetime,
        keep_checkpoints: bool = True,
    ) -> int:
        """
        Delete old runs.
        
        Args:
            older_than: Delete runs older than this
            keep_checkpoints: Keep checkpoint entries
        
        Returns:
            Number of runs deleted
        """
        pass
