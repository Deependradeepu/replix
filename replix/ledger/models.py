"""
Ledger Models - event entries for the append-only log.

All agent execution events are persisted as LedgerEntry objects.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class EntryType(str, Enum):
    """Types of ledger entries."""
    RUN_STARTED = "run_started"
    RUN_COMPLETED = "run_completed"
    RUN_FAILED = "run_failed"
    STEP_STARTED = "step_started"
    STEP_COMPLETED = "step_completed"
    EFFECT_SUBMITTED = "effect_submitted"
    EFFECT_COMPLETED = "effect_completed"
    EFFECT_FAILED = "effect_failed"
    STATE_TRANSITION = "state_transition"
    CHECKPOINT = "checkpoint"
    METRIC = "metric"
    LOG = "log"


class LedgerEntry(BaseModel):
    """
    Base class for all ledger entries.
    
    Every entry has:
    - Unique ID
    - Run ID (which agent run this belongs to)
    - Entry type
    - Timestamp
    - Sequence number (within the run)
    - Metadata
    """
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    run_id: str
    entry_type: EntryType
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    sequence: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)
    
    def model_dump_json_safe(self) -> dict[str, Any]:
        """Dump to JSON-safe dict."""
        data = self.model_dump()
        data["timestamp"] = self.timestamp.isoformat()
        data["entry_type"] = self.entry_type.value
        return data


class RunStartedEntry(LedgerEntry):
    """Entry when a run starts."""
    entry_type: EntryType = EntryType.RUN_STARTED
    input_data: Any = None
    config: dict[str, Any] = Field(default_factory=dict)


class RunCompletedEntry(LedgerEntry):
    """Entry when a run completes successfully."""
    entry_type: EntryType = EntryType.RUN_COMPLETED
    output: Any = None
    total_steps: int = 0
    total_tokens: int = 0
    total_cost: float = 0.0
    duration_ms: float = 0.0


class RunFailedEntry(LedgerEntry):
    """Entry when a run fails."""
    entry_type: EntryType = EntryType.RUN_FAILED
    error: str
    error_type: str = ""
    traceback: str = ""
    step_number: int = 0


class StepStartedEntry(LedgerEntry):
    """Entry when a step starts."""
    entry_type: EntryType = EntryType.STEP_STARTED
    step_number: int
    step_name: str = ""
    input_summary: str = ""


class StepCompletedEntry(LedgerEntry):
    """Entry when a step completes."""
    entry_type: EntryType = EntryType.STEP_COMPLETED
    step_number: int
    effects_count: int = 0
    should_continue: bool = True
    duration_ms: float = 0.0


class EffectEntry(LedgerEntry):
    """Base entry for effect-related events."""
    effect_id: str
    effect_type: str
    effect_data: dict[str, Any] = Field(default_factory=dict)


class EffectSubmittedEntry(EffectEntry):
    """Entry when an effect is submitted for execution."""
    entry_type: EntryType = EntryType.EFFECT_SUBMITTED


class EffectCompletedEntry(EffectEntry):
    """Entry when an effect completes successfully."""
    entry_type: EntryType = EntryType.EFFECT_COMPLETED
    output: Any = None
    tokens_used: int = 0
    cost: float = 0.0
    duration_ms: float = 0.0


class EffectFailedEntry(EffectEntry):
    """Entry when an effect fails."""
    entry_type: EntryType = EntryType.EFFECT_FAILED
    error: str
    error_type: str = ""
    retries: int = 0


class StateTransitionEntry(LedgerEntry):
    """Entry recording a state transition."""
    entry_type: EntryType = EntryType.STATE_TRANSITION
    step_number: int
    state_before_hash: str = ""
    state_after_hash: str = ""
    changes: list[dict[str, Any]] = Field(default_factory=list)


class CheckpointEntry(LedgerEntry):
    """Entry for a checkpoint (full state snapshot)."""
    entry_type: EntryType = EntryType.CHECKPOINT
    step_number: int
    state: dict[str, Any] = Field(default_factory=dict)


class MetricEntry(LedgerEntry):
    """Entry for a metric measurement."""
    entry_type: EntryType = EntryType.METRIC
    metric_name: str
    metric_value: float
    tags: dict[str, str] = Field(default_factory=dict)


class LogEntry(LedgerEntry):
    """Entry for a log message."""
    entry_type: EntryType = EntryType.LOG
    level: str = "info"
    message: str
    logger: str = ""
