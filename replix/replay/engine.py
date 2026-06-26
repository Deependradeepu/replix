"""
Replay Engine - deterministic replay of agent runs.

Enables debugging and testing by replaying previous runs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional, Any, AsyncIterator

from replix.core.primitives import AgentState, Effect, EffectResult, EffectStatus
from replix.ledger.base import Ledger
from replix.ledger.models import EntryType


@dataclass
class ReplayConfig:
    """Configuration for replay."""
    run_id: str
    from_step: int = 0
    to_step: Optional[int] = None
    live_effects: bool = False  # If True, re-execute effects instead of using cached
    strict_mode: bool = True    # Fail on any divergence
    pause_on_divergence: bool = False


@dataclass
class ReplayStep:
    """A single step in the replay."""
    step_number: int
    original_state: AgentState
    replayed_state: Optional[AgentState] = None
    original_effects: list[dict[str, Any]] = field(default_factory=list)
    replayed_effects: list[dict[str, Any]] = field(default_factory=list)
    diverged: bool = False
    divergence_details: str = ""


@dataclass
class ReplayResult:
    """Result of a replay operation."""
    run_id: str
    original_run_id: str
    steps: list[ReplayStep]
    total_steps: int
    divergent_steps: int
    success: bool
    error: Optional[str] = None
    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    completed_at: Optional[datetime] = None


class ReplayEngine:
    """
    Engine for replaying agent runs deterministically.
    
    Features:
    - Replay from any checkpoint
    - Compare original vs replayed outputs
    - Detect execution divergence
    - Step-by-step debugging
    """
    
    def __init__(self, ledger: Ledger):
        self.ledger = ledger
        self._cached_responses: dict[str, Any] = {}
    
    async def load_run(self, run_id: str) -> list[dict[str, Any]]:
        """
        Load all entries for a run.
        
        Args:
            run_id: The run to load
        
        Returns:
            List of entries in chronological order
        """
        entries = await self.ledger.get_run(run_id)
        return [e.model_dump() for e in entries]
    
    async def load_checkpoints(self, run_id: str) -> list[AgentState]:
        """Load all checkpoints for a run."""
        return await self.ledger.get_checkpoints(run_id)
    
    async def get_effect_responses(self, run_id: str) -> dict[str, Any]:
        """
        Get all effect responses for caching during replay.
        
        Returns a dict mapping effect_id to its response.
        """
        entries = await self.ledger.get_entries_by_type(
            run_id, EntryType.EFFECT_COMPLETED
        )
        
        responses = {}
        for entry in entries:
            data = entry.model_dump()
            effect_id = data.get("effect_id")
            if effect_id:
                responses[effect_id] = data.get("output")
        
        return responses
    
    async def replay(
        self,
        config: ReplayConfig,
        runtime: Any = None,  # AgentRuntime
    ) -> ReplayResult:
        """
        Replay a run.
        
        Args:
            config: Replay configuration
            runtime: Optional runtime for live effects
        
        Returns:
            ReplayResult with comparison details
        """
        result = ReplayResult(
            run_id=f"replay_{config.run_id}_{int(datetime.now().timestamp())}",
            original_run_id=config.run_id,
            steps=[],
            total_steps=0,
            divergent_steps=0,
            success=True,
        )
        
        try:
            # Load original run data
            entries = await self.load_run(config.run_id)
            checkpoints = await self.load_checkpoints(config.run_id)
            effect_responses = await self.get_effect_responses(config.run_id)
            
            # Cache responses for replay
            self._cached_responses = effect_responses
            
            # Find starting state
            starting_state = None
            if config.from_step > 0 and checkpoints:
                # Find checkpoint at or before from_step
                for checkpoint in reversed(checkpoints):
                    if checkpoint.step_count <= config.from_step:
                        starting_state = checkpoint
                        break
            
            if starting_state is None and checkpoints:
                starting_state = checkpoints[0] if checkpoints else None
            
            # Group entries by step
            steps_data = self._group_by_step(entries)
            
            # Replay each step
            for step_num, step_entries in sorted(steps_data.items()):
                if config.from_step > step_num:
                    continue
                if config.to_step is not None and step_num > config.to_step:
                    break
                
                replay_step = await self._replay_step(
                    step_num,
                    step_entries,
                    config,
                    runtime,
                )
                result.steps.append(replay_step)
                result.total_steps += 1
                
                if replay_step.diverged:
                    result.divergent_steps += 1
                    if config.strict_mode:
                        result.success = False
                        result.error = f"Divergence at step {step_num}: {replay_step.divergence_details}"
                        break
            
            result.completed_at = datetime.now(timezone.utc)
            
        except Exception as e:
            result.success = False
            result.error = str(e)
            result.completed_at = datetime.now(timezone.utc)
        
        return result
    
    def _group_by_step(
        self,
        entries: list[dict[str, Any]],
    ) -> dict[int, list[dict[str, Any]]]:
        """Group entries by step number."""
        steps: dict[int, list[dict[str, Any]]] = {}
        current_step = 0
        
        for entry in entries:
            entry_type = entry.get("entry_type")
            
            if entry_type == EntryType.STEP_STARTED.value:
                current_step = entry.get("step_number", current_step + 1)
            
            if current_step not in steps:
                steps[current_step] = []
            steps[current_step].append(entry)
        
        return steps
    
    async def _replay_step(
        self,
        step_num: int,
        entries: list[dict[str, Any]],
        config: ReplayConfig,
        runtime: Any,
    ) -> ReplayStep:
        """Replay a single step."""
        step = ReplayStep(
            step_number=step_num,
            original_state=AgentState(),  # Will be populated
        )
        
        # Extract original effects
        for entry in entries:
            entry_type = entry.get("entry_type")
            
            if entry_type == EntryType.EFFECT_SUBMITTED.value:
                step.original_effects.append({
                    "effect_id": entry.get("effect_id"),
                    "effect_type": entry.get("effect_type"),
                    "effect_data": entry.get("effect_data"),
                })
            
            elif entry_type == EntryType.EFFECT_COMPLETED.value:
                # Find matching effect and add output
                effect_id = entry.get("effect_id")
                for effect in step.original_effects:
                    if effect.get("effect_id") == effect_id:
                        effect["output"] = entry.get("output")
                        effect["completed"] = True
        
        # If live mode, re-execute effects
        if config.live_effects and runtime:
            for effect_data in step.original_effects:
                try:
                    # Re-execute effect (implementation depends on runtime)
                    replayed_output = await self._execute_effect(
                        effect_data, runtime
                    )
                    
                    step.replayed_effects.append({
                        **effect_data,
                        "output": replayed_output,
                        "completed": True,
                    })
                    
                    # Compare outputs
                    original_output = effect_data.get("output")
                    if original_output != replayed_output:
                        step.diverged = True
                        step.divergence_details = (
                            f"Effect {effect_data.get('effect_id')} output diverged"
                        )
                
                except Exception as e:
                    step.replayed_effects.append({
                        **effect_data,
                        "error": str(e),
                        "completed": False,
                    })
                    step.diverged = True
                    step.divergence_details = f"Effect failed: {e}"
        else:
            # Use cached responses
            step.replayed_effects = step.original_effects
        
        return step
    
    async def _execute_effect(
        self,
        effect_data: dict[str, Any],
        runtime: Any,
    ) -> Any:
        """Execute an effect and return the result."""
        # This would integrate with the actual runtime
        effect_id = effect_data.get("effect_id")
        
        # For now, return cached response
        return self._cached_responses.get(effect_id)
    
    async def stream_replay(
        self,
        config: ReplayConfig,
    ) -> AsyncIterator[ReplayStep]:
        """
        Stream replay steps one at a time.
        
        Yields steps as they are replayed.
        """
        entries = await self.load_run(config.run_id)
        effect_responses = await self.get_effect_responses(config.run_id)
        self._cached_responses = effect_responses
        
        steps_data = self._group_by_step(entries)
        
        for step_num, step_entries in sorted(steps_data.items()):
            if config.from_step > step_num:
                continue
            if config.to_step is not None and step_num > config.to_step:
                break
            
            step = await self._replay_step(
                step_num,
                step_entries,
                config,
                None,
            )
            yield step
    
    def get_cached_response(self, effect_id: str) -> Optional[Any]:
        """Get a cached effect response."""
        return self._cached_responses.get(effect_id)
    
    def clear_cache(self) -> None:
        """Clear the response cache."""
        self._cached_responses.clear()
