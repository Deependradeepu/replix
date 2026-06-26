"""
Run Diff - compare two agent runs.

Provides detailed comparison of run outputs and behavior.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from replix.ledger.base import Ledger
from replix.ledger.models import EntryType


@dataclass
class EffectDiff:
    """Difference in a single effect."""
    effect_id: str
    effect_type: str
    status: str  # "same", "different", "missing_left", "missing_right"
    left_output: Any = None
    right_output: Any = None
    differences: list[str] = field(default_factory=list)


@dataclass
class StepDiff:
    """Difference in a single step."""
    step_number: int
    status: str  # "same", "different", "missing"
    effect_diffs: list[EffectDiff] = field(default_factory=list)
    state_diff: dict[str, Any] = field(default_factory=dict)


@dataclass
class RunDiff:
    """Complete difference between two runs."""
    left_run_id: str
    right_run_id: str
    total_steps_left: int = 0
    total_steps_right: int = 0
    identical: bool = True
    step_diffs: list[StepDiff] = field(default_factory=list)
    metrics_diff: dict[str, Any] = field(default_factory=dict)
    summary: str = ""
    
    @property
    def divergent_steps(self) -> int:
        return sum(1 for d in self.step_diffs if d.status != "same")


async def compare_runs(
    ledger: Ledger,
    left_run_id: str,
    right_run_id: str,
) -> RunDiff:
    """
    Compare two agent runs.
    
    Args:
        ledger: Ledger to read from
        left_run_id: First run ID
        right_run_id: Second run ID
    
    Returns:
        RunDiff with detailed comparison
    """
    diff = RunDiff(
        left_run_id=left_run_id,
        right_run_id=right_run_id,
    )
    
    # Load both runs
    left_entries = await ledger.get_run(left_run_id)
    right_entries = await ledger.get_run(right_run_id)
    
    # Group by step
    left_steps = _group_by_step([e.model_dump() if hasattr(e, 'model_dump') else e for e in left_entries])
    right_steps = _group_by_step([e.model_dump() if hasattr(e, 'model_dump') else e for e in right_entries])
    
    diff.total_steps_left = len(left_steps)
    diff.total_steps_right = len(right_steps)
    
    # Compare steps
    all_steps = set(left_steps.keys()) | set(right_steps.keys())
    
    for step_num in sorted(all_steps):
        left_step = left_steps.get(step_num)
        right_step = right_steps.get(step_num)
        
        if left_step is None:
            diff.step_diffs.append(StepDiff(
                step_number=step_num,
                status="missing_left",
            ))
            diff.identical = False
        elif right_step is None:
            diff.step_diffs.append(StepDiff(
                step_number=step_num,
                status="missing_right",
            ))
            diff.identical = False
        else:
            step_diff = _compare_steps(step_num, left_step, right_step)
            diff.step_diffs.append(step_diff)
            if step_diff.status != "same":
                diff.identical = False
    
    # Compare metrics
    left_metrics = await ledger.get_run_metrics(left_run_id)
    right_metrics = await ledger.get_run_metrics(right_run_id)
    diff.metrics_diff = _compare_metrics(left_metrics, right_metrics)
    
    # Generate summary
    diff.summary = _generate_summary(diff)
    
    return diff


def _group_by_step(entries: list[dict[str, Any]]) -> dict[int, list[dict[str, Any]]]:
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


def _compare_steps(
    step_num: int,
    left: list[dict[str, Any]],
    right: list[dict[str, Any]],
) -> StepDiff:
    """Compare two step entry lists."""
    step_diff = StepDiff(
        step_number=step_num,
        status="same",
    )
    
    # Extract effects from both sides
    left_effects = _extract_effects(left)
    right_effects = _extract_effects(right)
    
    all_effect_ids = set(left_effects.keys()) | set(right_effects.keys())
    
    for effect_id in all_effect_ids:
        left_effect = left_effects.get(effect_id)
        right_effect = right_effects.get(effect_id)
        
        if left_effect is None:
            step_diff.effect_diffs.append(EffectDiff(
                effect_id=effect_id,
                effect_type=right_effect.get("effect_type", "unknown") if right_effect else "unknown",
                status="missing_left",
                right_output=right_effect.get("output") if right_effect else None,
            ))
            step_diff.status = "different"
        
        elif right_effect is None:
            step_diff.effect_diffs.append(EffectDiff(
                effect_id=effect_id,
                effect_type=left_effect.get("effect_type", "unknown"),
                status="missing_right",
                left_output=left_effect.get("output"),
            ))
            step_diff.status = "different"
        
        else:
            # Compare outputs
            left_output = left_effect.get("output")
            right_output = right_effect.get("output")
            
            if left_output == right_output:
                step_diff.effect_diffs.append(EffectDiff(
                    effect_id=effect_id,
                    effect_type=left_effect.get("effect_type", "unknown"),
                    status="same",
                    left_output=left_output,
                    right_output=right_output,
                ))
            else:
                differences = _diff_values(left_output, right_output)
                step_diff.effect_diffs.append(EffectDiff(
                    effect_id=effect_id,
                    effect_type=left_effect.get("effect_type", "unknown"),
                    status="different",
                    left_output=left_output,
                    right_output=right_output,
                    differences=differences,
                ))
                step_diff.status = "different"
    
    return step_diff


def _extract_effects(entries: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Extract effect data from entries."""
    effects: dict[str, dict[str, Any]] = {}
    
    for entry in entries:
        entry_type = entry.get("entry_type")
        effect_id = entry.get("effect_id")
        
        if not effect_id:
            continue
        
        if effect_id not in effects:
            effects[effect_id] = {}
        
        if entry_type == EntryType.EFFECT_SUBMITTED.value:
            effects[effect_id].update({
                "effect_type": entry.get("effect_type"),
                "effect_data": entry.get("effect_data"),
            })
        
        elif entry_type == EntryType.EFFECT_COMPLETED.value:
            effects[effect_id]["output"] = entry.get("output")
            effects[effect_id]["completed"] = True
        
        elif entry_type == EntryType.EFFECT_FAILED.value:
            effects[effect_id]["error"] = entry.get("error")
            effects[effect_id]["failed"] = True
    
    return effects


def _diff_values(left: Any, right: Any, path: str = "") -> list[str]:
    """Find differences between two values."""
    differences = []
    
    if type(left) != type(right):
        differences.append(f"{path}: type mismatch ({type(left).__name__} vs {type(right).__name__})")
        return differences
    
    if isinstance(left, dict):
        all_keys = set(left.keys()) | set(right.keys())
        for key in all_keys:
            key_path = f"{path}.{key}" if path else key
            if key not in left:
                differences.append(f"{key_path}: missing in left")
            elif key not in right:
                differences.append(f"{key_path}: missing in right")
            else:
                differences.extend(_diff_values(left[key], right[key], key_path))
    
    elif isinstance(left, list):
        if len(left) != len(right):
            differences.append(f"{path}: length mismatch ({len(left)} vs {len(right)})")
        for i, (l, r) in enumerate(zip(left, right)):
            differences.extend(_diff_values(l, r, f"{path}[{i}]"))
    
    elif left != right:
        left_str = str(left)[:50]
        right_str = str(right)[:50]
        differences.append(f"{path}: {left_str} != {right_str}")
    
    return differences


def _compare_metrics(
    left: dict[str, Any],
    right: dict[str, Any],
) -> dict[str, Any]:
    """Compare run metrics."""
    return {
        "tokens": {
            "left": left.get("total_tokens", 0),
            "right": right.get("total_tokens", 0),
            "diff": right.get("total_tokens", 0) - left.get("total_tokens", 0),
        },
        "cost": {
            "left": left.get("total_cost", 0),
            "right": right.get("total_cost", 0),
            "diff": right.get("total_cost", 0) - left.get("total_cost", 0),
        },
        "duration_ms": {
            "left": left.get("total_duration_ms", 0),
            "right": right.get("total_duration_ms", 0),
            "diff": right.get("total_duration_ms", 0) - left.get("total_duration_ms", 0),
        },
    }


def _generate_summary(diff: RunDiff) -> str:
    """Generate a human-readable summary."""
    if diff.identical:
        return f"Runs are identical ({diff.total_steps_left} steps)"
    
    lines = [
        f"Runs differ:",
        f"  Left: {diff.left_run_id} ({diff.total_steps_left} steps)",
        f"  Right: {diff.right_run_id} ({diff.total_steps_right} steps)",
        f"  Divergent steps: {diff.divergent_steps}",
    ]
    
    # Add metrics diff
    if diff.metrics_diff:
        tokens = diff.metrics_diff.get("tokens", {})
        if tokens.get("diff", 0) != 0:
            lines.append(f"  Token diff: {tokens.get('diff'):+d}")
        
        cost = diff.metrics_diff.get("cost", {})
        if cost.get("diff", 0) != 0:
            lines.append(f"  Cost diff: ${cost.get('diff'):+.4f}")
    
    return "\n".join(lines)
