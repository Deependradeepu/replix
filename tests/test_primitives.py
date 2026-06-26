"""
Tests for core primitives.
"""

import pytest
from datetime import datetime, timezone

from replix.core.primitives import (
    AgentState,
    Effect,
    EffectType,
    EffectResult,
    EffectStatus,
    LLMEffect,
    ToolEffect,
    HumanEffect,
    MemoryEffect,
    EmitEffect,
    MemoryOperation,
    StepResult,
    ExecutionContext,
    BudgetConfig,
    BudgetUsage,
    LLMMessage,
)


class TestAgentState:
    """Tests for AgentState."""
    
    def test_create_default(self):
        """Test default state creation."""
        state = AgentState()
        assert state.step_count == 0
        assert state.messages == []
        assert state.memory == {}
        assert state.goals == []
        assert state.run_id is not None
    
    def test_with_message(self):
        """Test adding a message."""
        state = AgentState()
        msg = LLMMessage(role="user", content="Hello")
        new_state = state.with_message(msg)
        
        assert len(new_state.messages) == 1
        assert new_state.messages[0].content == "Hello"
        assert new_state.step_count == 1
        # Original unchanged
        assert len(state.messages) == 0
    
    def test_with_memory(self):
        """Test updating memory."""
        state = AgentState()
        new_state = state.with_memory("key", "value")
        
        assert new_state.memory["key"] == "value"
        assert "key" not in state.memory
    
    def test_with_goal(self):
        """Test adding a goal."""
        state = AgentState()
        new_state = state.with_goal("Complete task")
        
        assert "Complete task" in new_state.goals
        assert len(state.goals) == 0


class TestEffects:
    """Tests for Effect types."""
    
    def test_llm_effect(self):
        """Test LLMEffect creation."""
        effect = LLMEffect(
            model="gpt-4",
            messages=[LLMMessage(role="user", content="Hello")],
            temperature=0.5,
        )
        
        assert effect.effect_type == EffectType.LLM
        assert effect.model == "gpt-4"
        assert len(effect.messages) == 1
        assert effect.temperature == 0.5
        assert "LLM call" in effect.get_description()
    
    def test_tool_effect(self):
        """Test ToolEffect creation."""
        effect = ToolEffect(
            tool_name="search",
            arguments={"query": "test"},
        )
        
        assert effect.effect_type == EffectType.TOOL
        assert effect.tool_name == "search"
        assert effect.arguments["query"] == "test"
        assert "search" in effect.get_description()
    
    def test_human_effect(self):
        """Test HumanEffect creation."""
        effect = HumanEffect(
            question="What should I do?",
            options=["A", "B", "C"],
        )
        
        assert effect.effect_type == EffectType.HUMAN
        assert effect.question == "What should I do?"
        assert len(effect.options) == 3
    
    def test_memory_effect(self):
        """Test MemoryEffect creation."""
        effect = MemoryEffect(
            operation=MemoryOperation.STORE,
            key="test_key",
            value="test_value",
        )
        
        assert effect.effect_type == EffectType.MEMORY
        assert effect.operation == MemoryOperation.STORE
    
    def test_emit_effect(self):
        """Test EmitEffect creation."""
        effect = EmitEffect(
            event_name="task_completed",
            payload={"result": "success"},
        )
        
        assert effect.effect_type == EffectType.EMIT
        assert effect.event_name == "task_completed"


class TestEffectResult:
    """Tests for EffectResult."""
    
    def test_success_result(self):
        """Test successful result."""
        result = EffectResult(
            effect_id="123",
            status=EffectStatus.COMPLETED,
            output="Success!",
            started_at=datetime.now(timezone.utc),
            completed_at=datetime.now(timezone.utc),
        )
        
        assert result.is_success
        assert result.output == "Success!"
        assert result.duration_ms is not None
    
    def test_failed_result(self):
        """Test failed result."""
        result = EffectResult(
            effect_id="123",
            status=EffectStatus.FAILED,
            error="Something went wrong",
        )
        
        assert not result.is_success
        assert result.error == "Something went wrong"


class TestStepResult:
    """Tests for StepResult."""
    
    def test_done_result(self):
        """Test creating done result."""
        state = AgentState()
        result = StepResult.done(state, "Final output")
        
        assert not result.should_continue
        assert result.final_output == "Final output"
        assert result.effects == []
    
    def test_continue_result(self):
        """Test creating continue result."""
        state = AgentState()
        effects = [ToolEffect(tool_name="test", arguments={})]
        result = StepResult.continue_with(state, effects)
        
        assert result.should_continue
        assert len(result.effects) == 1


class TestExecutionContext:
    """Tests for ExecutionContext."""
    
    def test_default_context(self):
        """Test default context."""
        ctx = ExecutionContext()
        
        assert ctx.trace_id is not None
        assert ctx.is_within_budget()
    
    def test_budget_check(self):
        """Test budget checking."""
        ctx = ExecutionContext(
            budget=BudgetConfig(max_tokens=100, max_steps=10),
            usage=BudgetUsage(tokens_used=50, steps_taken=5),
        )
        
        assert ctx.is_within_budget()
        
        # Exceed tokens
        ctx.usage.tokens_used = 100
        assert not ctx.is_within_budget()
    
    def test_capability_check(self):
        """Test capability checking."""
        ctx = ExecutionContext(capabilities={"web", "file"})
        
        assert ctx.has_capability("web")
        assert ctx.has_capability("file")
        assert not ctx.has_capability("admin")
    
    def test_wildcard_capability(self):
        """Test wildcard capability."""
        ctx = ExecutionContext(capabilities={"*"})
        
        assert ctx.has_capability("anything")
        assert ctx.has_capability("admin")
    
    def test_add_tokens(self):
        """Test adding tokens."""
        ctx = ExecutionContext()
        ctx.add_tokens(100, cost=0.01)
        
        assert ctx.usage.tokens_used == 100
        assert ctx.usage.cost_usd == 0.01
