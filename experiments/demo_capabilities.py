#!/usr/bin/env python3
"""
Replix Framework Capability Demonstration

This script demonstrates the unique features of the Replix framework:
1. Event Sourcing - Every action is logged to an immutable ledger
2. Replayability - Re-execute any previous run step-by-step
3. State Checkpointing - Save and restore agent state at any point
4. Run Comparison - Diff two runs to see exactly what changed
5. Observability - Built-in tracing and metrics
6. Policy Engine - Budget control, permissions, circuit breakers

This is what makes Replix unique compared to LangChain/LlamaIndex!
"""

import asyncio
import sys
import os
import time
import math
import json
from datetime import datetime, timezone
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

print("=" * 70)
print("  🚀 REPLIX FRAMEWORK CAPABILITY DEMONSTRATION")
print("=" * 70)
print()

# === Load Framework ===
print("📦 Loading Replix framework...")
load_start = time.time()

from replix import Agent
from replix.ledger.sqlite import SQLiteLedger
from replix.ledger.models import EntryType, LedgerEntry
from replix.replay.engine import ReplayEngine, ReplayConfig
from replix.replay.diff import compare_runs, RunDiff
from replix.core.primitives import AgentState, LLMMessage
from replix.observe.tracer import Tracer
from replix.observe.metrics import MetricsCollector
from replix.policy.budget import BudgetController, BudgetLimit
from replix.policy.circuit_breaker import CircuitBreaker, CircuitBreakerConfig

load_time = time.time() - load_start
print(f"✓ Framework loaded in {load_time*1000:.0f}ms\n")


class CapabilityDemo:
    """Demonstrates each unique capability of Replix."""
    
    def __init__(self):
        self.ledger = None
        self.replay_engine = None
        self.agent = None
        self.tracer = None
        self.run_ids = []  # Store run IDs for replay demo
        
    async def setup(self):
        """Initialize all components."""
        print("🔧 Setting up demo environment...")
        
        # Create SQLite ledger for event sourcing
        self.ledger = SQLiteLedger(path="demo_ledger.db")
        await self.ledger.initialize()
        print("  ✓ SQLite Ledger initialized (event sourcing)")
        
        # Create replay engine
        self.replay_engine = ReplayEngine(self.ledger)
        print("  ✓ Replay Engine ready")
        
        # Create tracer for observability
        self.tracer = Tracer("replix-demo")
        print("  ✓ Distributed Tracer configured")
        
        # Create agent
        self.agent = Agent(
            name="demo-agent",
            llm_provider="openai",
            llm_model="gpt-4",
            system_prompt="You are a helpful assistant that can perform calculations and remember things.",
        )
        
        # Register tools
        @self.agent.tool
        async def calculate(expression: str) -> str:
            """Calculate a mathematical expression."""
            allowed = {"sqrt": math.sqrt, "pi": math.pi, "sin": math.sin, "cos": math.cos}
            result = eval(expression, {"__builtins__": {}}, allowed)
            return f"Result: {result}"
        
        @self.agent.tool
        async def remember(key: str, value: str) -> str:
            """Store a key-value pair."""
            return f"Remembered: {key} = {value}"
        
        @self.agent.tool  
        async def recall(key: str) -> str:
            """Recall a stored value."""
            return f"Value for {key}: (simulated recall)"
        
        print("  ✓ Agent created with tools")
        print()

    async def demo_event_sourcing(self):
        """
        CAPABILITY 1: Event Sourcing
        
        Every single operation is recorded in an append-only ledger.
        This provides a complete audit trail for compliance and debugging.
        """
        print("=" * 70)
        print("  📜 CAPABILITY 1: EVENT SOURCING")
        print("=" * 70)
        print()
        print("  Unlike LangChain/LlamaIndex, Replix logs EVERY action to an")
        print("  immutable append-only ledger. This enables:")
        print("    • Complete audit trails for compliance")
        print("    • Debugging production issues")
        print("    • Reproducible agent behavior")
        print()
        
        # Simulate a run and log events
        import uuid
        run_id = f"demo_run_{int(time.time())}"
        self.run_ids.append(run_id)
        
        # Log run start
        from replix.ledger.models import (
            RunStartedEntry, StepStartedEntry, EffectSubmittedEntry,
            EffectCompletedEntry, StepCompletedEntry, RunCompletedEntry
        )
        
        print("  📝 Simulating an agent run with full event logging...")
        
        # Start run
        await self.ledger.append(RunStartedEntry(
            run_id=run_id,
            input_data={"query": "Calculate sqrt(144) + pi"},
            config={"model": "gpt-4", "temperature": 0.7}
        ))
        print(f"    → Logged: RUN_STARTED (run_id: {run_id[:20]}...)")
        
        # Step 1: Parse input
        await self.ledger.append(StepStartedEntry(
            run_id=run_id,
            step_number=1,
            step_name="parse_input",
            input_summary="Parse user query"
        ))
        print("    → Logged: STEP_STARTED (step 1: parse_input)")
        
        # Effect: Tool call
        effect_id = str(uuid.uuid4())
        await self.ledger.append(EffectSubmittedEntry(
            run_id=run_id,
            effect_id=effect_id,
            effect_type="tool_call",
            effect_data={"tool": "calculate", "args": {"expression": "sqrt(144) + pi"}}
        ))
        print(f"    → Logged: EFFECT_SUBMITTED (calculate tool)")
        
        # Effect completed
        await self.ledger.append(EffectCompletedEntry(
            run_id=run_id,
            effect_id=effect_id,
            effect_type="tool_call",
            output={"result": 15.141592653589793},
            tokens_used=50,
            cost=0.001,
            duration_ms=125.5
        ))
        print(f"    → Logged: EFFECT_COMPLETED (result: 15.14...)")
        
        # Complete step
        await self.ledger.append(StepCompletedEntry(
            run_id=run_id,
            step_number=1,
            effects_count=1,
            duration_ms=150.0
        ))
        print("    → Logged: STEP_COMPLETED (step 1)")
        
        # Complete run
        await self.ledger.append(RunCompletedEntry(
            run_id=run_id,
            output="The result of sqrt(144) + pi is approximately 15.14",
            total_steps=1,
            total_tokens=100,
            total_cost=0.002,
            duration_ms=250.0
        ))
        print("    → Logged: RUN_COMPLETED")
        print()
        
        # Show ledger contents
        entries = await self.ledger.get_run(run_id)
        print(f"  📊 Total entries in ledger: {len(entries)}")
        print()
        print("  Entry types logged:")
        for entry in entries:
            print(f"    [{entry.entry_type.value}] @ {entry.timestamp.strftime('%H:%M:%S.%f')[:-3]}")
        print()
        print("  ✅ Complete audit trail stored in SQLite database!")
        print()

    async def demo_replayability(self):
        """
        CAPABILITY 2: Deterministic Replay
        
        Replay any previous run step-by-step, with ability to:
        - Start from any checkpoint
        - Compare original vs replayed outputs
        - Detect execution divergence
        """
        print("=" * 70)
        print("  🔄 CAPABILITY 2: DETERMINISTIC REPLAY")
        print("=" * 70)
        print()
        print("  Replix can replay ANY previous run exactly as it happened!")
        print("  This is crucial for:")
        print("    • Debugging issues in production")
        print("    • Understanding agent behavior")
        print("    • Testing changes against historical runs")
        print()
        
        if not self.run_ids:
            print("  ⚠️  No runs to replay. Run demo_event_sourcing first!")
            return
        
        run_id = self.run_ids[-1]
        print(f"  🎬 Replaying run: {run_id}")
        print()
        
        # Create replay config
        config = ReplayConfig(
            run_id=run_id,
            from_step=0,
            to_step=None,  # Replay all steps
            live_effects=False,  # Use cached responses
            strict_mode=False,  # Don't fail on divergence
        )
        
        print("  Replay Configuration:")
        print(f"    • from_step: {config.from_step}")
        print(f"    • to_step: {config.to_step or 'all'}")
        print(f"    • live_effects: {config.live_effects}")
        print(f"    • strict_mode: {config.strict_mode}")
        print()
        
        # Execute replay
        result = await self.replay_engine.replay(config)
        
        print("  📊 Replay Results:")
        print(f"    • Run ID: {result.run_id}")
        print(f"    • Original Run: {result.original_run_id}")
        print(f"    • Total Steps: {result.total_steps}")
        print(f"    • Divergent Steps: {result.divergent_steps}")
        print(f"    • Success: {result.success}")
        if result.error:
            print(f"    • Error: {result.error}")
        print()
        
        # Stream replay step by step
        print("  🎞️  Step-by-step replay:")
        async for step in self.replay_engine.stream_replay(config):
            print(f"    Step {step.step_number}:")
            print(f"      • Original effects: {len(step.original_effects)}")
            print(f"      • Replayed effects: {len(step.replayed_effects)}")
            print(f"      • Diverged: {step.diverged}")
            if step.diverged:
                print(f"      • Details: {step.divergence_details}")
        print()
        print("  ✅ Replay completed! Every step can be examined in detail.")
        print()

    async def demo_checkpointing(self):
        """
        CAPABILITY 3: State Checkpointing
        
        Save agent state at any point and restore later.
        Useful for long-running tasks and fault tolerance.
        """
        print("=" * 70)
        print("  💾 CAPABILITY 3: STATE CHECKPOINTING")
        print("=" * 70)
        print()
        print("  Replix can checkpoint agent state at any moment!")
        print("  This enables:")
        print("    • Pause and resume long-running tasks")
        print("    • Fault tolerance (recover from crashes)")
        print("    • Time-travel debugging")
        print()
        
        run_id = f"checkpoint_demo_{int(time.time())}"
        self.run_ids.append(run_id)
        
        # Create some state
        state1 = AgentState(
            run_id=run_id,
            step_count=1,
            messages=[
                LLMMessage(role="user", content="What is 2+2?"),
                LLMMessage(role="assistant", content="The answer is 4.")
            ],
            metadata={"task": "math_help"}
        )
        
        # Checkpoint it
        print("  💾 Creating checkpoint at step 1...")
        await self.ledger.checkpoint(run_id, state1)
        print(f"    → State saved: {len(state1.messages)} messages, step {state1.step_count}")
        
        # Create more state
        state2 = AgentState(
            run_id=run_id,
            step_count=2,
            messages=[
                LLMMessage(role="user", content="What is 2+2?"),
                LLMMessage(role="assistant", content="The answer is 4."),
                LLMMessage(role="user", content="What about 3+3?"),
                LLMMessage(role="assistant", content="That would be 6.")
            ],
            metadata={"task": "math_help"}
        )
        
        print("  💾 Creating checkpoint at step 2...")
        await self.ledger.checkpoint(run_id, state2)
        print(f"    → State saved: {len(state2.messages)} messages, step {state2.step_count}")
        print()
        
        # Retrieve checkpoints
        print("  📚 Available checkpoints for this run:")
        checkpoints = await self.ledger.get_checkpoints(run_id)
        for i, cp in enumerate(checkpoints):
            print(f"    [{i+1}] Step {cp.step_count}: {len(cp.messages)} messages")
        print()
        
        # Get latest checkpoint
        latest = await self.ledger.get_latest_checkpoint(run_id)
        if latest:
            print(f"  ⏮️  Latest checkpoint: Step {latest.step_count}")
            print("    Messages in state:")
            for msg in latest.messages:
                role = msg.role if hasattr(msg, 'role') else "unknown"
                content = (msg.content if hasattr(msg, 'content') else str(msg))[:50]
                print(f"      [{role}]: {content}")
        print()
        print("  ✅ Checkpoints stored! Can restore to any point.")
        print()

    async def demo_run_comparison(self):
        """
        CAPABILITY 4: Run Comparison (Diff)
        
        Compare two runs to see exactly what changed.
        """
        print("=" * 70)
        print("  🔍 CAPABILITY 4: RUN COMPARISON (DIFF)")
        print("=" * 70)
        print()
        print("  Replix can diff any two runs to show exactly what changed!")
        print("  Perfect for:")
        print("    • A/B testing model changes")
        print("    • Debugging regressions")
        print("    • Understanding behavior changes")
        print()
        
        if len(self.run_ids) < 2:
            # Create a second run for comparison
            import uuid
            run_id2 = f"compare_run_{int(time.time())}"
            self.run_ids.append(run_id2)
            
            from replix.ledger.models import (
                RunStartedEntry, StepStartedEntry, EffectSubmittedEntry,
                EffectCompletedEntry, StepCompletedEntry, RunCompletedEntry
            )
            
            # Create slightly different run
            await self.ledger.append(RunStartedEntry(
                run_id=run_id2,
                input_data={"query": "Calculate sqrt(144) + pi"},
                config={"model": "gpt-4", "temperature": 0.8}  # Different temp
            ))
            
            await self.ledger.append(StepStartedEntry(
                run_id=run_id2,
                step_number=1,
                step_name="parse_input"
            ))
            
            effect_id = str(uuid.uuid4())
            await self.ledger.append(EffectSubmittedEntry(
                run_id=run_id2,
                effect_id=effect_id,
                effect_type="tool_call",
                effect_data={"tool": "calculate", "args": {"expression": "sqrt(144) + pi"}}
            ))
            
            # Slightly different result (simulating temperature variance)
            await self.ledger.append(EffectCompletedEntry(
                run_id=run_id2,
                effect_id=effect_id,
                effect_type="tool_call",
                output={"result": 15.141592653589793},
                tokens_used=48,  # Different token count
                cost=0.00095,
                duration_ms=130.2
            ))
            
            await self.ledger.append(StepCompletedEntry(
                run_id=run_id2,
                step_number=1,
                effects_count=1,
                duration_ms=155.0
            ))
            
            await self.ledger.append(RunCompletedEntry(
                run_id=run_id2,
                output="sqrt(144) + pi equals approximately 15.14",  # Different wording
                total_steps=1,
                total_tokens=98,
                total_cost=0.00195,
                duration_ms=260.0
            ))
        
        run1 = self.run_ids[0]
        run2 = self.run_ids[-1]
        
        print(f"  Comparing runs:")
        print(f"    Left:  {run1}")
        print(f"    Right: {run2}")
        print()
        
        # Perform diff
        diff = await compare_runs(self.ledger, run1, run2)
        
        print("  📊 Diff Results:")
        print(f"    • Identical: {diff.identical}")
        print(f"    • Left steps: {diff.total_steps_left}")
        print(f"    • Right steps: {diff.total_steps_right}")
        print(f"    • Divergent steps: {diff.divergent_steps}")
        print()
        
        print("  📈 Metrics Comparison:")
        for metric, data in diff.metrics_diff.items():
            if isinstance(data, dict):
                print(f"    • {metric}: {data.get('left', 0):.4f} → {data.get('right', 0):.4f} (Δ{data.get('diff', 0):+.4f})")
        print()
        
        print("  📝 Summary:")
        for line in diff.summary.split('\n'):
            print(f"    {line}")
        print()
        print("  ✅ Full diff available for detailed analysis!")
        print()

    async def demo_observability(self):
        """
        CAPABILITY 5: Native Observability
        
        Built-in distributed tracing and metrics collection.
        """
        print("=" * 70)
        print("  📊 CAPABILITY 5: NATIVE OBSERVABILITY")
        print("=" * 70)
        print()
        print("  Replix has BUILT-IN observability (not bolted on)!")
        print("  Features:")
        print("    • Distributed tracing (OpenTelemetry compatible)")
        print("    • Metrics collection (Prometheus format)")
        print("    • Automatic span propagation")
        print()
        
        # Demonstrate tracing
        print("  🔍 Distributed Tracing Example:")
        print()
        
        with self.tracer.span("user_request") as parent_span:
            parent_span.set_attribute("user_id", "demo_user")
            parent_span.set_attribute("request_type", "calculation")
            print("    └─ Span: user_request")
            
            with self.tracer.span("parse_query") as parse_span:
                parse_span.set_attribute("query_length", 25)
                print("       └─ Span: parse_query")
                time.sleep(0.01)  # Simulate work
            
            with self.tracer.span("execute_tool") as tool_span:
                tool_span.set_attribute("tool_name", "calculate")
                print("       └─ Span: execute_tool")
                
                with self.tracer.span("llm_call") as llm_span:
                    llm_span.set_attribute("model", "gpt-4")
                    llm_span.set_attribute("tokens", 150)
                    print("          └─ Span: llm_call")
                    time.sleep(0.02)  # Simulate LLM call
            
            with self.tracer.span("format_response") as format_span:
                format_span.set_attribute("format", "json")
                print("       └─ Span: format_response")
        
        print()
        print("  📈 Metrics Collection Example:")
        print()
        
        metrics = MetricsCollector.get_instance()
        
        # Counter
        requests = metrics.counter("agent_requests_total")
        requests.inc(labels={"agent": "demo-agent", "status": "success"})
        print("    • Counter: agent_requests_total +1")
        
        # Histogram  
        latency = metrics.histogram("request_latency_seconds")
        latency.observe(0.125, labels={"operation": "calculate"})
        print("    • Histogram: request_latency_seconds = 0.125s")
        
        # Gauge
        active = metrics.gauge("active_conversations")
        active.set(42)
        print("    • Gauge: active_conversations = 42")
        print()
        print("  ✅ Full observability stack built-in!")
        print()

    async def demo_policy_engine(self):
        """
        CAPABILITY 6: Policy Engine
        
        Built-in governance with budget control, permissions, and circuit breakers.
        """
        print("=" * 70)
        print("  🛡️ CAPABILITY 6: POLICY ENGINE")
        print("=" * 70)
        print()
        print("  Replix has production-grade governance BUILT-IN!")
        print("  Features:")
        print("    • Budget control (tokens, cost, requests)")
        print("    • Permission management (RBAC)")
        print("    • Circuit breaker (prevent cascading failures)")
        print()
        
        # Budget Control
        print("  💰 Budget Control Demo:")
        budget = BudgetController(
            token_limit=BudgetLimit(10000),   # Max 10K tokens
            cost_limit=BudgetLimit(1.0),       # Max $1.00
            request_limit=BudgetLimit(100),    # Max 100 requests
        )
        
        # Check before operation
        check = await budget.check()
        print(f"    • Budget check: {'✅ Allowed' if check.allowed else '❌ Denied'}")
        print(f"    • Remaining tokens: {check.remaining.get('tokens', 'N/A')}")
        print(f"    • Remaining cost: ${check.remaining.get('cost', 0):.4f}")
        
        # Record some usage
        budget.record_usage(tokens=500, cost=0.01)
        print("    • Recorded: 500 tokens, $0.01")
        
        check = await budget.check()
        print(f"    • After usage - Remaining: {check.remaining.get('tokens', 0):.0f} tokens, ${check.remaining.get('cost', 0):.4f}")
        print()
        
        # Circuit Breaker
        print("  ⚡ Circuit Breaker Demo:")
        breaker = CircuitBreaker("llm-api", CircuitBreakerConfig(
            failure_threshold=5,    # Open after 5 failures
            timeout_seconds=30,     # Stay open for 30s
            success_threshold=2,    # Close after 2 successes
        ))
        
        print(f"    • State: {breaker.state}")
        print(f"    • Can execute: {breaker.can_execute()}")
        
        # Simulate some successes
        for i in range(3):
            breaker.record_success()
        print("    • Recorded 3 successes")
        print(f"    • State: {breaker.state}")
        
        # Simulate failures
        for i in range(5):
            breaker.record_failure()
        print("    • Recorded 5 failures")
        print(f"    • State: {breaker.state}")
        print(f"    • Can execute: {breaker.can_execute()}")
        print()
        print("  ✅ Production-ready governance built-in!")
        print()

    async def demo_run_history(self):
        """
        Show run history and metrics.
        """
        print("=" * 70)
        print("  📋 BONUS: RUN HISTORY & ANALYTICS")
        print("=" * 70)
        print()
        
        # Get all runs
        runs = await self.ledger.get_runs(limit=10)
        print(f"  📚 Recent runs in ledger: {len(runs)}")
        print()
        
        for i, run in enumerate(runs[:5]):
            run_id = run.get("run_id", "unknown")
            started = run.get("started_at", "unknown")
            print(f"    [{i+1}] {run_id}")
            print(f"        Started: {started}")
            
            # Get metrics for this run
            metrics = await self.ledger.get_run_metrics(run_id)
            print(f"        Entries: {metrics.get('total_entries', 0)}")
            print(f"        Steps: {metrics.get('step_count', 0)}")
            print(f"        Effects: {metrics.get('effect_count', 0)}")
            print()
        
        # Get effect statistics
        stats = await self.ledger.get_effect_stats()
        print("  📊 Effect Statistics (all runs):")
        print(f"    • Total effects: {stats.get('total', 0)}")
        print(f"    • Completed: {stats.get('completed', 0)}")
        print(f"    • Failed: {stats.get('failed', 0)}")
        print()

    async def cleanup(self):
        """Clean up resources."""
        if self.ledger:
            await self.ledger.shutdown()

    async def run_all_demos(self):
        """Run all capability demonstrations."""
        try:
            await self.setup()
            
            await self.demo_event_sourcing()
            await self.demo_replayability()
            await self.demo_checkpointing()
            await self.demo_run_comparison()
            await self.demo_observability()
            await self.demo_policy_engine()
            await self.demo_run_history()
            
            print("=" * 70)
            print("  🎉 DEMONSTRATION COMPLETE")
            print("=" * 70)
            print()
            print("  These are the features that make Replix unique:")
            print()
            print("  ┌─────────────────────────────────────────────────────────────┐")
            print("  │ Feature              │ Replix │ LangChain │ LlamaIndex     │")
            print("  ├─────────────────────────────────────────────────────────────┤")
            print("  │ Event Sourcing       │   ✅   │     ❌    │     ❌          │")
            print("  │ Deterministic Replay │   ✅   │     ❌    │     ❌          │")
            print("  │ State Checkpointing  │   ✅   │  Partial  │   Partial      │")
            print("  │ Run Diff/Comparison  │   ✅   │     ❌    │     ❌          │")
            print("  │ Native Observability │   ✅   │  Add-on   │   Add-on       │")
            print("  │ Policy Engine        │   ✅   │  Partial  │     ❌          │")
            print("  │ Circuit Breaker      │   ✅   │     ❌    │     ❌          │")
            print("  └─────────────────────────────────────────────────────────────┘")
            print()
            print("  📂 Ledger database: demo_ledger.db")
            print("  📂 You can query it directly: sqlite3 demo_ledger.db")
            print()
            
        except Exception as e:
            print(f"  ❌ Error: {e}")
            import traceback
            traceback.print_exc()
            return 1
        finally:
            await self.cleanup()
        
        return 0


async def main():
    """Main entry point."""
    demo = CapabilityDemo()
    return await demo.run_all_demos()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
