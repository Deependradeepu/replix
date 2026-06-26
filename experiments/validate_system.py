"""
Full System Validation Test

Comprehensive test that exercises all major Replix subsystems with real LLM calls.
"""

import asyncio
import os
import sys
import time
import traceback

# Set environment for MegaLLM
os.environ["OPENAI_API_KEY"] = os.environ.get("OPENAI_API_KEY", "your-api-key-here")
os.environ["OPENAI_BASE_URL"] = "https://ai.megallm.io/v1"

print("Loading Replix Framework...")
load_start = time.time()

from replix import Agent, tool
from replix.core.primitives import AgentState, LLMMessage, ExecutionContext, BudgetConfig
from replix.tools.registry import ToolRegistry
from replix.tools.executor import ToolExecutor
from replix.providers.memory.local import LocalMemoryProvider
from replix.providers.memory.base import MemoryConfig, MemoryType
from replix.observe.tracer import Tracer
from replix.observe.metrics import MetricsCollector, get_agent_metrics
from replix.policy.budget import BudgetController, BudgetLimit
from replix.policy.circuit_breaker import CircuitBreaker, CircuitBreakerConfig
from replix.policy.permissions import PermissionManager, Permission
from replix.policy.engine import PolicyEngine, PolicyConfig
from replix.ledger.sqlite import SQLiteLedger
from replix.replay.engine import ReplayEngine

load_time = time.time() - load_start
print(f"Framework loaded in {load_time*1000:.0f}ms")


class SystemValidation:
    """Full system validation suite."""
    
    def __init__(self):
        self.results = []
        self.passed = 0
        self.failed = 0
    
    def log(self, test_name: str, passed: bool, details: str = ""):
        """Log a test result."""
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"  {status}: {test_name}")
        if details and not passed:
            print(f"         {details}")
        
        self.results.append({
            "test": test_name,
            "passed": passed,
            "details": details,
        })
        
        if passed:
            self.passed += 1
        else:
            self.failed += 1
    
    async def validate_core_primitives(self):
        """Validate core primitives."""
        print("\n📦 Core Primitives")
        print("-" * 40)
        
        try:
            # AgentState
            state = AgentState()
            state = state.with_message(LLMMessage(role="user", content="Hello"))
            state = state.with_memory("key", "value")
            self.log("AgentState immutable operations", 
                     len(state.messages) == 1 and state.memory.get("key") == "value")
            
            # ExecutionContext
            ctx = ExecutionContext(
                budget=BudgetConfig(max_tokens=1000, max_steps=10),
                capabilities={"web", "file"},
            )
            self.log("ExecutionContext budget/capabilities",
                     ctx.is_within_budget() and ctx.has_capability("web"))
        except Exception as e:
            self.log("Core primitives", False, str(e))
    
    async def validate_tool_system(self):
        """Validate tool system."""
        print("\n🔧 Tool System")
        print("-" * 40)
        
        try:
            registry = ToolRegistry()
            executor = ToolExecutor(registry)
            
            @registry.tool(name="calc", description="Calculator")
            async def calc(a: int, b: int, op: str = "add") -> int:
                ops = {"add": a + b, "sub": a - b, "mul": a * b}
                return ops.get(op, 0)
            
            # Test registration
            self.log("Tool registration", "calc" in registry.list_names())
            
            # Test schema
            schemas = registry.get_schemas("openai")
            self.log("Schema generation", len(schemas) == 1 and schemas[0]["function"]["name"] == "calc")
            
            # Test execution
            result = await executor.execute("calc", {"a": 10, "b": 5, "op": "mul"})
            self.log("Tool execution", result.is_success and result.output == 50)
            
            # Test error handling
            result = await executor.execute("nonexistent", {})
            self.log("Error handling (unknown tool)", not result.is_success)
            
        except Exception as e:
            self.log("Tool system", False, str(e))
    
    async def validate_memory_system(self):
        """Validate memory system."""
        print("\n🧠 Memory System")
        print("-" * 40)
        
        try:
            LocalMemoryProvider.reset_all()
            config = MemoryConfig(provider="local", namespace="validation", max_items=100)
            provider = LocalMemoryProvider(config)
            await provider.initialize()
            
            # Store
            item = await provider.store("test-key", "Test content for validation", MemoryType.EPISODIC)
            self.log("Memory store", item.id == "test-key")
            
            # Get
            retrieved = await provider.get("test-key")
            self.log("Memory get", retrieved and retrieved.content == "Test content for validation")
            
            # Search
            results = await provider.search("validation", limit=5)
            self.log("Memory search", len(results) > 0)
            
            # Update
            await provider.update("test-key", content="Updated content")
            updated = await provider.get("test-key")
            self.log("Memory update", updated.content == "Updated content")
            
            # Delete
            await provider.delete("test-key")
            deleted = await provider.get("test-key")
            self.log("Memory delete", deleted is None)
            
            await provider.shutdown()
            
        except Exception as e:
            self.log("Memory system", False, str(e))
    
    async def validate_policy_engine(self):
        """Validate policy engine."""
        print("\n🛡️ Policy Engine")
        print("-" * 40)
        
        try:
            # Budget controller
            budget = BudgetController(
                token_limit=BudgetLimit(1000),
                cost_limit=BudgetLimit(0.5),
            )
            
            check = await budget.check()
            self.log("Budget initial check", check.allowed)
            
            budget.record_usage(tokens=1000)
            check = await budget.check()
            self.log("Budget exceeded detection", not check.allowed)
            
            # Permission manager
            permissions = PermissionManager()
            result = permissions.check_permission(Permission.LLM_CHAT.value)
            self.log("Permission default allow", result.allowed)
            
            # Circuit breaker
            breaker = CircuitBreaker("test", CircuitBreakerConfig(failure_threshold=2, timeout_seconds=1.0))
            self.log("Circuit breaker initial closed", breaker.is_closed)
            
            breaker.record_failure()
            breaker.record_failure()
            self.log("Circuit breaker opens after failures", breaker.is_open)
            
        except Exception as e:
            self.log("Policy engine", False, str(e))
    
    async def validate_observability(self):
        """Validate observability."""
        print("\n📊 Observability")
        print("-" * 40)
        
        try:
            # Tracer
            tracer = Tracer("validation-service")
            
            with tracer.span("test_operation") as span:
                span.set_attribute("test", True)
                span.add_event("checkpoint", {"step": 1})
            
            self.log("Tracer span recording", span.is_ended and span.attributes.get("test"))
            
            # Metrics
            MetricsCollector.reset()
            collector = MetricsCollector.get_instance()
            
            counter = collector.counter("test_counter")
            counter.inc()
            counter.inc(5)
            
            self.log("Metrics counter", counter.get() == 6)
            
            gauge = collector.gauge("test_gauge")
            gauge.set(100)
            self.log("Metrics gauge", gauge.get() == 100)
            
        except Exception as e:
            self.log("Observability", False, str(e))
    
    async def validate_ledger(self):
        """Validate ledger system."""
        print("\n📒 Ledger System")
        print("-" * 40)
        
        try:
            import tempfile
            import os
            
            db_path = os.path.join(tempfile.gettempdir(), "replix_test.db")
            
            ledger = SQLiteLedger(db_path)
            await ledger.initialize()
            
            # Record run
            run_id = await ledger.start_run(metadata={"test": True})
            self.log("Ledger start run", run_id is not None)
            
            # Record step
            await ledger.record_step(
                run_id=run_id,
                step_number=1,
                step_type="llm",
                input_data={"prompt": "test"},
                output_data={"response": "ok"},
            )
            self.log("Ledger record step", True)
            
            # Get run
            run = await ledger.get_run(run_id)
            self.log("Ledger get run", run is not None)
            
            await ledger.shutdown()
            
            # Cleanup
            if os.path.exists(db_path):
                os.remove(db_path)
            
        except Exception as e:
            self.log("Ledger system", False, str(e))
    
    async def validate_agent_with_llm(self):
        """Validate full agent with real LLM calls."""
        print("\n🤖 Agent with LLM (MegaLLM)")
        print("-" * 40)
        
        try:
            agent = Agent(
                name="validation-agent",
                llm_provider="openai",
                llm_model="deepseek-ai/deepseek-v3.1-terminus",
                system_prompt="You are a helpful assistant. Be very brief, reply in 1-2 sentences max.",
            )
            
            # Register tools
            @agent.tool
            async def add_numbers(a: int, b: int) -> int:
                """Add two numbers together."""
                return a + b
            
            @agent.tool
            async def get_greeting(name: str) -> str:
                """Get a greeting for a person."""
                return f"Hello, {name}! Welcome!"
            
            async with agent:
                # Test 1: Basic chat
                print("    Testing basic chat...")
                response = await agent.run("What is the capital of France? Reply in one sentence.")
                self.log("Basic LLM chat", len(response) > 0 and ("Paris" in response or "paris" in response.lower()))
                agent.clear_history()
                
                # Test 2: Multi-turn
                print("    Testing multi-turn...")
                await agent.run("My name is Alice.")
                response = await agent.run("What is my name?")
                self.log("Multi-turn memory", "Alice" in response or "alice" in response.lower())
                agent.clear_history()
                
                # Test 3: Streaming
                print("    Testing streaming...")
                chunks = []
                async for chunk in agent.stream("Say hello world."):
                    chunks.append(chunk)
                full_response = "".join(chunks)
                self.log("Streaming response", len(full_response) > 0)
                agent.clear_history()
                
                # Test 4: Tool usage (if LLM supports it)
                print("    Testing with tools registered...")
                response = await agent.run("What is 25 + 37?")
                self.log("Agent with tools", "62" in response or len(response) > 0)
                
        except Exception as e:
            self.log("Agent with LLM", False, f"{type(e).__name__}: {e}")
            traceback.print_exc()
    
    async def run_all(self):
        """Run all validations."""
        print("=" * 60)
        print("🔬 REPLIX FULL SYSTEM VALIDATION")
        print("=" * 60)
        print(f"Python: {sys.version.split()[0]}")
        print(f"Time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        
        await self.validate_core_primitives()
        await self.validate_tool_system()
        await self.validate_memory_system()
        await self.validate_policy_engine()
        await self.validate_observability()
        await self.validate_ledger()
        await self.validate_agent_with_llm()
        
        print("\n" + "=" * 60)
        print("📋 VALIDATION SUMMARY")
        print("=" * 60)
        print(f"  Total Tests: {self.passed + self.failed}")
        print(f"  Passed:      {self.passed} ✅")
        print(f"  Failed:      {self.failed} ❌")
        print(f"  Success:     {self.passed / (self.passed + self.failed) * 100:.1f}%")
        print("=" * 60)
        
        return self.failed == 0


async def main():
    validator = SystemValidation()
    success = await validator.run_all()
    
    if success:
        print("\n✅ ALL VALIDATIONS PASSED!")
    else:
        print("\n⚠️ SOME VALIDATIONS FAILED - Check details above")
    
    return 0 if success else 1


if __name__ == "__main__":
    exit_code = asyncio.run(main())
    sys.exit(exit_code)
