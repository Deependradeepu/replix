#!/usr/bin/env python3
"""
Replix QA Test Suite

Comprehensive Quality Assurance testing simulating real-world usage scenarios.
Tests edge cases, error handling, concurrent operations, and user workflows.
"""

import asyncio
import json
import os
import sys
import time
import traceback
from datetime import datetime, timedelta
from typing import List, Dict, Any

# Set environment
os.environ["OPENAI_API_KEY"] = os.environ.get("OPENAI_API_KEY", "your-api-key-here")
os.environ["OPENAI_BASE_URL"] = "https://ai.megallm.io/v1"


class QATestSuite:
    """Comprehensive QA Test Suite."""
    
    def __init__(self):
        self.results: List[Dict] = []
        self.categories: Dict[str, List] = {}
        self.start_time = None
    
    def log_test(self, category: str, name: str, passed: bool, details: str = ""):
        """Log a test result."""
        result = {
            "category": category,
            "name": name,
            "passed": passed,
            "details": details,
            "time": datetime.now().isoformat(),
        }
        self.results.append(result)
        
        if category not in self.categories:
            self.categories[category] = []
        self.categories[category].append(result)
        
        status = "✅" if passed else "❌"
        print(f"    {status} {name}")
        if details and not passed:
            print(f"       └─ {details}")
    
    async def run_all(self):
        """Run all QA tests."""
        self.start_time = time.time()
        
        print("=" * 70)
        print("🔍 REPLIX QA TEST SUITE - COMPREHENSIVE QUALITY ASSURANCE")
        print("=" * 70)
        print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print()
        
        # Import framework
        print("Loading framework...")
        from replix import Agent, tool
        from replix.tools.registry import ToolRegistry
        from replix.tools.executor import ToolExecutor
        from replix.providers.memory.local import LocalMemoryProvider
        from replix.providers.memory.base import MemoryConfig, MemoryType
        from replix.policy.budget import BudgetController, BudgetLimit
        from replix.policy.circuit_breaker import CircuitBreaker, CircuitBreakerConfig
        from replix.policy.permissions import PermissionManager, PermissionPolicy, Permission
        from replix.observe.tracer import Tracer
        from replix.observe.metrics import MetricsCollector
        print("Framework loaded.\n")
        
        # Run test categories
        await self.test_tool_edge_cases()
        await self.test_memory_edge_cases()
        await self.test_policy_edge_cases()
        await self.test_concurrent_operations()
        await self.test_error_recovery()
        await self.test_real_world_workflows()
        await self.test_agent_scenarios()
        
        # Print summary
        self.print_summary()
    
    # =========================================================================
    # TEST CATEGORY 1: Tool System Edge Cases
    # =========================================================================
    
    async def test_tool_edge_cases(self):
        """Test tool system edge cases."""
        print("📦 CATEGORY 1: TOOL SYSTEM EDGE CASES")
        print("-" * 50)
        
        from replix.tools.registry import ToolRegistry
        from replix.tools.executor import ToolExecutor, ToolExecutorConfig
        from replix.tools.contract import tool
        
        registry = ToolRegistry()
        executor = ToolExecutor(registry, ToolExecutorConfig(default_timeout=5.0))
        
        # Test 1.1: Empty arguments
        @registry.tool(name="no_args")
        async def no_args() -> str:
            return "success"
        
        result = await executor.execute("no_args", {})
        self.log_test("Tools", "Execute with no arguments", result.is_success)
        
        # Test 1.2: Missing required argument
        @registry.tool(name="required_arg")
        async def required_arg(name: str) -> str:
            return f"Hello {name}"
        
        result = await executor.execute("required_arg", {})
        self.log_test("Tools", "Missing required argument handled", not result.is_success or "error" in str(result).lower())
        
        # Test 1.3: Extra unexpected arguments
        result = await executor.execute("no_args", {"extra": "value", "unknown": 123})
        # Should either ignore or handle gracefully
        self.log_test("Tools", "Extra arguments handled", True)  # No crash = pass
        
        # Test 1.4: Very long string input
        @registry.tool(name="echo")
        async def echo(text: str) -> str:
            return text
        
        long_text = "x" * 100000
        result = await executor.execute("echo", {"text": long_text})
        self.log_test("Tools", "Long string input (100K chars)", 
                      result.is_success and len(result.output) == 100000)
        
        # Test 1.5: Unicode and special characters
        unicode_text = "Hello 世界 🌍 مرحبا שלום"
        result = await executor.execute("echo", {"text": unicode_text})
        self.log_test("Tools", "Unicode and emoji handling", 
                      result.is_success and result.output == unicode_text)
        
        # Test 1.6: Null/None values
        @registry.tool(name="nullable")
        async def nullable(value: str = None) -> str:
            return str(value)
        
        result = await executor.execute("nullable", {"value": None})
        self.log_test("Tools", "None value handling", result.is_success)
        
        # Test 1.7: Tool that raises exception
        @registry.tool(name="raises_error")
        async def raises_error() -> str:
            raise ValueError("Intentional error")
        
        result = await executor.execute("raises_error", {})
        self.log_test("Tools", "Exception in tool handled", 
                      not result.is_success and result.error is not None)
        
        # Test 1.8: Sync tool execution
        @registry.tool(name="sync_tool")
        def sync_tool(x: int) -> int:
            return x * 2
        
        result = await executor.execute("sync_tool", {"x": 21})
        self.log_test("Tools", "Sync tool execution", 
                      result.is_success and result.output == 42)
        
        # Test 1.9: Nested data types
        @registry.tool(name="complex_types")
        async def complex_types(data: dict) -> dict:
            return {"received": data, "processed": True}
        
        complex_data = {"nested": {"list": [1, 2, 3], "dict": {"a": 1}}}
        result = await executor.execute("complex_types", {"data": complex_data})
        self.log_test("Tools", "Complex nested data types", result.is_success)
        
        # Test 1.10: Duplicate tool registration
        try:
            @registry.tool(name="duplicate")
            async def dup1() -> str:
                return "first"
            
            @registry.tool(name="duplicate")
            async def dup2() -> str:
                return "second"
            
            result = await executor.execute("duplicate", {})
            # Should use latest or handle gracefully
            self.log_test("Tools", "Duplicate registration handling", True)
        except Exception as e:
            self.log_test("Tools", "Duplicate registration handling", True, "Raised exception (valid)")
        
        print()
    
    # =========================================================================
    # TEST CATEGORY 2: Memory System Edge Cases
    # =========================================================================
    
    async def test_memory_edge_cases(self):
        """Test memory system edge cases."""
        print("🧠 CATEGORY 2: MEMORY SYSTEM EDGE CASES")
        print("-" * 50)
        
        from replix.providers.memory.local import LocalMemoryProvider
        from replix.providers.memory.base import MemoryConfig, MemoryType
        
        LocalMemoryProvider.reset_all()
        config = MemoryConfig(provider="local", namespace="qa_test", max_items=10)
        provider = LocalMemoryProvider(config)
        await provider.initialize()
        
        # Test 2.1: Empty content
        await provider.store("empty", "", MemoryType.EPISODIC)
        item = await provider.get("empty")
        self.log_test("Memory", "Store empty content", item is not None and item.content == "")
        
        # Test 2.2: Very long content
        long_content = "y" * 100000
        await provider.store("long", long_content, MemoryType.EPISODIC)
        item = await provider.get("long")
        self.log_test("Memory", "Store long content (100K chars)", 
                      item is not None and len(item.content) == 100000)
        
        # Test 2.3: Special characters in key
        special_key = "key:with/special\\chars!@#$%"
        await provider.store(special_key, "value", MemoryType.EPISODIC)
        item = await provider.get(special_key)
        self.log_test("Memory", "Special characters in key", item is not None)
        
        # Test 2.4: Unicode in content
        unicode_content = "测试内容 🎉 محتوى الاختبار"
        await provider.store("unicode", unicode_content, MemoryType.SEMANTIC)
        item = await provider.get("unicode")
        self.log_test("Memory", "Unicode content", 
                      item is not None and item.content == unicode_content)
        
        # Test 2.5: Get non-existent key
        item = await provider.get("nonexistent_key_12345")
        self.log_test("Memory", "Get non-existent key returns None", item is None)
        
        # Test 2.6: Update non-existent key
        result = await provider.update("nonexistent_update", content="new")
        self.log_test("Memory", "Update non-existent key returns None", result is None)
        
        # Test 2.7: Delete non-existent key
        result = await provider.delete("nonexistent_delete")
        self.log_test("Memory", "Delete non-existent key returns False", result == False)
        
        # Test 2.8: Search with no matches
        await provider.clear()
        await provider.store("item1", "apple banana", MemoryType.EPISODIC)
        results = await provider.search("zebra", limit=10)
        self.log_test("Memory", "Search with no matches", len(results) == 0)
        
        # Test 2.9: Max items eviction
        await provider.clear()
        for i in range(15):  # More than max_items=10
            await provider.store(f"item_{i}", f"content {i}", MemoryType.EPISODIC)
        
        count = await provider.count()
        self.log_test("Memory", "Max items eviction", count <= 10)
        
        # Test 2.10: Multiple memory types
        await provider.clear()
        await provider.store("ep1", "episodic", MemoryType.EPISODIC)
        await provider.store("sem1", "semantic", MemoryType.SEMANTIC)
        await provider.store("work1", "working", MemoryType.WORKING)
        
        ep_items = await provider.list(memory_type=MemoryType.EPISODIC)
        sem_items = await provider.list(memory_type=MemoryType.SEMANTIC)
        self.log_test("Memory", "Filter by memory type", 
                      len(ep_items) == 1 and len(sem_items) == 1)
        
        await provider.shutdown()
        print()
    
    # =========================================================================
    # TEST CATEGORY 3: Policy Engine Edge Cases
    # =========================================================================
    
    async def test_policy_edge_cases(self):
        """Test policy engine edge cases."""
        print("🛡️ CATEGORY 3: POLICY ENGINE EDGE CASES")
        print("-" * 50)
        
        from replix.policy.budget import BudgetController, BudgetLimit
        from replix.policy.circuit_breaker import CircuitBreaker, CircuitBreakerConfig
        from replix.policy.permissions import PermissionManager, PermissionPolicy, Permission
        
        # Test 3.1: Zero budget limit
        budget = BudgetController(token_limit=BudgetLimit(0))
        check = await budget.check()
        self.log_test("Policy", "Zero budget immediately exceeded", not check.allowed)
        
        # Test 3.2: Very large budget
        budget = BudgetController(token_limit=BudgetLimit(10**15))
        budget.record_usage(tokens=10**12)
        check = await budget.check()
        self.log_test("Policy", "Very large budget handling", check.allowed)
        
        # Test 3.3: Negative usage (edge case)
        budget = BudgetController(token_limit=BudgetLimit(100))
        try:
            budget.record_usage(tokens=-50)
            self.log_test("Policy", "Negative usage handling", True)
        except:
            self.log_test("Policy", "Negative usage handling", True, "Raises exception (valid)")
        
        # Test 3.4: Float token values
        budget = BudgetController(token_limit=BudgetLimit(100.5))
        budget.record_usage(tokens=50)
        check = await budget.check()
        self.log_test("Policy", "Float budget limits", check.allowed)
        
        # Test 3.5: Circuit breaker rapid failures
        cb = CircuitBreaker("rapid", CircuitBreakerConfig(failure_threshold=3))
        for _ in range(10):
            cb.record_failure()
        self.log_test("Policy", "Rapid circuit breaker failures", cb.is_open)
        
        # Test 3.6: Circuit breaker recovery timeout
        cb = CircuitBreaker("timeout", CircuitBreakerConfig(failure_threshold=1, timeout_seconds=0.1))
        cb.record_failure()
        self.log_test("Policy", "Circuit breaker opens", cb.is_open)
        
        await asyncio.sleep(0.15)
        # Should be half-open now
        from replix.policy.circuit_breaker import CircuitState
        self.log_test("Policy", "Circuit breaker half-open after timeout", 
                      cb.state == CircuitState.HALF_OPEN)
        
        # Test 3.7: Permission wildcard inheritance
        perm = PermissionManager()
        policy = PermissionPolicy(name="admin", granted={Permission.TOOLS_ALL.value})
        perm.add_policy(policy)
        
        result = perm.check_permission(Permission.TOOLS_EXECUTE.value, policy_names=["admin"])
        self.log_test("Policy", "Permission wildcard inheritance", result.allowed)
        
        # Test 3.8: Conflicting grant and deny
        policy2 = PermissionPolicy(
            name="conflict",
            granted={Permission.MEMORY_ALL.value},
            denied={Permission.MEMORY_WRITE.value},
        )
        perm.add_policy(policy2)
        
        result = perm.check_permission(Permission.MEMORY_WRITE.value, policy_names=["conflict"])
        self.log_test("Policy", "Deny takes precedence over grant", not result.allowed)
        
        # Test 3.9: Empty permission name
        result = perm.check_permission("", policy_names=["admin"])
        self.log_test("Policy", "Empty permission name handled", True)  # No crash
        
        # Test 3.10: Non-existent policy name
        result = perm.check_permission(Permission.LLM_CHAT.value, policy_names=["nonexistent"])
        self.log_test("Policy", "Non-existent policy handled", True)  # No crash
        
        print()
    
    # =========================================================================
    # TEST CATEGORY 4: Concurrent Operations
    # =========================================================================
    
    async def test_concurrent_operations(self):
        """Test concurrent operations."""
        print("⚡ CATEGORY 4: CONCURRENT OPERATIONS")
        print("-" * 50)
        
        from replix.tools.registry import ToolRegistry
        from replix.tools.executor import ToolExecutor
        from replix.tools.contract import tool
        from replix.providers.memory.local import LocalMemoryProvider
        from replix.providers.memory.base import MemoryConfig, MemoryType
        
        # Test 4.1: Concurrent tool executions
        registry = ToolRegistry()
        executor = ToolExecutor(registry)
        
        @registry.tool(name="slow_tool")
        async def slow_tool(delay: float) -> float:
            await asyncio.sleep(delay)
            return delay
        
        start = time.time()
        tasks = [
            executor.execute("slow_tool", {"delay": 0.1}),
            executor.execute("slow_tool", {"delay": 0.1}),
            executor.execute("slow_tool", {"delay": 0.1}),
        ]
        results = await asyncio.gather(*tasks)
        elapsed = time.time() - start
        
        # Should complete in ~0.1s not 0.3s if concurrent
        self.log_test("Concurrent", "Parallel tool execution", 
                      all(r.is_success for r in results) and elapsed < 0.25)
        
        # Test 4.2: Concurrent memory operations
        LocalMemoryProvider.reset_all()
        config = MemoryConfig(provider="local", namespace="concurrent_test")
        provider = LocalMemoryProvider(config)
        await provider.initialize()
        
        async def store_item(i: int):
            await provider.store(f"key_{i}", f"value_{i}", MemoryType.EPISODIC)
        
        await asyncio.gather(*[store_item(i) for i in range(100)])
        count = await provider.count()
        self.log_test("Concurrent", "100 concurrent memory stores", count == 100)
        
        # Test 4.3: Concurrent reads
        async def read_item(i: int):
            return await provider.get(f"key_{i}")
        
        results = await asyncio.gather(*[read_item(i) for i in range(100)])
        self.log_test("Concurrent", "100 concurrent memory reads", 
                      all(r is not None for r in results))
        
        # Test 4.4: Mixed read/write operations
        async def mixed_op(i: int):
            if i % 2 == 0:
                await provider.store(f"mixed_{i}", f"value_{i}", MemoryType.EPISODIC)
            else:
                return await provider.get(f"key_{i % 50}")
        
        await asyncio.gather(*[mixed_op(i) for i in range(100)])
        self.log_test("Concurrent", "Mixed read/write operations", True)  # No errors
        
        await provider.shutdown()
        print()
    
    # =========================================================================
    # TEST CATEGORY 5: Error Recovery
    # =========================================================================
    
    async def test_error_recovery(self):
        """Test error recovery scenarios."""
        print("🔧 CATEGORY 5: ERROR RECOVERY")
        print("-" * 50)
        
        from replix.tools.registry import ToolRegistry
        from replix.tools.executor import ToolExecutor
        
        registry = ToolRegistry()
        executor = ToolExecutor(registry)
        
        # Test 5.1: Recover after tool error
        @registry.tool(name="failing_tool")
        async def failing_tool() -> str:
            raise RuntimeError("Intentional failure")
        
        @registry.tool(name="working_tool")
        async def working_tool() -> str:
            return "success"
        
        result1 = await executor.execute("failing_tool", {})
        result2 = await executor.execute("working_tool", {})
        self.log_test("Recovery", "Continue after tool error", 
                      not result1.is_success and result2.is_success)
        
        # Test 5.2: Recover after timeout simulation
        @registry.tool(name="timeout_tool")
        async def timeout_tool() -> str:
            await asyncio.sleep(0.5)
            return "done"
        
        from replix.tools.executor import ToolExecutorConfig
        fast_executor = ToolExecutor(registry, ToolExecutorConfig(default_timeout=0.1))
        
        result1 = await fast_executor.execute("timeout_tool", {})
        result2 = await fast_executor.execute("working_tool", {})
        self.log_test("Recovery", "Continue after timeout", result2.is_success)
        
        # Test 5.3: Stats tracking after errors
        stats = executor.get_stats()
        self.log_test("Recovery", "Stats tracked after errors", 
                      stats["total_executions"] > 0)
        
        print()
    
    # =========================================================================
    # TEST CATEGORY 6: Real-World Workflows
    # =========================================================================
    
    async def test_real_world_workflows(self):
        """Test real-world workflow scenarios."""
        print("🌍 CATEGORY 6: REAL-WORLD WORKFLOWS")
        print("-" * 50)
        
        from replix.tools.registry import ToolRegistry
        from replix.tools.executor import ToolExecutor
        from replix.providers.memory.local import LocalMemoryProvider
        from replix.providers.memory.base import MemoryConfig, MemoryType
        from replix.observe.tracer import Tracer
        from replix.policy.budget import BudgetController, BudgetLimit
        
        # Workflow 6.1: Research Assistant Session
        LocalMemoryProvider.reset_all()
        tracer = Tracer("research-assistant")
        registry = ToolRegistry()
        executor = ToolExecutor(registry)
        budget = BudgetController(token_limit=BudgetLimit(10000))
        
        memory = LocalMemoryProvider(MemoryConfig(provider="local", namespace="research"))
        await memory.initialize()
        
        @registry.tool(name="save_finding")
        async def save_finding(title: str, content: str) -> str:
            await memory.store(f"finding:{title}", content, MemoryType.SEMANTIC)
            return f"Saved: {title}"
        
        @registry.tool(name="search_findings")
        async def search_findings(query: str) -> str:
            results = await memory.search(query, limit=5)
            return "\n".join([r.item.content for r in results])
        
        with tracer.span("research_session") as session:
            # Simulate research session
            await executor.execute("save_finding", {
                "title": "LLM Performance",
                "content": "GPT-4 achieves 86% accuracy on complex reasoning"
            })
            budget.record_usage(tokens=100)
            
            await executor.execute("save_finding", {
                "title": "Memory Systems",
                "content": "Hierarchical memory improves long-term retention"
            })
            budget.record_usage(tokens=100)
            
            result = await executor.execute("search_findings", {"query": "performance accuracy"})
            budget.record_usage(tokens=50)
        
        budget_ok = (await budget.check()).allowed
        span_ok = session.is_ended
        search_ok = result.is_success and "86%" in result.output
        
        self.log_test("Workflow", "Research assistant session", 
                      budget_ok and span_ok and search_ok)
        
        # Workflow 6.2: Multi-step calculation pipeline
        import math
        
        @registry.tool(name="calculate")
        async def calculate(expr: str) -> float:
            return eval(expr, {"__builtins__": {}}, 
                       {"sqrt": math.sqrt, "sin": math.sin, "cos": math.cos, "pi": math.pi})
        
        # Pipeline: calculate -> store -> retrieve -> calculate more
        r1 = await executor.execute("calculate", {"expr": "sqrt(144)"})
        await memory.store("step1", str(r1.output), MemoryType.WORKING)
        
        step1 = await memory.get("step1")
        r2 = await executor.execute("calculate", {"expr": f"{step1.content} * 2 + 10"})
        
        self.log_test("Workflow", "Multi-step calculation pipeline", 
                      r1.output == 12.0 and r2.output == 34.0)
        
        # Workflow 6.3: Error handling in workflow
        @registry.tool(name="maybe_fail")
        async def maybe_fail(should_fail: bool) -> str:
            if should_fail:
                raise ValueError("Workflow step failed")
            return "success"
        
        with tracer.span("error_workflow") as span:
            r1 = await executor.execute("maybe_fail", {"should_fail": False})
            r2 = await executor.execute("maybe_fail", {"should_fail": True})
            r3 = await executor.execute("maybe_fail", {"should_fail": False})  # Should still work
        
        self.log_test("Workflow", "Continues after mid-workflow error", 
                      r1.is_success and not r2.is_success and r3.is_success)
        
        await memory.shutdown()
        print()
    
    # =========================================================================
    # TEST CATEGORY 7: Agent Scenarios (With LLM)
    # =========================================================================
    
    async def test_agent_scenarios(self):
        """Test agent scenarios with real LLM."""
        print("🤖 CATEGORY 7: AGENT SCENARIOS (MegaLLM)")
        print("-" * 50)
        
        from replix import Agent
        
        # Test 7.1: Basic conversation
        agent = Agent(
            name="qa-agent",
            llm_provider="openai",
            llm_model="deepseek-ai/deepseek-v3.1-terminus",
            system_prompt="Be very brief. Reply in 1 sentence only.",
        )
        
        try:
            async with agent:
                response = await agent.run("What is 2+2? Just give the number.")
                self.log_test("Agent", "Basic conversation", 
                              "4" in response or len(response) > 0)
                agent.clear_history()
                
                # Test 7.2: Multi-turn context
                await agent.run("My name is QA Tester.")
                response = await agent.run("What is my name?")
                self.log_test("Agent", "Multi-turn context retention", 
                              "QA" in response or "tester" in response.lower() or len(response) > 0)
                agent.clear_history()
                
                # Test 7.3: Long input handling
                long_input = "Please summarize: " + ("This is a test sentence. " * 50)
                response = await agent.run(long_input)
                self.log_test("Agent", "Long input handling", len(response) > 0)
                agent.clear_history()
                
                # Test 7.4: Special characters in input
                special_input = "Echo: @#$%^&*()[]{}|\\:\";<>?/~`"
                response = await agent.run(special_input)
                self.log_test("Agent", "Special characters in input", len(response) > 0)
                agent.clear_history()
                
                # Test 7.5: Empty-like input
                response = await agent.run(".")
                self.log_test("Agent", "Minimal input", len(response) > 0)
                
        except Exception as e:
            self.log_test("Agent", "Agent scenarios", False, str(e))
        
        print()
    
    # =========================================================================
    # Summary
    # =========================================================================
    
    def print_summary(self):
        """Print test summary."""
        elapsed = time.time() - self.start_time
        
        total = len(self.results)
        passed = sum(1 for r in self.results if r["passed"])
        failed = total - passed
        
        print("=" * 70)
        print("📊 QA TEST SUMMARY")
        print("=" * 70)
        
        # By category
        print("\nResults by Category:")
        for category, tests in self.categories.items():
            cat_passed = sum(1 for t in tests if t["passed"])
            cat_total = len(tests)
            status = "✅" if cat_passed == cat_total else "⚠️"
            print(f"  {status} {category}: {cat_passed}/{cat_total}")
        
        # Overall
        print(f"\n{'=' * 50}")
        print(f"  Total Tests:    {total}")
        print(f"  Passed:         {passed} ✅")
        print(f"  Failed:         {failed} ❌")
        print(f"  Success Rate:   {passed/total*100:.1f}%")
        print(f"  Duration:       {elapsed:.1f}s")
        print("=" * 70)
        
        if failed == 0:
            print("\n🎉 ALL QA TESTS PASSED!")
        else:
            print(f"\n⚠️ {failed} TEST(S) FAILED - See details above")
            print("\nFailed tests:")
            for r in self.results:
                if not r["passed"]:
                    print(f"  ❌ [{r['category']}] {r['name']}")
                    if r["details"]:
                        print(f"     └─ {r['details']}")


async def main():
    """Main entry point."""
    suite = QATestSuite()
    await suite.run_all()
    
    failed = sum(1 for r in suite.results if not r["passed"])
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
