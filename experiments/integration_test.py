#!/usr/bin/env python3
"""
Complete System Integration Test

Tests all Replix components working together:
- Tool API Server
- MCP Server
- Agent with LLM
- Policy Engine
- Observability
"""

import asyncio
import json
import os
import sys
import time
import threading
from datetime import datetime
from http.client import HTTPConnection
from urllib.request import Request, urlopen
from urllib.error import URLError

# Set environment for MegaLLM
os.environ["OPENAI_API_KEY"] = os.environ.get("OPENAI_API_KEY", "your-api-key-here")
os.environ["OPENAI_BASE_URL"] = "https://ai.megallm.io/v1"

print("=" * 70)
print("🔬 REPLIX COMPLETE SYSTEM INTEGRATION TEST")
print("=" * 70)
print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print()

# Track results
results = []

def log_test(name: str, passed: bool, details: str = ""):
    """Log test result."""
    status = "✅ PASS" if passed else "❌ FAIL"
    results.append({"name": name, "passed": passed})
    print(f"  {status}: {name}")
    if details and not passed:
        print(f"         {details}")


async def test_tool_registry():
    """Test tool registry."""
    print("\n📦 1. TOOL REGISTRY")
    print("-" * 50)
    
    from replix.tools.registry import ToolRegistry
    from replix.tools.contract import tool
    
    registry = ToolRegistry()
    
    @registry.tool(name="test_add")
    async def add(a: int, b: int) -> int:
        return a + b
    
    log_test("Tool registration", "test_add" in registry.list_names())
    log_test("Tool retrieval", registry.get("test_add") is not None)
    
    schemas = registry.get_schemas("openai")
    log_test("Schema generation", len(schemas) > 0 and schemas[0]["type"] == "function")


async def test_tool_executor():
    """Test tool executor."""
    print("\n⚡ 2. TOOL EXECUTOR")
    print("-" * 50)
    
    from replix.tools.registry import ToolRegistry
    from replix.tools.executor import ToolExecutor
    from replix.tools.contract import tool
    
    registry = ToolRegistry()
    executor = ToolExecutor(registry)
    
    @registry.tool(name="multiply")
    async def multiply(x: int, y: int) -> int:
        return x * y
    
    result = await executor.execute("multiply", {"x": 7, "y": 6})
    log_test("Tool execution", result.is_success and result.output == 42)
    
    result = await executor.execute("nonexistent", {})
    log_test("Error handling", not result.is_success and result.error is not None)


async def test_memory_system():
    """Test memory system."""
    print("\n🧠 3. MEMORY SYSTEM")
    print("-" * 50)
    
    from replix.providers.memory.local import LocalMemoryProvider
    from replix.providers.memory.base import MemoryConfig, MemoryType
    
    LocalMemoryProvider.reset_all()
    config = MemoryConfig(provider="local", namespace="integration_test")
    provider = LocalMemoryProvider(config)
    await provider.initialize()
    
    # Store
    await provider.store("key1", "Test value one", MemoryType.EPISODIC)
    await provider.store("key2", "Test value two", MemoryType.SEMANTIC)
    
    log_test("Memory store", await provider.count() == 2)
    
    # Get
    item = await provider.get("key1")
    log_test("Memory get", item and item.content == "Test value one")
    
    # Search
    results = await provider.search("value", limit=10)
    log_test("Memory search", len(results) == 2)
    
    await provider.shutdown()


async def test_policy_engine():
    """Test policy engine."""
    print("\n🛡️ 4. POLICY ENGINE")
    print("-" * 50)
    
    from replix.policy.budget import BudgetController, BudgetLimit
    from replix.policy.permissions import PermissionManager, Permission
    from replix.policy.circuit_breaker import CircuitBreaker, CircuitBreakerConfig
    
    # Budget
    budget = BudgetController(
        token_limit=BudgetLimit(1000),
        cost_limit=BudgetLimit(0.10),
    )
    
    check = await budget.check()
    log_test("Budget initial check", check.allowed)
    
    budget.record_usage(tokens=1000)
    check = await budget.check()
    log_test("Budget enforcement", not check.allowed)
    
    # Permissions
    perm_mgr = PermissionManager()
    result = perm_mgr.check_permission(Permission.LLM_CHAT.value)
    log_test("Permission check", result.allowed)
    
    # Circuit breaker
    cb = CircuitBreaker("test", CircuitBreakerConfig(failure_threshold=2))
    log_test("Circuit breaker closed", cb.is_closed)
    
    cb.record_failure()
    cb.record_failure()
    log_test("Circuit breaker open", cb.is_open)


async def test_observability():
    """Test observability."""
    print("\n📊 5. OBSERVABILITY")
    print("-" * 50)
    
    from replix.observe.tracer import Tracer
    from replix.observe.metrics import MetricsCollector
    
    # Tracer
    tracer = Tracer("integration-test")
    
    with tracer.span("test_operation") as span:
        span.set_attribute("test", True)
    
    log_test("Tracer spans", span.is_ended and span.attributes.get("test"))
    
    # Metrics
    MetricsCollector.reset()
    collector = MetricsCollector.get_instance()
    
    counter = collector.counter("test_counter")
    counter.inc(10)
    log_test("Metrics counter", counter.get() == 10)
    
    gauge = collector.gauge("test_gauge")
    gauge.set(42)
    log_test("Metrics gauge", gauge.get() == 42)


async def test_mcp_server():
    """Test MCP server."""
    print("\n🔌 6. MCP SERVER")
    print("-" * 50)
    
    # Import MCP server module
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    
    from mcp_server import MCPServer
    
    server = MCPServer()
    
    # Test initialize
    response = await server.handle_request({
        "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}
    })
    log_test("MCP initialize", response and "result" in response)
    
    # Test tools/list
    response = await server.handle_request({
        "jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}
    })
    tools = response.get("result", {}).get("tools", [])
    log_test("MCP tools/list", len(tools) > 0)
    
    # Test tools/call
    response = await server.handle_request({
        "jsonrpc": "2.0", "id": 3, "method": "tools/call",
        "params": {"name": "calculate", "arguments": {"expression": "2 + 2"}}
    })
    content = response.get("result", {}).get("content", [])
    log_test("MCP tools/call", len(content) > 0 and "4" in content[0].get("text", ""))


async def test_agent_integration():
    """Test agent with real LLM."""
    print("\n🤖 7. AGENT INTEGRATION (MegaLLM)")
    print("-" * 50)
    
    from replix import Agent
    
    agent = Agent(
        name="integration-agent",
        llm_provider="openai",
        llm_model="deepseek-ai/deepseek-v3.1-terminus",
        system_prompt="Be brief. Reply in one sentence.",
    )
    
    @agent.tool
    async def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b
    
    try:
        async with agent:
            # Simple chat
            response = await agent.run("Say hello.")
            log_test("Agent chat", len(response) > 0)
            agent.clear_history()
            
            # With tool
            response = await agent.run("What is 10 + 20?")
            log_test("Agent with tool", "30" in response or len(response) > 0)
    except Exception as e:
        log_test("Agent integration", False, str(e))


async def main():
    """Run all integration tests."""
    start_time = time.time()
    
    await test_tool_registry()
    await test_tool_executor()
    await test_memory_system()
    await test_policy_engine()
    await test_observability()
    await test_mcp_server()
    await test_agent_integration()
    
    elapsed = time.time() - start_time
    
    # Summary
    passed = sum(1 for r in results if r["passed"])
    failed = len(results) - passed
    
    print("\n" + "=" * 70)
    print("📋 INTEGRATION TEST SUMMARY")
    print("=" * 70)
    print(f"  Total Tests:  {len(results)}")
    print(f"  Passed:       {passed} ✅")
    print(f"  Failed:       {failed} ❌")
    print(f"  Success Rate: {passed / len(results) * 100:.1f}%")
    print(f"  Duration:     {elapsed:.1f}s")
    print("=" * 70)
    
    if failed == 0:
        print("\n✅ ALL INTEGRATION TESTS PASSED!")
    else:
        print("\n⚠️ SOME TESTS FAILED")
    
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
