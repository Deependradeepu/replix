#!/usr/bin/env python3
"""
Replix Production Demo

This script demonstrates the Replix framework in a production-like scenario,
simulating how a real user would interact with all components together.

Scenario: An AI Research Assistant that can:
- Answer questions using LLM
- Perform calculations
- Search and store information in memory
- Track budget and enforce limits
- Handle failures gracefully with circuit breakers
- Log all operations with tracing and metrics
"""

import asyncio
import os
import sys
import time
from datetime import datetime

# Configure for MegaLLM
os.environ["OPENAI_API_KEY"] = os.environ.get("OPENAI_API_KEY", "your-api-key-here")
os.environ["OPENAI_BASE_URL"] = "https://ai.megallm.io/v1"

print("=" * 70)
print("🚀 REPLIX PRODUCTION DEMO - AI Research Assistant")
print("=" * 70)
print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("Loading framework...\n")

load_start = time.time()

# Import all components
from replix import Agent, tool
from replix.core.primitives import ExecutionContext, BudgetConfig, BudgetUsage
from replix.providers.memory.local import LocalMemoryProvider
from replix.providers.memory.base import MemoryConfig, MemoryType
from replix.observe.tracer import Tracer
from replix.observe.metrics import MetricsCollector, get_agent_metrics
from replix.policy.budget import BudgetController, BudgetLimit
from replix.policy.circuit_breaker import CircuitBreaker, CircuitBreakerConfig, CircuitBreakerRegistry
from replix.policy.permissions import PermissionManager, PermissionPolicy, Permission
from replix.policy.engine import PolicyEngine, PolicyConfig

load_time = time.time() - load_start
print(f"✓ Framework loaded in {load_time*1000:.0f}ms\n")


class ProductionDemo:
    """Production-like demo orchestrating all components."""
    
    def __init__(self):
        self.operation_count = 0
        self.start_time = None
        
    async def setup(self):
        """Initialize all production components."""
        print("📦 PHASE 1: SYSTEM INITIALIZATION")
        print("-" * 50)
        
        # 1. Initialize Memory System
        print("  Setting up memory system...")
        LocalMemoryProvider.reset_all()
        self.memory_config = MemoryConfig(
            provider="local",
            namespace="research_assistant",
            max_items=1000,
        )
        self.memory = LocalMemoryProvider(self.memory_config)
        await self.memory.initialize()
        print("  ✓ Memory system ready")
        
        # 2. Initialize Observability
        print("  Setting up observability...")
        self.tracer = Tracer("research-assistant")
        MetricsCollector.reset()
        self.metrics = get_agent_metrics()
        print("  ✓ Tracer and metrics ready")
        
        # 3. Initialize Policy Engine
        print("  Setting up policy engine...")
        self.budget = BudgetController(
            token_limit=BudgetLimit(50000),  # 50K tokens max
            cost_limit=BudgetLimit(0.50),     # $0.50 max
            request_limit=BudgetLimit(20),    # 20 requests max
        )
        
        self.permissions = PermissionManager()
        self.permissions.add_policy(PermissionPolicy(
            name="assistant",
            granted={
                Permission.LLM_CHAT.value,
                Permission.TOOLS_EXECUTE.value,
                Permission.MEMORY_READ.value,
                Permission.MEMORY_WRITE.value,
            },
            denied={
                Permission.FILESYSTEM_WRITE.value,
                Permission.ADMIN_ALL.value,
            },
        ))
        
        self.circuit_breakers = CircuitBreakerRegistry()
        self.llm_breaker = self.circuit_breakers.get_or_create("llm_service")
        print("  ✓ Policy engine ready")
        
        # 4. Create Agent with Tools
        print("  Creating AI agent...")
        self.agent = Agent(
            name="research-assistant",
            llm_provider="openai",
            llm_model="deepseek-ai/deepseek-v3.1-terminus",
            llm_temperature=0.7,
            system_prompt="""You are Research Assistant, an AI that helps with research tasks.
You have access to tools for calculations and memory storage.
Be helpful, accurate, and concise. When using tools, explain what you're doing.
Keep responses brief - 2-3 sentences unless more detail is needed.""",
        )
        
        # Register tools
        @self.agent.tool
        async def calculate(expression: str) -> str:
            """Calculate a mathematical expression.
            
            Args:
                expression: A math expression like '2 + 2' or 'sqrt(16)'
            """
            import math
            try:
                # Safe evaluation with math functions
                allowed = {
                    "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos,
                    "tan": math.tan, "log": math.log, "exp": math.exp,
                    "pi": math.pi, "e": math.e, "pow": pow, "abs": abs,
                }
                result = eval(expression, {"__builtins__": {}}, allowed)
                return f"Result: {result}"
            except Exception as e:
                return f"Error: {e}"
        
        @self.agent.tool
        async def save_note(title: str, content: str) -> str:
            """Save a note to memory.
            
            Args:
                title: Title of the note
                content: Content to save
            """
            key = f"note:{title.lower().replace(' ', '_')}"
            await self.memory.store(key, content, MemoryType.EPISODIC)
            return f"Saved note '{title}'"
        
        @self.agent.tool
        async def search_notes(query: str) -> str:
            """Search saved notes.
            
            Args:
                query: Search query
            """
            results = await self.memory.search(query, limit=5)
            if not results:
                return "No notes found matching your query."
            return "\n".join([f"- {r.item.content}" for r in results])
        
        @self.agent.tool
        async def get_current_time() -> str:
            """Get the current date and time."""
            return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        print("  ✓ Agent with 4 tools ready")
        print()
        
        self.start_time = time.time()
    
    async def check_policies(self, operation: str) -> bool:
        """Check all policies before an operation."""
        # Check budget
        budget_result = await self.budget.check()
        if not budget_result.allowed:
            print(f"  ⚠️ Budget exceeded: {budget_result.violations}")
            return False
        
        # Check permissions
        perm_result = self.permissions.check_permission(
            Permission.LLM_CHAT.value,
            policy_names=["assistant"],
        )
        if not perm_result.allowed:
            print(f"  ⚠️ Permission denied for {operation}")
            return False
        
        # Check circuit breaker
        if not self.llm_breaker.can_execute():
            print(f"  ⚠️ Circuit breaker OPEN - service unavailable")
            return False
        
        return True
    
    async def run_with_tracing(self, message: str, user: str = "User") -> str:
        """Run agent with full tracing and policy enforcement."""
        self.operation_count += 1
        
        with self.tracer.span(f"request_{self.operation_count}") as span:
            span.set_attribute("user", user)
            span.set_attribute("message_length", len(message))
            
            # Policy check
            if not await self.check_policies("llm_chat"):
                return "[Operation blocked by policy]"
            
            try:
                # Execute with LLM
                response = await self.agent.run(message)
                
                # Record success
                self.llm_breaker.record_success()
                self.budget.record_usage(tokens=200, cost=0.002, requests=1)
                self.metrics["runs_total"].inc()
                
                span.set_attribute("success", True)
                return response
                
            except Exception as e:
                # Record failure
                self.llm_breaker.record_failure()
                self.metrics["errors"].inc()
                span.set_attribute("success", False)
                span.set_attribute("error", str(e))
                return f"[Error: {e}]"
    
    async def run_demo(self):
        """Run the production demo."""
        await self.setup()
        
        async with self.agent:
            print("📝 PHASE 2: INTERACTIVE SESSION")
            print("-" * 50)
            print("Simulating a research session with the AI assistant...\n")
            
            # Conversation flow
            conversations = [
                ("Researcher", "Hello! What can you help me with?"),
                ("Researcher", "What's the current time?"),
                ("Researcher", "Calculate the square root of 144 plus 25 divided by 5"),
                ("Researcher", "Save a note titled 'Replix Performance' with content: Replix achieves 3935 ops/sec for tool execution"),
                ("Researcher", "What notes do I have about performance?"),
                ("Researcher", "Save another note titled 'Framework Comparison' with content: Replix is 20-100x faster than LangChain"),
                ("Researcher", "Search for notes about Replix"),
                ("Researcher", "Calculate 2^10 * 3"),
                ("Researcher", "What's the formula for calculating compound interest? Just give the formula."),
            ]
            
            for user, message in conversations:
                print(f"👤 {user}: {message}")
                
                response = await self.run_with_tracing(message, user)
                print(f"🤖 Assistant: {response}")
                print()
                
                # Small delay between messages
                await asyncio.sleep(0.5)
            
            print("-" * 50)
            print()
            
            # Streaming demo
            print("📡 PHASE 3: STREAMING RESPONSE")
            print("-" * 50)
            print("👤 Researcher: Write a brief summary of what we discussed today.")
            print("🤖 Assistant: ", end="", flush=True)
            
            async for chunk in self.agent.stream("Write a brief 2-sentence summary of our conversation today about Replix framework."):
                print(chunk, end="", flush=True)
            print("\n")
            
        # Final report
        await self.print_report()
    
    async def print_report(self):
        """Print production metrics report."""
        elapsed = time.time() - self.start_time
        
        print("=" * 70)
        print("📊 PRODUCTION METRICS REPORT")
        print("=" * 70)
        
        # Budget summary
        budget_summary = self.budget.get_summary()
        print("\n💰 BUDGET USAGE")
        print(f"    Tokens Used:    {budget_summary['usage']['tokens']:,} / {budget_summary['limits']['tokens']:,}")
        print(f"    Cost:           ${budget_summary['usage']['cost_usd']:.4f} / ${budget_summary['limits']['cost_usd']:.2f}")
        print(f"    Requests:       {budget_summary['usage']['requests']} / {budget_summary['limits']['requests']}")
        
        # Circuit breaker status
        print("\n🔌 CIRCUIT BREAKERS")
        summaries = self.circuit_breakers.get_all_summaries()
        for name, summary in summaries.items():
            stats = summary.get('stats', {})
            total = stats.get('total_calls', 0)
            failures = stats.get('failures', stats.get('failed_calls', 0))
            print(f"    {name}: {summary.get('state', 'UNKNOWN')} (calls: {total}, failures: {failures})")
        
        # Memory stats
        memory_count = await self.memory.count()
        print("\n🧠 MEMORY")
        print(f"    Items Stored:   {memory_count}")
        
        # Tracing stats
        spans = self.tracer.get_all_spans()
        print("\n📍 TRACES")
        print(f"    Total Spans:    {len(spans)}")
        if spans:
            durations = [s.duration_ms for s in spans if s.duration_ms]
            if durations:
                print(f"    Avg Duration:   {sum(durations)/len(durations):.0f}ms")
        
        # Metrics
        print("\n📈 METRICS")
        print(f"    Total Runs:     {self.metrics['runs_total'].get()}")
        print(f"    Errors:         {self.metrics['errors'].get()}")
        
        # Session info
        print("\n⏱️ SESSION")
        print(f"    Duration:       {elapsed:.1f}s")
        print(f"    Operations:     {self.operation_count}")
        
        print("\n" + "=" * 70)
        print("✅ PRODUCTION DEMO COMPLETE")
        print("=" * 70)


async def main():
    """Main entry point."""
    try:
        demo = ProductionDemo()
        await demo.run_demo()
        return 0
    except KeyboardInterrupt:
        print("\n\n⚠️ Demo interrupted by user")
        return 1
    except Exception as e:
        print(f"\n\n❌ Demo failed: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
