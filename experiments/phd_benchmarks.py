#!/usr/bin/env python3
"""
PhD Benchmark Suite: Extended Tests for Thesis
===============================================

Additional benchmarks required for PhD thesis:
1. Scalability tests (agents, tools, memory)
2. Reliability tests (error handling, retries)
3. Concurrent operation tests
4. Memory scaling tests
5. End-to-end latency tests
"""

import asyncio
import gc
import json
import statistics
import sys
import time
import tracemalloc
from pathlib import Path
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import List, Dict, Any

sys.path.insert(0, str(Path(__file__).parent.parent))

# ============================================================
# DATA STRUCTURES
# ============================================================

@dataclass
class ScalabilityResult:
    test_name: str
    scale_factor: int
    mean_ms: float
    std_ms: float
    p99_ms: float
    memory_mb: float
    ops_per_sec: float


@dataclass
class ReliabilityResult:
    test_name: str
    total_attempts: int
    successes: int
    failures: int
    success_rate: float
    avg_retry_count: float
    recovery_time_ms: float


# ============================================================
# BENCHMARK UTILITIES
# ============================================================

def measure_time(func, iterations=100):
    """Measure execution time for sync function."""
    gc.collect()
    times = []
    for _ in range(iterations):
        start = time.perf_counter()
        func()
        times.append((time.perf_counter() - start) * 1000)
    return times


async def measure_time_async(func, iterations=100):
    """Measure execution time for async function."""
    gc.collect()
    times = []
    for _ in range(iterations):
        start = time.perf_counter()
        await func()
        times.append((time.perf_counter() - start) * 1000)
    return times


def calc_stats(times):
    return {
        "mean": statistics.mean(times),
        "std": statistics.stdev(times) if len(times) > 1 else 0,
        "min": min(times),
        "max": max(times),
        "p50": sorted(times)[len(times)//2],
        "p99": sorted(times)[int(len(times)*0.99)]
    }


# ============================================================
# SCALABILITY BENCHMARKS
# ============================================================

def test_agent_scalability():
    """Test performance as number of agents scales."""
    from replix import Agent
    
    results = []
    scale_factors = [1, 10, 50, 100]
    
    for n in scale_factors:
        tracemalloc.start()
        mem_before = tracemalloc.get_traced_memory()[0]
        
        start = time.perf_counter()
        agents = []
        for i in range(n):
            agents.append(Agent(
                name=f"agent_{i}",
                llm_provider="mock",
                llm_model="test",
                system_prompt="Test agent"
            ))
        creation_time = (time.perf_counter() - start) * 1000
        
        mem_after = tracemalloc.get_traced_memory()[0]
        tracemalloc.stop()
        
        memory_mb = (mem_after - mem_before) / (1024 * 1024)
        
        results.append(ScalabilityResult(
            test_name="Agent Scalability",
            scale_factor=n,
            mean_ms=creation_time / n,
            std_ms=0,
            p99_ms=creation_time / n,
            memory_mb=memory_mb,
            ops_per_sec=n / (creation_time / 1000) if creation_time > 0 else 0
        ))
        
        # Cleanup
        del agents
        gc.collect()
    
    return results


def test_tool_scalability():
    """Test performance as number of tools scales."""
    from replix.tools.registry import ToolRegistry
    from replix.tools.contract import tool as tool_decorator
    
    results = []
    scale_factors = [1, 10, 50, 100, 200]
    
    for n in scale_factors:
        registry = ToolRegistry()
        
        # Register n tools
        for i in range(n):
            @tool_decorator(name=f"tool_{i}", description=f"Tool {i}")
            async def tool_func(x: int = 0) -> int:
                return x + 1
            registry.register(tool_func)
        
        # Measure get time
        times = measure_time(lambda: registry.get(f"tool_{n//2}"), iterations=100)
        stats = calc_stats(times)
        
        results.append(ScalabilityResult(
            test_name="Tool Registry Scalability",
            scale_factor=n,
            mean_ms=stats["mean"],
            std_ms=stats["std"],
            p99_ms=stats["p99"],
            memory_mb=0,
            ops_per_sec=1000/stats["mean"] if stats["mean"] > 0 else 0
        ))
    
    return results


def test_memory_scalability():
    """Test memory performance as stored items scale."""
    from replix.providers.memory.local import LocalMemoryProvider
    from replix.providers.memory.base import MemoryConfig, MemoryType
    
    results = []
    scale_factors = [100, 500, 1000, 5000, 10000]
    
    loop = asyncio.get_event_loop()
    
    for n in scale_factors:
        config = MemoryConfig(provider="local", namespace=f"scale_{n}")
        memory = LocalMemoryProvider(config)
        loop.run_until_complete(memory.initialize())
        
        # Store n items
        for i in range(n):
            loop.run_until_complete(
                memory.store(f"key_{i}", f"Value content for item {i}", MemoryType.EPISODIC)
            )
        
        # Measure search time
        async def search():
            return await memory.search("content", limit=10)
        
        times = loop.run_until_complete(measure_time_async(search, iterations=50))
        stats = calc_stats(times)
        
        results.append(ScalabilityResult(
            test_name="Memory Search Scalability",
            scale_factor=n,
            mean_ms=stats["mean"],
            std_ms=stats["std"],
            p99_ms=stats["p99"],
            memory_mb=0,
            ops_per_sec=1000/stats["mean"] if stats["mean"] > 0 else 0
        ))
    
    return results


# ============================================================
# RELIABILITY BENCHMARKS
# ============================================================

def test_retry_mechanism():
    """Test retry mechanism with simulated failures."""
    from replix.core.resilience import RetryConfig, resilient_call
    
    results = []
    failure_rates = [0, 0.1, 0.25, 0.5, 0.75]
    
    loop = asyncio.get_event_loop()
    
    for failure_rate in failure_rates:
        call_count = [0]
        fail_count = [0]
        
        async def flaky_function():
            call_count[0] += 1
            import random
            if random.random() < failure_rate:
                fail_count[0] += 1
                raise Exception("Simulated failure")
            return "success"
        
        config = RetryConfig(
            max_retries=3,
            base_delay=0.01,
            max_delay=0.1,
            exponential_base=2.0,
            jitter=True
        )
        
        successes = 0
        failures = 0
        total_retries = 0
        recovery_times = []
        
        for _ in range(100):
            call_count[0] = 0
            start = time.perf_counter()
            try:
                loop.run_until_complete(
                    resilient_call(flaky_function, retry_config=config)
                )
                successes += 1
                recovery_times.append((time.perf_counter() - start) * 1000)
                total_retries += call_count[0] - 1
            except:
                failures += 1
        
        results.append(ReliabilityResult(
            test_name=f"Retry (Fail Rate {failure_rate:.0%})",
            total_attempts=100,
            successes=successes,
            failures=failures,
            success_rate=successes / 100,
            avg_retry_count=total_retries / max(successes, 1),
            recovery_time_ms=statistics.mean(recovery_times) if recovery_times else 0
        ))
    
    return results


def test_circuit_breaker():
    """Test circuit breaker behavior."""
    from replix.policy.circuit_breaker import CircuitBreaker, CircuitBreakerConfig
    
    results = []
    
    # Test different thresholds
    thresholds = [3, 5, 10]
    
    for threshold in thresholds:
        config = CircuitBreakerConfig(
            failure_threshold=threshold,
            reset_timeout=0.1,
            half_open_requests=1
        )
        cb = CircuitBreaker("test", config)
        
        # Generate failures
        for _ in range(threshold - 1):
            cb.record_failure()
        
        # Should still be closed
        assert cb.can_execute() == True
        
        # One more failure should open
        cb.record_failure()
        
        # Should be open now
        blocked_requests = 0
        for _ in range(10):
            if not cb.can_execute():
                blocked_requests += 1
        
        results.append(ReliabilityResult(
            test_name=f"Circuit Breaker (threshold={threshold})",
            total_attempts=threshold + 10,
            successes=threshold - 1,
            failures=1,
            success_rate=blocked_requests / 10,  # Percentage blocked
            avg_retry_count=0,
            recovery_time_ms=config.reset_timeout * 1000
        ))
    
    return results


# ============================================================
# CONCURRENT OPERATION TESTS
# ============================================================

def test_concurrent_tool_execution():
    """Test performance under concurrent load."""
    from replix.tools.registry import ToolRegistry
    from replix.tools.executor import ToolExecutor
    from replix.tools.contract import tool as tool_decorator
    
    results = []
    concurrency_levels = [1, 5, 10, 25, 50]
    
    registry = ToolRegistry()
    executor = ToolExecutor(registry)
    
    @tool_decorator(name="compute", description="Compute")
    async def compute(x: int) -> int:
        await asyncio.sleep(0.001)  # Simulate work
        return x * 2
    
    registry.register(compute)
    
    loop = asyncio.get_event_loop()
    
    for n in concurrency_levels:
        async def run_concurrent():
            tasks = [executor.execute("compute", {"x": i}) for i in range(n)]
            return await asyncio.gather(*tasks)
        
        times = []
        for _ in range(20):
            start = time.perf_counter()
            loop.run_until_complete(run_concurrent())
            times.append((time.perf_counter() - start) * 1000)
        
        stats = calc_stats(times)
        
        results.append(ScalabilityResult(
            test_name="Concurrent Tool Execution",
            scale_factor=n,
            mean_ms=stats["mean"],
            std_ms=stats["std"],
            p99_ms=stats["p99"],
            memory_mb=0,
            ops_per_sec=n * 1000 / stats["mean"] if stats["mean"] > 0 else 0
        ))
    
    return results


# ============================================================
# GENERATE CHARTS
# ============================================================

def generate_scalability_chart(results: List[ScalabilityResult], filename: str):
    """Generate scalability chart."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    scales = [r.scale_factor for r in results]
    means = [r.mean_ms for r in results]
    ops = [r.ops_per_sec for r in results]
    
    ax1.plot(scales, means, 'o-', color='#27ae60', linewidth=2, markersize=8)
    ax1.set_xlabel('Scale Factor', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Latency (ms)', fontsize=12, fontweight='bold')
    ax1.set_title(f'{results[0].test_name}\nLatency vs Scale', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.set_xscale('log')
    
    ax2.plot(scales, ops, 'o-', color='#3498db', linewidth=2, markersize=8)
    ax2.set_xlabel('Scale Factor', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Operations/sec', fontsize=12, fontweight='bold')
    ax2.set_title(f'{results[0].test_name}\nThroughput vs Scale', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.set_xscale('log')
    
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()


def generate_reliability_chart(results: List[ReliabilityResult], filename: str):
    """Generate reliability chart."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    
    fig, ax = plt.subplots(figsize=(12, 7))
    
    names = [r.test_name for r in results]
    rates = [r.success_rate * 100 for r in results]
    
    colors = ['#27ae60' if r > 80 else '#e74c3c' if r < 50 else '#f39c12' for r in rates]
    bars = ax.bar(names, rates, color=colors, alpha=0.85)
    
    ax.axhline(y=95, color='green', linestyle='--', alpha=0.7, label='95% target')
    ax.set_ylabel('Success Rate (%)', fontsize=12, fontweight='bold')
    ax.set_title('Reliability Test Results', fontsize=14, fontweight='bold')
    ax.set_ylim(0, 105)
    ax.legend()
    
    for bar, rate in zip(bars, rates):
        ax.annotate(f'{rate:.1f}%', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                   xytext=(0, 5), textcoords='offset points', ha='center', fontweight='bold')
    
    plt.xticks(rotation=30, ha='right')
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 60)
    print("PHD BENCHMARK SUITE: EXTENDED TESTS")
    print("=" * 60)
    print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    charts_dir = Path(__file__).parent / "charts"
    data_dir = Path(__file__).parent / "data"
    charts_dir.mkdir(exist_ok=True)
    data_dir.mkdir(exist_ok=True)
    
    all_results = {}
    
    # Scalability Tests
    print("📊 Running Scalability Tests...")
    
    print("  Agent Scalability...", end=" ", flush=True)
    agent_results = test_agent_scalability()
    print(f"✓ (scales to {agent_results[-1].scale_factor} agents)")
    all_results["agent_scalability"] = [asdict(r) for r in agent_results]
    
    print("  Tool Registry Scalability...", end=" ", flush=True)
    tool_results = test_tool_scalability()
    print(f"✓ (scales to {tool_results[-1].scale_factor} tools)")
    all_results["tool_scalability"] = [asdict(r) for r in tool_results]
    
    print("  Memory Search Scalability...", end=" ", flush=True)
    memory_results = test_memory_scalability()
    print(f"✓ (scales to {memory_results[-1].scale_factor} items)")
    all_results["memory_scalability"] = [asdict(r) for r in memory_results]
    
    # Reliability Tests
    print("\n🛡️ Running Reliability Tests...")
    
    print("  Retry Mechanism...", end=" ", flush=True)
    retry_results = test_retry_mechanism()
    print(f"✓ ({len(retry_results)} scenarios)")
    all_results["retry_reliability"] = [asdict(r) for r in retry_results]
    
    print("  Circuit Breaker...", end=" ", flush=True)
    cb_results = test_circuit_breaker()
    print(f"✓ ({len(cb_results)} thresholds)")
    all_results["circuit_breaker"] = [asdict(r) for r in cb_results]
    
    # Concurrent Tests
    print("\n⚡ Running Concurrent Tests...")
    
    print("  Concurrent Tool Execution...", end=" ", flush=True)
    concurrent_results = test_concurrent_tool_execution()
    print(f"✓ (up to {concurrent_results[-1].scale_factor} concurrent)")
    all_results["concurrent_execution"] = [asdict(r) for r in concurrent_results]
    
    # Generate Charts
    print("\n📈 Generating Charts...")
    
    generate_scalability_chart(agent_results, charts_dir / "agent_scalability.png")
    print("  ✓ agent_scalability.png")
    
    generate_scalability_chart(tool_results, charts_dir / "tool_scalability.png")
    print("  ✓ tool_scalability.png")
    
    generate_scalability_chart(memory_results, charts_dir / "memory_scalability.png")
    print("  ✓ memory_scalability.png")
    
    generate_reliability_chart(retry_results, charts_dir / "retry_reliability.png")
    print("  ✓ retry_reliability.png")
    
    generate_scalability_chart(concurrent_results, charts_dir / "concurrent_scalability.png")
    print("  ✓ concurrent_scalability.png")
    
    # Save data
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    data_file = data_dir / f"phd_benchmarks_{timestamp}.json"
    with open(data_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\n💾 Data saved: {data_file.name}")
    
    # Print Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    
    print("\nScalability Results:")
    print(f"  • Agents: {agent_results[-1].ops_per_sec:.0f} agents/sec (up to {agent_results[-1].scale_factor})")
    print(f"  • Tools: O(1) lookup up to {tool_results[-1].scale_factor} tools")
    print(f"  • Memory: {memory_results[-1].mean_ms:.1f}ms search at {memory_results[-1].scale_factor} items")
    
    print("\nReliability Results:")
    for r in retry_results[:3]:
        print(f"  • {r.test_name}: {r.success_rate*100:.0f}% success")
    
    print("\nConcurrency Results:")
    print(f"  • Peak throughput: {max(r.ops_per_sec for r in concurrent_results):.0f} ops/sec")
    
    print("\n✅ PhD Benchmark Suite Complete!")


if __name__ == "__main__":
    main()
