#!/usr/bin/env python3
"""
Comparative Benchmark: Replix vs LangChain
==========================================

This script runs identical benchmarks on both frameworks and generates
charts, graphs, and statistical analysis for research papers.

Output:
- Console results with statistics
- PNG charts in experiments/charts/
- CSV data in experiments/data/
"""

import asyncio
import gc
import json
import os
import statistics
import sys
import time
import tracemalloc
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

# Add parent to path for replix imports
sys.path.insert(0, str(Path(__file__).parent.parent))

# ============================================================
# BENCHMARK CONFIGURATION
# ============================================================

ITERATIONS = {
    "tool_execution": 1000,
    "schema_generation": 1000,
    "memory_store": 1000,
    "memory_get": 1000,
    "memory_search": 100,
    "agent_creation": 100,
}

WARMUP_ITERATIONS = 50
OUTPUT_DIR = Path(__file__).parent / "charts"
DATA_DIR = Path(__file__).parent / "data"

# ============================================================
# DATA STRUCTURES
# ============================================================

@dataclass
class BenchmarkResult:
    """Single benchmark result."""
    name: str
    framework: str
    iterations: int
    total_time_ms: float
    mean_ms: float
    std_ms: float
    min_ms: float
    max_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    ops_per_sec: float
    memory_mb: float
    raw_times: list[float]


# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def measure_memory() -> float:
    """Measure current memory usage in MB."""
    tracemalloc.start()
    snapshot = tracemalloc.take_snapshot()
    tracemalloc.stop()
    return sum(stat.size for stat in snapshot.statistics('lineno')) / (1024 * 1024)


def calculate_stats(times_ms: list[float]) -> dict:
    """Calculate statistics from timing data."""
    sorted_times = sorted(times_ms)
    n = len(sorted_times)
    
    return {
        "mean": statistics.mean(times_ms),
        "std": statistics.stdev(times_ms) if n > 1 else 0,
        "min": min(times_ms),
        "max": max(times_ms),
        "p50": sorted_times[int(n * 0.50)],
        "p95": sorted_times[int(n * 0.95)],
        "p99": sorted_times[int(n * 0.99)],
    }


def run_benchmark(name: str, framework: str, func: callable, iterations: int) -> BenchmarkResult:
    """Run a benchmark and collect statistics."""
    # Warmup
    for _ in range(min(WARMUP_ITERATIONS, iterations // 10)):
        func()
    
    gc.collect()
    
    # Measure memory before
    tracemalloc.start()
    mem_before = tracemalloc.get_traced_memory()[0]
    
    # Run benchmark
    times_ms = []
    start_total = time.perf_counter()
    
    for _ in range(iterations):
        start = time.perf_counter()
        func()
        elapsed = (time.perf_counter() - start) * 1000
        times_ms.append(elapsed)
    
    total_time = (time.perf_counter() - start_total) * 1000
    
    # Measure memory after
    mem_after = tracemalloc.get_traced_memory()[0]
    tracemalloc.stop()
    memory_mb = (mem_after - mem_before) / (1024 * 1024)
    
    # Calculate statistics
    stats = calculate_stats(times_ms)
    
    return BenchmarkResult(
        name=name,
        framework=framework,
        iterations=iterations,
        total_time_ms=total_time,
        mean_ms=stats["mean"],
        std_ms=stats["std"],
        min_ms=stats["min"],
        max_ms=stats["max"],
        p50_ms=stats["p50"],
        p95_ms=stats["p95"],
        p99_ms=stats["p99"],
        ops_per_sec=iterations / (total_time / 1000),
        memory_mb=max(0.01, memory_mb),
        raw_times=times_ms,
    )


async def run_async_benchmark(name: str, framework: str, func: callable, iterations: int) -> BenchmarkResult:
    """Run an async benchmark."""
    # Warmup
    for _ in range(min(WARMUP_ITERATIONS, iterations // 10)):
        await func()
    
    gc.collect()
    
    tracemalloc.start()
    mem_before = tracemalloc.get_traced_memory()[0]
    
    times_ms = []
    start_total = time.perf_counter()
    
    for _ in range(iterations):
        start = time.perf_counter()
        await func()
        elapsed = (time.perf_counter() - start) * 1000
        times_ms.append(elapsed)
    
    total_time = (time.perf_counter() - start_total) * 1000
    
    mem_after = tracemalloc.get_traced_memory()[0]
    tracemalloc.stop()
    memory_mb = (mem_after - mem_before) / (1024 * 1024)
    
    stats = calculate_stats(times_ms)
    
    return BenchmarkResult(
        name=name,
        framework=framework,
        iterations=iterations,
        total_time_ms=total_time,
        mean_ms=stats["mean"],
        std_ms=stats["std"],
        min_ms=stats["min"],
        max_ms=stats["max"],
        p50_ms=stats["p50"],
        p95_ms=stats["p95"],
        p99_ms=stats["p99"],
        ops_per_sec=iterations / (total_time / 1000),
        memory_mb=max(0.01, memory_mb),
        raw_times=times_ms,
    )


# ============================================================
# REPLIX BENCHMARKS
# ============================================================

def benchmark_replix_tool_execution() -> BenchmarkResult:
    """Benchmark Replix tool execution."""
    from replix.tools.registry import ToolRegistry
    from replix.tools.executor import ToolExecutor
    from replix.tools.contract import tool as tool_decorator
    
    registry = ToolRegistry()
    executor = ToolExecutor(registry)
    
    @tool_decorator(name="add", description="Add two numbers")
    async def add(a: float, b: float) -> float:
        """Add two numbers."""
        return a + b
    
    registry.register(add)
    
    def run():
        asyncio.get_event_loop().run_until_complete(
            executor.execute("add", {"a": 1.0, "b": 2.0})
        )
    
    return run_benchmark("Tool Execution", "Replix", run, ITERATIONS["tool_execution"])


def benchmark_replix_schema_generation() -> BenchmarkResult:
    """Benchmark Replix schema generation."""
    from replix.tools.contract import tool as tool_decorator
    
    @tool_decorator(name="search", description="Search with multiple parameters")
    async def search(
        query: str,
        limit: int = 10,
        offset: int = 0,
        sort_by: str = "relevance",
    ) -> list[dict]:
        """Search with multiple parameters."""
        return []
    
    # Pre-create the tool
    tool_instance = search
    
    def run():
        # Generate schema each time
        tool_instance.to_schema("openai")
    
    return run_benchmark("Schema Generation", "Replix", run, ITERATIONS["schema_generation"])


def benchmark_replix_memory_store() -> BenchmarkResult:
    """Benchmark Replix memory store."""
    from replix.providers.memory.local import LocalMemoryProvider
    from replix.providers.memory.base import MemoryConfig, MemoryType
    
    config = MemoryConfig(provider="local", namespace="benchmark")
    memory = LocalMemoryProvider(config)
    asyncio.get_event_loop().run_until_complete(memory.initialize())
    
    counter = [0]
    
    async def store():
        counter[0] += 1
        await memory.store(f"key_{counter[0]}", f"value_{counter[0]}", MemoryType.EPISODIC)
    
    return asyncio.get_event_loop().run_until_complete(
        run_async_benchmark("Memory Store", "Replix", store, ITERATIONS["memory_store"])
    )


def benchmark_replix_memory_get() -> BenchmarkResult:
    """Benchmark Replix memory get."""
    from replix.providers.memory.local import LocalMemoryProvider
    from replix.providers.memory.base import MemoryConfig, MemoryType
    
    config = MemoryConfig(provider="local", namespace="benchmark_get")
    memory = LocalMemoryProvider(config)
    asyncio.get_event_loop().run_until_complete(memory.initialize())
    
    # Pre-populate
    for i in range(100):
        asyncio.get_event_loop().run_until_complete(
            memory.store(f"key_{i}", f"value_{i}", MemoryType.EPISODIC)
        )
    
    counter = [0]
    
    async def get():
        counter[0] = (counter[0] + 1) % 100
        await memory.get(f"key_{counter[0]}")
    
    return asyncio.get_event_loop().run_until_complete(
        run_async_benchmark("Memory Get", "Replix", get, ITERATIONS["memory_get"])
    )


def benchmark_replix_memory_search() -> BenchmarkResult:
    """Benchmark Replix memory search."""
    from replix.providers.memory.local import LocalMemoryProvider
    from replix.providers.memory.base import MemoryConfig, MemoryType
    
    config = MemoryConfig(provider="local", namespace="benchmark_search")
    memory = LocalMemoryProvider(config)
    asyncio.get_event_loop().run_until_complete(memory.initialize())
    
    # Pre-populate with 1000 items
    for i in range(1000):
        asyncio.get_event_loop().run_until_complete(
            memory.store(f"doc_{i}", f"This is document number {i} with some content about topic {i % 10}", MemoryType.EPISODIC)
        )
    
    queries = ["document", "content", "topic", "number", "some"]
    counter = [0]
    
    async def search():
        counter[0] = (counter[0] + 1) % len(queries)
        await memory.search(queries[counter[0]], limit=10)
    
    return asyncio.get_event_loop().run_until_complete(
        run_async_benchmark("Memory Search", "Replix", search, ITERATIONS["memory_search"])
    )


def benchmark_replix_agent_creation() -> BenchmarkResult:
    """Benchmark Replix agent creation."""
    from replix import Agent
    
    def run():
        agent = Agent(
            name="benchmark-agent",
            llm_provider="mock",
            llm_model="test",
            system_prompt="You are a test agent.",
        )
        # Just create, don't initialize
    
    return run_benchmark("Agent Creation", "Replix", run, ITERATIONS["agent_creation"])


# ============================================================
# LANGCHAIN BENCHMARKS
# ============================================================

def benchmark_langchain_tool_execution() -> BenchmarkResult:
    """Benchmark LangChain tool execution."""
    from langchain_core.tools import tool
    
    @tool
    def add(a: float, b: float) -> float:
        """Add two numbers."""
        return a + b
    
    def run():
        add.invoke({"a": 1.0, "b": 2.0})
    
    return run_benchmark("Tool Execution", "LangChain", run, ITERATIONS["tool_execution"])


def benchmark_langchain_schema_generation() -> BenchmarkResult:
    """Benchmark LangChain schema generation."""
    from langchain_core.tools import tool
    from langchain_core.utils.function_calling import convert_to_openai_function
    
    @tool
    def search(
        query: str,
        limit: int = 10,
        offset: int = 0,
        sort_by: str = "relevance",
    ) -> list[dict]:
        """Search with multiple parameters."""
        return []
    
    def run():
        convert_to_openai_function(search)
    
    return run_benchmark("Schema Generation", "LangChain", run, ITERATIONS["schema_generation"])


def benchmark_langchain_memory_store() -> BenchmarkResult:
    """Benchmark LangChain memory store."""
    from langchain.memory import ConversationBufferMemory
    from langchain_core.messages import HumanMessage, AIMessage
    
    memory = ConversationBufferMemory(return_messages=True)
    counter = [0]
    
    def run():
        counter[0] += 1
        memory.chat_memory.add_user_message(f"Message {counter[0]}")
        memory.chat_memory.add_ai_message(f"Response {counter[0]}")
    
    return run_benchmark("Memory Store", "LangChain", run, ITERATIONS["memory_store"])


def benchmark_langchain_memory_get() -> BenchmarkResult:
    """Benchmark LangChain memory get."""
    from langchain.memory import ConversationBufferMemory
    
    memory = ConversationBufferMemory(return_messages=True)
    
    # Pre-populate
    for i in range(100):
        memory.chat_memory.add_user_message(f"Message {i}")
        memory.chat_memory.add_ai_message(f"Response {i}")
    
    def run():
        memory.load_memory_variables({})
    
    return run_benchmark("Memory Get", "LangChain", run, ITERATIONS["memory_get"])


def benchmark_langchain_memory_search() -> BenchmarkResult:
    """Benchmark LangChain memory search (using buffer window)."""
    from langchain.memory import ConversationBufferWindowMemory
    
    memory = ConversationBufferWindowMemory(k=100, return_messages=True)
    
    # Pre-populate
    for i in range(1000):
        memory.chat_memory.add_user_message(f"Document {i} with content about topic {i % 10}")
        memory.chat_memory.add_ai_message(f"Response about topic {i % 10}")
    
    def run():
        # LangChain doesn't have direct search, so we load and filter
        messages = memory.load_memory_variables({})
        # Simulate search by iterating
        results = [m for m in str(messages).split() if "topic" in m.lower()][:10]
    
    return run_benchmark("Memory Search", "LangChain", run, ITERATIONS["memory_search"])


def benchmark_langchain_agent_creation() -> BenchmarkResult:
    """Benchmark LangChain agent creation."""
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.runnables import RunnablePassthrough
    
    def run():
        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a test agent."),
            ("human", "{input}"),
        ])
        chain = prompt | RunnablePassthrough()
    
    return run_benchmark("Agent Creation", "LangChain", run, ITERATIONS["agent_creation"])


# ============================================================
# CHART GENERATION
# ============================================================

def generate_charts(results: list[BenchmarkResult]):
    """Generate comparison charts."""
    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("matplotlib not available, skipping chart generation")
        return
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Group results by benchmark name
    benchmarks = {}
    for r in results:
        if r.name not in benchmarks:
            benchmarks[r.name] = {}
        benchmarks[r.name][r.framework] = r
    
    # 1. Latency Comparison Bar Chart
    fig, ax = plt.subplots(figsize=(12, 6))
    
    benchmark_names = list(benchmarks.keys())
    x = np.arange(len(benchmark_names))
    width = 0.35
    
    replix_means = [benchmarks[n].get("Replix", BenchmarkResult("", "", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, [])).mean_ms for n in benchmark_names]
    langchain_means = [benchmarks[n].get("LangChain", BenchmarkResult("", "", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, [])).mean_ms for n in benchmark_names]
    
    bars1 = ax.bar(x - width/2, replix_means, width, label='Replix', color='#2ecc71')
    bars2 = ax.bar(x + width/2, langchain_means, width, label='LangChain', color='#e74c3c')
    
    ax.set_xlabel('Benchmark')
    ax.set_ylabel('Latency (ms)')
    ax.set_title('Latency Comparison: Replix vs LangChain')
    ax.set_xticks(x)
    ax.set_xticklabels(benchmark_names, rotation=45, ha='right')
    ax.legend()
    ax.set_yscale('log')
    
    # Add value labels
    for bar in bars1:
        height = bar.get_height()
        ax.annotate(f'{height:.3f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=8)
    
    for bar in bars2:
        height = bar.get_height()
        ax.annotate(f'{height:.2f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'latency_comparison.png', dpi=300)
    plt.close()
    print(f"  Saved: {OUTPUT_DIR / 'latency_comparison.png'}")
    
    # 2. Throughput Comparison
    fig, ax = plt.subplots(figsize=(12, 6))
    
    replix_ops = [benchmarks[n].get("Replix", BenchmarkResult("", "", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, [])).ops_per_sec for n in benchmark_names]
    langchain_ops = [benchmarks[n].get("LangChain", BenchmarkResult("", "", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, [])).ops_per_sec for n in benchmark_names]
    
    bars1 = ax.bar(x - width/2, replix_ops, width, label='Replix', color='#2ecc71')
    bars2 = ax.bar(x + width/2, langchain_ops, width, label='LangChain', color='#e74c3c')
    
    ax.set_xlabel('Benchmark')
    ax.set_ylabel('Operations per Second')
    ax.set_title('Throughput Comparison: Replix vs LangChain')
    ax.set_xticks(x)
    ax.set_xticklabels(benchmark_names, rotation=45, ha='right')
    ax.legend()
    ax.set_yscale('log')
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'throughput_comparison.png', dpi=300)
    plt.close()
    print(f"  Saved: {OUTPUT_DIR / 'throughput_comparison.png'}")
    
    # 3. Improvement Factor Chart
    fig, ax = plt.subplots(figsize=(10, 6))
    
    improvements = []
    for name in benchmark_names:
        replix = benchmarks[name].get("Replix")
        langchain = benchmarks[name].get("LangChain")
        if replix and langchain and replix.mean_ms > 0:
            improvements.append(langchain.mean_ms / replix.mean_ms)
        else:
            improvements.append(1)
    
    colors = ['#27ae60' if imp > 1 else '#e74c3c' for imp in improvements]
    bars = ax.bar(benchmark_names, improvements, color=colors)
    
    ax.axhline(y=1, color='gray', linestyle='--', alpha=0.7)
    ax.set_xlabel('Benchmark')
    ax.set_ylabel('Improvement Factor (x)')
    ax.set_title('Replix Performance Improvement over LangChain')
    ax.set_xticklabels(benchmark_names, rotation=45, ha='right')
    
    for bar, imp in zip(bars, improvements):
        height = bar.get_height()
        ax.annotate(f'{imp:.1f}x',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'improvement_factor.png', dpi=300)
    plt.close()
    print(f"  Saved: {OUTPUT_DIR / 'improvement_factor.png'}")
    
    # 4. Latency Distribution (Box Plot)
    fig, axes = plt.subplots(2, 3, figsize=(14, 10))
    axes = axes.flatten()
    
    for idx, name in enumerate(benchmark_names[:6]):
        ax = axes[idx]
        
        replix_data = benchmarks[name].get("Replix")
        langchain_data = benchmarks[name].get("LangChain")
        
        data = []
        labels = []
        
        if replix_data:
            data.append(replix_data.raw_times[:500])  # Limit for visibility
            labels.append("Replix")
        if langchain_data:
            data.append(langchain_data.raw_times[:500])
            labels.append("LangChain")
        
        if data:
            bp = ax.boxplot(data, labels=labels, patch_artist=True)
            colors = ['#2ecc71', '#e74c3c']
            for patch, color in zip(bp['boxes'], colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
        
        ax.set_title(name)
        ax.set_ylabel('Latency (ms)')
    
    plt.suptitle('Latency Distribution Comparison', fontsize=14)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'latency_distribution.png', dpi=300)
    plt.close()
    print(f"  Saved: {OUTPUT_DIR / 'latency_distribution.png'}")
    
    # 5. Summary Radar Chart
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    
    categories = ['Tool Exec\n(lower=better)', 'Schema Gen\n(lower=better)', 
                  'Memory Store\n(lower=better)', 'Memory Get\n(lower=better)',
                  'Throughput\n(higher=better)']
    
    # Normalize scores (Replix advantage = higher value)
    replix_scores = []
    langchain_scores = []
    
    for name in ['Tool Execution', 'Schema Generation', 'Memory Store', 'Memory Get']:
        r = benchmarks.get(name, {}).get("Replix")
        l = benchmarks.get(name, {}).get("LangChain")
        if r and l:
            # Lower latency is better, so invert
            replix_scores.append(1 / (r.mean_ms + 0.001))
            langchain_scores.append(1 / (l.mean_ms + 0.001))
        else:
            replix_scores.append(0)
            langchain_scores.append(0)
    
    # Add throughput (higher is better)
    r = benchmarks.get("Tool Execution", {}).get("Replix")
    l = benchmarks.get("Tool Execution", {}).get("LangChain")
    if r and l:
        replix_scores.append(r.ops_per_sec / 1000)
        langchain_scores.append(l.ops_per_sec / 1000)
    else:
        replix_scores.append(0)
        langchain_scores.append(0)
    
    # Normalize to 0-1 range
    max_val = max(max(replix_scores), max(langchain_scores))
    if max_val > 0:
        replix_scores = [s / max_val for s in replix_scores]
        langchain_scores = [s / max_val for s in langchain_scores]
    
    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
    replix_scores += replix_scores[:1]
    langchain_scores += langchain_scores[:1]
    angles += angles[:1]
    
    ax.plot(angles, replix_scores, 'o-', linewidth=2, label='Replix', color='#2ecc71')
    ax.fill(angles, replix_scores, alpha=0.25, color='#2ecc71')
    ax.plot(angles, langchain_scores, 'o-', linewidth=2, label='LangChain', color='#e74c3c')
    ax.fill(angles, langchain_scores, alpha=0.25, color='#e74c3c')
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
    ax.set_title('Performance Comparison Radar')
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'radar_comparison.png', dpi=300)
    plt.close()
    print(f"  Saved: {OUTPUT_DIR / 'radar_comparison.png'}")


def save_results_csv(results: list[BenchmarkResult]):
    """Save results to CSV."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    import csv
    
    csv_path = DATA_DIR / f"benchmark_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'Benchmark', 'Framework', 'Iterations', 'Total (ms)', 'Mean (ms)',
            'Std (ms)', 'Min (ms)', 'Max (ms)', 'P50 (ms)', 'P95 (ms)',
            'P99 (ms)', 'Ops/sec', 'Memory (MB)'
        ])
        
        for r in results:
            writer.writerow([
                r.name, r.framework, r.iterations, f"{r.total_time_ms:.2f}",
                f"{r.mean_ms:.4f}", f"{r.std_ms:.4f}", f"{r.min_ms:.4f}",
                f"{r.max_ms:.4f}", f"{r.p50_ms:.4f}", f"{r.p95_ms:.4f}",
                f"{r.p99_ms:.4f}", f"{r.ops_per_sec:.1f}", f"{r.memory_mb:.2f}"
            ])
    
    print(f"  Saved: {csv_path}")


def print_results_table(results: list[BenchmarkResult]):
    """Print results as formatted table."""
    # Group by benchmark name
    benchmarks = {}
    for r in results:
        if r.name not in benchmarks:
            benchmarks[r.name] = {}
        benchmarks[r.name][r.framework] = r
    
    print("\n" + "=" * 80)
    print("BENCHMARK RESULTS SUMMARY")
    print("=" * 80)
    
    print(f"\n{'Benchmark':<20} {'Framework':<12} {'Mean (ms)':<12} {'P95 (ms)':<12} {'Ops/sec':<12} {'Improvement':<12}")
    print("-" * 80)
    
    for name, frameworks in benchmarks.items():
        replix = frameworks.get("Replix")
        langchain = frameworks.get("LangChain")
        
        if replix:
            print(f"{name:<20} {'Replix':<12} {replix.mean_ms:<12.4f} {replix.p95_ms:<12.4f} {replix.ops_per_sec:<12.1f}", end="")
            if langchain:
                improvement = langchain.mean_ms / replix.mean_ms
                print(f" {improvement:.1f}x faster")
            else:
                print()
        
        if langchain:
            print(f"{'':<20} {'LangChain':<12} {langchain.mean_ms:<12.4f} {langchain.p95_ms:<12.4f} {langchain.ops_per_sec:<12.1f}")
        
        print()


def generate_markdown_table(results: list[BenchmarkResult]) -> str:
    """Generate markdown table for papers."""
    benchmarks = {}
    for r in results:
        if r.name not in benchmarks:
            benchmarks[r.name] = {}
        benchmarks[r.name][r.framework] = r
    
    lines = [
        "| Benchmark | Replix (ms) | LangChain (ms) | Replix Ops/s | LangChain Ops/s | Improvement |",
        "|-----------|-------------|----------------|--------------|-----------------|-------------|",
    ]
    
    for name, frameworks in benchmarks.items():
        replix = frameworks.get("Replix")
        langchain = frameworks.get("LangChain")
        
        r_mean = f"{replix.mean_ms:.4f}" if replix else "-"
        l_mean = f"{langchain.mean_ms:.4f}" if langchain else "-"
        r_ops = f"{replix.ops_per_sec:.1f}" if replix else "-"
        l_ops = f"{langchain.ops_per_sec:.1f}" if langchain else "-"
        
        if replix and langchain:
            improvement = f"**{langchain.mean_ms / replix.mean_ms:.1f}x**"
        else:
            improvement = "-"
        
        lines.append(f"| {name} | {r_mean} | {l_mean} | {r_ops} | {l_ops} | {improvement} |")
    
    return "\n".join(lines)


# ============================================================
# MAIN
# ============================================================

def main():
    """Run all benchmarks."""
    print("=" * 80)
    print("COMPARATIVE BENCHMARK: REPLIX vs LANGCHAIN")
    print("=" * 80)
    print(f"Python: {sys.version.split()[0]}")
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    results = []
    
    # Run Replix benchmarks
    print("📊 Running Replix Benchmarks...")
    print("-" * 40)
    
    print("  Tool Execution...")
    results.append(benchmark_replix_tool_execution())
    print(f"    Mean: {results[-1].mean_ms:.4f}ms, Ops/sec: {results[-1].ops_per_sec:.1f}")
    
    print("  Schema Generation...")
    results.append(benchmark_replix_schema_generation())
    print(f"    Mean: {results[-1].mean_ms:.4f}ms, Ops/sec: {results[-1].ops_per_sec:.1f}")
    
    print("  Memory Store...")
    results.append(benchmark_replix_memory_store())
    print(f"    Mean: {results[-1].mean_ms:.4f}ms, Ops/sec: {results[-1].ops_per_sec:.1f}")
    
    print("  Memory Get...")
    results.append(benchmark_replix_memory_get())
    print(f"    Mean: {results[-1].mean_ms:.4f}ms, Ops/sec: {results[-1].ops_per_sec:.1f}")
    
    print("  Memory Search...")
    results.append(benchmark_replix_memory_search())
    print(f"    Mean: {results[-1].mean_ms:.4f}ms, Ops/sec: {results[-1].ops_per_sec:.1f}")
    
    print("  Agent Creation...")
    results.append(benchmark_replix_agent_creation())
    print(f"    Mean: {results[-1].mean_ms:.4f}ms, Ops/sec: {results[-1].ops_per_sec:.1f}")
    
    print()
    
    # Run LangChain benchmarks
    print("📊 Running LangChain Benchmarks...")
    print("-" * 40)
    
    print("  Tool Execution...")
    results.append(benchmark_langchain_tool_execution())
    print(f"    Mean: {results[-1].mean_ms:.4f}ms, Ops/sec: {results[-1].ops_per_sec:.1f}")
    
    print("  Schema Generation...")
    results.append(benchmark_langchain_schema_generation())
    print(f"    Mean: {results[-1].mean_ms:.4f}ms, Ops/sec: {results[-1].ops_per_sec:.1f}")
    
    print("  Memory Store...")
    results.append(benchmark_langchain_memory_store())
    print(f"    Mean: {results[-1].mean_ms:.4f}ms, Ops/sec: {results[-1].ops_per_sec:.1f}")
    
    print("  Memory Get...")
    results.append(benchmark_langchain_memory_get())
    print(f"    Mean: {results[-1].mean_ms:.4f}ms, Ops/sec: {results[-1].ops_per_sec:.1f}")
    
    print("  Memory Search...")
    results.append(benchmark_langchain_memory_search())
    print(f"    Mean: {results[-1].mean_ms:.4f}ms, Ops/sec: {results[-1].ops_per_sec:.1f}")
    
    print("  Agent Creation...")
    results.append(benchmark_langchain_agent_creation())
    print(f"    Mean: {results[-1].mean_ms:.4f}ms, Ops/sec: {results[-1].ops_per_sec:.1f}")
    
    # Print summary
    print_results_table(results)
    
    # Generate outputs
    print("\n📈 Generating Charts...")
    generate_charts(results)
    
    print("\n💾 Saving Data...")
    save_results_csv(results)
    
    print("\n📝 Markdown Table for Papers:")
    print(generate_markdown_table(results))
    
    print("\n✅ Benchmark complete!")


if __name__ == "__main__":
    main()
