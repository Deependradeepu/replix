#!/usr/bin/env python3
"""
Complete Framework Benchmark: Replix vs LangChain vs LlamaIndex
================================================================

This script runs comprehensive benchmarks on all 3 frameworks and generates
publication-quality PNG charts for research papers and thesis.

Output:
- experiments/charts/*.png - Publication-ready charts
- experiments/data/*.csv - Raw benchmark data
- experiments/data/*.json - Full statistics
"""

import asyncio
import gc
import json
import os
import statistics
import sys
import time
import tracemalloc
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, List, Dict

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# ============================================================
# CONFIGURATION
# ============================================================

ITERATIONS = {
    "tool_execution": 1000,
    "schema_generation": 1000,
    "memory_store": 1000,
    "memory_get": 1000,
    "memory_search": 100,
    "agent_creation": 100,
}

WARMUP = 50
CHARTS_DIR = Path(__file__).parent / "charts"
DATA_DIR = Path(__file__).parent / "data"

# Colors for frameworks
COLORS = {
    "Replix": "#2ecc71",      # Green
    "LangChain": "#e74c3c",   # Red
    "LlamaIndex": "#3498db",  # Blue
}

# ============================================================
# DATA STRUCTURES
# ============================================================

@dataclass
class BenchmarkResult:
    name: str
    framework: str
    iterations: int
    total_time_ms: float
    mean_ms: float
    std_ms: float
    min_ms: float
    max_ms: float
    median_ms: float
    p95_ms: float
    p99_ms: float
    ops_per_sec: float
    memory_mb: float
    raw_times: List[float]

    def to_dict(self) -> dict:
        d = asdict(self)
        d['raw_times'] = d['raw_times'][:100]  # Truncate for JSON
        return d


# ============================================================
# BENCHMARK UTILITIES
# ============================================================

def calc_stats(times: List[float]) -> dict:
    if not times:
        return {}
    sorted_t = sorted(times)
    n = len(sorted_t)
    return {
        "mean": statistics.mean(times),
        "std": statistics.stdev(times) if n > 1 else 0,
        "min": min(times),
        "max": max(times),
        "median": sorted_t[n // 2],
        "p95": sorted_t[int(n * 0.95)],
        "p99": sorted_t[int(n * 0.99)],
    }


def run_sync_benchmark(name: str, framework: str, func: Callable, iterations: int) -> BenchmarkResult:
    # Warmup
    for _ in range(min(WARMUP, iterations // 10)):
        try:
            func()
        except:
            pass
    
    gc.collect()
    tracemalloc.start()
    mem_before = tracemalloc.get_traced_memory()[0]
    
    times_ms = []
    start_total = time.perf_counter()
    
    for _ in range(iterations):
        start = time.perf_counter()
        func()
        times_ms.append((time.perf_counter() - start) * 1000)
    
    total_time = (time.perf_counter() - start_total) * 1000
    
    mem_after = tracemalloc.get_traced_memory()[0]
    tracemalloc.stop()
    memory_mb = max(0.01, (mem_after - mem_before) / (1024 * 1024))
    
    stats = calc_stats(times_ms)
    
    return BenchmarkResult(
        name=name,
        framework=framework,
        iterations=iterations,
        total_time_ms=total_time,
        mean_ms=stats["mean"],
        std_ms=stats["std"],
        min_ms=stats["min"],
        max_ms=stats["max"],
        median_ms=stats["median"],
        p95_ms=stats["p95"],
        p99_ms=stats["p99"],
        ops_per_sec=iterations / (total_time / 1000),
        memory_mb=memory_mb,
        raw_times=times_ms,
    )


async def run_async_benchmark(name: str, framework: str, func: Callable, iterations: int) -> BenchmarkResult:
    for _ in range(min(WARMUP, iterations // 10)):
        try:
            await func()
        except:
            pass
    
    gc.collect()
    tracemalloc.start()
    mem_before = tracemalloc.get_traced_memory()[0]
    
    times_ms = []
    start_total = time.perf_counter()
    
    for _ in range(iterations):
        start = time.perf_counter()
        await func()
        times_ms.append((time.perf_counter() - start) * 1000)
    
    total_time = (time.perf_counter() - start_total) * 1000
    
    mem_after = tracemalloc.get_traced_memory()[0]
    tracemalloc.stop()
    memory_mb = max(0.01, (mem_after - mem_before) / (1024 * 1024))
    
    stats = calc_stats(times_ms)
    
    return BenchmarkResult(
        name=name,
        framework=framework,
        iterations=iterations,
        total_time_ms=total_time,
        mean_ms=stats["mean"],
        std_ms=stats["std"],
        min_ms=stats["min"],
        max_ms=stats["max"],
        median_ms=stats["median"],
        p95_ms=stats["p95"],
        p99_ms=stats["p99"],
        ops_per_sec=iterations / (total_time / 1000),
        memory_mb=memory_mb,
        raw_times=times_ms,
    )


# ============================================================
# REPLIX BENCHMARKS
# ============================================================

def replix_tool_execution() -> BenchmarkResult:
    from replix.tools.registry import ToolRegistry
    from replix.tools.executor import ToolExecutor
    from replix.tools.contract import tool as tool_decorator
    
    registry = ToolRegistry()
    executor = ToolExecutor(registry)
    
    @tool_decorator(name="add", description="Add two numbers")
    async def add(a: float, b: float) -> float:
        return a + b
    
    registry.register(add)
    loop = asyncio.get_event_loop()
    
    def run():
        loop.run_until_complete(executor.execute("add", {"a": 1.0, "b": 2.0}))
    
    return run_sync_benchmark("Tool Execution", "Replix", run, ITERATIONS["tool_execution"])


def replix_schema_generation() -> BenchmarkResult:
    from replix.tools.contract import tool as tool_decorator
    
    @tool_decorator(name="search", description="Search")
    async def search(query: str, limit: int = 10, offset: int = 0) -> list:
        return []
    
    tool_instance = search
    
    def run():
        tool_instance.to_schema("openai")
    
    return run_sync_benchmark("Schema Generation", "Replix", run, ITERATIONS["schema_generation"])


def replix_memory_store() -> BenchmarkResult:
    from replix.providers.memory.local import LocalMemoryProvider
    from replix.providers.memory.base import MemoryConfig, MemoryType
    
    config = MemoryConfig(provider="local", namespace="bench_store")
    memory = LocalMemoryProvider(config)
    asyncio.get_event_loop().run_until_complete(memory.initialize())
    
    counter = [0]
    
    async def store():
        counter[0] += 1
        await memory.store(f"key_{counter[0]}", f"value_{counter[0]}", MemoryType.EPISODIC)
    
    return asyncio.get_event_loop().run_until_complete(
        run_async_benchmark("Memory Store", "Replix", store, ITERATIONS["memory_store"])
    )


def replix_memory_get() -> BenchmarkResult:
    from replix.providers.memory.local import LocalMemoryProvider
    from replix.providers.memory.base import MemoryConfig, MemoryType
    
    config = MemoryConfig(provider="local", namespace="bench_get")
    memory = LocalMemoryProvider(config)
    loop = asyncio.get_event_loop()
    loop.run_until_complete(memory.initialize())
    
    for i in range(100):
        loop.run_until_complete(memory.store(f"key_{i}", f"value_{i}", MemoryType.EPISODIC))
    
    counter = [0]
    
    async def get():
        counter[0] = (counter[0] + 1) % 100
        await memory.get(f"key_{counter[0]}")
    
    return loop.run_until_complete(
        run_async_benchmark("Memory Get", "Replix", get, ITERATIONS["memory_get"])
    )


def replix_memory_search() -> BenchmarkResult:
    from replix.providers.memory.local import LocalMemoryProvider
    from replix.providers.memory.base import MemoryConfig, MemoryType
    
    config = MemoryConfig(provider="local", namespace="bench_search")
    memory = LocalMemoryProvider(config)
    loop = asyncio.get_event_loop()
    loop.run_until_complete(memory.initialize())
    
    for i in range(500):
        loop.run_until_complete(
            memory.store(f"doc_{i}", f"Document {i} about topic {i % 10}", MemoryType.EPISODIC)
        )
    
    queries = ["document", "topic", "about"]
    counter = [0]
    
    async def search():
        counter[0] = (counter[0] + 1) % len(queries)
        await memory.search(queries[counter[0]], limit=10)
    
    return loop.run_until_complete(
        run_async_benchmark("Memory Search", "Replix", search, ITERATIONS["memory_search"])
    )


def replix_agent_creation() -> BenchmarkResult:
    from replix import Agent
    
    def run():
        Agent(name="bench", llm_provider="mock", llm_model="test", system_prompt="Test")
    
    return run_sync_benchmark("Agent Creation", "Replix", run, ITERATIONS["agent_creation"])


# ============================================================
# LANGCHAIN BENCHMARKS
# ============================================================

def langchain_tool_execution() -> BenchmarkResult:
    from langchain_core.tools import tool
    
    @tool
    def add(a: float, b: float) -> float:
        """Add two numbers."""
        return a + b
    
    def run():
        add.invoke({"a": 1.0, "b": 2.0})
    
    return run_sync_benchmark("Tool Execution", "LangChain", run, ITERATIONS["tool_execution"])


def langchain_schema_generation() -> BenchmarkResult:
    from langchain_core.tools import tool
    from langchain_core.utils.function_calling import convert_to_openai_function
    
    @tool
    def search(query: str, limit: int = 10, offset: int = 0) -> list:
        """Search."""
        return []
    
    def run():
        convert_to_openai_function(search)
    
    return run_sync_benchmark("Schema Generation", "LangChain", run, ITERATIONS["schema_generation"])


def langchain_memory_store() -> BenchmarkResult:
    import warnings
    warnings.filterwarnings("ignore")
    from langchain.memory import ConversationBufferMemory
    
    memory = ConversationBufferMemory(return_messages=True)
    counter = [0]
    
    def run():
        counter[0] += 1
        memory.chat_memory.add_user_message(f"Msg {counter[0]}")
        memory.chat_memory.add_ai_message(f"Resp {counter[0]}")
    
    return run_sync_benchmark("Memory Store", "LangChain", run, ITERATIONS["memory_store"])


def langchain_memory_get() -> BenchmarkResult:
    import warnings
    warnings.filterwarnings("ignore")
    from langchain.memory import ConversationBufferMemory
    
    memory = ConversationBufferMemory(return_messages=True)
    for i in range(100):
        memory.chat_memory.add_user_message(f"Msg {i}")
        memory.chat_memory.add_ai_message(f"Resp {i}")
    
    def run():
        memory.load_memory_variables({})
    
    return run_sync_benchmark("Memory Get", "LangChain", run, ITERATIONS["memory_get"])


def langchain_memory_search() -> BenchmarkResult:
    import warnings
    warnings.filterwarnings("ignore")
    from langchain.memory import ConversationBufferWindowMemory
    
    memory = ConversationBufferWindowMemory(k=100, return_messages=True)
    for i in range(500):
        memory.chat_memory.add_user_message(f"Document {i} about topic {i % 10}")
        memory.chat_memory.add_ai_message(f"Response about topic {i % 10}")
    
    def run():
        messages = memory.load_memory_variables({})
        [m for m in str(messages).split() if "topic" in m.lower()][:10]
    
    return run_sync_benchmark("Memory Search", "LangChain", run, ITERATIONS["memory_search"])


def langchain_agent_creation() -> BenchmarkResult:
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.runnables import RunnablePassthrough
    
    def run():
        prompt = ChatPromptTemplate.from_messages([("system", "Test"), ("human", "{input}")])
        chain = prompt | RunnablePassthrough()
    
    return run_sync_benchmark("Agent Creation", "LangChain", run, ITERATIONS["agent_creation"])


# ============================================================
# LLAMAINDEX BENCHMARKS
# ============================================================

def llamaindex_tool_execution() -> BenchmarkResult:
    from llama_index.core.tools import FunctionTool
    
    def add(a: float, b: float) -> float:
        """Add two numbers."""
        return a + b
    
    tool = FunctionTool.from_defaults(fn=add)
    
    def run():
        tool.call(a=1.0, b=2.0)
    
    return run_sync_benchmark("Tool Execution", "LlamaIndex", run, ITERATIONS["tool_execution"])


def llamaindex_schema_generation() -> BenchmarkResult:
    from llama_index.core.tools import FunctionTool
    
    def search(query: str, limit: int = 10, offset: int = 0) -> list:
        """Search."""
        return []
    
    tool = FunctionTool.from_defaults(fn=search)
    
    def run():
        tool.metadata.to_openai_tool()
    
    return run_sync_benchmark("Schema Generation", "LlamaIndex", run, ITERATIONS["schema_generation"])


def llamaindex_memory_store() -> BenchmarkResult:
    from llama_index.core.memory import ChatMemoryBuffer
    from llama_index.core.llms import ChatMessage, MessageRole
    
    memory = ChatMemoryBuffer.from_defaults(token_limit=8000)
    counter = [0]
    
    def run():
        counter[0] += 1
        memory.put(ChatMessage(role=MessageRole.USER, content=f"Msg {counter[0]}"))
        memory.put(ChatMessage(role=MessageRole.ASSISTANT, content=f"Resp {counter[0]}"))
    
    return run_sync_benchmark("Memory Store", "LlamaIndex", run, ITERATIONS["memory_store"])


def llamaindex_memory_get() -> BenchmarkResult:
    from llama_index.core.memory import ChatMemoryBuffer
    from llama_index.core.llms import ChatMessage, MessageRole
    
    memory = ChatMemoryBuffer.from_defaults(token_limit=8000)
    for i in range(100):
        memory.put(ChatMessage(role=MessageRole.USER, content=f"Msg {i}"))
        memory.put(ChatMessage(role=MessageRole.ASSISTANT, content=f"Resp {i}"))
    
    def run():
        memory.get()
    
    return run_sync_benchmark("Memory Get", "LlamaIndex", run, ITERATIONS["memory_get"])


def llamaindex_memory_search() -> BenchmarkResult:
    from llama_index.core.memory import ChatMemoryBuffer
    from llama_index.core.llms import ChatMessage, MessageRole
    
    memory = ChatMemoryBuffer.from_defaults(token_limit=16000)
    for i in range(500):
        memory.put(ChatMessage(role=MessageRole.USER, content=f"Doc {i} about topic {i % 10}"))
        memory.put(ChatMessage(role=MessageRole.ASSISTANT, content=f"Resp about topic {i % 10}"))
    
    def run():
        msgs = memory.get()
        [m for m in msgs if "topic" in m.content.lower()][:10]
    
    return run_sync_benchmark("Memory Search", "LlamaIndex", run, ITERATIONS["memory_search"])


def llamaindex_agent_creation() -> BenchmarkResult:
    from llama_index.core.agent import ReActAgent
    from llama_index.core.tools import FunctionTool
    
    def dummy(x: str) -> str:
        """Dummy."""
        return x
    
    tool = FunctionTool.from_defaults(fn=dummy)
    
    def run():
        # Just create tools and prompt, not full agent (requires LLM)
        from llama_index.core.prompts import PromptTemplate
        PromptTemplate("You are a test agent. {query}")
    
    return run_sync_benchmark("Agent Creation", "LlamaIndex", run, ITERATIONS["agent_creation"])


# ============================================================
# CHART GENERATION
# ============================================================

def generate_charts(results: List[BenchmarkResult]):
    """Generate publication-quality PNG charts."""
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Try matplotlib, if fails use ASCII fallback
    try:
        # Force Agg backend to avoid display issues
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import numpy as np
        
        plt.style.use('seaborn-v0_8-whitegrid')
    except Exception as e:
        print(f"  Warning: matplotlib failed ({e}), using pillow fallback")
        generate_pillow_charts(results)
        return
    
    # Group results
    benchmarks = {}
    for r in results:
        if r.name not in benchmarks:
            benchmarks[r.name] = {}
        benchmarks[r.name][r.framework] = r
    
    benchmark_names = list(benchmarks.keys())
    frameworks = ["Replix", "LangChain", "LlamaIndex"]
    
    # ========== CHART 1: Latency Comparison Bar Chart ==========
    fig, ax = plt.subplots(figsize=(14, 8))
    
    x = np.arange(len(benchmark_names))
    width = 0.25
    
    for i, fw in enumerate(frameworks):
        means = [benchmarks[n].get(fw, BenchmarkResult("", "", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, [])).mean_ms 
                 for n in benchmark_names]
        offset = (i - 1) * width
        bars = ax.bar(x + offset, means, width, label=fw, color=COLORS[fw], alpha=0.85)
        
        for bar, val in zip(bars, means):
            if val > 0:
                ax.annotate(f'{val:.3f}' if val < 1 else f'{val:.2f}',
                           xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                           xytext=(0, 3), textcoords="offset points",
                           ha='center', va='bottom', fontsize=8, rotation=45)
    
    ax.set_xlabel('Benchmark', fontsize=12, fontweight='bold')
    ax.set_ylabel('Latency (ms) - Log Scale', fontsize=12, fontweight='bold')
    ax.set_title('Framework Latency Comparison: Replix vs LangChain vs LlamaIndex', 
                 fontsize=14, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(benchmark_names, rotation=30, ha='right', fontsize=10)
    ax.legend(loc='upper right', fontsize=10)
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / 'latency_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"    ✓ latency_comparison.png")
    
    # ========== CHART 2: Throughput Comparison ==========
    fig, ax = plt.subplots(figsize=(14, 8))
    
    for i, fw in enumerate(frameworks):
        ops = [benchmarks[n].get(fw, BenchmarkResult("", "", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, [])).ops_per_sec 
               for n in benchmark_names]
        offset = (i - 1) * width
        ax.bar(x + offset, ops, width, label=fw, color=COLORS[fw], alpha=0.85)
    
    ax.set_xlabel('Benchmark', fontsize=12, fontweight='bold')
    ax.set_ylabel('Operations per Second - Log Scale', fontsize=12, fontweight='bold')
    ax.set_title('Framework Throughput Comparison', fontsize=14, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(benchmark_names, rotation=30, ha='right', fontsize=10)
    ax.legend(loc='upper right', fontsize=10)
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / 'throughput_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"    ✓ throughput_comparison.png")
    
    # ========== CHART 3: Improvement Factor ==========
    fig, ax = plt.subplots(figsize=(12, 7))
    
    improvements_lc = []
    improvements_li = []
    
    for name in benchmark_names:
        replix = benchmarks[name].get("Replix")
        langchain = benchmarks[name].get("LangChain")
        llamaindex = benchmarks[name].get("LlamaIndex")
        
        if replix and replix.mean_ms > 0:
            improvements_lc.append(langchain.mean_ms / replix.mean_ms if langchain else 1)
            improvements_li.append(llamaindex.mean_ms / replix.mean_ms if llamaindex else 1)
        else:
            improvements_lc.append(1)
            improvements_li.append(1)
    
    x = np.arange(len(benchmark_names))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, improvements_lc, width, label='vs LangChain', color='#e74c3c', alpha=0.85)
    bars2 = ax.bar(x + width/2, improvements_li, width, label='vs LlamaIndex', color='#3498db', alpha=0.85)
    
    ax.axhline(y=1, color='gray', linestyle='--', alpha=0.7, linewidth=2)
    ax.set_xlabel('Benchmark', fontsize=12, fontweight='bold')
    ax.set_ylabel('Improvement Factor (X times faster)', fontsize=12, fontweight='bold')
    ax.set_title('Replix Performance Improvement over Competitors', fontsize=14, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(benchmark_names, rotation=30, ha='right', fontsize=10)
    ax.legend(loc='upper right', fontsize=10)
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)
    
    for bar in bars1:
        height = bar.get_height()
        if height > 1:
            ax.annotate(f'{height:.1f}x', xy=(bar.get_x() + bar.get_width()/2, height),
                       xytext=(0, 3), textcoords="offset points", ha='center', fontweight='bold', fontsize=9)
    
    for bar in bars2:
        height = bar.get_height()
        if height > 1:
            ax.annotate(f'{height:.1f}x', xy=(bar.get_x() + bar.get_width()/2, height),
                       xytext=(0, 3), textcoords="offset points", ha='center', fontweight='bold', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / 'improvement_factor.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"    ✓ improvement_factor.png")
    
    # ========== CHART 4: Box Plot Distribution ==========
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()
    
    for idx, name in enumerate(benchmark_names[:6]):
        ax = axes[idx]
        data = []
        labels = []
        colors_box = []
        
        for fw in frameworks:
            r = benchmarks[name].get(fw)
            if r and r.raw_times:
                data.append(r.raw_times[:200])
                labels.append(fw)
                colors_box.append(COLORS[fw])
        
        if data:
            bp = ax.boxplot(data, labels=labels, patch_artist=True)
            for patch, color in zip(bp['boxes'], colors_box):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
        
        ax.set_title(name, fontsize=11, fontweight='bold')
        ax.set_ylabel('Latency (ms)', fontsize=9)
        ax.grid(True, alpha=0.3)
    
    plt.suptitle('Latency Distribution by Benchmark', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / 'latency_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"    ✓ latency_distribution.png")
    
    # ========== CHART 5: Radar Chart ==========
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
    
    categories = ['Tool\nExecution', 'Schema\nGeneration', 'Memory\nStore', 
                  'Memory\nGet', 'Memory\nSearch', 'Agent\nCreation']
    
    # Normalize scores - higher is better (inverted latency)
    scores = {fw: [] for fw in frameworks}
    
    for name in benchmark_names:
        all_means = [benchmarks[name].get(fw, BenchmarkResult("", "", 0, 0, float('inf'), 0, 0, 0, 0, 0, 0, 0, 0, [])).mean_ms 
                     for fw in frameworks]
        max_mean = max(m for m in all_means if m > 0) if any(m > 0 for m in all_means) else 1
        
        for fw in frameworks:
            r = benchmarks[name].get(fw)
            if r and r.mean_ms > 0:
                # Inverted score (lower latency = higher score)
                scores[fw].append(max_mean / r.mean_ms)
            else:
                scores[fw].append(0)
    
    # Normalize to 0-1
    max_score = max(max(s) for s in scores.values()) if scores else 1
    for fw in scores:
        scores[fw] = [s / max_score for s in scores[fw]]
    
    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
    
    for fw in frameworks:
        values = scores[fw] + scores[fw][:1]
        angles_plot = angles + angles[:1]
        ax.plot(angles_plot, values, 'o-', linewidth=2, label=fw, color=COLORS[fw])
        ax.fill(angles_plot, values, alpha=0.25, color=COLORS[fw])
    
    ax.set_xticks(angles)
    ax.set_xticklabels(categories, fontsize=10)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0), fontsize=10)
    ax.set_title('Performance Radar (Higher = Better)', fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / 'radar_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"    ✓ radar_comparison.png")
    
    # ========== CHART 6: Summary Table as Image ==========
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.axis('off')
    
    headers = ['Benchmark', 'Replix', 'LangChain', 'LlamaIndex', 'Best Improvement']
    rows = []
    
    for name in benchmark_names:
        replix = benchmarks[name].get("Replix")
        langchain = benchmarks[name].get("LangChain")
        llamaindex = benchmarks[name].get("LlamaIndex")
        
        r_val = f"{replix.mean_ms:.4f}ms" if replix else "-"
        l_val = f"{langchain.mean_ms:.4f}ms" if langchain else "-"
        li_val = f"{llamaindex.mean_ms:.4f}ms" if llamaindex else "-"
        
        improvements = []
        if replix and replix.mean_ms > 0:
            if langchain:
                improvements.append(langchain.mean_ms / replix.mean_ms)
            if llamaindex:
                improvements.append(llamaindex.mean_ms / replix.mean_ms)
        
        best_imp = f"{max(improvements):.1f}x" if improvements else "-"
        rows.append([name, r_val, l_val, li_val, best_imp])
    
    table = ax.table(cellText=rows, colLabels=headers, loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 2)
    
    # Style header
    for i in range(len(headers)):
        table[(0, i)].set_facecolor('#2c3e50')
        table[(0, i)].set_text_props(color='white', fontweight='bold')
    
    # Highlight Replix column
    for i in range(1, len(rows) + 1):
        table[(i, 1)].set_facecolor('#d5f4e6')
    
    ax.set_title('Benchmark Results Summary', fontsize=16, fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / 'summary_table.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"    ✓ summary_table.png")


def generate_pillow_charts(results: List[BenchmarkResult]):
    """Fallback chart generation using Pillow if matplotlib fails."""
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        print("  Pillow not available, skipping chart generation")
        return
    
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Group results
    benchmarks = {}
    for r in results:
        if r.name not in benchmarks:
            benchmarks[r.name] = {}
        benchmarks[r.name][r.framework] = r
    
    # Create a simple summary image
    img = Image.new('RGB', (1200, 800), color='white')
    draw = ImageDraw.Draw(img)
    
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 24)
        font_small = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 16)
    except:
        font = ImageFont.load_default()
        font_small = font
    
    y = 30
    draw.text((400, y), "Benchmark Results Summary", fill='black', font=font)
    y += 50
    
    draw.text((50, y), "Benchmark", fill='black', font=font_small)
    draw.text((250, y), "Replix", fill='#2ecc71', font=font_small)
    draw.text((400, y), "LangChain", fill='#e74c3c', font=font_small)
    draw.text((550, y), "LlamaIndex", fill='#3498db', font=font_small)
    draw.text((700, y), "Improvement", fill='black', font=font_small)
    y += 30
    draw.line([(50, y), (850, y)], fill='gray', width=2)
    y += 20
    
    for name in benchmarks:
        replix = benchmarks[name].get("Replix")
        langchain = benchmarks[name].get("LangChain")
        llamaindex = benchmarks[name].get("LlamaIndex")
        
        draw.text((50, y), name[:20], fill='black', font=font_small)
        
        if replix:
            draw.text((250, y), f"{replix.mean_ms:.4f}ms", fill='#2ecc71', font=font_small)
        if langchain:
            draw.text((400, y), f"{langchain.mean_ms:.4f}ms", fill='#e74c3c', font=font_small)
        if llamaindex:
            draw.text((550, y), f"{llamaindex.mean_ms:.4f}ms", fill='#3498db', font=font_small)
        
        if replix and replix.mean_ms > 0:
            improvements = []
            if langchain:
                improvements.append(langchain.mean_ms / replix.mean_ms)
            if llamaindex:
                improvements.append(llamaindex.mean_ms / replix.mean_ms)
            if improvements:
                draw.text((700, y), f"{max(improvements):.1f}x faster", fill='#27ae60', font=font_small)
        
        y += 35
    
    img.save(CHARTS_DIR / 'summary_pillow.png')
    print(f"    ✓ summary_pillow.png (Pillow fallback)")


def save_data(results: List[BenchmarkResult]):
    """Save benchmark data to CSV and JSON."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # Save CSV
    csv_path = DATA_DIR / f"full_benchmark_{timestamp}.csv"
    with open(csv_path, 'w') as f:
        f.write("Benchmark,Framework,Iterations,Mean_ms,Std_ms,Min_ms,Max_ms,Median_ms,P95_ms,P99_ms,Ops_per_sec,Memory_MB\n")
        for r in results:
            f.write(f"{r.name},{r.framework},{r.iterations},{r.mean_ms:.6f},{r.std_ms:.6f},"
                   f"{r.min_ms:.6f},{r.max_ms:.6f},{r.median_ms:.6f},{r.p95_ms:.6f},{r.p99_ms:.6f},"
                   f"{r.ops_per_sec:.1f},{r.memory_mb:.2f}\n")
    print(f"    ✓ {csv_path.name}")
    
    # Save JSON
    json_path = DATA_DIR / f"full_benchmark_{timestamp}.json"
    with open(json_path, 'w') as f:
        json.dump({
            "timestamp": timestamp,
            "python_version": sys.version,
            "results": [r.to_dict() for r in results]
        }, f, indent=2)
    print(f"    ✓ {json_path.name}")
    
    return csv_path, json_path


def print_summary(results: List[BenchmarkResult]):
    """Print formatted summary."""
    benchmarks = {}
    for r in results:
        if r.name not in benchmarks:
            benchmarks[r.name] = {}
        benchmarks[r.name][r.framework] = r
    
    print("\n" + "=" * 100)
    print("BENCHMARK RESULTS SUMMARY")
    print("=" * 100)
    print(f"\n{'Benchmark':<20} {'Replix':<15} {'LangChain':<15} {'LlamaIndex':<15} {'Best Improvement':<20}")
    print("-" * 100)
    
    for name in benchmarks:
        replix = benchmarks[name].get("Replix")
        langchain = benchmarks[name].get("LangChain")
        llamaindex = benchmarks[name].get("LlamaIndex")
        
        r_val = f"{replix.mean_ms:.4f}ms" if replix else "-"
        l_val = f"{langchain.mean_ms:.4f}ms" if langchain else "-"
        li_val = f"{llamaindex.mean_ms:.4f}ms" if llamaindex else "-"
        
        improvements = []
        if replix and replix.mean_ms > 0:
            if langchain and langchain.mean_ms > 0:
                improvements.append(("LangChain", langchain.mean_ms / replix.mean_ms))
            if llamaindex and llamaindex.mean_ms > 0:
                improvements.append(("LlamaIndex", llamaindex.mean_ms / replix.mean_ms))
        
        if improvements:
            best = max(improvements, key=lambda x: x[1])
            imp_str = f"{best[1]:.1f}x vs {best[0]}"
        else:
            imp_str = "-"
        
        print(f"{name:<20} {r_val:<15} {l_val:<15} {li_val:<15} {imp_str:<20}")
    
    print("=" * 100)


def get_markdown_table(results: List[BenchmarkResult]) -> str:
    """Generate markdown table for papers."""
    benchmarks = {}
    for r in results:
        if r.name not in benchmarks:
            benchmarks[r.name] = {}
        benchmarks[r.name][r.framework] = r
    
    lines = [
        "| Benchmark | Replix | LangChain | LlamaIndex | Best Improvement |",
        "|-----------|--------|-----------|------------|------------------|",
    ]
    
    for name in benchmarks:
        replix = benchmarks[name].get("Replix")
        langchain = benchmarks[name].get("LangChain")
        llamaindex = benchmarks[name].get("LlamaIndex")
        
        r_val = f"{replix.mean_ms:.4f}ms" if replix else "-"
        l_val = f"{langchain.mean_ms:.4f}ms" if langchain else "-"
        li_val = f"{llamaindex.mean_ms:.4f}ms" if llamaindex else "-"
        
        improvements = []
        if replix and replix.mean_ms > 0:
            if langchain:
                improvements.append(langchain.mean_ms / replix.mean_ms)
            if llamaindex:
                improvements.append(llamaindex.mean_ms / replix.mean_ms)
        
        imp_str = f"**{max(improvements):.1f}x**" if improvements else "-"
        lines.append(f"| {name} | {r_val} | {l_val} | {li_val} | {imp_str} |")
    
    return "\n".join(lines)


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 100)
    print("COMPLETE FRAMEWORK BENCHMARK: REPLIX vs LANGCHAIN vs LLAMAINDEX")
    print("=" * 100)
    print(f"Python: {sys.version.split()[0]}")
    print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Iterations: {ITERATIONS}")
    print()
    
    results = []
    
    # ========== REPLIX ==========
    print("📊 REPLIX Benchmarks")
    print("-" * 50)
    
    print("  Tool Execution...", end=" ", flush=True)
    results.append(replix_tool_execution())
    print(f"✓ {results[-1].mean_ms:.4f}ms ({results[-1].ops_per_sec:.0f} ops/s)")
    
    print("  Schema Generation...", end=" ", flush=True)
    results.append(replix_schema_generation())
    print(f"✓ {results[-1].mean_ms:.4f}ms ({results[-1].ops_per_sec:.0f} ops/s)")
    
    print("  Memory Store...", end=" ", flush=True)
    results.append(replix_memory_store())
    print(f"✓ {results[-1].mean_ms:.4f}ms ({results[-1].ops_per_sec:.0f} ops/s)")
    
    print("  Memory Get...", end=" ", flush=True)
    results.append(replix_memory_get())
    print(f"✓ {results[-1].mean_ms:.4f}ms ({results[-1].ops_per_sec:.0f} ops/s)")
    
    print("  Memory Search...", end=" ", flush=True)
    results.append(replix_memory_search())
    print(f"✓ {results[-1].mean_ms:.4f}ms ({results[-1].ops_per_sec:.0f} ops/s)")
    
    print("  Agent Creation...", end=" ", flush=True)
    results.append(replix_agent_creation())
    print(f"✓ {results[-1].mean_ms:.4f}ms ({results[-1].ops_per_sec:.0f} ops/s)")
    
    print()
    
    # ========== LANGCHAIN ==========
    print("📊 LANGCHAIN Benchmarks")
    print("-" * 50)
    
    print("  Tool Execution...", end=" ", flush=True)
    results.append(langchain_tool_execution())
    print(f"✓ {results[-1].mean_ms:.4f}ms ({results[-1].ops_per_sec:.0f} ops/s)")
    
    print("  Schema Generation...", end=" ", flush=True)
    results.append(langchain_schema_generation())
    print(f"✓ {results[-1].mean_ms:.4f}ms ({results[-1].ops_per_sec:.0f} ops/s)")
    
    print("  Memory Store...", end=" ", flush=True)
    results.append(langchain_memory_store())
    print(f"✓ {results[-1].mean_ms:.4f}ms ({results[-1].ops_per_sec:.0f} ops/s)")
    
    print("  Memory Get...", end=" ", flush=True)
    results.append(langchain_memory_get())
    print(f"✓ {results[-1].mean_ms:.4f}ms ({results[-1].ops_per_sec:.0f} ops/s)")
    
    print("  Memory Search...", end=" ", flush=True)
    results.append(langchain_memory_search())
    print(f"✓ {results[-1].mean_ms:.4f}ms ({results[-1].ops_per_sec:.0f} ops/s)")
    
    print("  Agent Creation...", end=" ", flush=True)
    results.append(langchain_agent_creation())
    print(f"✓ {results[-1].mean_ms:.4f}ms ({results[-1].ops_per_sec:.0f} ops/s)")
    
    print()
    
    # ========== LLAMAINDEX ==========
    print("📊 LLAMAINDEX Benchmarks")
    print("-" * 50)
    
    print("  Tool Execution...", end=" ", flush=True)
    results.append(llamaindex_tool_execution())
    print(f"✓ {results[-1].mean_ms:.4f}ms ({results[-1].ops_per_sec:.0f} ops/s)")
    
    print("  Schema Generation...", end=" ", flush=True)
    results.append(llamaindex_schema_generation())
    print(f"✓ {results[-1].mean_ms:.4f}ms ({results[-1].ops_per_sec:.0f} ops/s)")
    
    print("  Memory Store...", end=" ", flush=True)
    results.append(llamaindex_memory_store())
    print(f"✓ {results[-1].mean_ms:.4f}ms ({results[-1].ops_per_sec:.0f} ops/s)")
    
    print("  Memory Get...", end=" ", flush=True)
    results.append(llamaindex_memory_get())
    print(f"✓ {results[-1].mean_ms:.4f}ms ({results[-1].ops_per_sec:.0f} ops/s)")
    
    print("  Memory Search...", end=" ", flush=True)
    results.append(llamaindex_memory_search())
    print(f"✓ {results[-1].mean_ms:.4f}ms ({results[-1].ops_per_sec:.0f} ops/s)")
    
    print("  Agent Creation...", end=" ", flush=True)
    results.append(llamaindex_agent_creation())
    print(f"✓ {results[-1].mean_ms:.4f}ms ({results[-1].ops_per_sec:.0f} ops/s)")
    
    # Summary
    print_summary(results)
    
    # Generate charts
    print("\n📈 Generating Charts...")
    generate_charts(results)
    
    # Save data
    print("\n💾 Saving Data...")
    csv_path, json_path = save_data(results)
    
    # Print markdown table
    print("\n📝 Markdown Table for Papers:")
    print(get_markdown_table(results))
    
    print("\n✅ BENCHMARK COMPLETE!")
    print(f"   Charts: {CHARTS_DIR}")
    print(f"   Data: {DATA_DIR}")
    
    return results


if __name__ == "__main__":
    main()
