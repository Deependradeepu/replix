#!/usr/bin/env python3
"""
Enhanced Agentic Workflow Comparison Test
==========================================

Full-scale comparative benchmark across Replix, LangChain, and LlamaIndex
using real Mistral Large API calls with proper rate limiting.

Features:
- 5 diverse agentic tasks
- 1 request/second rate limiting for Mistral
- Proper LlamaIndex setup using AgentRunner
- Comprehensive metrics collection
- Tool call tracking across all frameworks

Author: Deependra Kumar Kumawat
Date: Jan 16, 2026
"""

import asyncio
import gc
import json
import os
import sys
import time
import traceback
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# =============================================================================
# CONFIGURATION
# =============================================================================

# Mistral API Configuration
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
MISTRAL_BASE_URL = "https://api.mistral.ai/v1"
MISTRAL_MODEL = "mistral-large-latest"

# Rate limiting for Mistral (1 req/sec)
RATE_LIMIT_DELAY = 1.5  # seconds between API calls

USE_OPENAI_FALLBACK = OPENAI_API_KEY and not MISTRAL_API_KEY
USE_REAL_LLM = bool(MISTRAL_API_KEY or OPENAI_API_KEY)
OPENAI_MODEL = "gpt-4o-mini"

OUTPUT_DIR = Path(__file__).parent / "data"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Global rate limiter
last_api_call = 0

async def rate_limit():
    """Enforce rate limiting."""
    global last_api_call
    now = time.time()
    elapsed = now - last_api_call
    if elapsed < RATE_LIMIT_DELAY:
        await asyncio.sleep(RATE_LIMIT_DELAY - elapsed)
    last_api_call = time.time()

# =============================================================================
# EXPANDED TEST SCENARIOS
# =============================================================================

AGENTIC_TASKS = [
    {
        "name": "Research Task",
        "description": "Multi-step research with tool usage",
        "prompt": "Research AI agents. Search for recent developments, calculate years since ELIZA (1966), and save key findings.",
    },
    {
        "name": "Data Analysis",
        "description": "Financial calculations",
        "prompt": "Calculate compound interest on $10000 at 5% for 10 years, find percentage growth, and give a recommendation.",
    },
    {
        "name": "Project Planning",
        "description": "Multi-tool coordination",
        "prompt": "Plan a project: calculate days until Jan 1, 2027 from Jan 15, 2026, search for project best practices, get current time.",
    },
    {
        "name": "Math Problem",
        "description": "Complex calculations",
        "prompt": "Solve: If a car travels 60 mph for 2.5 hours, then 45 mph for 1.5 hours, what is the total distance and average speed?",
    },
    {
        "name": "Knowledge Query",
        "description": "Information retrieval and synthesis",
        "prompt": "What are the top 3 machine learning frameworks? Search for information and save a comparison note.",
    },
]

# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass
class AgentRunResult:
    """Result from a single agent run."""
    framework: str
    task_name: str
    success: bool
    output: str
    tool_calls: int
    total_time_ms: float
    llm_calls: int
    tokens_used: int
    error: Optional[str] = None
    steps: List[Dict[str, Any]] = field(default_factory=list)

@dataclass
class FrameworkComparison:
    """Comparative results for a single task."""
    task_name: str
    replix: Optional[AgentRunResult] = None
    langchain: Optional[AgentRunResult] = None
    llamaindex: Optional[AgentRunResult] = None

# =============================================================================
# TOOL IMPLEMENTATIONS
# =============================================================================

TOOL_RESPONSES = {
    "ai agents": "AI agents evolved from ELIZA (1966) to modern LLM-based systems. Key: ReAct (2022), AutoGPT (2023), Claude (2024).",
    "project": "Best practices: 1) Clear objectives, 2) Milestones, 3) Resource allocation, 4) Progress tracking, 5) Regular reviews.",
    "machine learning": "Top ML frameworks: 1) PyTorch - research favorite, 2) TensorFlow - production, 3) JAX - high performance.",
    "default": "Found relevant information on the requested topic.",
}

def search_tool(query: str) -> str:
    """Search tool with simulated results."""
    query_lower = query.lower()
    for key, value in TOOL_RESPONSES.items():
        if key in query_lower:
            return value
    return TOOL_RESPONSES["default"]

def calculate_tool(expression: str) -> str:
    """Safe calculator."""
    try:
        allowed = {"pow": pow, "abs": abs, "round": round, "min": min, "max": max}
        result = eval(expression, {"__builtins__": {}}, allowed)
        return f"Result: {result}"
    except Exception as e:
        return f"Error: {e}"

def save_note_tool(title: str, content: str) -> str:
    """Save note."""
    return f"Saved note: '{title}'"

def get_time_tool() -> str:
    """Get current time."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

# =============================================================================
# REPLIX RUNNER
# =============================================================================

async def run_replix_agent(task: Dict[str, Any]) -> AgentRunResult:
    """Run task with Replix framework."""
    from replix import Agent
    
    start_time = time.perf_counter()
    tool_calls = 0
    steps = []
    output = ""
    error = None
    success = False
    
    try:
        await rate_limit()
        
        agent = Agent(
            name="replix-agent",
            llm_provider="openai",
            llm_model=MISTRAL_MODEL if not USE_OPENAI_FALLBACK else OPENAI_MODEL,
            system_prompt="You are a helpful assistant. Use tools when needed: search, calculate, save_note, get_current_time.",
        )
        
        @agent.tool
        async def search(query: str) -> str:
            """Search for information."""
            nonlocal tool_calls
            tool_calls += 1
            steps.append({"tool": "search", "input": query})
            return search_tool(query)
        
        @agent.tool
        async def calculate(expression: str) -> str:
            """Evaluate math expression."""
            nonlocal tool_calls
            tool_calls += 1
            steps.append({"tool": "calculate", "input": expression})
            return calculate_tool(expression)
        
        @agent.tool
        async def save_note(title: str, content: str) -> str:
            """Save a note."""
            nonlocal tool_calls
            tool_calls += 1
            steps.append({"tool": "save_note", "input": {"title": title, "content": content}})
            return save_note_tool(title, content)
        
        @agent.tool
        async def get_current_time() -> str:
            """Get current time."""
            nonlocal tool_calls
            tool_calls += 1
            steps.append({"tool": "get_current_time", "input": None})
            return get_time_tool()
        
        async with agent:
            output = await agent.run(task["prompt"])
            success = True
        
    except Exception as e:
        error = str(e)
        traceback.print_exc()
    
    total_time = (time.perf_counter() - start_time) * 1000
    
    return AgentRunResult(
        framework="Replix",
        task_name=task["name"],
        success=success,
        output=output[:500] if output else "",
        tool_calls=tool_calls,
        total_time_ms=total_time,
        llm_calls=1,
        tokens_used=len(output) // 4 if output else 0,
        error=error,
        steps=steps,
    )

# =============================================================================
# LANGCHAIN RUNNER
# =============================================================================

async def run_langchain_agent(task: Dict[str, Any]) -> AgentRunResult:
    """Run task with LangChain framework."""
    import warnings
    warnings.filterwarnings("ignore")
    
    start_time = time.perf_counter()
    tool_calls = 0
    steps = []
    output = ""
    error = None
    success = False
    
    try:
        await rate_limit()
        
        from langchain_core.tools import tool
        from langchain_openai import ChatOpenAI
        from langchain.agents import create_tool_calling_agent, AgentExecutor
        from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
        
        @tool
        def search(query: str) -> str:
            """Search for information."""
            nonlocal tool_calls
            tool_calls += 1
            steps.append({"tool": "search", "input": query})
            return search_tool(query)
        
        @tool
        def calculate(expression: str) -> str:
            """Evaluate math expression."""
            nonlocal tool_calls
            tool_calls += 1
            steps.append({"tool": "calculate", "input": expression})
            return calculate_tool(expression)
        
        @tool
        def save_note(title: str, content: str) -> str:
            """Save a note."""
            nonlocal tool_calls
            tool_calls += 1
            steps.append({"tool": "save_note", "input": {"title": title, "content": content}})
            return save_note_tool(title, content)
        
        @tool
        def get_current_time() -> str:
            """Get current time."""
            nonlocal tool_calls
            tool_calls += 1
            steps.append({"tool": "get_current_time", "input": None})
            return get_time_tool()
        
        tools = [search, calculate, save_note, get_current_time]
        
        if USE_OPENAI_FALLBACK:
            llm = ChatOpenAI(model=OPENAI_MODEL, temperature=0)
        else:
            llm = ChatOpenAI(
                model=MISTRAL_MODEL,
                base_url=MISTRAL_BASE_URL,
                api_key=MISTRAL_API_KEY,
                temperature=0,
            )
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a helpful assistant. Use tools when needed."),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ])
        
        agent = create_tool_calling_agent(llm, tools, prompt)
        executor = AgentExecutor(agent=agent, tools=tools, verbose=False, max_iterations=10)
        
        result = await asyncio.to_thread(executor.invoke, {"input": task["prompt"]})
        output = result.get("output", "")
        success = True
        
    except Exception as e:
        error = str(e)
        traceback.print_exc()
    
    total_time = (time.perf_counter() - start_time) * 1000
    
    return AgentRunResult(
        framework="LangChain",
        task_name=task["name"],
        success=success,
        output=output[:500] if output else "",
        tool_calls=tool_calls,
        total_time_ms=total_time,
        llm_calls=1,
        tokens_used=len(output) // 4 if output else 0,
        error=error,
        steps=steps,
    )

# =============================================================================
# LLAMAINDEX RUNNER
# =============================================================================

async def run_llamaindex_agent(task: Dict[str, Any]) -> AgentRunResult:
    """Run task with LlamaIndex framework."""
    import warnings
    warnings.filterwarnings("ignore")
    
    start_time = time.perf_counter()
    tool_calls = 0
    steps = []
    output = ""
    error = None
    success = False
    
    try:
        await rate_limit()
        
        from llama_index.core.tools import FunctionTool
        from llama_index.core.agent import AgentRunner
        from llama_index.core.agent.react.base import ReActAgentWorker
        from llama_index.llms.openai import OpenAI
        
        def search_wrapper(query: str) -> str:
            """Search for information."""
            nonlocal tool_calls
            tool_calls += 1
            steps.append({"tool": "search", "input": query})
            return search_tool(query)
        
        def calculate_wrapper(expression: str) -> str:
            """Evaluate math expression."""
            nonlocal tool_calls
            tool_calls += 1
            steps.append({"tool": "calculate", "input": expression})
            return calculate_tool(expression)
        
        def save_note_wrapper(title: str, content: str) -> str:
            """Save a note."""
            nonlocal tool_calls
            tool_calls += 1
            steps.append({"tool": "save_note", "input": {"title": title, "content": content}})
            return save_note_tool(title, content)
        
        def get_time_wrapper() -> str:
            """Get current time."""
            nonlocal tool_calls
            tool_calls += 1
            steps.append({"tool": "get_current_time", "input": None})
            return get_time_tool()
        
        tools = [
            FunctionTool.from_defaults(fn=search_wrapper, name="search"),
            FunctionTool.from_defaults(fn=calculate_wrapper, name="calculate"),
            FunctionTool.from_defaults(fn=save_note_wrapper, name="save_note"),
            FunctionTool.from_defaults(fn=get_time_wrapper, name="get_current_time"),
        ]
        
        if USE_OPENAI_FALLBACK:
            llm = OpenAI(model=OPENAI_MODEL, temperature=0)
        else:
            llm = OpenAI(
                model=MISTRAL_MODEL,
                api_base=MISTRAL_BASE_URL,
                api_key=MISTRAL_API_KEY,
                temperature=0,
            )
        
        # Use AgentRunner with ReActAgentWorker for older API compatibility
        agent_worker = ReActAgentWorker.from_tools(tools, llm=llm, verbose=False)
        agent = AgentRunner(agent_worker)
        
        response = await asyncio.to_thread(agent.chat, task["prompt"])
        output = str(response)
        success = True
        
    except Exception as e:
        error = str(e)
        traceback.print_exc()
    
    total_time = (time.perf_counter() - start_time) * 1000
    
    return AgentRunResult(
        framework="LlamaIndex",
        task_name=task["name"],
        success=success,
        output=output[:500] if output else "",
        tool_calls=tool_calls,
        total_time_ms=total_time,
        llm_calls=1,
        tokens_used=len(output) // 4 if output else 0,
        error=error,
        steps=steps,
    )

# =============================================================================
# MAIN BENCHMARK RUNNER
# =============================================================================

async def run_full_comparison() -> List[FrameworkComparison]:
    """Run all tasks on all frameworks with rate limiting."""
    results = []
    
    print("=" * 80)
    print("  🚀 ENHANCED AGENTIC WORKFLOW COMPARISON TEST")
    print("=" * 80)
    print()
    
    if USE_REAL_LLM:
        model = OPENAI_MODEL if USE_OPENAI_FALLBACK else MISTRAL_MODEL
        print(f"  📡 Using: {model}")
        print(f"  ⏱️  Rate limit: {RATE_LIMIT_DELAY}s between API calls")
    else:
        print("  ⚠️  No API key found - running in mock mode")
        return results
    
    print(f"  📋 Tasks: {len(AGENTIC_TASKS)}")
    print()
    
    for i, task in enumerate(AGENTIC_TASKS, 1):
        print(f"  [{i}/{len(AGENTIC_TASKS)}] {task['name']}")
        print(f"       {task['description']}")
        
        comparison = FrameworkComparison(task_name=task["name"])
        
        # Run Replix
        print("       🟢 Replix...", end=" ", flush=True)
        gc.collect()
        try:
            comparison.replix = await run_replix_agent(task)
            status = "✅" if comparison.replix.success else "❌"
            print(f"{status} {comparison.replix.total_time_ms:.0f}ms, {comparison.replix.tool_calls} tools")
        except Exception as e:
            print(f"❌ {e}")
        
        # Run LangChain
        print("       🔴 LangChain...", end=" ", flush=True)
        gc.collect()
        try:
            comparison.langchain = await run_langchain_agent(task)
            status = "✅" if comparison.langchain.success else "❌"
            print(f"{status} {comparison.langchain.total_time_ms:.0f}ms, {comparison.langchain.tool_calls} tools")
        except Exception as e:
            print(f"❌ {e}")
        
        # Run LlamaIndex
        print("       🔵 LlamaIndex...", end=" ", flush=True)
        gc.collect()
        try:
            comparison.llamaindex = await run_llamaindex_agent(task)
            status = "✅" if comparison.llamaindex.success else "❌"
            print(f"{status} {comparison.llamaindex.total_time_ms:.0f}ms, {comparison.llamaindex.tool_calls} tools")
        except Exception as e:
            print(f"❌ {e}")
        
        results.append(comparison)
        print()
    
    return results


def print_summary(results: List[FrameworkComparison]):
    """Print results summary."""
    print("=" * 80)
    print("  📊 FINAL RESULTS")
    print("=" * 80)
    print()
    
    # Collect totals
    totals = {"Replix": {"time": 0, "tools": 0, "success": 0}, 
              "LangChain": {"time": 0, "tools": 0, "success": 0}, 
              "LlamaIndex": {"time": 0, "tools": 0, "success": 0}}
    
    print("  Task Results:")
    print("  " + "-" * 76)
    
    for comp in results:
        print(f"  {comp.task_name}:")
        
        if comp.replix:
            s = "✅" if comp.replix.success else "❌"
            print(f"    Replix:     {s} {comp.replix.total_time_ms:7.0f}ms | {comp.replix.tool_calls} tools")
            if comp.replix.success:
                totals["Replix"]["time"] += comp.replix.total_time_ms
                totals["Replix"]["tools"] += comp.replix.tool_calls
                totals["Replix"]["success"] += 1
        
        if comp.langchain:
            s = "✅" if comp.langchain.success else "❌"
            print(f"    LangChain:  {s} {comp.langchain.total_time_ms:7.0f}ms | {comp.langchain.tool_calls} tools")
            if comp.langchain.success:
                totals["LangChain"]["time"] += comp.langchain.total_time_ms
                totals["LangChain"]["tools"] += comp.langchain.tool_calls
                totals["LangChain"]["success"] += 1
        
        if comp.llamaindex:
            s = "✅" if comp.llamaindex.success else "❌"
            print(f"    LlamaIndex: {s} {comp.llamaindex.total_time_ms:7.0f}ms | {comp.llamaindex.tool_calls} tools")
            if comp.llamaindex.success:
                totals["LlamaIndex"]["time"] += comp.llamaindex.total_time_ms
                totals["LlamaIndex"]["tools"] += comp.llamaindex.tool_calls
                totals["LlamaIndex"]["success"] += 1
        
        print()
    
    print("  " + "=" * 76)
    print("  SUMMARY:")
    print("  " + "-" * 76)
    
    n = len(results)
    for fw in ["Replix", "LangChain", "LlamaIndex"]:
        t = totals[fw]
        avg_time = t["time"] / t["success"] if t["success"] > 0 else 0
        print(f"  {fw:12}: Success {t['success']}/{n} | Total {t['time']:8.0f}ms | Avg {avg_time:7.0f}ms | Tools: {t['tools']}")
    
    print()
    
    # Speedup comparisons
    if totals["Replix"]["success"] > 0 and totals["Replix"]["time"] > 0:
        if totals["LangChain"]["time"] > 0:
            speedup = totals["LangChain"]["time"] / totals["Replix"]["time"]
            print(f"  🚀 Replix vs LangChain: {speedup:.2f}x {'faster' if speedup > 1 else 'slower'}")
        if totals["LlamaIndex"]["time"] > 0:
            speedup = totals["LlamaIndex"]["time"] / totals["Replix"]["time"]
            print(f"  🚀 Replix vs LlamaIndex: {speedup:.2f}x {'faster' if speedup > 1 else 'slower'}")
    
    print()


def save_results(results: List[FrameworkComparison]):
    """Save results to JSON."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = OUTPUT_DIR / f"enhanced_benchmark_{timestamp}.json"
    
    data = {
        "timestamp": timestamp,
        "model": MISTRAL_MODEL if not USE_OPENAI_FALLBACK else OPENAI_MODEL,
        "rate_limit_seconds": RATE_LIMIT_DELAY,
        "num_tasks": len(AGENTIC_TASKS),
        "tasks": [],
    }
    
    for comp in results:
        task_data = {"task_name": comp.task_name}
        for fw, result in [("replix", comp.replix), ("langchain", comp.langchain), ("llamaindex", comp.llamaindex)]:
            if result:
                task_data[fw] = asdict(result)
            else:
                task_data[fw] = None
        data["tasks"].append(task_data)
    
    with open(output_file, "w") as f:
        json.dump(data, f, indent=2, default=str)
    
    print(f"  📂 Results: {output_file}")
    return output_file


async def main():
    """Main entry point."""
    print()
    print("  ╔══════════════════════════════════════════════════════════════╗")
    print("  ║  REPLIX vs LANGCHAIN vs LLAMAINDEX - Enhanced Benchmark     ║")
    print("  ╚══════════════════════════════════════════════════════════════╝")
    print()
    
    results = await run_full_comparison()
    
    if results:
        print_summary(results)
        save_results(results)
    
    print("  ✅ Complete!")
    print()
    
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
