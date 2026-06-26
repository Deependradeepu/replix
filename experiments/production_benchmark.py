#!/usr/bin/env python3
"""
Production Use Cases Benchmark
==============================

Real-world agentic workflows comparing Replix, LangChain, and LlamaIndex.
Uses Mistral Large with proper tool calling setup.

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

sys.path.insert(0, str(Path(__file__).parent.parent))

# =============================================================================
# CONFIGURATION
# =============================================================================

MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
MISTRAL_BASE_URL = "https://api.mistral.ai/v1"
MISTRAL_MODEL = "mistral-large-latest"

RATE_LIMIT_DELAY = 1.5  # Mistral rate limiting
USE_REAL_LLM = bool(MISTRAL_API_KEY or OPENAI_API_KEY)

OUTPUT_DIR = Path(__file__).parent / "data"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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
# REAL-WORLD USE CASES
# =============================================================================

USE_CASES = [
    {
        "name": "Customer Support Agent",
        "description": "Handle customer inquiry with order lookup and calculation",
        "prompt": """Customer asks: "I ordered 3 items at $49.99 each with 8% tax. 
One is defective. Calculate my total, find return policy info, and tell me refund amount for 1 item.""",
    },
    {
        "name": "Research Assistant",
        "description": "Multi-source research with synthesis",
        "prompt": """Research task: Compare Python vs JavaScript for web development.
Search for recent trends, calculate market share percentages if Python is 35% and JavaScript is 65%,
and save a summary note with your findings.""",
    },
    {
        "name": "Data Pipeline Agent",  
        "description": "ETL-like data processing workflow",
        "prompt": """Process this data:
1. Calculate: 1000 records * 0.5KB each = total size in MB
2. Calculate processing time at 100 records/sec
3. Search for data pipeline best practices
4. Log the current timestamp
5. Save a pipeline report note.""",
    },
    {
        "name": "Financial Analyst",
        "description": "Investment analysis with calculations",
        "prompt": """Investment analysis:
- Portfolio: $100,000 initial
- Returns: Year 1: +12%, Year 2: -5%, Year 3: +18%
Calculate the final value, CAGR, and maximum drawdown.
Search for market outlook and provide recommendation.""",
    },
    {
        "name": "Project Manager",
        "description": "Sprint planning and estimation",
        "prompt": """Sprint planning:
- 5 developers, 10 work days
- Each dev capacity: 6 story points/day
Calculate total capacity. We have 250 story points backlog.
How many sprints needed? Search for agile best practices and create a sprint summary.""",
    },
]

# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass
class RunResult:
    framework: str
    task: str
    success: bool
    output: str
    tool_calls: int
    time_ms: float
    tokens: int
    error: Optional[str] = None
    tools_used: List[str] = field(default_factory=list)

# =============================================================================
# SIMULATED TOOLS
# =============================================================================

def search(query: str) -> str:
    """Simulated search with realistic responses."""
    q = query.lower()
    if "python" in q or "javascript" in q:
        return "Web dev trends: JS dominates frontend (React, Vue). Python growing in backend (FastAPI, Django). Both essential for full-stack."
    if "return policy" in q or "refund" in q:
        return "Return policy: 30-day returns, full refund minus shipping. Defective items: free return shipping."
    if "pipeline" in q or "data" in q:
        return "ETL best practices: batch processing, error handling, monitoring, incremental loads, idempotency."
    if "market" in q or "invest" in q:
        return "Market outlook 2024: moderate growth expected, diversification recommended, watch for interest rate changes."
    if "agile" in q or "sprint" in q:
        return "Agile practices: timeboxed sprints, daily standups, retrospectives, continuous improvement, WIP limits."
    return f"Found information about: {query}"

def calculate(expr: str) -> str:
    """Safe calculator."""
    try:
        allowed = {"pow": pow, "abs": abs, "round": round, "min": min, "max": max}
        result = eval(expr, {"__builtins__": {}}, allowed)
        return f"Result: {result}"
    except:
        return f"Calculation: {expr}"

def save_note(title: str, content: str) -> str:
    return f"Saved: '{title}'"

def get_time() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

# =============================================================================
# REPLIX RUNNER
# =============================================================================

async def run_replix(task: Dict) -> RunResult:
    """Run with Replix."""
    from replix import Agent
    
    start = time.perf_counter()
    tool_calls = 0
    tools_used = []
    output = ""
    error = None
    
    try:
        await rate_limit()
        
        # Set environment for OpenAI client to use Mistral
        os.environ["OPENAI_API_KEY"] = MISTRAL_API_KEY or ""
        os.environ["OPENAI_BASE_URL"] = MISTRAL_BASE_URL
        
        agent = Agent(
            name="replix-agent",
            llm_provider="openai",
            llm_model=MISTRAL_MODEL,
            system_prompt="""You are an AI assistant with access to these tools:
- search(query): Search for information
- calculate(expression): Evaluate math expressions  
- save_note(title, content): Save notes
- get_current_time(): Get current timestamp

IMPORTANT: When the user asks you to perform calculations or searches, you MUST use the appropriate tools.
Always use tools when available instead of computing things yourself.""",
            enable_tools=True,
        )
        
        @agent.tool
        async def search_tool(query: str) -> str:
            """Search for information on a topic."""
            nonlocal tool_calls
            tool_calls += 1
            tools_used.append("search")
            return search(query)
        
        @agent.tool
        async def calculate_tool(expression: str) -> str:
            """Evaluate a mathematical expression."""
            nonlocal tool_calls
            tool_calls += 1
            tools_used.append("calculate")
            return calculate(expression)
        
        @agent.tool
        async def save_note_tool(title: str, content: str) -> str:
            """Save a note with title and content."""
            nonlocal tool_calls
            tool_calls += 1
            tools_used.append("save_note")
            return save_note(title, content)
        
        @agent.tool
        async def get_current_time() -> str:
            """Get the current date and time."""
            nonlocal tool_calls
            tool_calls += 1
            tools_used.append("get_time")
            return get_time()
        
        async with agent:
            output = await agent.run(task["prompt"])
        
    except Exception as e:
        error = str(e)[:200]
        traceback.print_exc()
    
    return RunResult(
        framework="Replix",
        task=task["name"],
        success=error is None,
        output=output[:300] if output else "",
        tool_calls=tool_calls,
        time_ms=(time.perf_counter() - start) * 1000,
        tokens=len(output) // 4 if output else 0,
        error=error,
        tools_used=tools_used,
    )

# =============================================================================
# LANGCHAIN RUNNER
# =============================================================================

async def run_langchain(task: Dict) -> RunResult:
    """Run with LangChain."""
    import warnings
    warnings.filterwarnings("ignore")
    
    start = time.perf_counter()
    tool_calls = 0
    tools_used = []
    output = ""
    error = None
    
    try:
        await rate_limit()
        
        from langchain_core.tools import tool
        from langchain_openai import ChatOpenAI
        from langchain.agents import create_tool_calling_agent, AgentExecutor
        from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
        
        @tool
        def search_tool(query: str) -> str:
            """Search for information."""
            nonlocal tool_calls
            tool_calls += 1
            tools_used.append("search")
            return search(query)
        
        @tool
        def calculate_tool(expression: str) -> str:
            """Evaluate math expression."""
            nonlocal tool_calls
            tool_calls += 1
            tools_used.append("calculate")
            return calculate(expression)
        
        @tool
        def save_note_tool(title: str, content: str) -> str:
            """Save a note."""
            nonlocal tool_calls
            tool_calls += 1
            tools_used.append("save_note")
            return save_note(title, content)
        
        @tool
        def get_current_time() -> str:
            """Get current time."""
            nonlocal tool_calls
            tool_calls += 1
            tools_used.append("get_time")
            return get_time()
        
        tools = [search_tool, calculate_tool, save_note_tool, get_current_time]
        
        llm = ChatOpenAI(
            model=MISTRAL_MODEL,
            base_url=MISTRAL_BASE_URL,
            api_key=MISTRAL_API_KEY,
            temperature=0,
        )
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are an AI assistant. Use tools for calculations and searches."),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ])
        
        agent = create_tool_calling_agent(llm, tools, prompt)
        executor = AgentExecutor(agent=agent, tools=tools, verbose=False, max_iterations=10)
        
        result = await asyncio.to_thread(executor.invoke, {"input": task["prompt"]})
        output = result.get("output", "")
        
    except Exception as e:
        error = str(e)[:200]
        traceback.print_exc()
    
    return RunResult(
        framework="LangChain",
        task=task["name"],
        success=error is None,
        output=output[:300] if output else "",
        tool_calls=tool_calls,
        time_ms=(time.perf_counter() - start) * 1000,
        tokens=len(output) // 4 if output else 0,
        error=error,
        tools_used=tools_used,
    )

# =============================================================================
# LLAMAINDEX RUNNER
# =============================================================================

async def run_llamaindex(task: Dict) -> RunResult:
    """Run with LlamaIndex using new workflow API."""
    import warnings
    warnings.filterwarnings("ignore")
    
    start = time.perf_counter()
    tool_calls = 0
    tools_used = []
    output = ""
    error = None
    
    try:
        await rate_limit()
        
        from llama_index.core.tools import FunctionTool
        from llama_index.core.agent import ReActAgent
        from llama_index.llms.openai import OpenAI
        
        def search_fn(query: str) -> str:
            """Search for information."""
            nonlocal tool_calls
            tool_calls += 1
            tools_used.append("search")
            return search(query)
        
        def calculate_fn(expression: str) -> str:
            """Evaluate math expression."""
            nonlocal tool_calls
            tool_calls += 1
            tools_used.append("calculate")
            return calculate(expression)
        
        def save_note_fn(title: str, content: str) -> str:
            """Save a note."""
            nonlocal tool_calls
            tool_calls += 1
            tools_used.append("save_note")
            return save_note(title, content)
        
        def get_time_fn() -> str:
            """Get current time."""
            nonlocal tool_calls
            tool_calls += 1
            tools_used.append("get_time")
            return get_time()
        
        tools = [
            FunctionTool.from_defaults(fn=search_fn, name="search"),
            FunctionTool.from_defaults(fn=calculate_fn, name="calculate"),
            FunctionTool.from_defaults(fn=save_note_fn, name="save_note"),
            FunctionTool.from_defaults(fn=get_time_fn, name="get_current_time"),
        ]
        
        llm = OpenAI(
            model=MISTRAL_MODEL,
            api_base=MISTRAL_BASE_URL,
            api_key=MISTRAL_API_KEY,
            temperature=0,
        )
        
        # Use the new ReActAgent class (workflow-based)
        agent = ReActAgent(
            tools=tools,
            llm=llm,
            verbose=False,
            max_iterations=10,
        )
        
        # Use the run() method
        response = await asyncio.to_thread(agent.run, task["prompt"])
        output = str(response)
        
    except Exception as e:
        error = str(e)[:200]
        traceback.print_exc()
    
    return RunResult(
        framework="LlamaIndex",
        task=task["name"],
        success=error is None,
        output=output[:300] if output else "",
        tool_calls=tool_calls,
        time_ms=(time.perf_counter() - start) * 1000,
        tokens=len(output) // 4 if output else 0,
        error=error,
        tools_used=tools_used,
    )

# =============================================================================
# MAIN
# =============================================================================

async def main():
    print()
    print("  ╔════════════════════════════════════════════════════════════╗")
    print("  ║  PRODUCTION USE CASES BENCHMARK                            ║")
    print("  ║  Replix vs LangChain vs LlamaIndex                         ║")
    print("  ╚════════════════════════════════════════════════════════════╝")
    print()
    
    if not USE_REAL_LLM:
        print("  ❌ No API key found. Set MISTRAL_API_KEY")
        return 1
    
    print(f"  📡 Model: {MISTRAL_MODEL}")
    print(f"  ⏱️  Rate limit: {RATE_LIMIT_DELAY}s")
    print(f"  📋 Use cases: {len(USE_CASES)}")
    print()
    
    results = []
    
    for i, uc in enumerate(USE_CASES, 1):
        print(f"  [{i}/{len(USE_CASES)}] {uc['name']}")
        
        # Replix
        print("       🟢 Replix...", end=" ", flush=True)
        gc.collect()
        r1 = await run_replix(uc)
        print(f"{'✅' if r1.success else '❌'} {r1.time_ms:.0f}ms | {r1.tool_calls} tools {r1.tools_used}")
        
        # LangChain
        print("       🔴 LangChain...", end=" ", flush=True)
        gc.collect()
        r2 = await run_langchain(uc)
        print(f"{'✅' if r2.success else '❌'} {r2.time_ms:.0f}ms | {r2.tool_calls} tools {r2.tools_used}")
        
        # LlamaIndex
        print("       🔵 LlamaIndex...", end=" ", flush=True)
        gc.collect()
        r3 = await run_llamaindex(uc)
        print(f"{'✅' if r3.success else '❌'} {r3.time_ms:.0f}ms | {r3.tool_calls} tools {r3.tools_used}")
        
        results.extend([r1, r2, r3])
        print()
    
    # Summary
    print("=" * 70)
    print("  📊 SUMMARY")
    print("=" * 70)
    
    for fw in ["Replix", "LangChain", "LlamaIndex"]:
        fw_results = [r for r in results if r.framework == fw]
        success = sum(1 for r in fw_results if r.success)
        total_time = sum(r.time_ms for r in fw_results if r.success)
        total_tools = sum(r.tool_calls for r in fw_results if r.success)
        
        print(f"  {fw:12}: {success}/{len(fw_results)} success | {total_time:8.0f}ms | {total_tools:2} tools")
    
    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = OUTPUT_DIR / f"production_benchmark_{timestamp}.json"
    
    with open(output_file, "w") as f:
        json.dump({
            "timestamp": timestamp,
            "model": MISTRAL_MODEL,
            "results": [asdict(r) for r in results]
        }, f, indent=2)
    
    print(f"\n  📂 Results: {output_file}")
    print("  ✅ Complete!")
    
    return 0

if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
