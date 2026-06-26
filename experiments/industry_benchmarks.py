#!/usr/bin/env python3
"""
Industry Standard Agent Benchmarks
===================================

Standard evaluation metrics for LLM agent frameworks:
1. Tool Invocation Accuracy - Does agent call correct tools?
2. Parameter Correctness - Are tool parameters correct?
3. Task Completion Rate - Does agent complete the task?
4. Trajectory Efficiency - Minimum tools used for task?
5. Response Quality - Is the final answer correct?

Based on:
- Berkeley Function Calling Leaderboard (BFCL)
- AgentBench
- ToolLLM evaluation methodology

Tests all 3 frameworks: Replix, LangChain, LlamaIndex
"""

import asyncio
import json
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional

# Configure Mistral
os.environ["MISTRAL_API_KEY"] = os.environ.get("OPENAI_API_KEY", "your-api-key-here")
os.environ["OPENAI_API_KEY"] = os.environ["MISTRAL_API_KEY"]
os.environ["OPENAI_BASE_URL"] = "https://api.mistral.ai/v1"
ACTIVE_MODEL = "mistral-small-2506"

sys.path.insert(0, str(Path(__file__).parent.parent))

# =============================================================================
# BENCHMARK DATA CLASSES
# =============================================================================

@dataclass
class ToolCall:
    """Record of a tool call."""
    name: str
    arguments: Dict[str, Any]
    result: str = ""


@dataclass
class BenchmarkCase:
    """A single benchmark test case."""
    name: str
    description: str
    prompt: str
    expected_tools: List[str]  # Tools that MUST be called
    expected_params: Dict[str, Dict[str, Any]]  # tool_name -> expected params
    expected_answer_contains: List[str]  # Keywords expected in answer
    max_tool_calls: int = 10  # Efficiency ceiling


@dataclass
class BenchmarkResult:
    """Result of running a benchmark."""
    framework: str
    case_name: str
    success: bool
    tool_calls: List[ToolCall]
    response: str
    latency_ms: float
    
    # Metrics
    invocation_accuracy: float = 0.0  # % of expected tools called
    param_accuracy: float = 0.0  # % of params correct
    answer_accuracy: float = 0.0  # % of expected keywords found
    efficiency_score: float = 0.0  # 1.0 if optimal, less if more calls
    
    error: str = ""


# =============================================================================
# BENCHMARK CASES (Industry Standard Tests)
# =============================================================================

BENCHMARK_CASES = [
    # Test 1: Simple single tool call
    BenchmarkCase(
        name="single_tool_call",
        description="Basic tool invocation with correct parameters",
        prompt="What is 15 * 23 + 47?",
        expected_tools=["calculate"],
        expected_params={"calculate": {"expression": "15 * 23 + 47"}},
        expected_answer_contains=["392"],
        max_tool_calls=1,
    ),
    
    # Test 2: Parallel tool calls
    BenchmarkCase(
        name="parallel_tool_calls",
        description="Multiple independent tool calls",
        prompt="What is the weather in Tokyo and London?",
        expected_tools=["get_weather", "get_weather"],
        expected_params={
            "get_weather": {"city": ["tokyo", "london"]}  # Either order
        },
        expected_answer_contains=["tokyo", "london"],
        max_tool_calls=2,
    ),
    
    # Test 3: Sequential reasoning
    BenchmarkCase(
        name="sequential_reasoning",
        description="Tool calls that depend on previous results",
        prompt="What is the current time? Then calculate how many seconds until midnight.",
        expected_tools=["get_time", "calculate"],
        expected_params={},  # Dynamic based on time
        expected_answer_contains=["seconds", "midnight"],
        max_tool_calls=3,
    ),
    
    # Test 4: Tool selection (choose right tool)
    BenchmarkCase(
        name="tool_selection",
        description="Agent must choose correct tool from options",
        prompt="Search for information about quantum computing breakthroughs in 2024.",
        expected_tools=["search"],
        expected_params={"search": {"query": "quantum"}},  # Must contain quantum
        expected_answer_contains=["quantum"],
        max_tool_calls=2,
    ),
    
    # Test 5: No tool needed
    BenchmarkCase(
        name="no_tool_needed",
        description="Agent should NOT call tools for simple questions",
        prompt="What is 2 + 2?",
        expected_tools=[],  # Should answer directly
        expected_params={},
        expected_answer_contains=["4"],
        max_tool_calls=0,
    ),
    
    # Test 6: Multi-step workflow
    BenchmarkCase(
        name="multi_step_workflow",
        description="Complex task requiring multiple tool types",
        prompt="Get the current time, search for today's tech news, and save a summary note.",
        expected_tools=["get_time", "search", "save_note"],
        expected_params={},
        expected_answer_contains=["saved", "note"],
        max_tool_calls=5,
    ),
]


# =============================================================================
# MOCK TOOLS (Deterministic for testing)
# =============================================================================

def calculate(expression: str) -> str:
    """Calculate a mathematical expression."""
    try:
        result = eval(expression, {"__builtins__": {}})
        return json.dumps({"result": result, "expression": expression})
    except Exception as e:
        return json.dumps({"error": str(e)})


def get_weather(city: str) -> str:
    """Get weather for a city (mock data)."""
    data = {
        "tokyo": {"temp": 28, "condition": "Clear", "humidity": 60},
        "london": {"temp": 15, "condition": "Cloudy", "humidity": 75},
        "new york": {"temp": 22, "condition": "Sunny", "humidity": 45},
    }
    weather = data.get(city.lower(), {"temp": 20, "condition": "Unknown", "humidity": 50})
    return json.dumps({"city": city, **weather})


def get_time() -> str:
    """Get current time."""
    now = datetime.now()
    return json.dumps({
        "time": now.strftime("%H:%M:%S"),
        "date": now.strftime("%Y-%m-%d"),
        "timestamp": now.isoformat()
    })


def search(query: str) -> str:
    """Search for information (mock results)."""
    return json.dumps({
        "query": query,
        "results": [
            {"title": f"Result about {query}", "snippet": f"Information about {query}..."},
            {"title": f"More on {query}", "snippet": f"Details regarding {query}..."},
        ]
    })


def save_note(title: str, content: str) -> str:
    """Save a note."""
    return json.dumps({"status": "saved", "title": title, "id": "note_123"})


# =============================================================================
# REPLIX RUNNER
# =============================================================================

async def run_replix_benchmark(case: BenchmarkCase) -> BenchmarkResult:
    """Run benchmark with Replix."""
    from replix import Agent
    
    tool_calls = []
    start = time.time()
    
    try:
        agent = Agent(
            name="benchmark-agent",
            llm_provider="openai",
            llm_model=ACTIVE_MODEL,
            system_prompt="""You are a helpful assistant with access to tools.
Use tools when needed to get accurate information.
For simple arithmetic like 2+2, answer directly without tools.""",
            llm_timeout_seconds=60.0,
            enable_ledger=False,
        )
        
        @agent.tool()
        async def tool_calculate(expression: str) -> str:
            """Calculate a mathematical expression like '15 * 23 + 47'."""
            tool_calls.append(ToolCall("calculate", {"expression": expression}))
            return calculate(expression)
        
        @agent.tool()
        async def tool_get_weather(city: str) -> str:
            """Get current weather for a city."""
            tool_calls.append(ToolCall("get_weather", {"city": city}))
            return get_weather(city)
        
        @agent.tool()
        async def tool_get_time() -> str:
            """Get the current time and date."""
            tool_calls.append(ToolCall("get_time", {}))
            return get_time()
        
        @agent.tool()
        async def tool_search(query: str) -> str:
            """Search for information on a topic."""
            tool_calls.append(ToolCall("search", {"query": query}))
            return search(query)
        
        @agent.tool()
        async def tool_save_note(title: str, content: str) -> str:
            """Save a note with a title and content."""
            tool_calls.append(ToolCall("save_note", {"title": title, "content": content}))
            return save_note(title, content)
        
        async with agent:
            response = await agent.run(case.prompt)
        
        latency = (time.time() - start) * 1000
        
        return _evaluate_result("Replix", case, tool_calls, response, latency)
        
    except Exception as e:
        latency = (time.time() - start) * 1000
        return BenchmarkResult(
            framework="Replix",
            case_name=case.name,
            success=False,
            tool_calls=tool_calls,
            response="",
            latency_ms=latency,
            error=str(e)[:200]
        )


# =============================================================================
# LANGCHAIN RUNNER
# =============================================================================

def run_langchain_benchmark(case: BenchmarkCase) -> BenchmarkResult:
    """Run benchmark with LangChain."""
    tool_calls = []
    start = time.time()
    
    try:
        from langchain_openai import ChatOpenAI
        from langchain_core.tools import tool as lc_tool
        from langchain.agents import create_tool_calling_agent, AgentExecutor
        from langchain_core.prompts import ChatPromptTemplate
        
        llm = ChatOpenAI(model=ACTIVE_MODEL, timeout=60)
        
        @lc_tool
        def lc_calculate(expression: str) -> str:
            """Calculate a mathematical expression like '15 * 23 + 47'."""
            tool_calls.append(ToolCall("calculate", {"expression": expression}))
            return calculate(expression)
        
        @lc_tool
        def lc_get_weather(city: str) -> str:
            """Get current weather for a city."""
            tool_calls.append(ToolCall("get_weather", {"city": city}))
            return get_weather(city)
        
        @lc_tool
        def lc_get_time() -> str:
            """Get the current time and date."""
            tool_calls.append(ToolCall("get_time", {}))
            return get_time()
        
        @lc_tool
        def lc_search(query: str) -> str:
            """Search for information on a topic."""
            tool_calls.append(ToolCall("search", {"query": query}))
            return search(query)
        
        @lc_tool
        def lc_save_note(title: str, content: str) -> str:
            """Save a note with a title and content."""
            tool_calls.append(ToolCall("save_note", {"title": title, "content": content}))
            return save_note(title, content)
        
        tools = [lc_calculate, lc_get_weather, lc_get_time, lc_search, lc_save_note]
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a helpful assistant with access to tools.
Use tools when needed to get accurate information.
For simple arithmetic like 2+2, answer directly without tools."""),
            ("human", "{input}"),
            ("placeholder", "{agent_scratchpad}"),
        ])
        
        agent = create_tool_calling_agent(llm, tools, prompt)
        executor = AgentExecutor(agent=agent, tools=tools, max_iterations=10, verbose=False)
        
        result = executor.invoke({"input": case.prompt})
        response = str(result.get("output", ""))
        
        latency = (time.time() - start) * 1000
        
        return _evaluate_result("LangChain", case, tool_calls, response, latency)
        
    except Exception as e:
        latency = (time.time() - start) * 1000
        return BenchmarkResult(
            framework="LangChain",
            case_name=case.name,
            success=False,
            tool_calls=tool_calls,
            response="",
            latency_ms=latency,
            error=str(e)[:200]
        )


# =============================================================================
# LLAMAINDEX RUNNER
# =============================================================================

async def run_llamaindex_benchmark(case: BenchmarkCase) -> BenchmarkResult:
    """Run benchmark with LlamaIndex."""
    tool_calls = []
    start = time.time()
    
    try:
        from llama_index.core.tools import FunctionTool
        from llama_index.core.agent import ReActAgent
        from llama_index.llms.openai_like import OpenAILike
        
        llm = OpenAILike(
            model=ACTIVE_MODEL,
            api_key=os.environ["OPENAI_API_KEY"],
            api_base=os.environ["OPENAI_BASE_URL"],
            timeout=60,
            is_chat_model=True,
        )
        
        def li_calculate(expression: str) -> str:
            """Calculate a mathematical expression like '15 * 23 + 47'."""
            tool_calls.append(ToolCall("calculate", {"expression": expression}))
            return calculate(expression)
        
        def li_get_weather(city: str) -> str:
            """Get current weather for a city."""
            tool_calls.append(ToolCall("get_weather", {"city": city}))
            return get_weather(city)
        
        def li_get_time() -> str:
            """Get the current time and date."""
            tool_calls.append(ToolCall("get_time", {}))
            return get_time()
        
        def li_search(query: str) -> str:
            """Search for information on a topic."""
            tool_calls.append(ToolCall("search", {"query": query}))
            return search(query)
        
        def li_save_note(title: str, content: str) -> str:
            """Save a note with a title and content."""
            tool_calls.append(ToolCall("save_note", {"title": title, "content": content}))
            return save_note(title, content)
        
        tools = [
            FunctionTool.from_defaults(fn=li_calculate, name="calculate"),
            FunctionTool.from_defaults(fn=li_get_weather, name="get_weather"),
            FunctionTool.from_defaults(fn=li_get_time, name="get_time"),
            FunctionTool.from_defaults(fn=li_search, name="search"),
            FunctionTool.from_defaults(fn=li_save_note, name="save_note"),
        ]
        
        agent = ReActAgent(
            llm=llm,
            tools=tools,
            system_prompt="""You are a helpful assistant with access to tools.
Use tools when needed to get accurate information.
For simple arithmetic like 2+2, answer directly without tools.""",
            verbose=False,
            timeout=60,
        )
        
        response = await agent.run(user_msg=case.prompt)
        response_str = str(response)
        
        latency = (time.time() - start) * 1000
        
        return _evaluate_result("LlamaIndex", case, tool_calls, response_str, latency)
        
    except Exception as e:
        latency = (time.time() - start) * 1000
        return BenchmarkResult(
            framework="LlamaIndex",
            case_name=case.name,
            success=False,
            tool_calls=tool_calls,
            response="",
            latency_ms=latency,
            error=str(e)[:200]
        )


# =============================================================================
# EVALUATION FUNCTIONS
# =============================================================================

def _evaluate_result(
    framework: str,
    case: BenchmarkCase,
    tool_calls: List[ToolCall],
    response: str,
    latency_ms: float,
) -> BenchmarkResult:
    """Evaluate benchmark result against expected outcomes."""
    
    # 1. Invocation Accuracy
    called_tools = [tc.name for tc in tool_calls]
    expected_unique = list(set(case.expected_tools))
    if expected_unique:
        matched = sum(1 for t in expected_unique if t in called_tools)
        invocation_accuracy = matched / len(expected_unique)
    else:
        # No tools expected - success if none called
        invocation_accuracy = 1.0 if len(tool_calls) == 0 else 0.0
    
    # 2. Parameter Accuracy (simplified check)
    param_accuracy = 1.0  # Default to pass if no specific params expected
    for tool_name, expected in case.expected_params.items():
        for tc in tool_calls:
            if tc.name == tool_name:
                for key, expected_val in expected.items():
                    actual_val = str(tc.arguments.get(key, "")).lower()
                    if isinstance(expected_val, list):
                        # Any value matches
                        if not any(ev.lower() in actual_val for ev in expected_val):
                            param_accuracy *= 0.5
                    elif expected_val.lower() not in actual_val:
                        param_accuracy *= 0.5
    
    # 3. Answer Accuracy
    response_lower = response.lower()
    if case.expected_answer_contains:
        matched = sum(1 for kw in case.expected_answer_contains if kw.lower() in response_lower)
        answer_accuracy = matched / len(case.expected_answer_contains)
    else:
        answer_accuracy = 1.0
    
    # 4. Efficiency Score
    if case.max_tool_calls > 0:
        efficiency_score = min(1.0, case.max_tool_calls / max(len(tool_calls), 1))
    else:
        efficiency_score = 1.0 if len(tool_calls) == 0 else 0.5
    
    # Overall success
    success = (invocation_accuracy >= 0.5 and answer_accuracy >= 0.5)
    
    return BenchmarkResult(
        framework=framework,
        case_name=case.name,
        success=success,
        tool_calls=tool_calls,
        response=response[:500],
        latency_ms=latency_ms,
        invocation_accuracy=invocation_accuracy,
        param_accuracy=param_accuracy,
        answer_accuracy=answer_accuracy,
        efficiency_score=efficiency_score,
    )


# =============================================================================
# MAIN BENCHMARK RUNNER
# =============================================================================

async def run_benchmarks():
    """Run all benchmarks for all frameworks."""
    print("=" * 70)
    print("INDUSTRY STANDARD AGENT BENCHMARKS")
    print("=" * 70)
    print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Model: {ACTIVE_MODEL}")
    print(f"Test Cases: {len(BENCHMARK_CASES)}")
    print()
    
    all_results = []
    
    for case in BENCHMARK_CASES:
        print(f"\n📋 Test: {case.name}")
        print(f"   {case.description}")
        print("-" * 50)
        
        # Run Replix
        print("  🟢 Replix...", end=" ", flush=True)
        replix_result = await run_replix_benchmark(case)
        all_results.append(replix_result)
        status = "✓" if replix_result.success else "✗"
        print(f"{status} {replix_result.latency_ms/1000:.1f}s, {len(replix_result.tool_calls)} tools")
        if replix_result.error:
            print(f"      Error: {replix_result.error[:60]}")
        
        # Run LangChain
        print("  🔴 LangChain...", end=" ", flush=True)
        langchain_result = run_langchain_benchmark(case)
        all_results.append(langchain_result)
        status = "✓" if langchain_result.success else "✗"
        print(f"{status} {langchain_result.latency_ms/1000:.1f}s, {len(langchain_result.tool_calls)} tools")
        if langchain_result.error:
            print(f"      Error: {langchain_result.error[:60]}")
        
        # Run LlamaIndex
        print("  🔵 LlamaIndex...", end=" ", flush=True)
        llamaindex_result = await run_llamaindex_benchmark(case)
        all_results.append(llamaindex_result)
        status = "✓" if llamaindex_result.success else "✗"
        print(f"{status} {llamaindex_result.latency_ms/1000:.1f}s, {len(llamaindex_result.tool_calls)} tools")
        if llamaindex_result.error:
            print(f"      Error: {llamaindex_result.error[:60]}")
    
    # Summary
    print("\n" + "=" * 70)
    print("BENCHMARK RESULTS SUMMARY")
    print("=" * 70)
    
    for fw in ["Replix", "LangChain", "LlamaIndex"]:
        fw_results = [r for r in all_results if r.framework == fw]
        successes = sum(1 for r in fw_results if r.success)
        avg_invocation = sum(r.invocation_accuracy for r in fw_results) / len(fw_results)
        avg_answer = sum(r.answer_accuracy for r in fw_results) / len(fw_results)
        avg_efficiency = sum(r.efficiency_score for r in fw_results) / len(fw_results)
        avg_latency = sum(r.latency_ms for r in fw_results) / len(fw_results)
        
        print(f"\n{fw}:")
        print(f"  Pass Rate:     {successes}/{len(fw_results)} ({100*successes/len(fw_results):.0f}%)")
        print(f"  Tool Accuracy: {100*avg_invocation:.0f}%")
        print(f"  Answer Score:  {100*avg_answer:.0f}%")
        print(f"  Efficiency:    {100*avg_efficiency:.0f}%")
        print(f"  Avg Latency:   {avg_latency/1000:.1f}s")
    
    # Detailed results table
    print("\n" + "-" * 70)
    print(f"{'Test Case':<25} {'Framework':<12} {'Pass':<6} {'Tools':<6} {'Inv%':<6} {'Ans%':<6}")
    print("-" * 70)
    
    for r in all_results:
        status = "✓" if r.success else "✗"
        print(f"{r.case_name:<25} {r.framework:<12} {status:<6} {len(r.tool_calls):<6} {100*r.invocation_accuracy:<5.0f}% {100*r.answer_accuracy:<5.0f}%")
    
    # Save results
    data_dir = Path(__file__).parent / "data"
    data_dir.mkdir(exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_file = data_dir / f"benchmark_results_{timestamp}.json"
    
    with open(results_file, 'w') as f:
        json.dump({
            "date": datetime.now().isoformat(),
            "model": ACTIVE_MODEL,
            "results": [
                {
                    "framework": r.framework,
                    "case_name": r.case_name,
                    "success": r.success,
                    "tool_calls": [{"name": tc.name, "args": tc.arguments} for tc in r.tool_calls],
                    "response": r.response,
                    "latency_ms": r.latency_ms,
                    "invocation_accuracy": r.invocation_accuracy,
                    "param_accuracy": r.param_accuracy,
                    "answer_accuracy": r.answer_accuracy,
                    "efficiency_score": r.efficiency_score,
                    "error": r.error,
                }
                for r in all_results
            ]
        }, f, indent=2)
    
    print(f"\n💾 Results saved: {results_file.name}")
    print("\n✅ Benchmarks Complete!")


if __name__ == "__main__":
    asyncio.run(run_benchmarks())
