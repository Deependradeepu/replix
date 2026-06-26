#!/usr/bin/env python3
"""
Real-World Framework Comparison: Replix vs LangChain vs LlamaIndex
===================================================================

Runs actual end-to-end experiments with real LLM calls to compare
the three frameworks on identical tasks.

Scenarios:
1. Research Assistant - Tool use + summarization
2. Data Analysis - Math tools + reasoning

Uses MegaLLM API for all frameworks.
"""

import asyncio
import json
import os
import sys
import time
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Callable

# Set environment
os.environ["MEGALLM_API_KEY"] = os.environ.get("OPENAI_API_KEY", "your-api-key-here")
os.environ["MEGALLM_MODEL_NAME"] = "deepseek-ai/deepseek-v3.1-terminus"
os.environ["MEGALLM_BASE_URL"] = "https://ai.megallm.io/v1"
os.environ["OPENAI_API_KEY"] = os.environ["MEGALLM_API_KEY"]
os.environ["OPENAI_API_BASE"] = os.environ["MEGALLM_BASE_URL"]
os.environ["OPENAI_BASE_URL"] = os.environ["MEGALLM_BASE_URL"]  # Standard env var

sys.path.insert(0, str(Path(__file__).parent.parent))

# ============================================================
# DATA STRUCTURES
# ============================================================

@dataclass
class ExperimentResult:
    framework: str
    scenario: str
    task: str
    success: bool
    response: str
    latency_ms: float
    tokens_used: int
    tool_calls: int
    error: str = ""

    def to_dict(self):
        return asdict(self)


# ============================================================
# COMMON TOOLS
# ============================================================

def calculator(expression: str) -> str:
    """Evaluate a mathematical expression."""
    try:
        # Safe eval for math
        allowed = {"__builtins__": {}, "abs": abs, "round": round, "min": min, "max": max, "sum": sum, "pow": pow}
        result = eval(expression, allowed)
        return f"Result: {result}"
    except Exception as e:
        return f"Error: {e}"


def get_weather(city: str) -> str:
    """Get weather for a city (simulated)."""
    weathers = {
        "new york": "Sunny, 22°C, Humidity 45%",
        "london": "Cloudy, 15°C, Humidity 72%",
        "tokyo": "Rainy, 18°C, Humidity 85%",
        "paris": "Partly Cloudy, 19°C, Humidity 55%",
        "default": "Clear, 20°C, Humidity 50%"
    }
    return weathers.get(city.lower(), weathers["default"])


def search_database(query: str) -> str:
    """Search a database (simulated)."""
    data = {
        "sales": "Q1: $2.5M, Q2: $3.1M, Q3: $2.8M, Q4: $4.2M. Total: $12.6M",
        "employees": "Total: 156. Engineering: 45, Sales: 32, Marketing: 28, Operations: 51",
        "products": "Active products: 23. Top seller: Widget Pro ($890K). New launches: 5",
        "customers": "Total customers: 2,450. Enterprise: 89, SMB: 1,200, Individual: 1,161",
    }
    for key, value in data.items():
        if key in query.lower():
            return value
    return "No results found for query."


def unit_converter(value: float, from_unit: str, to_unit: str) -> str:
    """Convert between units."""
    conversions = {
        ("km", "miles"): 0.621371,
        ("miles", "km"): 1.60934,
        ("kg", "lbs"): 2.20462,
        ("lbs", "kg"): 0.453592,
        ("celsius", "fahrenheit"): lambda x: x * 9/5 + 32,
        ("fahrenheit", "celsius"): lambda x: (x - 32) * 5/9,
    }
    key = (from_unit.lower(), to_unit.lower())
    if key in conversions:
        factor = conversions[key]
        if callable(factor):
            result = factor(value)
        else:
            result = value * factor
        return f"{value} {from_unit} = {result:.2f} {to_unit}"
    return f"Cannot convert from {from_unit} to {to_unit}"


# ============================================================
# SCENARIOS
# ============================================================

SCENARIOS = {
    "research_assistant": {
        "description": "Multi-step reasoning with tool use",
        "tasks": [
            "What is the weather in New York and London? Compare them.",
            "Calculate the compound interest on $10000 at 5% annual rate for 3 years. Show your work.",
            "Search the database for sales data and analyze the quarterly trends.",
        ]
    },
    "data_analyst": {
        "description": "Math calculations and unit conversions",
        "tasks": [
            "Convert 100 kilometers to miles, then calculate how long it takes to travel that distance at 60 mph.",
            "If we have 156 employees and want to give each a $500 bonus, what's the total cost? Then convert this to Indian Rupees (assume 1 USD = 83 INR).",
            "Search for customer data and calculate the average revenue per enterprise customer if total revenue is $12.6 million.",
        ]
    }
}


# ============================================================
# REPLIX EXPERIMENT
# ============================================================

async def run_replix_experiment(scenario: str, tasks: List[str]) -> List[ExperimentResult]:
    """Run experiments using Replix framework."""
    from replix import Agent
    
    results = []
    
    # Create agent with tools
    agent = Agent(
        name="replix-test",
        llm_provider="openai",  # Use OpenAI-compatible API
        llm_model="deepseek-ai/deepseek-v3.1-terminus",
        system_prompt="You are a helpful assistant. Use the available tools to answer questions accurately. Always show your reasoning.",
        llm_timeout_seconds=60.0,
        retry_max_attempts=2,
    )
    
    # Register tools
    @agent.tool
    async def calc(expression: str) -> str:
        """Evaluate a mathematical expression like '2+2' or '100*1.05**3'."""
        return calculator(expression)
    
    @agent.tool
    async def weather(city: str) -> str:
        """Get the current weather for a city."""
        return get_weather(city)
    
    @agent.tool
    async def search(query: str) -> str:
        """Search the company database for information about sales, employees, products, or customers."""
        return search_database(query)
    
    @agent.tool
    async def convert(value: float, from_unit: str, to_unit: str) -> str:
        """Convert a value from one unit to another (km/miles, kg/lbs, celsius/fahrenheit)."""
        return unit_converter(value, from_unit, to_unit)
    
    async with agent:
        for task in tasks:
            start = time.perf_counter()
            try:
                response = await agent.run(task)
                latency = (time.perf_counter() - start) * 1000
                
                results.append(ExperimentResult(
                    framework="Replix",
                    scenario=scenario,
                    task=task[:50] + "..." if len(task) > 50 else task,
                    success=True,
                    response=str(response)[:500],
                    latency_ms=latency,
                    tokens_used=0,  # Would need usage tracking
                    tool_calls=response.count("tool") if hasattr(response, 'count') else 0,
                ))
            except Exception as e:
                latency = (time.perf_counter() - start) * 1000
                results.append(ExperimentResult(
                    framework="Replix",
                    scenario=scenario,
                    task=task[:50] + "...",
                    success=False,
                    response="",
                    latency_ms=latency,
                    tokens_used=0,
                    tool_calls=0,
                    error=str(e)[:200],
                ))
    
    return results


# ============================================================
# LANGCHAIN EXPERIMENT
# ============================================================

def run_langchain_experiment(scenario: str, tasks: List[str]) -> List[ExperimentResult]:
    """Run experiments using LangChain framework."""
    from langchain_core.tools import tool
    from langchain_openai import ChatOpenAI
    from langchain.agents import create_tool_calling_agent, AgentExecutor
    from langchain_core.prompts import ChatPromptTemplate
    
    results = []
    
    # Create LLM
    llm = ChatOpenAI(
        model="deepseek-ai/deepseek-v3.1-terminus",
        api_key=os.environ["MEGALLM_API_KEY"],
        base_url=os.environ["MEGALLM_BASE_URL"],
        timeout=60.0,
    )
    
    # Define tools
    @tool
    def calc(expression: str) -> str:
        """Evaluate a mathematical expression like '2+2' or '100*1.05**3'."""
        return calculator(expression)
    
    @tool
    def weather(city: str) -> str:
        """Get the current weather for a city."""
        return get_weather(city)
    
    @tool
    def search(query: str) -> str:
        """Search the company database for information about sales, employees, products, or customers."""
        return search_database(query)
    
    @tool
    def convert(value: float, from_unit: str, to_unit: str) -> str:
        """Convert a value from one unit to another (km/miles, kg/lbs, celsius/fahrenheit)."""
        return unit_converter(value, from_unit, to_unit)
    
    tools = [calc, weather, search, convert]
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant. Use the available tools to answer questions accurately. Always show your reasoning."),
        ("human", "{input}"),
        ("placeholder", "{agent_scratchpad}"),
    ])
    
    agent = create_tool_calling_agent(llm, tools, prompt)
    executor = AgentExecutor(agent=agent, tools=tools, verbose=False, max_iterations=5)
    
    for task in tasks:
        start = time.perf_counter()
        try:
            response = executor.invoke({"input": task})
            latency = (time.perf_counter() - start) * 1000
            
            results.append(ExperimentResult(
                framework="LangChain",
                scenario=scenario,
                task=task[:50] + "..." if len(task) > 50 else task,
                success=True,
                response=str(response.get("output", ""))[:500],
                latency_ms=latency,
                tokens_used=0,
                tool_calls=len(response.get("intermediate_steps", [])),
            ))
        except Exception as e:
            latency = (time.perf_counter() - start) * 1000
            results.append(ExperimentResult(
                framework="LangChain",
                scenario=scenario,
                task=task[:50] + "...",
                success=False,
                response="",
                latency_ms=latency,
                tokens_used=0,
                tool_calls=0,
                error=str(e)[:200],
            ))
    
    return results


# ============================================================
# LLAMAINDEX EXPERIMENT
# ============================================================

def run_llamaindex_experiment(scenario: str, tasks: List[str]) -> List[ExperimentResult]:
    """Run experiments using LlamaIndex framework."""
    from llama_index.core.tools import FunctionTool
    from llama_index.core.agent import ReActAgent
    from llama_index.llms.openai import OpenAI
    
    results = []
    
    # Create LLM
    llm = OpenAI(
        model="deepseek-ai/deepseek-v3.1-terminus",
        api_key=os.environ["MEGALLM_API_KEY"],
        api_base=os.environ["MEGALLM_BASE_URL"],
        timeout=60.0,
    )
    
    # Define tools
    def calc_fn(expression: str) -> str:
        """Evaluate a mathematical expression like '2+2' or '100*1.05**3'."""
        return calculator(expression)
    
    def weather_fn(city: str) -> str:
        """Get the current weather for a city."""
        return get_weather(city)
    
    def search_fn(query: str) -> str:
        """Search the company database for information about sales, employees, products, or customers."""
        return search_database(query)
    
    def convert_fn(value: float, from_unit: str, to_unit: str) -> str:
        """Convert a value from one unit to another (km/miles, kg/lbs, celsius/fahrenheit)."""
        return unit_converter(value, from_unit, to_unit)
    
    tools = [
        FunctionTool.from_defaults(fn=calc_fn, name="calc"),
        FunctionTool.from_defaults(fn=weather_fn, name="weather"),
        FunctionTool.from_defaults(fn=search_fn, name="search"),
        FunctionTool.from_defaults(fn=convert_fn, name="convert"),
    ]
    
    agent = ReActAgent.from_tools(
        tools,
        llm=llm,
        verbose=False,
        max_iterations=5,
    )
    
    for task in tasks:
        start = time.perf_counter()
        try:
            response = agent.chat(task)
            latency = (time.perf_counter() - start) * 1000
            
            results.append(ExperimentResult(
                framework="LlamaIndex",
                scenario=scenario,
                task=task[:50] + "..." if len(task) > 50 else task,
                success=True,
                response=str(response)[:500],
                latency_ms=latency,
                tokens_used=0,
                tool_calls=0,
            ))
        except Exception as e:
            latency = (time.perf_counter() - start) * 1000
            results.append(ExperimentResult(
                framework="LlamaIndex",
                scenario=scenario,
                task=task[:50] + "...",
                success=False,
                response="",
                latency_ms=latency,
                tokens_used=0,
                tool_calls=0,
                error=str(e)[:200],
            ))
    
    return results


# ============================================================
# GENERATE CHARTS
# ============================================================

def generate_comparison_charts(all_results: List[ExperimentResult]):
    """Generate comparison charts."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    
    charts_dir = Path(__file__).parent / "charts"
    charts_dir.mkdir(exist_ok=True)
    
    # Group by framework
    frameworks = ["Replix", "LangChain", "LlamaIndex"]
    colors = {"Replix": "#27ae60", "LangChain": "#e74c3c", "LlamaIndex": "#3498db"}
    
    # Chart 1: Average Latency by Framework
    fig, ax = plt.subplots(figsize=(10, 7))
    
    avg_latencies = []
    for fw in frameworks:
        fw_results = [r for r in all_results if r.framework == fw and r.success]
        avg = sum(r.latency_ms for r in fw_results) / len(fw_results) if fw_results else 0
        avg_latencies.append(avg)
    
    bars = ax.bar(frameworks, avg_latencies, color=[colors[f] for f in frameworks], alpha=0.85)
    ax.set_ylabel('Average Latency (ms)', fontsize=12, fontweight='bold')
    ax.set_title('End-to-End Latency Comparison\n(Real LLM Calls)', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    for bar, val in zip(bars, avg_latencies):
        ax.annotate(f'{val:.0f}ms', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                   xytext=(0, 5), textcoords='offset points', ha='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(charts_dir / 'real_latency_comparison.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print("  ✓ real_latency_comparison.png")
    
    # Chart 2: Success Rate
    fig, ax = plt.subplots(figsize=(10, 7))
    
    success_rates = []
    for fw in frameworks:
        fw_results = [r for r in all_results if r.framework == fw]
        rate = sum(1 for r in fw_results if r.success) / len(fw_results) * 100 if fw_results else 0
        success_rates.append(rate)
    
    bars = ax.bar(frameworks, success_rates, color=[colors[f] for f in frameworks], alpha=0.85)
    ax.set_ylabel('Success Rate (%)', fontsize=12, fontweight='bold')
    ax.set_title('Task Completion Success Rate\n(Real LLM Calls)', fontsize=14, fontweight='bold')
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3, axis='y')
    
    for bar, val in zip(bars, success_rates):
        ax.annotate(f'{val:.1f}%', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                   xytext=(0, 5), textcoords='offset points', ha='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(charts_dir / 'real_success_rate.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print("  ✓ real_success_rate.png")
    
    # Chart 3: Latency by Scenario
    fig, ax = plt.subplots(figsize=(12, 7))
    
    scenarios = list(SCENARIOS.keys())
    x = np.arange(len(scenarios))
    width = 0.25
    
    for i, fw in enumerate(frameworks):
        scenario_latencies = []
        for scenario in scenarios:
            s_results = [r for r in all_results if r.framework == fw and r.scenario == scenario and r.success]
            avg = sum(r.latency_ms for r in s_results) / len(s_results) if s_results else 0
            scenario_latencies.append(avg)
        ax.bar(x + (i-1)*width, scenario_latencies, width, label=fw, color=colors[fw], alpha=0.85)
    
    ax.set_xlabel('Scenario', fontsize=12, fontweight='bold')
    ax.set_ylabel('Average Latency (ms)', fontsize=12, fontweight='bold')
    ax.set_title('Latency by Scenario', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace('_', ' ').title() for s in scenarios])
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(charts_dir / 'real_latency_by_scenario.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print("  ✓ real_latency_by_scenario.png")


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 70)
    print("REAL-WORLD FRAMEWORK COMPARISON")
    print("Replix vs LangChain vs LlamaIndex")
    print("=" * 70)
    print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"LLM: {os.environ['MEGALLM_MODEL_NAME']}")
    print(f"API: {os.environ['MEGALLM_BASE_URL']}")
    print()
    
    all_results = []
    
    for scenario_name, scenario_data in SCENARIOS.items():
        print(f"\n📋 Scenario: {scenario_name.replace('_', ' ').title()}")
        print(f"   {scenario_data['description']}")
        print("-" * 70)
        
        tasks = scenario_data["tasks"]
        
        # Run Replix
        print("\n🟢 Running Replix...", flush=True)
        try:
            replix_results = asyncio.get_event_loop().run_until_complete(
                run_replix_experiment(scenario_name, tasks)
            )
            all_results.extend(replix_results)
            for r in replix_results:
                status = "✓" if r.success else "✗"
                print(f"   {status} {r.task}: {r.latency_ms:.0f}ms")
        except Exception as e:
            print(f"   ✗ Error: {e}")
        
        # Run LangChain
        print("\n🔴 Running LangChain...", flush=True)
        try:
            langchain_results = run_langchain_experiment(scenario_name, tasks)
            all_results.extend(langchain_results)
            for r in langchain_results:
                status = "✓" if r.success else "✗"
                print(f"   {status} {r.task}: {r.latency_ms:.0f}ms")
        except Exception as e:
            print(f"   ✗ Error: {e}")
        
        # Run LlamaIndex
        print("\n🔵 Running LlamaIndex...", flush=True)
        try:
            llamaindex_results = run_llamaindex_experiment(scenario_name, tasks)
            all_results.extend(llamaindex_results)
            for r in llamaindex_results:
                status = "✓" if r.success else "✗"
                print(f"   {status} {r.task}: {r.latency_ms:.0f}ms")
        except Exception as e:
            print(f"   ✗ Error: {e}")
    
    # Summary
    print("\n" + "=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)
    
    frameworks = ["Replix", "LangChain", "LlamaIndex"]
    
    print(f"\n{'Framework':<15} {'Success':<10} {'Avg Latency':<15} {'Total Tasks':<12}")
    print("-" * 55)
    
    for fw in frameworks:
        fw_results = [r for r in all_results if r.framework == fw]
        successes = sum(1 for r in fw_results if r.success)
        total = len(fw_results)
        avg_latency = sum(r.latency_ms for r in fw_results if r.success) / max(successes, 1)
        print(f"{fw:<15} {successes}/{total:<8} {avg_latency:>8.0f}ms      {total:<12}")
    
    # Generate charts
    if all_results:
        print("\n📈 Generating Charts...")
        generate_comparison_charts(all_results)
    
    # Save results
    data_dir = Path(__file__).parent / "data"
    data_dir.mkdir(exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_file = data_dir / f"real_experiment_{timestamp}.json"
    with open(results_file, 'w') as f:
        json.dump([r.to_dict() for r in all_results], f, indent=2)
    print(f"\n💾 Results saved: {results_file.name}")
    
    # Print sample responses
    print("\n" + "=" * 70)
    print("SAMPLE RESPONSES")
    print("=" * 70)
    
    for fw in frameworks:
        fw_results = [r for r in all_results if r.framework == fw and r.success]
        if fw_results:
            r = fw_results[0]
            print(f"\n{fw}:")
            print(f"  Task: {r.task}")
            print(f"  Response: {r.response[:200]}...")
    
    print("\n✅ Experiment Complete!")


if __name__ == "__main__":
    main()
