#!/usr/bin/env python3
"""
Real-World Agentic Workflow Comparison Test
============================================

This script runs a FULL-SCALE agentic workflow with REAL LLM calls and tool
execution across all three frameworks:
1. Replix  
2. LangChain
3. LlamaIndex

Uses Mistral Large (mistral-large-latest) via OpenAI-compatible API.

The workflow tests:
- Agent creation and initialization
- Tool registration and schema generation
- Multi-step reasoning with tool calls
- Memory/context management
- Full agent execution loop

Author: Deependra Kumar Kumawat
Date: Jan 15, 2026
"""

import asyncio
import gc
import json
import os
import sys
import time
import traceback
import tracemalloc
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# =============================================================================
# CONFIGURATION
# =============================================================================

# Use Mistral via OpenAI-compatible API, or fallback to OpenAI
# Set MISTRAL_API_KEY or OPENAI_API_KEY environment variable
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
MISTRAL_BASE_URL = os.getenv("MISTRAL_BASE_URL", "https://api.mistral.ai/v1")
MISTRAL_MODEL = "mistral-large-latest"

# Use OpenAI as fallback if Mistral key not available
USE_OPENAI_FALLBACK = OPENAI_API_KEY and not MISTRAL_API_KEY
USE_REAL_LLM = bool(MISTRAL_API_KEY or OPENAI_API_KEY)
OPENAI_MODEL = "gpt-4o-mini"  # Cost-effective alternative

OUTPUT_DIR = Path(__file__).parent / "data"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# =============================================================================
# TEST SCENARIOS - Real-World Tasks
# =============================================================================

AGENTIC_TASKS = [
    {
        "name": "Research Task",
        "description": "Research a topic using multiple tools",
        "prompt": "I need to research AI agents. First, search for recent information about AI agents, then calculate how many years since the first AI agent was created in 1966, and finally save the key findings. Provide a summary.",
    },
    {
        "name": "Data Analysis Task",
        "description": "Analyze data with calculations",
        "prompt": "Analyze this: Calculate the compound interest on $10000 at 5% annual rate for 10 years, then calculate what percentage growth that represents. Save the results and provide a recommendation.",
    },
    {
        "name": "Multi-Tool Task",
        "description": "Use multiple tools in sequence",
        "prompt": "Help me plan a project: 1) Calculate how many days until Jan 1, 2027 (from today Jan 15, 2026), 2) Search for best practices in project planning, 3) Save the project timeline, and 4) Get the current time for logging.",
    },
]

# Simulated tool results (for consistent testing)
TOOL_RESPONSES = {
    "search": {
        "ai agents": "AI agents are autonomous systems that use LLMs to perform tasks. Key developments: 1966-ELIZA, 2022-ReAct, 2023-AutoGPT, 2024-Claude Agents.",
        "project planning": "Best practices: 1) Define clear objectives, 2) Break into milestones, 3) Allocate resources, 4) Track progress, 5) Regular reviews.",
        "default": "Found relevant information on the requested topic.",
    },
    "calculate": lambda expr: eval(expr, {"__builtins__": {"pow": pow, "abs": abs}}, {}),
    "save_note": lambda title, content: f"Saved: '{title}'",
    "get_time": lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
}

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
# TOOL DEFINITIONS
# =============================================================================

def create_search_tool():
    """Search tool that returns simulated results."""
    def search(query: str) -> str:
        """Search for information on a topic."""
        query_lower = query.lower()
        for key, value in TOOL_RESPONSES["search"].items():
            if key in query_lower:
                return value
        return TOOL_RESPONSES["search"]["default"]
    return search

def create_calculate_tool():
    """Calculator tool."""
    def calculate(expression: str) -> str:
        """Evaluate a mathematical expression safely."""
        try:
            # Safe evaluation
            allowed = {
                "pow": pow, "abs": abs, "round": round,
                "min": min, "max": max, "sum": sum,
            }
            result = eval(expression, {"__builtins__": {}}, allowed)
            return f"Result: {result}"
        except Exception as e:
            return f"Error: {str(e)}"
    return calculate

def create_save_note_tool():
    """Tool to save notes."""
    notes = {}
    def save_note(title: str, content: str) -> str:
        """Save a note with a title and content."""
        notes[title] = content
        return f"Successfully saved note: '{title}'"
    return save_note

def create_get_time_tool():
    """Tool to get current time."""
    def get_current_time() -> str:
        """Get the current date and time."""
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return get_current_time

# =============================================================================
# REPLIX RUNNER
# =============================================================================

async def run_replix_agent(task: Dict[str, Any], use_real_llm: bool = True) -> AgentRunResult:
    """Run task with Replix framework."""
    from replix import Agent
    from replix.ledger.sqlite import SQLiteLedger
    
    start_time = time.perf_counter()
    tool_calls = 0
    llm_calls = 0
    tokens_used = 0
    steps = []
    output = ""
    error = None
    success = False
    
    try:
        # Initialize ledger for observability
        ledger = SQLiteLedger(path="replix_test_ledger.db")
        await ledger.initialize()
        
        # Determine LLM config
        if use_real_llm and (MISTRAL_API_KEY or OPENAI_API_KEY):
            if USE_OPENAI_FALLBACK:
                llm_provider = "openai"
                llm_model = OPENAI_MODEL
            else:
                llm_provider = "openai"  # Mistral is OpenAI-compatible
                llm_model = MISTRAL_MODEL
        else:
            llm_provider = "mock"
            llm_model = "test"
        
        # Create agent
        agent = Agent(
            name="replix-research-agent",
            llm_provider=llm_provider,
            llm_model=llm_model,
            system_prompt="""You are a helpful research assistant. Use the available tools to complete tasks.
When asked to research, calculate, or save information, use the appropriate tools.
Provide clear, structured responses.""",
        )
        
        # Register tools
        @agent.tool
        async def search(query: str) -> str:
            """Search for information on a topic."""
            nonlocal tool_calls
            tool_calls += 1
            steps.append({"tool": "search", "input": query})
            return create_search_tool()(query)
        
        @agent.tool
        async def calculate(expression: str) -> str:
            """Evaluate a mathematical expression."""
            nonlocal tool_calls
            tool_calls += 1
            steps.append({"tool": "calculate", "input": expression})
            return create_calculate_tool()(expression)
        
        @agent.tool
        async def save_note(title: str, content: str) -> str:
            """Save a note with title and content."""
            nonlocal tool_calls
            tool_calls += 1
            steps.append({"tool": "save_note", "input": {"title": title, "content": content}})
            return create_save_note_tool()(title, content)
        
        @agent.tool
        async def get_current_time() -> str:
            """Get the current date and time."""
            nonlocal tool_calls
            tool_calls += 1
            steps.append({"tool": "get_current_time", "input": None})
            return create_get_time_tool()()
        
        # Run agent
        async with agent:
            output = await agent.run(task["prompt"])
            llm_calls = 1  # At minimum
            tokens_used = len(output) // 4  # Rough estimate
            success = True
        
        await ledger.shutdown()
        
    except Exception as e:
        error = str(e)
        traceback.print_exc()
    
    total_time = (time.perf_counter() - start_time) * 1000
    
    return AgentRunResult(
        framework="Replix",
        task_name=task["name"],
        success=success,
        output=output if output else "",
        tool_calls=tool_calls,
        total_time_ms=total_time,
        llm_calls=llm_calls,
        tokens_used=tokens_used,
        error=error,
        steps=steps,
    )

# =============================================================================
# LANGCHAIN RUNNER
# =============================================================================

async def run_langchain_agent(task: Dict[str, Any], use_real_llm: bool = True) -> AgentRunResult:
    """Run task with LangChain framework."""
    import warnings
    warnings.filterwarnings("ignore")
    
    start_time = time.perf_counter()
    tool_calls = 0
    llm_calls = 0
    tokens_used = 0
    steps = []
    output = ""
    error = None
    success = False
    
    try:
        from langchain_core.tools import tool
        from langchain_core.messages import HumanMessage, SystemMessage
        from langchain_openai import ChatOpenAI
        from langchain.agents import create_tool_calling_agent, AgentExecutor
        from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
        
        # Create tools
        @tool
        def search(query: str) -> str:
            """Search for information on a topic."""
            nonlocal tool_calls
            tool_calls += 1
            steps.append({"tool": "search", "input": query})
            return create_search_tool()(query)
        
        @tool
        def calculate(expression: str) -> str:
            """Evaluate a mathematical expression."""
            nonlocal tool_calls
            tool_calls += 1
            steps.append({"tool": "calculate", "input": expression})
            return create_calculate_tool()(expression)
        
        @tool
        def save_note(title: str, content: str) -> str:
            """Save a note with title and content."""
            nonlocal tool_calls
            tool_calls += 1
            steps.append({"tool": "save_note", "input": {"title": title, "content": content}})
            return create_save_note_tool()(title, content)
        
        @tool
        def get_current_time() -> str:
            """Get the current date and time."""
            nonlocal tool_calls
            tool_calls += 1
            steps.append({"tool": "get_current_time", "input": None})
            return create_get_time_tool()()
        
        tools = [search, calculate, save_note, get_current_time]
        
        # Create LLM
        if use_real_llm and (MISTRAL_API_KEY or OPENAI_API_KEY):
            if USE_OPENAI_FALLBACK:
                llm = ChatOpenAI(
                    model=OPENAI_MODEL,
                    temperature=0,
                )
            else:
                llm = ChatOpenAI(
                    model=MISTRAL_MODEL,
                    base_url=MISTRAL_BASE_URL,
                    api_key=MISTRAL_API_KEY,
                    temperature=0,
                )
        else:
            # Mock response
            output = f"[LangChain Mock] Processed: {task['prompt'][:50]}..."
            success = True
            return AgentRunResult(
                framework="LangChain",
                task_name=task["name"],
                success=success,
                output=output,
                tool_calls=tool_calls,
                total_time_ms=(time.perf_counter() - start_time) * 1000,
                llm_calls=0,
                tokens_used=0,
                error=None,
                steps=steps,
            )
        
        # Create prompt
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a helpful research assistant. Use the available tools to complete tasks.
When asked to research, calculate, or save information, use the appropriate tools.
Provide clear, structured responses."""),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ])
        
        # Create and run agent
        agent = create_tool_calling_agent(llm, tools, prompt)
        executor = AgentExecutor(agent=agent, tools=tools, verbose=False, max_iterations=10)
        
        result = await asyncio.to_thread(executor.invoke, {"input": task["prompt"]})
        output = result.get("output", "")
        llm_calls = 1
        tokens_used = len(output) // 4
        success = True
        
    except Exception as e:
        error = str(e)
        traceback.print_exc()
    
    total_time = (time.perf_counter() - start_time) * 1000
    
    return AgentRunResult(
        framework="LangChain",
        task_name=task["name"],
        success=success,
        output=output if output else "",
        tool_calls=tool_calls,
        total_time_ms=total_time,
        llm_calls=llm_calls,
        tokens_used=tokens_used,
        error=error,
        steps=steps,
    )

# =============================================================================
# LLAMAINDEX RUNNER
# =============================================================================

async def run_llamaindex_agent(task: Dict[str, Any], use_real_llm: bool = True) -> AgentRunResult:
    """Run task with LlamaIndex framework."""
    import warnings
    warnings.filterwarnings("ignore")
    
    start_time = time.perf_counter()
    tool_calls = 0
    llm_calls = 0
    tokens_used = 0
    steps = []
    output = ""
    error = None
    success = False
    
    try:
        from llama_index.core.tools import FunctionTool
        from llama_index.core.agent import ReActAgent
        from llama_index.llms.openai import OpenAI
        
        # Tool wrappers with tracking
        def search_wrapper(query: str) -> str:
            """Search for information on a topic."""
            nonlocal tool_calls
            tool_calls += 1
            steps.append({"tool": "search", "input": query})
            return create_search_tool()(query)
        
        def calculate_wrapper(expression: str) -> str:
            """Evaluate a mathematical expression."""
            nonlocal tool_calls
            tool_calls += 1
            steps.append({"tool": "calculate", "input": expression})
            return create_calculate_tool()(expression)
        
        def save_note_wrapper(title: str, content: str) -> str:
            """Save a note with title and content."""
            nonlocal tool_calls
            tool_calls += 1
            steps.append({"tool": "save_note", "input": {"title": title, "content": content}})
            return create_save_note_tool()(title, content)
        
        def get_time_wrapper() -> str:
            """Get the current date and time."""
            nonlocal tool_calls
            tool_calls += 1
            steps.append({"tool": "get_current_time", "input": None})
            return create_get_time_tool()()
        
        # Create FunctionTools
        tools = [
            FunctionTool.from_defaults(fn=search_wrapper, name="search", description="Search for information"),
            FunctionTool.from_defaults(fn=calculate_wrapper, name="calculate", description="Evaluate math"),
            FunctionTool.from_defaults(fn=save_note_wrapper, name="save_note", description="Save a note"),
            FunctionTool.from_defaults(fn=get_time_wrapper, name="get_current_time", description="Get current time"),
        ]
        
        # Create LLM
        if use_real_llm and (MISTRAL_API_KEY or OPENAI_API_KEY):
            if USE_OPENAI_FALLBACK:
                llm = OpenAI(
                    model=OPENAI_MODEL,
                    temperature=0,
                )
            else:
                llm = OpenAI(
                    model=MISTRAL_MODEL,
                    api_base=MISTRAL_BASE_URL,
                    api_key=MISTRAL_API_KEY,
                    temperature=0,
                )
        else:
            # Mock response
            output = f"[LlamaIndex Mock] Processed: {task['prompt'][:50]}..."
            success = True
            return AgentRunResult(
                framework="LlamaIndex",
                task_name=task["name"],
                success=success,
                output=output,
                tool_calls=tool_calls,
                total_time_ms=(time.perf_counter() - start_time) * 1000,
                llm_calls=0,
                tokens_used=0,
                error=None,
                steps=steps,
            )
        
        # Create agent
        agent = ReActAgent.from_tools(
            tools,
            llm=llm,
            verbose=False,
            max_iterations=10,
        )
        
        # Run
        response = await asyncio.to_thread(agent.chat, task["prompt"])
        output = str(response)
        llm_calls = 1
        tokens_used = len(output) // 4
        success = True
        
    except Exception as e:
        error = str(e)
        traceback.print_exc()
    
    total_time = (time.perf_counter() - start_time) * 1000
    
    return AgentRunResult(
        framework="LlamaIndex",
        task_name=task["name"],
        success=success,
        output=output if output else "",
        tool_calls=tool_calls,
        total_time_ms=total_time,
        llm_calls=llm_calls,
        tokens_used=tokens_used,
        error=error,
        steps=steps,
    )

# =============================================================================
# MAIN BENCHMARK RUNNER
# =============================================================================

async def run_full_comparison(use_real_llm: bool = True) -> List[FrameworkComparison]:
    """Run all tasks on all frameworks."""
    results = []
    
    print("=" * 80)
    print("  🚀 REAL-WORLD AGENTIC WORKFLOW COMPARISON TEST")
    print("=" * 80)
    print()
    
    # Check for API key
    if use_real_llm:
        if MISTRAL_API_KEY or OPENAI_API_KEY:
            if USE_OPENAI_FALLBACK:
                print(f"  📡 Using OpenAI API with model: {OPENAI_MODEL}")
            else:
                print(f"  📡 Using Mistral API with model: {MISTRAL_MODEL}")
        else:
            print("  ⚠️  No API key found. Set MISTRAL_API_KEY or OPENAI_API_KEY")
            print("     Running in MOCK mode...")
            use_real_llm = False
    else:
        print("  🔧 Running in MOCK mode (no LLM calls)")
    
    print()
    
    for task in AGENTIC_TASKS:
        print(f"  📋 Task: {task['name']}")
        print(f"     {task['description']}")
        print()
        
        comparison = FrameworkComparison(task_name=task["name"])
        
        # Run Replix
        print("     🟢 Replix...")
        gc.collect()
        try:
            comparison.replix = await run_replix_agent(task, use_real_llm)
            status = "✅" if comparison.replix.success else "❌"
            print(f"        {status} Time: {comparison.replix.total_time_ms:.0f}ms, Tools: {comparison.replix.tool_calls}")
            if comparison.replix.error:
                print(f"        Error: {comparison.replix.error[:100]}")
        except Exception as e:
            print(f"        ❌ Failed: {e}")
        
        # Run LangChain
        print("     🔴 LangChain...")
        gc.collect()
        try:
            comparison.langchain = await run_langchain_agent(task, use_real_llm)
            status = "✅" if comparison.langchain.success else "❌"
            print(f"        {status} Time: {comparison.langchain.total_time_ms:.0f}ms, Tools: {comparison.langchain.tool_calls}")
            if comparison.langchain.error:
                print(f"        Error: {comparison.langchain.error[:100]}")
        except Exception as e:
            print(f"        ❌ Failed: {e}")
        
        # Run LlamaIndex
        print("     🔵 LlamaIndex...")
        gc.collect()
        try:
            comparison.llamaindex = await run_llamaindex_agent(task, use_real_llm)
            status = "✅" if comparison.llamaindex.success else "❌"
            print(f"        {status} Time: {comparison.llamaindex.total_time_ms:.0f}ms, Tools: {comparison.llamaindex.tool_calls}")
            if comparison.llamaindex.error:
                print(f"        Error: {comparison.llamaindex.error[:100]}")
        except Exception as e:
            print(f"        ❌ Failed: {e}")
        
        results.append(comparison)
        print()
    
    return results


def print_summary(results: List[FrameworkComparison]):
    """Print summary table."""
    print("=" * 80)
    print("  📊 SUMMARY RESULTS")
    print("=" * 80)
    print()
    
    print("  ┌" + "─" * 76 + "┐")
    print("  │ {:^20} │ {:^15} │ {:^15} │ {:^15} │".format(
        "Task", "Replix", "LangChain", "LlamaIndex"))
    print("  ├" + "─" * 76 + "┤")
    
    total_times = {"Replix": 0, "LangChain": 0, "LlamaIndex": 0}
    success_counts = {"Replix": 0, "LangChain": 0, "LlamaIndex": 0}
    
    for comp in results:
        replix_str = "-"
        langchain_str = "-"
        llamaindex_str = "-"
        
        if comp.replix:
            replix_str = f"{comp.replix.total_time_ms:.0f}ms"
            if comp.replix.success:
                total_times["Replix"] += comp.replix.total_time_ms
                success_counts["Replix"] += 1
            else:
                replix_str += " ❌"
        
        if comp.langchain:
            langchain_str = f"{comp.langchain.total_time_ms:.0f}ms"
            if comp.langchain.success:
                total_times["LangChain"] += comp.langchain.total_time_ms
                success_counts["LangChain"] += 1
            else:
                langchain_str += " ❌"
        
        if comp.llamaindex:
            llamaindex_str = f"{comp.llamaindex.total_time_ms:.0f}ms"
            if comp.llamaindex.success:
                total_times["LlamaIndex"] += comp.llamaindex.total_time_ms
                success_counts["LlamaIndex"] += 1
            else:
                llamaindex_str += " ❌"
        
        print("  │ {:^20} │ {:^15} │ {:^15} │ {:^15} │".format(
            comp.task_name[:20], replix_str, langchain_str, llamaindex_str))
    
    print("  ├" + "─" * 76 + "┤")
    print("  │ {:^20} │ {:^15} │ {:^15} │ {:^15} │".format(
        "TOTAL TIME",
        f"{total_times['Replix']:.0f}ms",
        f"{total_times['LangChain']:.0f}ms",
        f"{total_times['LlamaIndex']:.0f}ms"))
    print("  │ {:^20} │ {:^15} │ {:^15} │ {:^15} │".format(
        "SUCCESS RATE",
        f"{success_counts['Replix']}/{len(results)}",
        f"{success_counts['LangChain']}/{len(results)}",
        f"{success_counts['LlamaIndex']}/{len(results)}"))
    print("  └" + "─" * 76 + "┘")
    print()
    
    # Calculate speedups
    if total_times["Replix"] > 0:
        if total_times["LangChain"] > 0:
            speedup_lc = total_times["LangChain"] / total_times["Replix"]
            print(f"  🚀 Replix is {speedup_lc:.1f}x faster than LangChain (total time)")
        if total_times["LlamaIndex"] > 0:
            speedup_li = total_times["LlamaIndex"] / total_times["Replix"]
            print(f"  🚀 Replix is {speedup_li:.1f}x faster than LlamaIndex (total time)")
    print()


def save_results(results: List[FrameworkComparison]):
    """Save results to JSON."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = OUTPUT_DIR / f"agentic_workflow_results_{timestamp}.json"
    
    data = {
        "timestamp": timestamp,
        "model": MISTRAL_MODEL if not USE_OPENAI_FALLBACK else OPENAI_MODEL,
        "tasks": [asdict(comp) for comp in results],
    }
    
    # Convert nested dataclasses
    for task in data["tasks"]:
        for fw in ["replix", "langchain", "llamaindex"]:
            if task[fw]:
                task[fw] = asdict(task[fw]) if hasattr(task[fw], '__dataclass_fields__') else task[fw]
    
    with open(output_file, "w") as f:
        json.dump(data, f, indent=2, default=str)
    
    print(f"  📂 Results saved to: {output_file}")


async def main():
    """Main entry point."""
    print()
    print("  ╔═══════════════════════════════════════════════════════════════════════╗")
    print("  ║   REPLIX vs LANGCHAIN vs LLAMAINDEX - Agentic Workflow Comparison    ║")
    print("  ╚═══════════════════════════════════════════════════════════════════════╝")
    print()
    
    # Run with real LLM if API key available
    use_real_llm = USE_REAL_LLM
    
    results = await run_full_comparison(use_real_llm)
    print_summary(results)
    save_results(results)
    
    print("  ✅ Test complete!")
    print()
    
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
