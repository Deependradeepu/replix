#!/usr/bin/env python3
"""
Advanced Workflow Experiments: Complex Multi-Step Agent Scenarios
=================================================================

Tests complex real-world workflows:
1. Research Pipeline - Search -> Analyze -> Summarize
2. Data Processing - Fetch -> Transform -> Aggregate
3. Decision Making - Evaluate options -> Make recommendation
4. Multi-Tool Coordination - Use multiple tools in sequence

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
from typing import List, Dict, Any

# Set environment
os.environ["MEGALLM_API_KEY"] = os.environ.get("OPENAI_API_KEY", "your-api-key-here")
os.environ["MEGALLM_MODEL_NAME"] = "deepseek-ai/deepseek-v3.1-terminus"
os.environ["MEGALLM_BASE_URL"] = "https://ai.megallm.io/v1"
os.environ["OPENAI_API_KEY"] = os.environ["MEGALLM_API_KEY"]
os.environ["OPENAI_BASE_URL"] = os.environ["MEGALLM_BASE_URL"]

sys.path.insert(0, str(Path(__file__).parent.parent))

# ============================================================
# DATA STRUCTURES
# ============================================================

@dataclass
class WorkflowResult:
    framework: str
    workflow: str
    steps_completed: int
    total_steps: int
    success: bool
    response: str
    total_latency_ms: float
    tool_calls: int
    error: str = ""

    def to_dict(self):
        return asdict(self)


# ============================================================
# SIMULATED DATA AND TOOLS
# ============================================================

# Simulated database
DATABASE = {
    "products": [
        {"id": 1, "name": "Widget Pro", "price": 299, "stock": 150, "category": "electronics"},
        {"id": 2, "name": "Gadget Plus", "price": 199, "stock": 80, "category": "electronics"},
        {"id": 3, "name": "Smart Device", "price": 499, "stock": 25, "category": "electronics"},
        {"id": 4, "name": "Office Chair", "price": 349, "stock": 60, "category": "furniture"},
        {"id": 5, "name": "Standing Desk", "price": 599, "stock": 30, "category": "furniture"},
    ],
    "customers": [
        {"id": 1, "name": "Acme Corp", "tier": "enterprise", "orders": 45, "revenue": 125000},
        {"id": 2, "name": "TechStart", "tier": "startup", "orders": 12, "revenue": 15000},
        {"id": 3, "name": "BigRetail", "tier": "enterprise", "orders": 89, "revenue": 450000},
    ],
    "analytics": {
        "q1_revenue": 2500000,
        "q2_revenue": 3100000,
        "q3_revenue": 2800000,
        "q4_revenue": 4200000,
        "top_products": ["Widget Pro", "Smart Device", "Standing Desk"],
        "growth_rate": 0.15,
    }
}


def search_products(query: str) -> str:
    """Search products by name or category."""
    results = [p for p in DATABASE["products"] 
               if query.lower() in p["name"].lower() or query.lower() in p["category"].lower()]
    if results:
        return json.dumps(results, indent=2)
    return "No products found."


def get_analytics(metric: str) -> str:
    """Get analytics data."""
    if metric in DATABASE["analytics"]:
        return f"{metric}: {DATABASE['analytics'][metric]}"
    return json.dumps(DATABASE["analytics"], indent=2)


def calculate_stats(numbers: str) -> str:
    """Calculate statistics on a list of numbers."""
    try:
        nums = [float(x.strip()) for x in numbers.split(",")]
        return json.dumps({
            "count": len(nums),
            "sum": sum(nums),
            "mean": sum(nums) / len(nums),
            "min": min(nums),
            "max": max(nums),
        })
    except:
        return "Error: provide comma-separated numbers"


def get_customer_info(name: str) -> str:
    """Get customer information."""
    for c in DATABASE["customers"]:
        if name.lower() in c["name"].lower():
            return json.dumps(c, indent=2)
    return "Customer not found."


def format_report(title: str, content: str) -> str:
    """Format a report with title and content."""
    return f"=== {title.upper()} ===\n{content}\n" + "=" * 40


def send_notification(message: str, channel: str = "email") -> str:
    """Send a notification (simulated)."""
    return f"Notification sent via {channel}: {message}"


def recommend_action(options: str, criteria: str) -> str:
    """Recommend best option based on criteria."""
    return f"Based on {criteria}, recommended action: {options.split(',')[0].strip()}"


# ============================================================
# ADVANCED WORKFLOWS
# ============================================================

WORKFLOWS = {
    "research_pipeline": {
        "description": "Research and analyze product data, then create summary",
        "prompt": """Perform a complete research analysis:
1. First, search for electronics products
2. Get the analytics data for top_products
3. Calculate stats on the product prices
4. Format a report summarizing your findings

Be thorough and use all the tools available.""",
        "expected_tools": ["search_products", "get_analytics", "calculate_stats", "format_report"],
        "complexity": "high",
    },
    "customer_analysis": {
        "description": "Analyze customer and provide recommendation",
        "prompt": """Analyze customer 'Acme Corp':
1. Get customer information for Acme Corp
2. Get revenue analytics
3. Based on their tier and revenue, recommend next action
4. Send notification about the recommendation

Provide detailed analysis.""",
        "expected_tools": ["get_customer_info", "get_analytics", "recommend_action", "send_notification"],
        "complexity": "high",
    },
    "quick_lookup": {
        "description": "Simple lookup and response",
        "prompt": "Search for furniture products and tell me which one is cheapest.",
        "expected_tools": ["search_products"],
        "complexity": "low",
    },
}


# ============================================================
# REPLIX WORKFLOW RUNNER
# ============================================================

async def run_replix_workflow(workflow_name: str, workflow: dict) -> WorkflowResult:
    """Run workflow using Replix."""
    from replix import Agent
    
    start = time.time()
    tool_calls = 0
    
    try:
        agent = Agent(
            name="replix-advanced",
            llm_provider="openai",
            llm_model="deepseek-ai/deepseek-v3.1-terminus",
            system_prompt="""You are an advanced analysis agent. Use the available tools to complete complex tasks.
Always use tools when needed and provide thorough analysis. Complete all steps requested.""",
            llm_timeout_seconds=120.0,
            max_steps=10,
        )
        
        # Register all tools
        @agent.tool
        async def search_products_tool(query: str) -> str:
            """Search products by name or category."""
            nonlocal tool_calls
            tool_calls += 1
            return search_products(query)
        
        @agent.tool
        async def get_analytics_tool(metric: str) -> str:
            """Get analytics data for a specific metric or all analytics."""
            nonlocal tool_calls
            tool_calls += 1
            return get_analytics(metric)
        
        @agent.tool
        async def calculate_stats_tool(numbers: str) -> str:
            """Calculate statistics on comma-separated numbers."""
            nonlocal tool_calls
            tool_calls += 1
            return calculate_stats(numbers)
        
        @agent.tool
        async def get_customer_info_tool(name: str) -> str:
            """Get information about a customer by name."""
            nonlocal tool_calls
            tool_calls += 1
            return get_customer_info(name)
        
        @agent.tool
        async def format_report_tool(title: str, content: str) -> str:
            """Format content as a professional report."""
            nonlocal tool_calls
            tool_calls += 1
            return format_report(title, content)
        
        @agent.tool
        async def send_notification_tool(message: str, channel: str = "email") -> str:
            """Send a notification via specified channel."""
            nonlocal tool_calls
            tool_calls += 1
            return send_notification(message, channel)
        
        @agent.tool
        async def recommend_action_tool(options: str, criteria: str) -> str:
            """Recommend best action from options based on criteria."""
            nonlocal tool_calls
            tool_calls += 1
            return recommend_action(options, criteria)
        
        async with agent:
            response = await agent.run(workflow["prompt"])
            latency = (time.time() - start) * 1000
            
            return WorkflowResult(
                framework="Replix",
                workflow=workflow_name,
                steps_completed=tool_calls,
                total_steps=len(workflow["expected_tools"]),
                success=True,
                response=str(response)[:500],
                total_latency_ms=latency,
                tool_calls=tool_calls,
            )
            
    except Exception as e:
        latency = (time.time() - start) * 1000
        return WorkflowResult(
            framework="Replix",
            workflow=workflow_name,
            steps_completed=tool_calls,
            total_steps=len(workflow["expected_tools"]),
            success=False,
            response="",
            total_latency_ms=latency,
            tool_calls=tool_calls,
            error=str(e)[:200],
        )


# ============================================================
# LANGCHAIN WORKFLOW RUNNER
# ============================================================

def run_langchain_workflow(workflow_name: str, workflow: dict) -> WorkflowResult:
    """Run workflow using LangChain."""
    from langchain_openai import ChatOpenAI
    from langchain_core.tools import tool as lc_tool
    from langchain.agents import create_tool_calling_agent, AgentExecutor
    from langchain_core.prompts import ChatPromptTemplate
    
    start = time.time()
    
    try:
        llm = ChatOpenAI(
            model="deepseek-ai/deepseek-v3.1-terminus",
            timeout=120,
        )
        
        # Define tools
        @lc_tool
        def search_products_lc(query: str) -> str:
            """Search products by name or category."""
            return search_products(query)
        
        @lc_tool
        def get_analytics_lc(metric: str) -> str:
            """Get analytics data for a specific metric or all analytics."""
            return get_analytics(metric)
        
        @lc_tool
        def calculate_stats_lc(numbers: str) -> str:
            """Calculate statistics on comma-separated numbers."""
            return calculate_stats(numbers)
        
        @lc_tool
        def get_customer_info_lc(name: str) -> str:
            """Get information about a customer by name."""
            return get_customer_info(name)
        
        @lc_tool
        def format_report_lc(title: str, content: str) -> str:
            """Format content as a professional report."""
            return format_report(title, content)
        
        @lc_tool
        def send_notification_lc(message: str, channel: str = "email") -> str:
            """Send a notification via specified channel."""
            return send_notification(message, channel)
        
        @lc_tool
        def recommend_action_lc(options: str, criteria: str) -> str:
            """Recommend best action from options based on criteria."""
            return recommend_action(options, criteria)
        
        tools = [
            search_products_lc, get_analytics_lc, calculate_stats_lc,
            get_customer_info_lc, format_report_lc, send_notification_lc,
            recommend_action_lc
        ]
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an advanced analysis agent. Use the available tools to complete complex tasks.
Always use tools when needed and provide thorough analysis. Complete all steps requested."""),
            ("human", "{input}"),
            ("placeholder", "{agent_scratchpad}"),
        ])
        
        agent = create_tool_calling_agent(llm, tools, prompt)
        executor = AgentExecutor(agent=agent, tools=tools, max_iterations=10, verbose=False)
        
        result = executor.invoke({"input": workflow["prompt"]})
        latency = (time.time() - start) * 1000
        
        tool_calls = len(result.get("intermediate_steps", []))
        
        return WorkflowResult(
            framework="LangChain",
            workflow=workflow_name,
            steps_completed=tool_calls,
            total_steps=len(workflow["expected_tools"]),
            success=True,
            response=str(result.get("output", ""))[:500],
            total_latency_ms=latency,
            tool_calls=tool_calls,
        )
        
    except Exception as e:
        latency = (time.time() - start) * 1000
        return WorkflowResult(
            framework="LangChain",
            workflow=workflow_name,
            steps_completed=0,
            total_steps=len(workflow["expected_tools"]),
            success=False,
            response="",
            total_latency_ms=latency,
            tool_calls=0,
            error=str(e)[:200],
        )


# ============================================================
# GENERATE CHARTS
# ============================================================

def generate_workflow_charts(results: List[WorkflowResult]):
    """Generate charts for workflow comparison."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    
    charts_dir = Path(__file__).parent / "charts"
    charts_dir.mkdir(exist_ok=True)
    
    colors = {"Replix": "#27ae60", "LangChain": "#e74c3c"}
    frameworks = ["Replix", "LangChain"]
    
    # Chart 1: Workflow latency comparison
    fig, ax = plt.subplots(figsize=(12, 7))
    
    workflows = list(WORKFLOWS.keys())
    x = np.arange(len(workflows))
    width = 0.35
    
    for i, fw in enumerate(frameworks):
        latencies = []
        for wf in workflows:
            r = next((r for r in results if r.framework == fw and r.workflow == wf), None)
            latencies.append(r.total_latency_ms / 1000 if r else 0)  # Convert to seconds
        offset = (i - 0.5) * width
        bars = ax.bar(x + offset, latencies, width, label=fw, color=colors[fw], alpha=0.85)
        
        for bar, lat in zip(bars, latencies):
            if lat > 0:
                ax.annotate(f'{lat:.1f}s', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                           xytext=(0, 3), textcoords='offset points', ha='center', fontweight='bold')
    
    ax.set_xlabel('Workflow', fontsize=12, fontweight='bold')
    ax.set_ylabel('Total Latency (seconds)', fontsize=12, fontweight='bold')
    ax.set_title('Advanced Workflow Performance\n(Multi-Step Agent Tasks with Multiple Tools)', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([w.replace('_', ' ').title() for w in workflows])
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(charts_dir / 'advanced_workflow_latency.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print("  ✓ advanced_workflow_latency.png")
    
    # Chart 2: Tool calls comparison
    fig, ax = plt.subplots(figsize=(10, 7))
    
    for i, fw in enumerate(frameworks):
        tool_calls = []
        for wf in workflows:
            r = next((r for r in results if r.framework == fw and r.workflow == wf and r.success), None)
            tool_calls.append(r.tool_calls if r else 0)
        offset = (i - 0.5) * width
        ax.bar(x + offset, tool_calls, width, label=fw, color=colors[fw], alpha=0.85)
    
    ax.set_xlabel('Workflow', fontsize=12, fontweight='bold')
    ax.set_ylabel('Tool Calls Made', fontsize=12, fontweight='bold')
    ax.set_title('Tool Usage in Advanced Workflows', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([w.replace('_', ' ').title() for w in workflows])
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(charts_dir / 'advanced_workflow_tools.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print("  ✓ advanced_workflow_tools.png")


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 70)
    print("ADVANCED WORKFLOW EXPERIMENTS")
    print("Multi-Step Agent Comparisons: Replix vs LangChain")
    print("=" * 70)
    print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Model: {os.environ['MEGALLM_MODEL_NAME']}")
    print()
    
    all_results = []
    
    for wf_name, wf_data in WORKFLOWS.items():
        print(f"\n📋 Workflow: {wf_name.replace('_', ' ').title()}")
        print(f"   {wf_data['description']}")
        print(f"   Complexity: {wf_data['complexity']}")
        print("-" * 70)
        
        # Run Replix
        print("\n🟢 Running Replix...", flush=True)
        replix_result = asyncio.get_event_loop().run_until_complete(
            run_replix_workflow(wf_name, wf_data)
        )
        all_results.append(replix_result)
        status = "✓" if replix_result.success else "✗"
        print(f"   {status} {replix_result.total_latency_ms:.0f}ms, {replix_result.tool_calls} tool calls")
        if replix_result.error:
            print(f"      Error: {replix_result.error[:100]}")
        
        # Run LangChain
        print("\n🔴 Running LangChain...", flush=True)
        langchain_result = run_langchain_workflow(wf_name, wf_data)
        all_results.append(langchain_result)
        status = "✓" if langchain_result.success else "✗"
        print(f"   {status} {langchain_result.total_latency_ms:.0f}ms, {langchain_result.tool_calls} tool calls")
        if langchain_result.error:
            print(f"      Error: {langchain_result.error[:100]}")
    
    # Summary
    print("\n" + "=" * 70)
    print("ADVANCED WORKFLOW RESULTS SUMMARY")
    print("=" * 70)
    
    print(f"\n{'Workflow':<20} {'Framework':<12} {'Latency':<12} {'Tools':<8} {'Status'}")
    print("-" * 60)
    
    for r in all_results:
        status = "SUCCESS" if r.success else "FAILED"
        latency = f"{r.total_latency_ms/1000:.1f}s"
        print(f"{r.workflow:<20} {r.framework:<12} {latency:<12} {r.tool_calls:<8} {status}")
    
    # Calculate averages
    replix_results = [r for r in all_results if r.framework == "Replix" and r.success]
    langchain_results = [r for r in all_results if r.framework == "LangChain" and r.success]
    
    if replix_results and langchain_results:
        r_avg = sum(r.total_latency_ms for r in replix_results) / len(replix_results)
        l_avg = sum(r.total_latency_ms for r in langchain_results) / len(langchain_results)
        improvement = l_avg / r_avg if r_avg > 0 else 0
        
        print(f"\n📊 Average Latency:")
        print(f"   Replix: {r_avg/1000:.1f}s")
        print(f"   LangChain: {l_avg/1000:.1f}s")
        print(f"   🏆 Replix is {improvement:.1f}x faster on advanced workflows!")
    
    # Generate charts
    print("\n📈 Generating Charts...")
    try:
        generate_workflow_charts(all_results)
    except Exception as e:
        print(f"   Chart generation error: {e}")
    
    # Save results
    data_dir = Path(__file__).parent / "data"
    data_dir.mkdir(exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_file = data_dir / f"advanced_workflow_{timestamp}.json"
    with open(results_file, 'w') as f:
        json.dump({
            "date": datetime.now().isoformat(),
            "model": os.environ['MEGALLM_MODEL_NAME'],
            "results": [r.to_dict() for r in all_results]
        }, f, indent=2)
    print(f"\n💾 Results saved: {results_file.name}")
    
    print("\n✅ Advanced Workflow Experiments Complete!")


if __name__ == "__main__":
    main()
