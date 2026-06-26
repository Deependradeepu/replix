#!/usr/bin/env python3
"""
Real-World Production Use Cases
================================

Complex, realistic scenarios that test agent capabilities at scale:

1. **Research Assistant** - Multi-source research with synthesis
2. **DevOps Assistant** - System health check and troubleshooting
3. **Financial Analyst** - Multi-step data analysis and reporting
4. **Content Creator** - Research, outline, and write content

All use REAL APIs where possible (GitHub, PyPI, npm, HN, etc.)
"""

import asyncio
import json
import os
import sys
import time
import urllib.request
import urllib.parse
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Any

# Configure Mistral
os.environ["MISTRAL_API_KEY"] = os.environ.get("MISTRAL_API_KEY", "")
os.environ["OPENAI_API_KEY"] = os.environ["MISTRAL_API_KEY"]
os.environ["OPENAI_BASE_URL"] = "https://api.mistral.ai/v1"
ACTIVE_MODEL = "mistral-small-2506"

sys.path.insert(0, str(Path(__file__).parent.parent))


@dataclass
class RealWorldResult:
    """Result from a real-world use case."""
    framework: str
    use_case: str
    success: bool
    response: str
    tool_calls: int
    latency_ms: float
    steps_completed: int
    total_steps: int
    error: str = ""


# =============================================================================
# REAL API TOOLS
# =============================================================================

def fetch_github_repo(owner: str, repo: str) -> str:
    """Fetch GitHub repository details."""
    try:
        url = f"https://api.github.com/repos/{owner}/{repo}"
        req = urllib.request.Request(url, headers={"User-Agent": "BenchmarkBot/1.0"})
        with urllib.request.urlopen(req, timeout=15) as response:
            data = json.loads(response.read().decode())
            return json.dumps({
                "name": data["full_name"],
                "description": data.get("description", "")[:200],
                "stars": data["stargazers_count"],
                "forks": data["forks_count"],
                "language": data.get("language"),
                "open_issues": data["open_issues_count"],
                "created_at": data["created_at"][:10],
                "last_push": data["pushed_at"][:10],
                "topics": data.get("topics", [])[:5],
            }, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e)})


def fetch_github_issues(owner: str, repo: str, state: str = "open") -> str:
    """Fetch recent GitHub issues."""
    try:
        url = f"https://api.github.com/repos/{owner}/{repo}/issues?state={state}&per_page=5"
        req = urllib.request.Request(url, headers={"User-Agent": "BenchmarkBot/1.0"})
        with urllib.request.urlopen(req, timeout=15) as response:
            data = json.loads(response.read().decode())
            issues = [{
                "number": issue["number"],
                "title": issue["title"][:80],
                "state": issue["state"],
                "comments": issue["comments"],
                "created": issue["created_at"][:10],
            } for issue in data[:5]]
            return json.dumps({"issues": issues, "count": len(issues)}, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e)})


def fetch_github_releases(owner: str, repo: str) -> str:
    """Fetch latest GitHub releases."""
    try:
        url = f"https://api.github.com/repos/{owner}/{repo}/releases?per_page=3"
        req = urllib.request.Request(url, headers={"User-Agent": "BenchmarkBot/1.0"})
        with urllib.request.urlopen(req, timeout=15) as response:
            data = json.loads(response.read().decode())
            releases = [{
                "tag": r.get("tag_name"),
                "name": r.get("name", "")[:50],
                "date": r.get("published_at", "")[:10],
                "prerelease": r.get("prerelease", False),
            } for r in data[:3]]
            return json.dumps({"releases": releases}, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e)})


def fetch_pypi_package(package: str) -> str:
    """Fetch Python package info from PyPI."""
    try:
        url = f"https://pypi.org/pypi/{package}/json"
        with urllib.request.urlopen(url, timeout=15) as response:
            data = json.loads(response.read().decode())
            info = data["info"]
            return json.dumps({
                "name": info["name"],
                "version": info["version"],
                "summary": info.get("summary", "")[:200],
                "author": info.get("author"),
                "license": info.get("license"),
                "requires_python": info.get("requires_python"),
                "downloads": "N/A",  # Not in API anymore
                "project_urls": list(info.get("project_urls", {}).keys())[:3],
            }, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e)})


def fetch_npm_package(package: str) -> str:
    """Fetch npm package info."""
    try:
        url = f"https://registry.npmjs.org/{package}"
        with urllib.request.urlopen(url, timeout=15) as response:
            data = json.loads(response.read().decode())
            latest = data.get("dist-tags", {}).get("latest", "unknown")
            latest_info = data.get("versions", {}).get(latest, {})
            return json.dumps({
                "name": data["name"],
                "version": latest,
                "description": data.get("description", "")[:200],
                "license": latest_info.get("license"),
                "maintainers": len(data.get("maintainers", [])),
                "dependencies": len(latest_info.get("dependencies", {})),
            }, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e)})


def fetch_hacker_news(category: str = "top", limit: int = 5) -> str:
    """Fetch Hacker News stories."""
    try:
        cat_map = {"top": "topstories", "new": "newstories", "best": "beststories"}
        url = f"https://hacker-news.firebaseio.com/v0/{cat_map.get(category, 'topstories')}.json"
        with urllib.request.urlopen(url, timeout=10) as response:
            story_ids = json.loads(response.read().decode())[:limit]
        
        stories = []
        for sid in story_ids:
            story_url = f"https://hacker-news.firebaseio.com/v0/item/{sid}.json"
            with urllib.request.urlopen(story_url, timeout=10) as response:
                story = json.loads(response.read().decode())
                stories.append({
                    "title": story.get("title", "")[:80],
                    "score": story.get("score", 0),
                    "comments": story.get("descendants", 0),
                    "url": story.get("url", "")[:100],
                    "by": story.get("by"),
                })
        return json.dumps({"stories": stories, "category": category}, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e)})


def calculate(expression: str) -> str:
    """Safe calculator."""
    try:
        allowed = {"__builtins__": {}, "abs": abs, "round": round, "min": min, "max": max, "sum": sum}
        result = eval(expression, allowed)
        return json.dumps({"expression": expression, "result": result})
    except Exception as e:
        return json.dumps({"error": str(e)})


def get_current_datetime() -> str:
    """Get current date and time."""
    now = datetime.now()
    return json.dumps({
        "date": now.strftime("%Y-%m-%d"),
        "time": now.strftime("%H:%M:%S"),
        "weekday": now.strftime("%A"),
        "timestamp": now.isoformat(),
    })


def save_report(title: str, content: str, category: str = "general") -> str:
    """Save a report (simulated)."""
    return json.dumps({
        "status": "saved",
        "id": f"report_{int(time.time())}",
        "title": title,
        "category": category,
        "length": len(content),
    })


def compare_numbers(numbers: str) -> str:
    """Compare and analyze a list of numbers."""
    try:
        nums = [float(n.strip()) for n in numbers.split(",")]
        return json.dumps({
            "count": len(nums),
            "min": min(nums),
            "max": max(nums),
            "sum": sum(nums),
            "average": sum(nums) / len(nums),
            "range": max(nums) - min(nums),
        })
    except Exception as e:
        return json.dumps({"error": str(e)})


# =============================================================================
# REAL-WORLD USE CASES
# =============================================================================

USE_CASES = {
    "research_assistant": {
        "name": "AI Framework Research",
        "description": "Research and compare AI/ML frameworks with real data",
        "prompt": """You are a senior AI researcher. Perform comprehensive research:

1. Get GitHub info for 'pytorch/pytorch' and 'tensorflow/tensorflow'
2. Check their recent releases
3. Get their open issue counts
4. Get PyPI info for 'torch' and 'tensorflow'
5. Calculate the ratio of stars between PyTorch and TensorFlow
6. Save a research report summarizing your findings

Provide a detailed comparison with data-backed insights.""",
        "expected_steps": 7,
        "expected_tools": ["fetch_github_repo", "fetch_github_releases", "fetch_github_issues", 
                          "fetch_pypi_package", "calculate", "save_report"],
    },
    
    "devops_assistant": {
        "name": "Open Source Health Check",
        "description": "Analyze health metrics of open source projects",
        "prompt": """You are a DevOps engineer evaluating open source dependencies. Analyze:

1. Check GitHub health for 'expressjs/express' (stars, issues, last push)
2. Check npm package info for 'express'
3. Check GitHub health for 'fastify/fastify' 
4. Check npm package info for 'fastify'
5. Compare their stars and calculate the difference
6. Check their open issues
7. Provide a health assessment and recommendation

Which framework would you recommend for a new Node.js project?""",
        "expected_steps": 7,
        "expected_tools": ["fetch_github_repo", "fetch_npm_package", "fetch_github_issues", "calculate"],
    },
    
    "financial_analyst": {
        "name": "Tech Ecosystem Analysis",
        "description": "Analyze tech ecosystem metrics and trends",
        "prompt": """You are a tech industry analyst. Create a market analysis:

1. Get current date and time for the report header
2. Fetch top 5 Hacker News stories to understand current tech trends
3. Research 'vercel/next.js' on GitHub (it's a trending framework)
4. Get npm info for 'next'
5. Research 'sveltejs/svelte' on GitHub
6. Get npm info for 'svelte'
7. Calculate the combined stars of Next.js and Svelte
8. Save an analysis report with your findings

Include specific numbers and identify emerging patterns.""",
        "expected_steps": 8,
        "expected_tools": ["get_current_datetime", "fetch_hacker_news", "fetch_github_repo", 
                          "fetch_npm_package", "calculate", "save_report"],
    },
    
    "content_creator": {
        "name": "Tech Blog Research",
        "description": "Research and prepare content for a tech blog post",
        "prompt": """You are a tech content writer preparing a blog post about Python web frameworks.

1. Get the current date for the article
2. Research 'pallets/flask' on GitHub
3. Get PyPI info for 'flask'
4. Research 'tiangolo/fastapi' on GitHub  
5. Get PyPI info for 'fastapi'
6. Check recent Flask releases
7. Check recent FastAPI releases
8. Compare their GitHub stars (calculate ratio and difference)
9. Save a blog outline with your research findings

Create an engaging narrative with real data points.""",
        "expected_steps": 9,
        "expected_tools": ["get_current_datetime", "fetch_github_repo", "fetch_pypi_package",
                          "fetch_github_releases", "calculate", "save_report"],
    },
}


# =============================================================================
# REPLIX RUNNER
# =============================================================================

async def run_replix(use_case: dict) -> RealWorldResult:
    """Run use case with Replix."""
    from replix import Agent
    
    tool_calls = [0]
    steps = [0]
    start = time.time()
    
    try:
        agent = Agent(
            name="realworld-agent",
            llm_provider="openai",
            llm_model=ACTIVE_MODEL,
            system_prompt="You are an expert assistant. Use tools to gather real data and provide thorough analysis.",
            llm_timeout_seconds=90.0,
            max_steps=20,
            enable_ledger=False,
        )
        
        @agent.tool()
        async def github_repo(owner: str, repo: str) -> str:
            """Get GitHub repository info. Args: owner (str), repo (str)"""
            tool_calls[0] += 1
            return fetch_github_repo(owner, repo)
        
        @agent.tool()
        async def github_issues(owner: str, repo: str, state: str = "open") -> str:
            """Get GitHub issues. Args: owner (str), repo (str), state (str, default 'open')"""
            tool_calls[0] += 1
            return fetch_github_issues(owner, repo, state)
        
        @agent.tool()
        async def github_releases(owner: str, repo: str) -> str:
            """Get GitHub releases. Args: owner (str), repo (str)"""
            tool_calls[0] += 1
            return fetch_github_releases(owner, repo)
        
        @agent.tool()
        async def pypi_package(package: str) -> str:
            """Get PyPI package info. Args: package (str)"""
            tool_calls[0] += 1
            return fetch_pypi_package(package)
        
        @agent.tool()
        async def npm_package(package: str) -> str:
            """Get npm package info. Args: package (str)"""
            tool_calls[0] += 1
            return fetch_npm_package(package)
        
        @agent.tool()
        async def hacker_news(category: str = "top", limit: int = 5) -> str:
            """Get Hacker News stories. Args: category ('top'/'new'/'best'), limit (int)"""
            tool_calls[0] += 1
            return fetch_hacker_news(category, limit)
        
        @agent.tool()
        async def calc(expression: str) -> str:
            """Calculate expression. Args: expression (str)"""
            tool_calls[0] += 1
            return calculate(expression)
        
        @agent.tool()
        async def current_datetime() -> str:
            """Get current date and time."""
            tool_calls[0] += 1
            return get_current_datetime()
        
        @agent.tool()
        async def save_to_report(title: str, content: str, category: str = "analysis") -> str:
            """Save report. Args: title (str), content (str), category (str)"""
            tool_calls[0] += 1
            return save_report(title, content, category)
        
        async with agent:
            response = await agent.run(use_case["prompt"])
        
        latency = (time.time() - start) * 1000
        
        return RealWorldResult(
            framework="Replix",
            use_case=use_case["name"],
            success=True,
            response=str(response)[:1500],
            tool_calls=tool_calls[0],
            latency_ms=latency,
            steps_completed=tool_calls[0],
            total_steps=use_case["expected_steps"],
        )
        
    except Exception as e:
        return RealWorldResult(
            framework="Replix",
            use_case=use_case["name"],
            success=False,
            response="",
            tool_calls=tool_calls[0],
            latency_ms=(time.time() - start) * 1000,
            steps_completed=tool_calls[0],
            total_steps=use_case["expected_steps"],
            error=str(e)[:200],
        )


# =============================================================================
# LANGCHAIN RUNNER
# =============================================================================

def run_langchain(use_case: dict) -> RealWorldResult:
    """Run use case with LangChain."""
    tool_calls = [0]
    start = time.time()
    
    try:
        from langchain_openai import ChatOpenAI
        from langchain_core.tools import tool as lc_tool
        from langchain.agents import create_tool_calling_agent, AgentExecutor
        from langchain_core.prompts import ChatPromptTemplate
        
        llm = ChatOpenAI(model=ACTIVE_MODEL, timeout=90)
        
        @lc_tool
        def github_repo(owner: str, repo: str) -> str:
            """Get GitHub repository info."""
            tool_calls[0] += 1
            return fetch_github_repo(owner, repo)
        
        @lc_tool
        def github_issues(owner: str, repo: str, state: str = "open") -> str:
            """Get GitHub issues."""
            tool_calls[0] += 1
            return fetch_github_issues(owner, repo, state)
        
        @lc_tool
        def github_releases(owner: str, repo: str) -> str:
            """Get GitHub releases."""
            tool_calls[0] += 1
            return fetch_github_releases(owner, repo)
        
        @lc_tool
        def pypi_package(package: str) -> str:
            """Get PyPI package info."""
            tool_calls[0] += 1
            return fetch_pypi_package(package)
        
        @lc_tool
        def npm_package(package: str) -> str:
            """Get npm package info."""
            tool_calls[0] += 1
            return fetch_npm_package(package)
        
        @lc_tool
        def hacker_news(category: str = "top", limit: int = 5) -> str:
            """Get Hacker News stories."""
            tool_calls[0] += 1
            return fetch_hacker_news(category, limit)
        
        @lc_tool
        def calc(expression: str) -> str:
            """Calculate expression."""
            tool_calls[0] += 1
            return calculate(expression)
        
        @lc_tool
        def current_datetime() -> str:
            """Get current date and time."""
            tool_calls[0] += 1
            return get_current_datetime()
        
        @lc_tool
        def save_to_report(title: str, content: str, category: str = "analysis") -> str:
            """Save report."""
            tool_calls[0] += 1
            return save_report(title, content, category)
        
        tools = [github_repo, github_issues, github_releases, pypi_package, 
                 npm_package, hacker_news, calc, current_datetime, save_to_report]
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are an expert assistant. Use tools to gather real data and provide thorough analysis."),
            ("human", "{input}"),
            ("placeholder", "{agent_scratchpad}"),
        ])
        
        agent = create_tool_calling_agent(llm, tools, prompt)
        executor = AgentExecutor(agent=agent, tools=tools, max_iterations=20, verbose=False)
        
        result = executor.invoke({"input": use_case["prompt"]})
        response = str(result.get("output", ""))
        
        latency = (time.time() - start) * 1000
        
        return RealWorldResult(
            framework="LangChain",
            use_case=use_case["name"],
            success=True,
            response=response[:1500],
            tool_calls=tool_calls[0],
            latency_ms=latency,
            steps_completed=tool_calls[0],
            total_steps=use_case["expected_steps"],
        )
        
    except Exception as e:
        return RealWorldResult(
            framework="LangChain",
            use_case=use_case["name"],
            success=False,
            response="",
            tool_calls=tool_calls[0],
            latency_ms=(time.time() - start) * 1000,
            steps_completed=tool_calls[0],
            total_steps=use_case["expected_steps"],
            error=str(e)[:200],
        )


# =============================================================================
# LLAMAINDEX RUNNER
# =============================================================================

async def run_llamaindex(use_case: dict) -> RealWorldResult:
    """Run use case with LlamaIndex."""
    tool_calls = [0]
    start = time.time()
    
    try:
        from llama_index.core.tools import FunctionTool
        from llama_index.core.agent import ReActAgent
        from llama_index.llms.openai_like import OpenAILike
        
        llm = OpenAILike(
            model=ACTIVE_MODEL,
            api_key=os.environ["OPENAI_API_KEY"],
            api_base=os.environ["OPENAI_BASE_URL"],
            timeout=90,
            is_chat_model=True,
        )
        
        def li_github_repo(owner: str, repo: str) -> str:
            """Get GitHub repository info."""
            tool_calls[0] += 1
            return fetch_github_repo(owner, repo)
        
        def li_github_issues(owner: str, repo: str, state: str = "open") -> str:
            """Get GitHub issues."""
            tool_calls[0] += 1
            return fetch_github_issues(owner, repo, state)
        
        def li_github_releases(owner: str, repo: str) -> str:
            """Get GitHub releases."""
            tool_calls[0] += 1
            return fetch_github_releases(owner, repo)
        
        def li_pypi_package(package: str) -> str:
            """Get PyPI package info."""
            tool_calls[0] += 1
            return fetch_pypi_package(package)
        
        def li_npm_package(package: str) -> str:
            """Get npm package info."""
            tool_calls[0] += 1
            return fetch_npm_package(package)
        
        def li_hacker_news(category: str = "top", limit: int = 5) -> str:
            """Get Hacker News stories."""
            tool_calls[0] += 1
            return fetch_hacker_news(category, limit)
        
        def li_calc(expression: str) -> str:
            """Calculate expression."""
            tool_calls[0] += 1
            return calculate(expression)
        
        def li_current_datetime() -> str:
            """Get current date and time."""
            tool_calls[0] += 1
            return get_current_datetime()
        
        def li_save_report(title: str, content: str, category: str = "analysis") -> str:
            """Save report."""
            tool_calls[0] += 1
            return save_report(title, content, category)
        
        tools = [
            FunctionTool.from_defaults(fn=li_github_repo, name="github_repo"),
            FunctionTool.from_defaults(fn=li_github_issues, name="github_issues"),
            FunctionTool.from_defaults(fn=li_github_releases, name="github_releases"),
            FunctionTool.from_defaults(fn=li_pypi_package, name="pypi_package"),
            FunctionTool.from_defaults(fn=li_npm_package, name="npm_package"),
            FunctionTool.from_defaults(fn=li_hacker_news, name="hacker_news"),
            FunctionTool.from_defaults(fn=li_calc, name="calc"),
            FunctionTool.from_defaults(fn=li_current_datetime, name="current_datetime"),
            FunctionTool.from_defaults(fn=li_save_report, name="save_to_report"),
        ]
        
        agent = ReActAgent(
            llm=llm,
            tools=tools,
            system_prompt="You are an expert assistant. Use tools to gather real data and provide thorough analysis.",
            verbose=False,
            timeout=90,
        )
        
        response = await agent.run(user_msg=use_case["prompt"])
        
        latency = (time.time() - start) * 1000
        
        return RealWorldResult(
            framework="LlamaIndex",
            use_case=use_case["name"],
            success=True,
            response=str(response)[:1500],
            tool_calls=tool_calls[0],
            latency_ms=latency,
            steps_completed=tool_calls[0],
            total_steps=use_case["expected_steps"],
        )
        
    except Exception as e:
        return RealWorldResult(
            framework="LlamaIndex",
            use_case=use_case["name"],
            success=False,
            response="",
            tool_calls=tool_calls[0],
            latency_ms=(time.time() - start) * 1000,
            steps_completed=tool_calls[0],
            total_steps=use_case["expected_steps"],
            error=str(e)[:200],
        )


# =============================================================================
# MAIN
# =============================================================================

async def main():
    print("=" * 75)
    print("REAL-WORLD PRODUCTION USE CASES")
    print("Complex Multi-Step Agent Workflows with Real APIs")
    print("=" * 75)
    print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Model: {ACTIVE_MODEL}")
    print(f"Use Cases: {len(USE_CASES)}")
    print()
    
    all_results = []
    
    for uc_key, uc_data in USE_CASES.items():
        print(f"\n{'='*75}")
        print(f"📋 {uc_data['name']}")
        print(f"   {uc_data['description']}")
        print(f"   Expected steps: {uc_data['expected_steps']}")
        print("-" * 75)
        
        # Run Replix
        print("  🟢 Replix...", end=" ", flush=True)
        replix_result = await run_replix(uc_data)
        all_results.append(replix_result)
        status = "✓" if replix_result.success else "✗"
        print(f"{status} {replix_result.latency_ms/1000:.1f}s, {replix_result.tool_calls} tools ({replix_result.steps_completed}/{replix_result.total_steps} steps)")
        if replix_result.error:
            print(f"      Error: {replix_result.error[:70]}")
        
        # Run LangChain
        print("  🔴 LangChain...", end=" ", flush=True)
        langchain_result = run_langchain(uc_data)
        all_results.append(langchain_result)
        status = "✓" if langchain_result.success else "✗"
        print(f"{status} {langchain_result.latency_ms/1000:.1f}s, {langchain_result.tool_calls} tools ({langchain_result.steps_completed}/{langchain_result.total_steps} steps)")
        if langchain_result.error:
            print(f"      Error: {langchain_result.error[:70]}")
        
        # Run LlamaIndex
        print("  🔵 LlamaIndex...", end=" ", flush=True)
        llamaindex_result = await run_llamaindex(uc_data)
        all_results.append(llamaindex_result)
        status = "✓" if llamaindex_result.success else "✗"
        print(f"{status} {llamaindex_result.latency_ms/1000:.1f}s, {llamaindex_result.tool_calls} tools ({llamaindex_result.steps_completed}/{llamaindex_result.total_steps} steps)")
        if llamaindex_result.error:
            print(f"      Error: {llamaindex_result.error[:70]}")
    
    # Summary
    print("\n" + "=" * 75)
    print("RESULTS SUMMARY")
    print("=" * 75)
    
    for fw in ["Replix", "LangChain", "LlamaIndex"]:
        fw_results = [r for r in all_results if r.framework == fw]
        successes = sum(1 for r in fw_results if r.success)
        total_tools = sum(r.tool_calls for r in fw_results)
        avg_latency = sum(r.latency_ms for r in fw_results) / len(fw_results)
        
        print(f"\n{fw}:")
        print(f"  Success Rate:  {successes}/{len(fw_results)} ({100*successes/len(fw_results):.0f}%)")
        print(f"  Total Tools:   {total_tools}")
        print(f"  Avg Latency:   {avg_latency/1000:.1f}s")
    
    # Save results
    data_dir = Path(__file__).parent / "data"
    data_dir.mkdir(exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_file = data_dir / f"realworld_results_{timestamp}.json"
    
    with open(results_file, 'w') as f:
        json.dump({
            "date": datetime.now().isoformat(),
            "model": ACTIVE_MODEL,
            "results": [asdict(r) for r in all_results]
        }, f, indent=2)
    
    print(f"\n💾 Results saved: {results_file.name}")
    print("\n✅ Real-World Benchmarks Complete!")


if __name__ == "__main__":
    asyncio.run(main())
