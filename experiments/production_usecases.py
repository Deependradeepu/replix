#!/usr/bin/env python3
"""
Production Use Case Experiments
===============================

Real production workflows with actual API calls (no simulation):
1. Web Search + Analysis - Real search API
2. Code Assistant - Real code analysis
3. Data Extraction - Real JSON/API processing

Compares all 3 frameworks: Replix, LangChain, LlamaIndex
Uses MegaLLM API for LLM calls.
"""

import asyncio
import json
import os
import sys
import time
import urllib.request
import urllib.parse
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any

# =============================================================================
# LLM PROVIDER CONFIGURATION
# =============================================================================
# Available providers - uncomment the one you want to use

# --- MISTRAL (ACTIVE) ---
ACTIVE_PROVIDER = "mistral"
os.environ["MISTRAL_API_KEY"] = os.environ.get("MISTRAL_API_KEY", "")
os.environ["MISTRAL_MODEL_NAME"] = "mistral-small-2506"
os.environ["MISTRAL_BASE_URL"] = "https://api.mistral.ai/v1"

# --- OPENROUTER (BACKUP) ---
os.environ["OPENROUTER_API_KEY"] = os.environ.get("OPENROUTER_API_KEY", "")
os.environ["OPENROUTER_MODEL_NAME"] = "openai/gpt-oss-120b"
os.environ["OPENROUTER_BASE_URL"] = "https://openrouter.ai/api/v1"

# Set active provider as OpenAI-compatible endpoint
if ACTIVE_PROVIDER == "mistral":
    os.environ["OPENAI_API_KEY"] = os.environ["MISTRAL_API_KEY"]
    os.environ["OPENAI_BASE_URL"] = os.environ["MISTRAL_BASE_URL"]
    ACTIVE_MODEL = os.environ["MISTRAL_MODEL_NAME"]
else:  # openrouter
    os.environ["OPENAI_API_KEY"] = os.environ["OPENROUTER_API_KEY"]
    os.environ["OPENAI_BASE_URL"] = os.environ["OPENROUTER_BASE_URL"]
    ACTIVE_MODEL = os.environ["OPENROUTER_MODEL_NAME"]

sys.path.insert(0, str(Path(__file__).parent.parent))

# Pre-import frameworks to detect issues early
LANGCHAIN_AVAILABLE = False
LLAMAINDEX_AVAILABLE = False

try:
    import warnings
    warnings.filterwarnings("ignore")
    from langchain_openai import ChatOpenAI
    from langchain_core.tools import tool as lc_tool
    from langchain.agents import create_tool_calling_agent, AgentExecutor
    from langchain_core.prompts import ChatPromptTemplate
    LANGCHAIN_AVAILABLE = True
except Exception as e:
    print(f"⚠️ LangChain import warning: {str(e)[:50]}...")
    LANGCHAIN_AVAILABLE = False

try:
    from llama_index.core.tools import FunctionTool
    from llama_index.core.agent import ReActAgent
    from llama_index.llms.openai_like import OpenAILike
    LLAMAINDEX_AVAILABLE = True
except Exception as e:
    print(f"⚠️ LlamaIndex import error: {str(e)[:50]}...")


@dataclass
class ProductionResult:
    framework: str
    use_case: str
    success: bool
    response: str
    latency_ms: float
    tool_calls: int
    error: str = ""

    def to_dict(self):
        return asdict(self)


# ============================================================
# REAL PRODUCTION TOOLS (No simulation)
# ============================================================

def fetch_github_repo_info(repo: str) -> str:
    """Fetch real GitHub repository information."""
    try:
        url = f"https://api.github.com/repos/{repo}"
        with urllib.request.urlopen(url, timeout=10) as response:
            data = json.loads(response.read().decode())
            return json.dumps({
                "name": data.get("name"),
                "description": data.get("description"),
                "stars": data.get("stargazers_count"),
                "forks": data.get("forks_count"),
                "language": data.get("language"),
                "open_issues": data.get("open_issues_count"),
                "created": data.get("created_at"),
                "url": data.get("html_url"),
            }, indent=2)
    except Exception as e:
        return f"Error fetching repo: {e}"


def fetch_npm_package_info(package: str) -> str:
    """Fetch real npm package information."""
    try:
        url = f"https://registry.npmjs.org/{package}"
        with urllib.request.urlopen(url, timeout=10) as response:
            data = json.loads(response.read().decode())
            latest = data.get("dist-tags", {}).get("latest", "unknown")
            latest_info = data.get("versions", {}).get(latest, {})
            return json.dumps({
                "name": data.get("name"),
                "description": data.get("description"),
                "latest_version": latest,
                "license": latest_info.get("license"),
                "dependencies": list(latest_info.get("dependencies", {}).keys())[:5],
            }, indent=2)
    except Exception as e:
        return f"Error fetching package: {e}"


def fetch_pypi_package_info(package: str) -> str:
    """Fetch real PyPI package information."""
    try:
        url = f"https://pypi.org/pypi/{package}/json"
        with urllib.request.urlopen(url, timeout=10) as response:
            data = json.loads(response.read().decode())
            info = data.get("info", {})
            return json.dumps({
                "name": info.get("name"),
                "version": info.get("version"),
                "summary": info.get("summary"),
                "author": info.get("author"),
                "license": info.get("license"),
                "requires_python": info.get("requires_python"),
                "homepage": info.get("home_page"),
            }, indent=2)
    except Exception as e:
        return f"Error fetching package: {e}"


def fetch_hacker_news_top(limit: int = 5) -> str:
    """Fetch real Hacker News top stories."""
    try:
        url = "https://hacker-news.firebaseio.com/v0/topstories.json"
        with urllib.request.urlopen(url, timeout=10) as response:
            story_ids = json.loads(response.read().decode())[:limit]
        
        stories = []
        for sid in story_ids:
            story_url = f"https://hacker-news.firebaseio.com/v0/item/{sid}.json"
            with urllib.request.urlopen(story_url, timeout=10) as response:
                story = json.loads(response.read().decode())
                stories.append({
                    "title": story.get("title"),
                    "score": story.get("score"),
                    "url": story.get("url", ""),
                    "by": story.get("by"),
                })
        return json.dumps(stories, indent=2)
    except Exception as e:
        return f"Error fetching HN: {e}"


def analyze_json_structure(json_str: str) -> str:
    """Analyze JSON structure and provide statistics."""
    try:
        data = json.loads(json_str) if isinstance(json_str, str) else json_str
        
        def analyze(obj, depth=0):
            if isinstance(obj, dict):
                return {"type": "object", "keys": list(obj.keys()), "key_count": len(obj)}
            elif isinstance(obj, list):
                return {"type": "array", "length": len(obj), "sample_type": type(obj[0]).__name__ if obj else "empty"}
            else:
                return {"type": type(obj).__name__, "value": str(obj)[:50]}
        
        return json.dumps(analyze(data), indent=2)
    except Exception as e:
        return f"Error analyzing JSON: {e}"


def calculate_expression(expr: str) -> str:
    """Calculate a mathematical expression safely."""
    try:
        allowed = {"__builtins__": {}, "abs": abs, "round": round, "min": min, "max": max, "sum": sum, "pow": pow, "len": len}
        result = eval(expr, allowed)
        return f"Result: {result}"
    except Exception as e:
        return f"Error: {e}"


# ============================================================
# USE CASES
# ============================================================

USE_CASES = {
    "github_research": {
        "description": "Research popular GitHub repositories and compare them",
        "prompt": """Research these GitHub repositories and provide analysis:
1. Fetch info for 'langchain-ai/langchain'
2. Fetch info for 'run-llama/llama_index'  
3. Compare their stars, forks, and describe which is more popular

Use the tools to get real data, then provide your analysis.""",
        "expected_tools": ["fetch_github_repo_info"],
    },
    "tech_stack_analysis": {
        "description": "Analyze a tech stack using real package registries",
        "prompt": """Analyze these packages from their official registries:
1. Get PyPI info for 'fastapi'
2. Get npm info for 'express'
3. Compare the two web frameworks and summarize their key differences

Use the tools to fetch real package data.""",
        "expected_tools": ["fetch_pypi_package_info", "fetch_npm_package_info"],
    },
    "news_digest": {
        "description": "Create a digest from real Hacker News stories",
        "prompt": """Create a tech news digest:
1. Fetch the top 5 Hacker News stories
2. Analyze the JSON structure of the results
3. Calculate the average score of the stories
4. Provide a brief summary of today's top tech news

Use the provided tools for each step.""",
        "expected_tools": ["fetch_hacker_news_top", "analyze_json_structure", "calculate_expression"],
    },
}


# ============================================================
# REPLIX RUNNER
# ============================================================

async def run_replix(use_case_name: str, use_case: dict) -> ProductionResult:
    """Run use case with Replix."""
    from replix import Agent
    
    start = time.time()
    tool_calls = [0]
    
    try:
        agent = Agent(
            name="replix-production",
            llm_provider="openai",
            llm_model=ACTIVE_MODEL,  # Use configured model (Mistral or OpenRouter)
            system_prompt="""You are a production assistant. Use the tools to fetch REAL data from APIs.
Always call the tools to get actual data - never make up information.
After getting data, provide thoughtful analysis.""",
            llm_timeout_seconds=60.0,  # Faster timeout
            retry_max_attempts=3,  # Fewer retries
            max_steps=10,
            enable_circuit_breaker=False,
        )
        
        @agent.tool()
        async def get_github_repo(repo: str) -> str:
            """Fetch GitHub repository info. Format: owner/repo (e.g., 'facebook/react')"""
            tool_calls[0] += 1
            return fetch_github_repo_info(repo)
        
        @agent.tool()
        async def get_pypi_package(package: str) -> str:
            """Fetch Python package info from PyPI."""
            tool_calls[0] += 1
            return fetch_pypi_package_info(package)
        
        @agent.tool()
        async def get_npm_package(package: str) -> str:
            """Fetch JavaScript package info from npm."""
            tool_calls[0] += 1
            return fetch_npm_package_info(package)
        
        @agent.tool()
        async def get_hacker_news(limit: int = 5) -> str:
            """Fetch top stories from Hacker News."""
            tool_calls[0] += 1
            return fetch_hacker_news_top(limit)
        
        @agent.tool()
        async def analyze_json(json_string: str) -> str:
            """Analyze the structure of a JSON string."""
            tool_calls[0] += 1
            return analyze_json_structure(json_string)
        
        @agent.tool()
        async def calculate(expression: str) -> str:
            """Calculate a mathematical expression."""
            tool_calls[0] += 1
            return calculate_expression(expression)
        
        async with agent:
            response = await agent.run(use_case["prompt"])
            latency = (time.time() - start) * 1000
            
            return ProductionResult(
                framework="Replix",
                use_case=use_case_name,
                success=True,
                response=str(response)[:800],
                latency_ms=latency,
                tool_calls=tool_calls[0],
            )
            
    except Exception as e:
        latency = (time.time() - start) * 1000
        return ProductionResult(
            framework="Replix",
            use_case=use_case_name,
            success=False,
            response="",
            latency_ms=latency,
            tool_calls=tool_calls[0],
            error=str(e)[:300],
        )


# ============================================================
# LANGCHAIN RUNNER
# ============================================================

def run_langchain(use_case_name: str, use_case: dict) -> ProductionResult:
    """Run use case with LangChain."""
    from langchain_openai import ChatOpenAI
    from langchain_core.tools import tool as lc_tool
    from langchain.agents import create_tool_calling_agent, AgentExecutor
    from langchain_core.prompts import ChatPromptTemplate
    
    start = time.time()
    
    if not LANGCHAIN_AVAILABLE:
        return ProductionResult(
            framework="LangChain",
            use_case=use_case_name,
            success=False,
            response="",
            latency_ms=0,
            tool_calls=0,
            error="LangChain execution skipped due to import error (NumPy/PyTorch conflict)",
        )
    
    try:
        llm = ChatOpenAI(
            model=ACTIVE_MODEL,  # Use Mistral via OpenAI-compatible API
            timeout=120,
        )
        
        @lc_tool
        def get_github_repo(repo: str) -> str:
            """Fetch GitHub repository info. Format: owner/repo (e.g., 'facebook/react')"""
            return fetch_github_repo_info(repo)
        
        @lc_tool
        def get_pypi_package(package: str) -> str:
            """Fetch Python package info from PyPI."""
            return fetch_pypi_package_info(package)
        
        @lc_tool
        def get_npm_package(package: str) -> str:
            """Fetch JavaScript package info from npm."""
            return fetch_npm_package_info(package)
        
        @lc_tool
        def get_hacker_news(limit: int = 5) -> str:
            """Fetch top stories from Hacker News."""
            return fetch_hacker_news_top(limit)
        
        @lc_tool
        def analyze_json(json_string: str) -> str:
            """Analyze the structure of a JSON string."""
            return analyze_json_structure(json_string)
        
        @lc_tool
        def calculate(expression: str) -> str:
            """Calculate a mathematical expression."""
            return calculate_expression(expression)
        
        tools = [get_github_repo, get_pypi_package, get_npm_package, get_hacker_news, analyze_json, calculate]
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a production assistant. Use the tools to fetch REAL data from APIs.
Always call the tools to get actual data - never make up information.
After getting data, provide thoughtful analysis."""),
            ("human", "{input}"),
            ("placeholder", "{agent_scratchpad}"),
        ])
        
        agent = create_tool_calling_agent(llm, tools, prompt)
        executor = AgentExecutor(agent=agent, tools=tools, max_iterations=10, verbose=False)
        
        result = executor.invoke({"input": use_case["prompt"]})
        latency = (time.time() - start) * 1000
        tool_calls = len(result.get("intermediate_steps", []))
        
        return ProductionResult(
            framework="LangChain",
            use_case=use_case_name,
            success=True,
            response=str(result.get("output", ""))[:800],
            latency_ms=latency,
            tool_calls=tool_calls,
        )
        
    except Exception as e:
        latency = (time.time() - start) * 1000
        return ProductionResult(
            framework="LangChain",
            use_case=use_case_name,
            success=False,
            response="",
            latency_ms=latency,
            tool_calls=0,
            error=str(e)[:300],
        )


# ============================================================
# LLAMAINDEX RUNNER  
# ============================================================

async def run_llamaindex(use_case_name: str, use_case: dict) -> ProductionResult:
    """Run use case with LlamaIndex."""
    start = time.time()
    
    if not LLAMAINDEX_AVAILABLE:
        return ProductionResult(
            framework="LlamaIndex",
            use_case=use_case_name,
            success=False,
            response="",
            latency_ms=0,
            tool_calls=0,
            error="LlamaIndex execution skipped due to import error",
        )
    
    try:
        from llama_index.core.tools import FunctionTool
        from llama_index.core.agent import ReActAgent
        from llama_index.llms.openai_like import OpenAILike
        
        llm = OpenAILike(
            model=ACTIVE_MODEL,  # Use Mistral via OpenAI-compatible API
            api_key=os.environ["OPENAI_API_KEY"],
            api_base=os.environ["OPENAI_BASE_URL"],
            timeout=120,
            is_chat_model=True,
        )
        
        tools = [
            FunctionTool.from_defaults(fn=fetch_github_repo_info, name="get_github_repo", 
                description="Fetch GitHub repository info. Format: owner/repo"),
            FunctionTool.from_defaults(fn=fetch_pypi_package_info, name="get_pypi_package",
                description="Fetch Python package info from PyPI"),
            FunctionTool.from_defaults(fn=fetch_npm_package_info, name="get_npm_package",
                description="Fetch JavaScript package info from npm"),
            FunctionTool.from_defaults(fn=fetch_hacker_news_top, name="get_hacker_news",
                description="Fetch top stories from Hacker News"),
            FunctionTool.from_defaults(fn=analyze_json_structure, name="analyze_json",
                description="Analyze the structure of a JSON string"),
            FunctionTool.from_defaults(fn=calculate_expression, name="calculate",
                description="Calculate a mathematical expression"),
        ]
        
        # LlamaIndex 0.14.x Workflow Agent
        agent = ReActAgent(
            llm=llm,
            tools=tools,
            system_prompt="You are a production assistant. Use tools to fetch real data.",
            verbose=False,
            timeout=120,
        )
        
        # Run workflow
        response = await agent.run(user_msg=use_case["prompt"])
        latency = (time.time() - start) * 1000
        
        return ProductionResult(
            framework="LlamaIndex",
            use_case=use_case_name,
            success=True,
            response=str(response)[:800],
            latency_ms=latency,
            tool_calls=0,  # Workflow doesn't easily expose this count in result
        )
        
    except Exception as e:
        latency = (time.time() - start) * 1000
        return ProductionResult(
            framework="LlamaIndex",
            use_case=use_case_name,
            success=False,
            response="",
            latency_ms=latency,
            tool_calls=0,
            error=str(e)[:300],
        )


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 70)
    print("PRODUCTION USE CASE EXPERIMENTS")
    print("Real API Calls - No Simulation")
    print("Replix vs LangChain vs LlamaIndex")
    print("=" * 70)
    print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Model: {ACTIVE_MODEL}")
    print()
    
    all_results = []
    
    for uc_name, uc_data in USE_CASES.items():
        print(f"\n📋 Use Case: {uc_name.replace('_', ' ').title()}")
        print(f"   {uc_data['description']}")
        print("-" * 70)
        
        # Run Replix
        print("\n🟢 Running Replix...", flush=True)
        replix_result = asyncio.get_event_loop().run_until_complete(run_replix(uc_name, uc_data))
        all_results.append(replix_result)
        status = "✓" if replix_result.success else "✗"
        print(f"   {status} {replix_result.latency_ms/1000:.1f}s, {replix_result.tool_calls} API calls")
        if replix_result.error:
            print(f"      Error: {replix_result.error[:80]}")
        
        # Run LangChain
        print("\n🔴 Running LangChain...", flush=True)
        langchain_result = run_langchain(uc_name, uc_data)
        all_results.append(langchain_result)
        status = "✓" if langchain_result.success else "✗"
        print(f"   {status} {langchain_result.latency_ms/1000:.1f}s, {langchain_result.tool_calls} API calls")
        if langchain_result.error:
            print(f"      Error: {langchain_result.error[:80]}")
        
        # Run LlamaIndex
        print("\n🔵 Running LlamaIndex...", flush=True)
        llamaindex_result = asyncio.get_event_loop().run_until_complete(run_llamaindex(uc_name, uc_data))
        all_results.append(llamaindex_result)
        status = "✓" if llamaindex_result.success else "✗"
        print(f"   {status} {llamaindex_result.latency_ms/1000:.1f}s")
        if llamaindex_result.error:
            print(f"      Error: {llamaindex_result.error[:80]}")
    
    # Summary
    print("\n" + "=" * 70)
    print("PRODUCTION RESULTS SUMMARY")
    print("=" * 70)
    
    print(f"\n{'Use Case':<20} {'Framework':<12} {'Latency':<12} {'Tools':<8} {'Status'}")
    print("-" * 65)
    
    for r in all_results:
        status = "SUCCESS" if r.success else "FAILED"
        latency = f"{r.latency_ms/1000:.1f}s"
        print(f"{r.use_case:<20} {r.framework:<12} {latency:<12} {r.tool_calls:<8} {status}")
    
    # Calculate framework averages
    print("\n" + "-" * 65)
    for fw in ["Replix", "LangChain", "LlamaIndex"]:
        fw_results = [r for r in all_results if r.framework == fw and r.success]
        if fw_results:
            avg = sum(r.latency_ms for r in fw_results) / len(fw_results)
            success_rate = len(fw_results) / len([r for r in all_results if r.framework == fw]) * 100
            print(f"{fw}: Avg {avg/1000:.1f}s, Success {success_rate:.0f}%")
    
    # Save results
    data_dir = Path(__file__).parent / "data"
    data_dir.mkdir(exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_file = data_dir / f"production_experiment_{timestamp}.json"
    with open(results_file, 'w') as f:
        json.dump({
            "date": datetime.now().isoformat(),
            "model": ACTIVE_MODEL,
            "results": [r.to_dict() for r in all_results]
        }, f, indent=2)
    print(f"\n💾 Results saved: {results_file.name}")
    
    print("\n✅ Production Experiments Complete!")


if __name__ == "__main__":
    main()
