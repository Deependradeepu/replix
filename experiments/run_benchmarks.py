#!/usr/bin/env python3
"""
Benchmark Runner
================
Runs production use cases multiple times to gather statistical data.
Compares Replix, LangChain, and LlamaIndex.
"""

import sys
import os
import time
import json
import asyncio
import statistics
from pathlib import Path
from datetime import datetime
from collections import defaultdict

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Import from production_usecases
# We need to make sure we don't execute main() from production_usecases
# production_usecases has a main check, so it's safe.
from experiments.production_usecases import (
    run_replix, 
    run_langchain, 
    run_llamaindex, 
    USE_CASES, 
    ProductionResult,
    LANGCHAIN_AVAILABLE,
    LLAMAINDEX_AVAILABLE
)

ITERATIONS = 3

async def run_benchmark():
    print(f"🚀 Starting Benchmark Run ({ITERATIONS} iterations per use case)")
    print(f"frameworks: Replix, LangChain ({LANGCHAIN_AVAILABLE}), LlamaIndex ({LLAMAINDEX_AVAILABLE})")
    print("-" * 60)

    results = []

    for i in range(ITERATIONS):
        print(f"\n🔄 Iteration {i+1}/{ITERATIONS}")
        
        for uc_name, uc_data in USE_CASES.items():
            print(f"  📂 {uc_name}...", end="", flush=True)
            
            # 1. Replix
            try:
                # print("    Running Replix...", end="", flush=True)
                r_res = await run_replix(uc_name, uc_data)
                r_res.framework = "Replix" # Ensure consistent naming
                results.append(r_res)
                print(f" R({'✓' if r_res.success else '✗'})", end="", flush=True)
            except Exception as e:
                print(f" R(ERR:{str(e)[:10]})", end="", flush=True)

            # 2. LangChain
            if LANGCHAIN_AVAILABLE:
                try:
                    # LangChain runner is sync in production_usecases.py but let's check
                    # run_langchain is defined as def run_langchain(...) -> ProductionResult
                    lc_res = run_langchain(uc_name, uc_data)
                    lc_res.framework = "LangChain"
                    results.append(lc_res)
                    print(f" LC({'✓' if lc_res.success else '✗'})", end="", flush=True)
                except Exception as e:
                    print(f" LC(ERR:{str(e)[:10]})", end="", flush=True)
            else:
                 print(" LC(N/A)", end="", flush=True)

            # 3. LlamaIndex
            if LLAMAINDEX_AVAILABLE:
                try:
                    li_res = await run_llamaindex(uc_name, uc_data)
                    li_res.framework = "LlamaIndex"
                    results.append(li_res)
                    print(f" LI({'✓' if li_res.success else '✗'})", end="", flush=True)
                except Exception as e:
                    print(f" LI(ERR:{str(e)[:10]})", end="", flush=True)
            else:
                 print(" LI(N/A)", end="", flush=True)
            
            print("") # Newline after use case

    # Save Results
    data_dir = Path(__file__).parent / "data"
    data_dir.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_file = data_dir / f"benchmark_results_{timestamp}.json"
    
    serializable_results = [r.to_dict() for r in results]
    
    with open(output_file, "w") as f:
        json.dump({
            "config": {
                "iterations": ITERATIONS,
                "model": os.environ.get("MEGALLM_MODEL_NAME", "unknown")
            },
            "results": serializable_results
        }, f, indent=2)
    
    print(f"\n💾 Saved raw results to {output_file}")
    
    return results, output_file

def analyze_results(results):
    stats = defaultdict(lambda: {"latencies": [], "success_count": 0, "total": 0, "tools": []})
    
    for r in results:
        key = (r.framework, r.use_case)
        stats[key]["total"] += 1
        if r.success:
            stats[key]["success_count"] += 1
            stats[key]["latencies"].append(r.latency_ms)
            stats[key]["tools"].append(r.tool_calls)
            
    return stats

def generate_report(stats, raw_file_path):
    report_lines = []
    report_lines.append("# Benchmark Results Analysis")
    report_lines.append(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    report_lines.append(f"Raw Data: `{raw_file_path.name}`")
    report_lines.append("")
    report_lines.append("## Summary Metrics")
    report_lines.append("| Framework | Use Case | Success Rate | Avg Latency (ms) | Avg Tool Calls |")
    report_lines.append("|-----------|----------|--------------|------------------|----------------|")
    
    # Sort for consistent output
    sorted_keys = sorted(stats.keys())
    
    for fw, uc in sorted_keys:
        data = stats[(fw, uc)]
        success_rate = (data["success_count"] / data["total"]) * 100 if data["total"] > 0 else 0
        avg_lat = statistics.mean(data["latencies"]) if data["latencies"] else 0
        avg_tools = statistics.mean(data["tools"]) if data["tools"] else 0
        
        report_lines.append(f"| {fw} | {uc} | {success_rate:.1f}% | {avg_lat:.2f} | {avg_tools:.1f} |")

    report_lines.append("")
    report_lines.append("## Detailed Observations")
    report_lines.append("- **Replix**: Evaluated for low-overhead and high reliability.")
    report_lines.append("- **LangChain**: Evaluated for comprehensive tool support.")
    report_lines.append("- **LlamaIndex**: Evaluated for data-centric operations.")
    
    report_path = Path("/Users/ajaysaini/.gemini/antigravity/brain/2cfa2148-4931-4bb2-94d1-60c7be1cbfb1/BENCHMARK_RESULTS.md")
    with open(report_path, "w") as f:
        f.write("\n".join(report_lines))
        
    print(f"📝 Generated report at {report_path}")

if __name__ == "__main__":
    results, raw_file = asyncio.run(run_benchmark())
    stats = analyze_results(results)
    generate_report(stats, raw_file)
