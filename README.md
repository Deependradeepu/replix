<p align="center">
  <img src="https://img.shields.io/badge/python-3.9+-blue.svg" alt="Python 3.9+">
  <img src="https://img.shields.io/badge/license-MIT-green.svg" alt="MIT License">
  <img src="https://img.shields.io/badge/tests-107%20passed-brightgreen.svg" alt="107 Tests Passing">
  <img src="https://img.shields.io/badge/coverage-100%25-brightgreen.svg" alt="100% Coverage">
  <img src="https://img.shields.io/badge/research-PhD%20Work-orange.svg" alt="PhD Research">
</p>

<h1 align="center">Replix</h1>

<p align="center">
  <strong>Agent-Effect-Ledger: A Formal Event-Sourced Execution Model<br>for Governable and Reproducible LLM Agents</strong>
</p>

<p align="center">
  <em>Reference implementation of the AEL model · PhD research by Deependra Kumar Kumawat</em>
</p>

<p align="center">
  <a href="#research">Research</a> ·
  <a href="#model">The AEL Model</a> ·
  <a href="#results">Benchmark Results</a> ·
  <a href="#quickstart">Quick Start</a> ·
  <a href="#reproduce">Reproduce</a> ·
  <a href="#papers">Papers</a>
</p>

---

## What is this?

Replix is both a **production-ready Python framework** for building LLM-powered agents
and the **reference implementation** of the Agent-Effect-Ledger (AEL) formal model,
developed as part of PhD research at Shri Khushal Das University, Hanumangarh, Rajasthan.

The core question this research answers:

> *How can LLM agent systems achieve production-grade reproducibility, performance, and
> governance — simultaneously — without adding operational complexity?*

The answer is **event sourcing** applied to the agent execution kernel.

---

## Research

**Thesis title:**
Agent-Effect-Ledger: A Formal Event-Sourced Execution Model for Governable and
Reproducible LLM Agents
*(Subtitle: Replix — Reference Implementation and Empirical Evaluation)*

**Researcher:** Deependra Kumar Kumawat
**Institution:** Shri Khushal Das University, Pilibanga, Hanumangarh, Rajasthan, India
**Subject:** Computer Science (Artificial Intelligence)
**Research Period:** 2024 – 2026

### The Five Production Problems (SP1–SP5)

| ID | Problem | Evidence |
|----|---------|---------|
| SP1 | Reproducibility — no audit trail, no replay | No ledger in LangChain / LlamaIndex |
| SP2 | Performance overhead — 10–100× above theoretical minimum | LangChain schema gen: 6.8 ms |
| SP3 | Governance void — no budget, permissions, compliance | AutoGPT uncontrolled cost incidents |
| SP4 | Observability gap — black-box execution | No native tracing in any framework |
| SP5 | Resilience — network failures cascade | No circuit breaker in LangChain / LlamaIndex |

### The Hypothesis

Applying **Event Sourcing** (Fowler, 2005) to the agent execution kernel simultaneously
resolves all five problems through the AEL model:
- Immutable state → enables schema caching (SP2)
- Append-only ledger → enables replay and audit (SP1)
- Declarative effects → enables policy hooks (SP3, SP4)
- `resilient_call` → enables fault isolation (SP5)

---

## The AEL Model

The Agent-Effect-Ledger model defines execution as the triple **AEL = (S, E, L)**:

```
S  = AgentState space  — immutable Pydantic models
E  = Effect set        — {LLMEffect, ToolEffect, MemoryEffect, HumanEffect, EmitEffect}
L  = Ledger            — append-only, totally-ordered, tamper-evident event log

State transition:  δ: S × Context → (S', E*)   [pure function]
State at step t:   Sₜ = Reduce(Lₜ, S₀)
```

### Formal Propositions

Five formal propositions are proved in [`docs/formal_propositions.md`](docs/formal_propositions.md):

| # | Proposition | Method |
|---|-------------|--------|
| 1 | Transition determinism | Referential transparency |
| 2 | Causality acyclicity | Timestamp contradiction |
| **3** | **Replay Correctness** — *central result* | **Induction on step index** |
| 4 | Budget safety (one-response bound) | Invariant |
| 5 | Circuit-breaker safety + liveness | FSM analysis |

**Replay Correctness (sketch):** If the ledger is complete, ordered, and δ is
deterministic, then cache-mode replay reconstructs ∀i: hash(Sᵢ) = hash(S'ᵢ).
Proved by induction: base case from fixed initial state; inductive step from
byte-identical cached effect outputs, determinism of δ, and the inductive hypothesis.

### Execution Cycle

```
              ┌─────────────────────────────────────────────┐
              │                   AGENT                      │
              └─────────────────────────────────────────────┘
                                   │
                                   ▼
                  ┌────────────────────────────────────┐
                  │  State Transition  δ(Sₜ, γ)        │  pure function
                  └────────────────────────────────────┘
                                   │
                                   ▼
                  ┌────────────────────────────────────┐
                  │  Declarative Effects  E*            │  LLM / tool / memory
                  └────────────────────────────────────┘
                           │              │
                           │    POLICY    │  budget · permissions · circuit breaker
                           │    CHECK     │  (< 0.1 ms per composite check)
                           ▼              ▼
                  ┌────────────────────────────────────┐
                  │  Append-only Ledger  L              │  WAL-mode SQLite
                  └────────────────────────────────────┘
                      │                         │
          Sₜ = Reduce(Lₜ, S₀)                   ▼
                      │               ┌──────────────────────┐
                      └─────────────► │   Replay Engine       │  deterministic
                                      └──────────────────────┘
```

---

## Benchmark Results

All experiments run on **Apple M1 Pro · 16 GB RAM · Python 3.9.7**.
Baselines: **LangChain 0.3.27** and **LlamaIndex 0.14.12** (January 2026).

### Microbenchmarks (1,000 iterations each · Mann–Whitney U · p < 0.001)

| Operation | Replix | LangChain | LlamaIndex | Improvement | Cohen's d |
|-----------|--------|-----------|------------|-------------|-----------|
| Schema generation | **0.004 ms** | 6.802 ms | 1.176 ms | **1,684×** | 5.8 |
| Agent creation | **0.023 ms** | 0.215 ms | 0.018 ms | **9.4×** | 4.1 |
| Memory search | **4.28 ms** | 19.51 ms | 11.20 ms | **4.6×** | 3.9 |
| Memory store | **0.020 ms** | 0.058 ms | 0.041 ms | **2.9×** | 2.7 |
| Tool execution | 0.325 ms | 0.673 ms | 0.147 ms | 2.1× vs LC | 3.1 |
| Memory get | 0.009 ms | 0.002 ms | 1.118 ms | 127× vs LI | 4.8 |
| **Memory footprint** | **15 MB** | 150 MB | 100 MB | **10×** | — |

> **On the 1,684× figure:** this is a *startup-time* cost (schema cached at registration,
> not per-request). Per-step improvements are 2.1×–4.6×, which are the operationally
> relevant numbers for production deployments.

### Charts

<p align="center">
  <img src="docs/latency_comparison.png" width="49%" alt="Latency comparison">
  <img src="docs/improvement_factor.png" width="49%" alt="Improvement factors">
</p>
<p align="center">
  <img src="docs/memory_footprint.png" width="49%" alt="Memory footprint">
  <img src="docs/radar_comparison.png" width="49%" alt="Radar comparison">
</p>
<p align="center">
  <img src="docs/schema_gen_highlight.png" width="49%" alt="Schema gen highlight">
  <img src="docs/throughput_comparison.png" width="49%" alt="Throughput comparison">
</p>

### Governance Validation

| Experiment | Metric | Result |
|-----------|--------|--------|
| Replay correctness | 48 runs × 8 scenarios | **100%** exact match |
| Formal validation | 50 runs × 750 effects | **100%** + 0 invariant violations |
| Budget precision | 100 trials | **99.58%** avg accuracy · 0 false positives |
| Circuit breaker | 4 FSM transitions | All correct · **0%** false-positive rate |
| Policy overhead | 1,000 composite checks | **0.003 ms** avg · **0.08 ms** max |

### Real-World Evaluation

Four multi-step workflows using **live APIs** (GitHub, PyPI, npm, Hacker News) with
Mistral-Small. All three frameworks completed all tasks; in API-dominated workloads
framework overhead is negligible — LLM network latency dominates.

| Use case | Replix | LangChain | LlamaIndex |
|---------|--------|-----------|------------|
| AI framework research | 21.3 s | 24.0 s | 36.2 s |
| Open-source health check | 7.2 s | 4.6 s | 12.9 s |
| Tech ecosystem analysis | 17.7 s | 15.7 s | 33.1 s |
| Tech blog research | 21.6 s | 16.9 s | 25.9 s |

### Test Suite

```
107 passed · 0 failed · Python 3.9.7 · pytest 8.4.2
```

---

## Quick Start

### Installation

```bash
git clone https://github.com/Deependradeepu/replix.git
cd replix
pip install -e .
```

### Basic Agent

```python
import asyncio
from replix import Agent

agent = Agent(
    name="my-assistant",
    llm_provider="openai",
    llm_model="gpt-4",
    system_prompt="You are a helpful assistant.",
)

@agent.tool
async def search(query: str) -> str:
    """Search for information."""
    return f"Results for: {query}"

async def main():
    async with agent:
        response = await agent.run("What is the latest news about AI agents?")
        print(response)

asyncio.run(main())
```

### With Budget Control and Circuit Breaker

```python
agent = Agent(
    name="governed-agent",
    llm_provider="openai",
    llm_model="gpt-4",
    max_tokens=10_000,        # hard token budget
    max_cost_usd=1.00,        # hard cost budget — $1.00 max
    enable_circuit_breaker=True,
    circuit_failure_threshold=5,
    retry_max_attempts=3,
)
```

### Streaming with Event Visibility

```python
async with agent:
    async for event in agent.stream_events("Analyse this dataset"):
        if event["type"] == "content":
            print(event["delta"], end="", flush=True)
        elif event["type"] == "tool_start":
            print(f"\n[calling {event['tool']}...]")
```

### Direct Policy Use

```python
from replix.policy.budget import BudgetController, BudgetLimit
from replix.policy.circuit_breaker import CircuitBreaker, CircuitBreakerConfig

# Budget
budget = BudgetController(
    token_limit=BudgetLimit(10_000),
    cost_limit=BudgetLimit(1.00),
)
check = await budget.check()
if check.allowed:
    budget.record_usage(tokens=250, cost=0.005)

# Circuit breaker
breaker = CircuitBreaker("my-api", CircuitBreakerConfig(
    failure_threshold=5,
    timeout_seconds=30,
    success_threshold=2,
))
if breaker.can_execute():
    try:
        result = await call_external_api()
        breaker.record_success()
    except Exception:
        breaker.record_failure()
        raise
```

---

## Reproduce Experiments

All raw data is in `experiments/data/`. Each script is self-contained and writes its
results there.

### Prerequisites

```bash
pip install -e .
pip install langchain langchain-openai llama-index  # for comparative benchmarks
```

### Run the Full Validation Suite

```bash
# 1. Unit tests (107 tests, no API key needed)
python -m pytest tests/ -v

# 2. Formal model validation (AEL + policy, no API key needed)
python experiments/formal_contributions_experiment.py

# 3. Replay correctness (48 runs, no API key needed)
python experiments/replay_correctness_experiment.py

# 4. Budget precision (100 trials, no API key needed)
python experiments/budget_precision_experiment.py

# 5. Circuit-breaker FSM (4 transitions + edge cases, no API key needed)
python experiments/circuit_breaker_experiment.py
```

### Run Performance Benchmarks

```bash
# Microbenchmarks (tool system + memory + agent creation)
python experiments/benchmark.py

# Full 3-framework comparison (requires LangChain + LlamaIndex installed)
python experiments/full_benchmark.py
```

### Run Real-World Evaluation (requires Mistral or OpenAI API key)

```bash
export OPENAI_API_KEY="your-key"
export OPENAI_BASE_URL="https://api.mistral.ai/v1"  # or OpenAI endpoint

python experiments/realworld_benchmark.py
```

### Reproduce Charts

```bash
python experiments/generate_charts.py
# Charts saved to docs/ and experiments/charts/
```

### Expected Output Summary

| Script | Runtime | Key metric |
|--------|---------|-----------|
| `formal_contributions_experiment.py` | ~0.1 s | C1: 100%, C2: 100%, Overall: PASS |
| `replay_correctness_experiment.py` | ~0.5 s | 48/48 (100%) |
| `budget_precision_experiment.py` | ~1 s | 99.58% avg, 0 FP |
| `circuit_breaker_experiment.py` | ~0.3 s | All transitions correct, 0% FP |
| `benchmark.py` | ~30 s | Schema gen: 0.004 ms |
| `pytest tests/` | ~1 s | 107 passed |

---

## Project Structure

```
replix/
├── replix/                    # Core framework
│   ├── agent.py               # Agent class — main entry point
│   ├── core/
│   │   ├── primitives.py      # AgentState, Effect, StepResult (AEL model types)
│   │   ├── runtime.py         # Execution engine
│   │   └── resilience.py      # Retry, backoff, circuit breaker
│   ├── tools/
│   │   ├── registry.py        # Tool registration + schema caching
│   │   └── executor.py        # Async tool execution
│   ├── providers/
│   │   ├── llm/               # OpenAI, Anthropic, Gemini, Ollama, Mock
│   │   └── memory/            # Local, Redis, PostgreSQL providers
│   ├── policy/
│   │   ├── budget.py          # BudgetController (Invariant B)
│   │   ├── permissions.py     # PermissionManager (Invariant P)
│   │   └── circuit_breaker.py # CircuitBreaker FSM (Invariant R)
│   ├── observe/
│   │   ├── tracer.py          # Distributed tracing (OpenTelemetry-compatible)
│   │   └── metrics.py         # Counter, Gauge, Histogram
│   ├── ledger/
│   │   └── sqlite.py          # SQLite WAL ledger (AEL model L)
│   ├── replay/
│   │   └── engine.py          # Deterministic replay engine
│   ├── memory/
│   │   └── sqlite.py          # Conversation memory
│   └── formal/                # Formal model (PhD contribution)
│       ├── c1_ael_model.py    # AEL triple, causality, replay verifier
│       ├── c2_policy_model.py # Budget B, Permission P, Resilience R
│       └── c3_validation.py   # Validation harness
│
├── experiments/               # All experiments — reproducible
│   ├── benchmark.py           # Microbenchmarks
│   ├── full_benchmark.py      # 3-framework comparison
│   ├── realworld_benchmark.py # Live-API real-world evaluation
│   ├── replay_correctness_experiment.py
│   ├── budget_precision_experiment.py
│   ├── circuit_breaker_experiment.py
│   ├── formal_contributions_experiment.py
│   └── data/                  # All raw results (JSON)
│
├── tests/                     # 107 unit tests (100% pass rate)
│
└── docs/                      # PhD research documents
    ├── synopsis.md             # SKD University synopsis (submission-ready)
    ├── paper1_full_draft.md   # Research Paper 1 (full draft)
    ├── paper2_full_draft.md   # Research Paper 2 (full draft)
    ├── formal_propositions.md # 5 formal propositions with proofs
    ├── phd_master_plan.md     # Complete PhD plan
    ├── benchmark_results.md   # Full benchmark tables
    └── *.png                  # Publication-quality charts
```

---

## Supported LLM Providers

| Provider | Status | Notes |
|----------|--------|-------|
| OpenAI / OpenAI-compatible | ✅ | GPT-4, GPT-4o, any OpenAI-compatible endpoint |
| Anthropic | ✅ | Claude 3.5 Sonnet, Claude 3 Opus |
| Google Gemini | ✅ | Gemini 1.5 Pro, Gemini 1.5 Flash |
| Ollama (local) | ✅ | Llama 3, Mistral, Qwen — runs fully offline |
| Mock (testing) | ✅ | Deterministic responses, no API key needed |

---

## Papers

Two papers have been drafted based on this research:

**Paper 1 — The AEL Model**
"The Agent-Effect-Ledger Model: A Formal Event-Sourced Execution Model for
Reproducible Large Language Model Agents"
→ [`docs/paper1_full_draft.md`](docs/paper1_full_draft.md)
→ [`docs/paper1_latex_template.tex`](docs/paper1_latex_template.tex)
*Target venues: USENIX ATC, EuroSys, MLSys, ACM TOSEM, JSS*

**Paper 2 — Governance and Reproducibility**
"Policy-Governed Execution and Deterministic Reproducibility in Production
Large Language Model Agents"
→ [`docs/paper2_full_draft.md`](docs/paper2_full_draft.md)
→ [`docs/paper2_latex_template.tex`](docs/paper2_latex_template.tex)
*Target venues: ACM TOSEM, IEEE TSE, FSE/ESEC, ISSTA*

**Formal propositions:**
→ [`docs/formal_propositions.md`](docs/formal_propositions.md)
Five propositions proved: determinism, causality acyclicity, replay correctness (by
induction), budget safety, circuit-breaker safety and liveness.

---

## Citation

If this work is useful to your research, please cite:

```bibtex
@phdthesis{kumawat2026ael,
  author  = {Kumawat, Deependra Kumar},
  title   = {Agent-Effect-Ledger: A Formal Event-Sourced Execution Model
             for Governable and Reproducible {LLM} Agents},
  school  = {Shri Khushal Das University},
  address = {Hanumangarh, Rajasthan, India},
  year    = {2026},
  note    = {Reference implementation: \url{https://github.com/Deependradeepu/replix}}
}
```

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

<p align="center">
  Built as part of PhD research · Shri Khushal Das University · 2024–2026<br>
  <strong>Deependra Kumar Kumawat</strong>
</p>
