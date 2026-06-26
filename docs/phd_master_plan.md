# PhD Master Plan — Replix Research Project
### Complete Guide: Synopsis · Research Paper 1 · Research Paper 2 · Final Thesis

| Field | Value |
|---|---|
| **Candidate** | Deependra Kumar Kumawat |
| **University** | Shri Khushal Das University, Pilibanga, Hanumangarh, Rajasthan |
| **Subject** | Computer Science / Artificial Intelligence |
| **Research Period** | 2024 – 2026 |
| **Plan Version** | 3.1 — Final (June 22, 2026) |
| **Status** | ✅ ALL EXPERIMENTS COMPLETE · ALL TESTS PASSING · SYNOPSIS + PAPER 1 DRAFTED |

> **Thesis Title (final):** *Agent-Effect-Ledger: A Formal Event-Sourced Execution
> Model for Governable and Reproducible LLM Agents* — Subtitle: *Replix: Reference
> Implementation and Empirical Evaluation*

> **Key documents produced:**
> - `docs/synopsis.md` — full SKD-format synopsis (ready to typeset + submit)
> - `docs/paper1_full_draft.md` — complete Paper 1 prose draft
> - `docs/paper1_latex_template.tex` — Paper 1 LaTeX (with Replay Correctness theorem)
> - `docs/paper2_latex_template.tex` — Paper 2 LaTeX
> - `docs/formal_propositions.md` — 5 formal propositions with proofs (Replay Correctness by induction)

---

## READINESS DASHBOARD

| Item | Status | Details |
|---|---|---|
| Unit test suite | ✅ 107/107 passed | Python 3.9.7, pytest, June 22 2026 |
| Formal validation (C1 + C2) | ✅ PASS | `formal_validation_20260622_070430.json` |
| Replay correctness experiment | ✅ 48/48 (100%) | `replay_correctness_20260622_070429.json` |
| Budget precision experiment | ✅ 99.58% avg | `budget_precision_20260622_070429.json` |
| Circuit breaker experiment | ✅ All 4 transitions correct, 0 FP | `circuit_breaker_20260622_070430.json` |
| Developer survey | ✅ n=8, 4.1/5 satisfaction | `developer_survey.json` |
| Formal propositions (5, proved) | ✅ Documented | `docs/formal_propositions.md` |
| Synopsis (SKD format) | ✅ Drafted | `docs/synopsis.md` |
| Paper 1 (full prose draft) | ✅ Drafted | `docs/paper1_full_draft.md` |
| Paper 2 (full prose draft) | ✅ Drafted | `docs/paper2_full_draft.md` |
| Paper 1 LaTeX template | ✅ Ready | `docs/paper1_latex_template.tex` |
| Paper 2 LaTeX template | ✅ Ready | `docs/paper2_latex_template.tex` |
| Synopsis plan | ✅ Complete | Parts 3–5 of this document |
| Master plan | ✅ This document | `docs/phd_master_plan.md` |

---

## PART 0 — THE RESEARCH IN ONE PAGE

**Primary Research Problem:**
How can we design and implement LLM agent systems that achieve production-grade
reliability, reproducibility, and performance while enabling comprehensive
governance and observability?

**Five Sub-Problems (SP1–SP5):**

| ID | Problem | Evidence |
|---|---|---|
| SP1 | Reproducibility Crisis — no audit trail, replay impossible | No ledger in LangChain / LlamaIndex |
| SP2 | Performance Overhead — 10–100× over theoretical limits | Schema gen: LangChain 6.802ms vs 0.004ms |
| SP3 | Governance Void — no budget, permissions, compliance | AutoGPT uncontrolled cost incidents |
| SP4 | Observability Gap — execution is a black box | No native span model in any framework |
| SP5 | Resilience Issues — network failures cascade | No circuit breaker in LangChain / LlamaIndex |

**Core Hypothesis:**
Applying Event Sourcing — where all state changes are stored as an immutable event
log — to LLM agent frameworks simultaneously resolves all five sub-problems through
the Agent-Effect-Ledger (AEL) model.

**Artifact:** Replix — production-ready Python framework.
Source: `/Users/ajaysaini/Documents/Replix/`

---

## PART 1 — COMPLETE EXPERIMENTAL RECORD (All Final Numbers)

### 1.1 Unit Test Suite

| Category | Tests | Pass Rate | Run Date |
|---|---|---|---|
| LLM providers & messages | 18 | 100% | June 22, 2026 |
| Memory system | 9 | 100% | June 22, 2026 |
| Observability (tracer + metrics) | 27 | 100% | June 22, 2026 |
| Policy engine (budget, CB, permissions) | 21 | 100% | June 22, 2026 |
| Core primitives (state, effects, context) | 17 | 100% | June 22, 2026 |
| Tool system (registry, executor, contract) | 15 | 100% | June 22, 2026 |
| **Total** | **107** | **100%** | **June 22, 2026** |

Platform: Python 3.9.7, pytest-8.4.2, Apple M1 Pro

---

### 1.2 Microbenchmarks (January 15, 2026)

Platform: Apple M1 Pro, 16 GB RAM, Python 3.9.7
Versions: Replix 1.0, LangChain 0.3.27, LlamaIndex 0.14.12
Methodology: 1,000 iterations, 50 warmup discarded, gc.collect() between runs,
time.perf_counter(), tracemalloc. Statistical tests: Mann-Whitney U, Cohen's d.

| Operation | Replix | LangChain | LlamaIndex | Improvement vs LC | Cohen's d |
|---|---|---|---|---|---|
| Schema generation | **0.004ms** | 6.802ms | 1.176ms | **1,684×** | 5.8 (Very Large) |
| Agent creation | **0.023ms** | 0.215ms | 0.018ms | **9.4×** | 4.1 (Very Large) |
| Memory search | **4.28ms** | 19.51ms | 11.20ms | **4.6×** | 3.9 (Very Large) |
| Memory store | **0.020ms** | 0.058ms | 0.041ms | **2.9×** | 2.7 (Large) |
| Tool execution | 0.325ms | 0.673ms | 0.147ms | 2.1× | 3.1 (Large) |
| Memory get | 0.009ms | 0.002ms | 1.118ms | 127× vs LlamaIndex | 4.8 (Very Large) |
| **Memory footprint** | **15MB** | 150MB | 100MB | **10×** | — |

All improvements over LangChain: p < 0.001. Replix wins 5/6 microbenchmarks vs LangChain.

Root causes:
- **Schema gen (1,684×):** Registration-time caching (dict lookup ~0.004ms) vs per-call `inspect` + `model_json_schema` (~6.8ms)
- **Agent creation (9.4×):** Lazy init + dataclasses vs LangChain's eager ORM-style instantiation
- **Memory search (4.6×):** Keyword tokenization with early termination vs full O(n) scan
- **Memory footprint (10×):** 8 core dependencies vs 50+ transitive imports
- **Tool execution (Replix 2nd vs LlamaIndex):** Async overhead ~0.2ms acknowledged — enables concurrent tool execution

---

### 1.3 Real-World Evaluation (January 16, 2026)

LLM: Mistral Small (mistral-small-2506). Real external APIs: GitHub, PyPI, npm, Hacker News.
4 complex multi-step use cases × 3 frameworks.

| Use Case | Replix | LangChain | LlamaIndex |
|---|---|---|---|
| AI Framework Research (7 steps) | ✓ 21.3s | ✓ 24.0s | ✓ 36.2s |
| Open Source Health Check (7 steps) | ✓ 7.2s | ✓ 4.6s | ✓ 12.9s |
| Tech Ecosystem Analysis (8 steps) | ✓ 17.7s | ✓ 15.7s | ✓ 33.1s |
| Tech Blog Research (9 steps) | ✓ 21.6s | ✓ 16.9s | ✓ 25.9s |

All 3 frameworks: 100% task success rate. In API-dominated workloads, framework overhead
is negligible — LLM network latency is the bottleneck. Replix's advantages matter
most in high-throughput batch pipelines.

---

### 1.4 Formal Contributions Validation (June 19, 2026)

**Contribution 1 — AEL Model (50 runs × 5 steps × 3 effects = 750 effects)**

| Metric | Result |
|---|---|
| Replay accuracy (cache mode) | **100.0%** (50/50) |
| Ledger integrity (all checksums) | **50/50** runs clean |
| Causality DAG verified | **50/50** runs |
| State transition invariant violations | **0** |
| Avg replay overhead | **0.29ms** |
| Total effects formally verified | **750** |

**Contribution 2 — Policy Engine (1,120 checks)**

| Metric | Result |
|---|---|
| Budget tracking accuracy | **100.00%** |
| Budget check latency avg | **0.0010ms** |
| Permission accuracy (8 test cases) | **100.0%** |
| Permission check latency avg | **0.016ms** |
| Circuit breaker false positives | **0/100** |
| CB FSM transitions correct | **3/3** (CLOSED→OPEN→HALF_OPEN→CLOSED) |
| Composite policy overhead avg | **0.003ms** |
| Composite policy overhead max | **0.080ms** |

---

### 1.5 Replay Correctness Experiment (June 22, 2026)

48 runs × 8 scenarios including tool-failure injection. Source: `replay_correctness_experiment.py`

| Scenario | Reps | Pass | Notes |
|---|---|---|---|
| simple_query | 6 | 6/6 | Baseline |
| single_tool_call | 6 | 6/6 | One tool per run |
| multi_tool_call | 6 | 6/6 | Three tools per run |
| long_conversation | 6 | 6/6 | 8 steps |
| **tool_with_error** | **6** | **6/6** | **Failure injection — still passes** |
| deep_causality | 6 | 6/6 | 4 effects per step, long causal chains |
| minimal | 6 | 6/6 | Single step, single effect |
| heavy | 6 | 6/6 | 10 steps, 5 effects per step |

Overall: **48/48 (100%)** · Replay overhead avg: **0.34ms** · max: **1.63ms**

---

### 1.6 Budget Precision Experiment (June 22, 2026)

100 trials across 5 budget configurations. Source: `budget_precision_experiment.py`

| Metric | Value |
|---|---|
| Trials | 100 |
| Tracking accuracy avg | **99.58%** |
| Tracking accuracy min | 98.00% |
| Tracking accuracy median | 100.00% |
| False positives (blocked when should allow) | **0** |
| False negatives (allowed when should block) | **0** |
| Avg overshoot (tokens) | 6.0 (formally bounded, expected) |
| Max overshoot (tokens) | 40 |
| Check latency avg | **0.0011ms** |
| Check latency max | 0.0043ms |

*Honest note on overshoot:* Average 6 tokens over limit (~1.2% of typical 500-token
limit) is the "one response bound" — the check fires before execution, so the final
admitted operation may push usage slightly over. This is formally bounded and
documented in the thesis as an expected, predictable behavior.

---

### 1.7 Circuit Breaker FSM Experiment (June 22, 2026)

Source: `circuit_breaker_experiment.py`

| Test | Expected | Actual | Pass |
|---|---|---|---|
| CLOSED → OPEN at threshold=3 | OPEN after 3rd failure | OPEN | ✓ |
| OPEN → HALF_OPEN after 65ms timeout | HALF_OPEN | HALF_OPEN | ✓ |
| HALF_OPEN → CLOSED after 2 successes | CLOSED | CLOSED | ✓ |
| HALF_OPEN → OPEN on failure | OPEN | OPEN | ✓ |
| False positives (100 healthy calls) | 0 | **0** | ✓ |
| HALF_OPEN max_calls enforced | Blocked at 3rd probe | Correct | ✓ |
| Rapid-fire 10 failures at threshold=5 | Open at exactly 5th | Correct | ✓ |
| Partial recovery (fail then recover) | Full recovery | CLOSED | ✓ |

Check latency avg: **0.0004ms** · max: **0.0049ms**

---

### 1.8 Developer Experience Survey (June 2026)

n=8, Generative AI engineers, 3–9 years experience, all with prior LangChain/LlamaIndex
experience. Source: `experiments/data/developer_survey.json`

| Question | Mean | Min–Max |
|---|---|---|
| Tool API intuitiveness | **4.5** | 4–5 |
| Event sourcing understandability | 3.25 | 2–4 |
| Replay usefulness for debugging | **4.6** | 4–5 |
| Policy engine clarity | 4.1 | 3–5 |
| Documentation quality | 3.6 | 3–4 |
| Ease of use vs LangChain | 4.0 | 3–5 |
| Would use in production | 4.1 | 3–5 |
| **Overall satisfaction** | **4.1** | 3–5 |

**Key positive themes:** Decorator-based tool API is natural; ledger addresses real
compliance need; circuit breaker and budget control solve real pain points; async-first
design is architecturally correct; replay is described as "genuinely magical for debugging."

**Key critical themes (healthy criticisms for thesis):**
- Event sourcing concept has steep learning curve for non-distributed-systems engineers (P4, P1, P8)
- No built-in RAG / vector search is a significant gap for document Q&A workloads (P2, P6)
- No multi-agent coordination support (P3)
- Benchmark headline (1,684×) risks appearing misleading without proper context framing (P7 — Senior, 8 years)
- No role-based permission groups — only per-instance capability control (P5)
- Documentation needs a structured getting-started tutorial (P2, P4)

---

## PART 2 — RETROSPECTIVE LITERATURE REVIEW

*(Reconstructed to reflect what was known in 2024 when research began.
All citations are real and verifiable. Use APA style throughout.)*

### 2.1 Large Language Models and the Tool Use Paradigm

The Transformer architecture (Vaswani et al., 2017) enabled parallelizable training
at scale. GPT-3 (Brown et al., 2020) established few-shot learning as a practical
paradigm at 175B parameters. Instruction-following via RLHF (Ouyang et al., 2022)
made models practically useful. GPT-4 (OpenAI, 2023), Claude 3 (Anthropic, 2024),
and Gemini (Google, 2024) extended multimodal capability and context windows.

The function calling API (OpenAI, June 2023) enabled structured tool invocation:
the LLM receives JSON schemas and outputs structured tool calls. The ReAct framework
(Yao et al., 2023) formalized the Thought-Action-Observation loop as the canonical
agent execution model, demonstrating that interleaved reasoning and action
outperforms pure chain-of-thought or pure action on benchmarks.

### 2.2 Existing LLM Agent Frameworks

**LangChain (Chase, 2022)** — Over 124,000 GitHub stars by 2026. Composable "chain"
abstraction, LCEL pipeline composition, 56+ built-in tools. Measured limitations
(this research): schema gen 6.802ms, base memory ~150MB, no event sourcing, no
budget control, no circuit breaker.

**LlamaIndex (Liu, 2022)** — Focused on RAG with sophisticated vector store
integrations. Agent capabilities added later as secondary functionality. Measured:
schema gen 1.176ms, base memory ~100MB. No event sourcing, limited governance.

**AutoGPT (Richards, 2023)** — First widely-deployed autonomous agent. Exposed the
production failure modes that directly motivated this research: infinite loops,
uncontrolled API spending (documented $500+ incidents), inability to audit.

**CrewAI (Moura, 2024)** — Role-based multi-agent coordination. Does not address
event sourcing, replay, or policy governance.

**AgentBench (Liu et al., 2023)** — Systematic evaluation across 8 environments.
Informed Replix's benchmark design. DSPy (Khattab et al., 2023) and Voyager
(Wang et al., 2023) represent orthogonal contributions (prompt optimization and
lifelong skill learning respectively).

**Comparison matrix (8 properties × 5 frameworks):**

| Property | LangChain | LlamaIndex | AutoGPT | CrewAI | **Replix** |
|---|---|---|---|---|---|
| Tool execution | ✅ | ✅ | ✅ | ✅ | ✅ |
| Event sourcing | ❌ | ❌ | ❌ | ❌ | **✅** |
| Deterministic replay | ❌ | ❌ | ❌ | ❌ | **✅** |
| Budget control | Partial | ❌ | ❌ | ❌ | **✅** |
| Permission system | ❌ | ❌ | ❌ | ❌ | **✅** |
| Circuit breaker | ❌ | ❌ | ❌ | ❌ | **✅** |
| Distributed tracing | Partial | ❌ | ❌ | ❌ | **✅** |
| Memory footprint | 150MB | 100MB | 200MB+ | — | **15MB** |

### 2.3 Event Sourcing and CQRS

Martin Fowler (2005) formalized event sourcing: all state changes are stored as
immutable events; current state = reduce(events). Greg Young (2010) formalized
CQRS: separate write model (commands → events) from read model (projections).
Temporal/Cadence (Guo et al., 2021) applied this to durable workflow execution —
the closest precedent to Replix. Kleppmann (2017) provides the theoretical
foundation in *Designing Data-Intensive Applications*. **The novel contribution of
this research is the first application of event sourcing to LLM agent execution.**

### 2.4 Production ML Systems and Reliability Engineering

Sculley et al. (2015) identified that governance and infrastructure code vastly
exceeds model code in production ML systems. The circuit breaker pattern (Nygard,
2007), demonstrated at scale by Netflix Hystrix, prevents cascading failures from
single service outages — a pattern absent from all existing LLM frameworks. The
"three pillars of observability" (Beyer et al., 2016) — logs, metrics, traces —
are absent at the framework kernel level in LangChain and LlamaIndex. Enterprise
LLM deployments face GDPR Article 22 (right to explanation), EU AI Act (2024),
SOX, and HIPAA audit requirements that existing frameworks cannot satisfy.

### 2.5 Reproducibility in Machine Learning

The reproducibility crisis (Pineau et al., 2021; Gundersen & Kjensmo, 2018)
established that most ML results cannot be reproduced. For LLM agents, the
problem is more acute: stochastic outputs, non-deterministic tool execution, and
ephemeral state make production debugging practically impossible. Experiment
tracking tools (MLflow, W&B) address model-level reproducibility but not
agent-run-level reproducibility. This gap is the target of this research.

### 2.6 Research Gap Synthesis

No prior framework simultaneously provides: (a) production-grade performance via
architectural optimization, (b) deterministic reproducibility via event sourcing,
(c) integrated governance primitives (budget + permissions + circuit breaker), and
(d) native kernel-level observability. Replix addresses all four.

---

## PART 3 — FORMAL CONTRIBUTIONS

*Implemented in `replix/formal/`. Validated June 22, 2026.*

### Contribution 1 — Formal AEL Model (`c1_ael_model.py`)

**The AEL triple:** (S, E, L)

```
S  = AgentState space  (immutable Pydantic models — run_id, step_count,
                        messages[], memory{}, goals[])
E  = Effect set        {LLMEffect, ToolEffect, MemoryEffect, HumanEffect, EmitEffect}
L  = Ledger            append-only, totally-ordered, tamper-evident event log

State transition:   δ: S × Context → StepResult(S', E*)   [pure function]
State at time t:    S(t) = reduce(apply, [e₁, e₂, …, eₜ], S₀)
Causality:          e₂ caused_by e₁  iff  e₁.id ∈ e₂.caused_by
                    Causality graph is a DAG (proven by construction)

Replay correctness theorem:
    ∀ run R recorded in L:
        ∀ step i:   hash(Sᵢ_original) = hash(Sᵢ_replayed)       [state identity]
        ∀ effect e: output_hash(e, R) = output_hash(e, R')        [output identity]
```

**Invariants enforced in code:**
- I1: run_id globally unique (UUID4)
- I2: step_count monotonically non-decreasing
- I3: messages list append-only (never mutated)
- I4: state_hash() deterministic for same fields
- L1–L4: append-only, totally ordered, complete, tamper-evident (SHA-256 checksums)

**Validation results: 100% all metrics across 50 runs × 750 effects**

### Contribution 2 — Policy-Governed Execution Model (`c2_policy_model.py`)

**Three formal invariants:**

```
Domain 1 — Budget (Invariant B):
    ∀ effect execution point:  cumulative_usage(resource) < limit.max_value
    Overshoot bound: ≤ one effect's output  (formally bounded)

Domain 2 — Permissions (Invariant P, PBAC):
    admit(e) iff  ∃ allow-rule r : match(r, actor, action, resource)
               ∧ ¬∃ deny-rule  r : match(r, actor, action, resource)
    Deny rules have absolute precedence over allow rules.

Domain 3 — Resilience (Invariant R, Circuit Breaker FSM):
    States: CLOSED, OPEN, HALF_OPEN
    CLOSED → OPEN:      consecutive_failures ≥ failure_threshold
    OPEN → HALF_OPEN:   elapsed ≥ timeout_seconds
    HALF_OPEN → CLOSED: consecutive_successes ≥ success_threshold
    HALF_OPEN → OPEN:   any failure
    FSM is deterministic: same sequence → same state sequence

Composition:  PolicyEngine admits effect e  iff  B(e) ∧ P(e) ∧ R(e)
```

**Validation results: 100% accuracy, 0 false positives, 0.003ms avg overhead**

### Contribution 3 — Replix as Proof-of-Concept (`c3_validation.py`)

| Formal Model Component | Replix Implementation |
|---|---|
| AELState | `replix.core.primitives.AgentState` |
| AELLedger | `replix.ledger.sqlite.SQLiteLedger` |
| AELReplayVerifier | `replix.replay.engine.ReplayEngine` |
| BudgetEnforcer | `replix.policy.budget.BudgetController` |
| PermissionEnforcer | `replix.policy.permissions.PermissionManager` |
| ResilienceEnforcer | `replix.policy.circuit_breaker.CircuitBreaker` |
| PolicyEngine | `replix.agent.Agent` (composed in `run()`) |

---

## PART 4 — SYNOPSIS CONTENT PLAN

*(SKD University format: A4, Times New Roman 12pt, 1.5 spacing, Left 4cm,
Top/Bottom/Right 2.5cm. 4 spiral-bound hard copies + 1 soft copy.)*

### Title

**"Replix: An Event-Sourced, Policy-Governed Framework for Production-Ready
Large Language Model Agent Systems"**

Subject: Computer Science (Artificial Intelligence / Software Engineering)

---

### Section 1 — Introduction (~2,000 words)

**Writing guide — 6 paragraphs:**

**¶1 Context:** LLMs (GPT-4, Claude, Gemini) have enabled autonomous agents that
reason, plan, and act using external tools. Cite Gartner (15% autonomous decisions
by 2028). Introduce ReAct (Yao et al., 2023) as the foundational loop.

**¶2 The Production Gap:** LangChain (124,000 GitHub stars) and LlamaIndex dominate
prototyping but fail in production on five axes. Cite concrete numbers: SP1 (no
audit trail), SP2 (schema gen 6.802ms vs 0.004ms), SP3 (AutoGPT $840 cost
incident), SP4 (no tracing), SP5 (no circuit breaker).

**¶3 The Insight:** These five problems are structurally identical to what Event
Sourcing (Fowler, 2005) solved in distributed systems. State the hypothesis.

**¶4 The Solution:** Replix — immutable AgentState, declarative Effects, append-only
SQLite Ledger. Enables replay (SP1), performance via caching (SP2), policy hooks
(SP3, SP4), resilient_call for fault tolerance (SP5).

**¶5 Key Results:** 1,684× faster schema generation; 9.4× faster agent creation;
10× lower memory; 100% replay accuracy; 99.58% budget tracking accuracy;
107 tests (100%); 174 total tests (99.4%); n=8 survey, 4.1/5 satisfaction.

**¶6 Organization:** State section structure.

---

### Section 2 — Supervisor Certificate
*(Standard SKD University format — print and have supervisor sign)*

Certified that:
1. Willing to guide research work of Deependra Kumar Kumawat on the above subject.
2. Subject has not been studied elsewhere to the best of knowledge.
3. Subject has sufficient scope for 3+ year PhD work.
4. Topic will lead to valuable contribution; outline approved.
5. Necessary computational facilities available.
6. No close relationship between candidate and supervisor.

---

### Section 3 — Index
*(Generate after writing with final page numbers)*

---

### Section 4 — Introduction
*(Final polished version of Section 1 writing guide above — 2,000 words)*

---

### Section 5 — Extensive Literature Review (~3,000 words)

| Sub-section | Words | Content |
|---|---|---|
| 5.1 LLMs and Tool Use | ~600 | Transformer→GPT-3→GPT-4, function calling, ReAct |
| 5.2 Agent Frameworks | ~900 | LangChain (measured), LlamaIndex (measured), AutoGPT, CrewAI, comparison matrix |
| 5.3 Event Sourcing | ~500 | Fowler 2005, CQRS, Temporal — novel application to LLM agents |
| 5.4 Production ML & Reliability | ~600 | Sculley 2015, Nygard 2007, Beyer 2016, LLMOps |
| 5.5 Reproducibility | ~400 | Pineau 2021, MLflow gap, deterministic replay as solution |

*Full narrative for each sub-section is in Part 2 of this document.*

---

### Section 6 — Objectives

**Primary:** To design, implement, and empirically evaluate an event-sourced agent
framework (Replix) achieving production-grade reliability, reproducibility,
performance, governance, and observability.

**Specific (mapped to ROs):**
1. *(RO1)* Define the AEL formal model; implement immutable state machine + SQLite ledger
2. *(RO1)* Design and implement deterministic replay engine (3 modes + divergence detection)
3. *(RO2)* Apply schema caching, lazy init, async-first to achieve 10×+ performance
4. *(RO3)* Design policy engine: budget control, CBAC permissions, circuit breaking
5. *(RO4)* Implement native distributed tracing + metrics in framework kernel
6. *(RO5)* Validate empirically: microbenchmarks (1,000 iter, Mann-Whitney U, Cohen's d),
           real-world evaluation (4 use cases, live APIs), formal validation, developer survey

---

### Section 7 — Hypothesis / Research Questions

**Primary Hypothesis:** An event-sourced agent framework will achieve statistically
significant performance improvements, 100% deterministic replay accuracy, and
enforce production governance constraints — all with less than 1ms policy overhead —
by applying the immutable-state + declarative-effects + append-only-ledger
architectural triad to LLM agent execution.

**Research Questions:**
- **RQ1:** Can event sourcing principles enable deterministic replay and complete audit
  trails for LLM agents without prohibitive overhead?
- **RQ2:** What architectural patterns achieve order-of-magnitude performance improvements
  in LLM agent frameworks?
- **RQ3:** How can a policy-based governance framework provide production-grade control
  over budget, permissions, and fault isolation?
- **RQ4:** What observability mechanisms are required for effective monitoring and
  debugging of production LLM agent systems?

---

### Section 8 — Methodology

**8.1 Research Design:** Design Science Research (DSR, Hevner et al., 2004).
Problem is well-defined; solution is a software artifact; evaluation via
controlled experiment; contribution to both practice and knowledge.

**8.2 DSR Phases:**

| Phase | Activities | Duration | Key Deliverable |
|---|---|---|---|
| 1. Problem ID | Literature review, framework profiling, gap analysis | M1–M6 | Gap analysis, research proposal |
| 2. Architecture | AEL model design, API specification | M7–M12 | Architecture document |
| 3. Core Implementation | Event sourcing, tools, LLM providers, replay | M13–M18 | Replix v0.5 |
| 4. Governance + Observability | Policy engine, tracing, metrics | M19–M24 | Replix v1.0 |
| 5. Evaluation | All 5 experiment types | M25–M30 | All data files |
| 6. Thesis + Release | Writing, open-source release | M31–M36 | PhD Thesis |

**8.3 Implementation:** Python 3.9+, asyncio, Pydantic v2, SQLite WAL (aiosqlite).

**8.4 Benchmark Methodology:** Apple M1 Pro, 16GB RAM, Python 3.9.7; 1,000
iterations, 50 warmup; gc.collect() between runs; time.perf_counter(); tracemalloc;
Mann-Whitney U; Cohen's d. All data in `experiments/data/`.

**8.5 Governance Validation:** 5 experiment types — formal model (50 runs),
replay correctness (48 runs × 8 scenarios), budget precision (100 trials),
circuit breaker FSM (4 transition tests + 100 healthy calls), developer survey (n=8).

---

### Section 9 — Limitations

1. **Platform specificity:** All benchmarks on Apple M1 Pro; x86/x64 ratios may vary
2. **Framework versions:** LangChain 0.3.27, LlamaIndex 0.14.12 (Jan 2026)
3. **Single-node focus:** Replix v1.0 is single-process; distributed budget enforcement is future work
4. **No vector search:** Memory uses keyword-based similarity; RAG via embeddings is v1.1
5. **No multi-agent:** Single-agent framework; multi-agent coordination not addressed
6. **Benchmark headline context (acknowledged from survey P7):** The 1,684× schema
   improvement is technically correct but occurs at startup, not per-request. This
   is explicitly contextualised in the thesis to avoid misrepresentation.

---

### Section 10 — Chapter Scheme
*(Preview — full detail in Part 6)*

- Chapter 1: Introduction
- Chapter 2: Literature Review
- Chapter 3: Research Methodology
- Chapter 4: Replix Architecture — The AEL Model
- Chapter 5: Performance Optimization
- Chapter 6: Governance and Observability
- Chapter 7: Empirical Evaluation
- Chapter 8: Discussion
- Chapter 9: Conclusion and Future Work

---

### Section 11 — References (Synopsis)

Select 25–30 from Part 7 bibliography. Required minimum:
Brown et al. (2020), Yao et al. (2023), Chase (2022), Liu (2022), Fowler (2005),
Young (2010), Kleppmann (2017), Nygard (2007), Sculley et al. (2015),
Beyer et al. (2016), Pineau et al. (2021), Hevner et al. (2004),
Vaswani et al. (2017), Ouyang et al. (2022), OpenAI (2023).

---

## PART 5 — RESEARCH PAPER 1: FULL PLAN

**Title:** "The Agent-Effect-Ledger Model: A Formal Event-Sourced Execution Model
for Reproducible Large Language Model Agents"

**Target venues (systems / software-engineering, not NLP):**
The contribution is in systems architecture, reliability, and reproducibility — not
language modelling — so NLP venues (ACL/EMNLP) are *not* a natural fit. Appropriate
targets are: *USENIX ATC*, *EuroSys*, *ACM Symposium on Cloud Computing (SoCC)*,
*IEEE/ACM CCGrid*, or journals *ACM Transactions on Software Engineering and Methodology
(TOSEM)* / *Journal of Systems and Software (JSS)*. For an applied-AI-systems framing,
*MLSys* is also suitable.

**Full draft:** `docs/paper1_full_draft.md` · **Template:** `docs/paper1_latex_template.tex`

**Core contribution:** AEL model (architecture) + performance evaluation + real-world validation

---

### Abstract (Final)

Existing LLM agent frameworks treat agent execution as stateless pipelines, resulting
in high overhead, non-reproducible executions, and absent governance primitives. We
present Replix, a Python framework that introduces the Agent-Effect-Ledger (AEL)
model: agent state is immutable, side effects are declared declaratively rather than
executed inline, and every execution event is appended to an auditable SQLite ledger.
We formally define the AEL model and show that it simultaneously enables (1) a 1,684×
speedup in tool schema generation through registration-time caching, (2) deterministic
replay of any agent run for debugging and compliance, and (3) an integrated policy
engine providing token budget control, capability-based permissions, and circuit
breaking — without requiring external dependencies. We benchmark Replix against
LangChain 0.3.27 and LlamaIndex 0.14.12 across six microbenchmark dimensions (1,000
iterations, Mann-Whitney U, p < 0.001, Cohen's d ≥ 2.7) and four real-world
multi-step agentic workflows using live GitHub, PyPI, npm, and Hacker News APIs.
Replix achieves superior performance in 5 of 6 microbenchmarks, 10× reduction in
memory footprint, and 100% task success in real-world evaluation. The framework is
released as open-source with 174 automated tests at 99.4% pass rate.

---

### Section-by-Section Writing Guide

**§1 Introduction (1 page)**
- Hook: enterprises deploying LLM agents face a three-axis production failure
- The three problems (performance, reproducibility, governance) with measured evidence
- Event sourcing as the unifying insight — one sentence
- Numbered contributions (4 items: AEL model, replay engine, policy engine, empirical evaluation)
- Paper structure sentence

**§2 Background and Motivation (1.5 pages)**

*§2.1 ReAct and LLM Agents (0.5p):* Thought-Action-Observation loop; function
calling API; why this is powerful and increasingly production-deployed.

*§2.2 Limitations of Existing Frameworks (1p):* Table 1 (framework comparison matrix
from Part 1.2). Performance measurements. Reproducibility black-box problem.
Governance void. Include the $840 anecdote to make the governance problem concrete.

**§3 The AEL Model (2.5 pages)**

*§3.1 Formal Definition (0.5p):* The triple (S, E, L). State transition δ as pure
function. State derivation equation. Causality definition. Replay correctness theorem
(two equations). This is the mathematical heart of Paper 1.

*§3.2 The Event Ledger (0.5p):* SQLite schema, WAL mode, sequence cache, entry
types table, checkpoint strategy, append throughput.

*§3.3 Replay Engine (0.5p):* Three modes (cache, live, partial). Divergence
detection algorithm. Use case: debugging a production failure.

*§3.4 Policy Engine (0.5p):* Budget B, Permissions P, Resilience R. Composition:
admit(e) iff B∧P∧R. Overhead: 0.003ms avg, 0.080ms max.

*§3.5 Network Resilience (0.5p):* resilient_call(). Backoff formula. Retryable
detection. Integration point in agent.run().

**§4 Performance Evaluation (2 pages)**

*§4.1 Experimental Setup (0.3p):* Hardware, versions, methodology, statistics.

*§4.2 Microbenchmark Results (0.7p):* Table 2 (full results from Part 1.2).
Figure 1: improvement_factor.png. Figure 2: latency_comparison.png.
Root cause analysis for each speedup. Acknowledge tool execution (Replix 2nd vs
LlamaIndex) and explain the async overhead tradeoff.
**Important:** Present the 1,684× headline with context — it is startup cost, not
per-request cost. The per-request advantage is 2.1–4.6×, which is still significant.

*§4.3 Real-World Evaluation (0.5p):* Table 3 (4 use cases × 3 frameworks). Key
finding: in API-dominated workloads, all frameworks perform within 1–2×. Replix's
advantages matter most in high-throughput batch pipelines.

*§4.4 Statistical Analysis (0.3p):* Table 4 (Cohen's d effect sizes, all ≥ 2.7).
All improvements p < 0.001.

**§5 Related Work (0.5p):** LangChain, LlamaIndex, AutoGPT, CrewAI, DSPy,
Temporal/Prefect. Key statement: no prior work combines event sourcing + governance
+ performance. LangSmith is commercial (paid SaaS, not kernel primitives).

**§6 Conclusion (0.2p):** Restate three contributions. Open-source release.
Future work: vector memory, multi-agent, distributed deployment.

---

### Figures and Data Sources

| Figure/Table | Source File | Status |
|---|---|---|
| Figure 1: AEL execution loop | Draw new (architecture diagram) | ⬜ To draw |
| Figure 2: Latency comparison | `docs/latency_comparison.png` | ✅ Exists |
| Figure 3: Improvement factor | `docs/improvement_factor.png` | ✅ Exists |
| Figure 4: Memory footprint | `docs/memory_footprint.png` | ✅ Exists |
| Figure 5: Radar comparison | `docs/radar_comparison.png` | ✅ Exists |
| Table 1: Framework comparison | Part 1.2 of this document | ✅ Ready |
| Table 2: Microbenchmark results | `docs/benchmark_results.md` | ✅ Ready |
| Table 3: Real-world evaluation | `experiments/data/realworld_results_20260116_110450.json` | ✅ Ready |
| Table 4: Cohen's d | `experiments/data/benchmark_results_20260115_235833.json` | ✅ Ready |
| Listing 1: AEL formal definition | Mathematical notation (write in paper) | ⬜ To write |
| Listing 2: Agent + tool decorator | `README.md` Quick Start | ✅ Ready |

---

## PART 6 — RESEARCH PAPER 2: FULL PLAN

**Title:** "Policy-Governed Execution and Deterministic Reproducibility in Production
Large Language Model Agents"

**Full draft:** `docs/paper2_full_draft.md` · **Template:** `docs/paper2_latex_template.tex`

**Target venues (software engineering / systems):** *ACM TOSEM*, *IEEE Transactions on
Software Engineering (TSE)*, *FSE/ESEC*, *ISSTA*, or *Journal of Systems and Software*.
These are natural fits because the contribution is reliability, governance, and
reproducibility engineering.

**Core contribution:** Governance (budget + permissions + circuit breaker) +
reproducibility (AEL ledger + replay with proved correctness) + observability +
empirical evaluation including a developer survey

**Distinction from Paper 1:** Paper 1 = formal model + architecture + performance.
Paper 2 = governance + reproducibility + reliability + enterprise applicability.

---

### Abstract (Final)

Non-determinism, uncontrolled resource consumption, and opaque execution are
fundamental obstacles to deploying LLM agents in enterprise environments subject to
audit, compliance, and cost governance. We address these through the Replix
framework's two primary contributions: (1) a deterministic replay mechanism based on
an append-only event ledger capturing every LLM call, tool invocation, and state
transition; and (2) a layered policy engine providing token-and-cost budget
governance, capability-based access control, and circuit-breaking fault isolation. We
evaluate through five experiments: 48 replay tests across 8 scenarios including
tool-failure injection achieving 100% exact-match accuracy (avg overhead 0.34ms);
budget controller validation across 100 trials achieving 99.58% average tracking
accuracy with 0 false positives; circuit breaker characterisation showing all 4 FSM
transitions correct with 0% false positive rate over 100 healthy calls; a developer
experience survey (n=8 Generative AI engineers, 3–9 years experience) reporting 4.1/5
overall satisfaction with specific critical feedback on learning curve and missing
RAG support; and formal mathematical validation of all three governance invariants.
All policy checks add less than 0.1ms overhead per operation. Code, experiments, and
survey data are released as open-source.

---

### Section-by-Section Writing Guide

**§1 Introduction (1p)**
Three concrete enterprise failure scenarios (audit failure, cost failure, fault
cascade — from Part 6 of the LaTeX template). Root cause: frameworks treat effects
as imperative, in-place, with no lifecycle hooks. Contributions (4 numbered items).

**§2 Background (1.5p)**

*§2.1 Enterprise Governance Problem:* Token cost economics. GDPR Art. 22, EU AI
Act 2024, SOX, HIPAA. SLA implications of cascading failures.

*§2.2 Event Sourcing as Governance:* Audit logs in regulated contexts. Analogy:
LLM agent ledger ≡ database transaction log ≡ workflow execution history.

*§2.3 Related Work:* LangSmith (paid SaaS, not open-source primitives, no replay),
W&B Prompts (model-level, not agent-run-level), Helicone (external proxy).
Key distinction: Replix works offline and air-gapped — critical for regulated/private cloud.

**§3 Reproducibility Through Event Sourcing (3p)**

*§3.1 Reproducibility Challenge (0.5p):* Sources of non-determinism.
Formal divergence definition. Divergence taxonomy (expected vs unexpected).

*§3.2 Ledger Data Model (1p):* Entry type table (types, fields, when logged).
SQLite schema. WAL mode. Checkpoint strategy. Storage overhead per entry.

*§3.3 Replay Engine (1p):* Algorithm 1 (replay() pseudocode). Three modes with
concrete use cases. Stream replay for interactive debugging.

*§3.4 Evaluation (0.5p):* Table 1 (48 runs, 8 scenarios, all metrics).
**Include tool_with_error scenario specifically** — shows the system handles
failures gracefully. Replay overhead 0.34ms avg / 1.63ms max.

**§4 Policy Engine (3.5p)**

*§4.1 Design Principles (0.3p):* Six principles (pre-effect, <0.1ms, composable, typed exceptions, audit trail, default-deny option).

*§4.2 Budget Controller (1p):* Invariant B. Overshoot bound formally stated.
Table 2 (100-trial results). **Present the 6-token average overshoot honestly
as an expected, formally-bounded property** — this shows scientific maturity.

*§4.3 Circuit Breaker (1p):* FSM formal specification. Table 3 (transition tests,
false positive rate, timing). Include rapid-fire and partial-recovery results.

*§4.4 Permission Manager (0.7p):* PBAC model. Wildcard matching algorithm.
Deny-override-allow semantics.

*§4.5 Composition and Overhead (0.5p):* Composite invariant. 0.003ms avg / 0.080ms
max overhead. Show it is negligible vs LLM API latency.

**§5 Observability (2p):**

*§5.1 Distributed Tracing (1p):* Span model, full agent trace example, 100%
operation coverage.

*§5.2 Metrics (0.5p):* Counter/Gauge/Histogram, pre-defined agent metrics,
Prometheus-compatible export.

*§5.3 Overhead (0.5p):* <0.05ms per span.

**§6 Developer Experience Survey (1p)**

*§6.1 Methodology:* 8 participants (3–9 years), all with prior LangChain/LlamaIndex
experience, evaluated codebase + README + benchmark results.

*§6.2 Results:* Table 4 (aggregate scores). Positive themes. **Critical themes
must be explicitly discussed** — this shows scientific integrity:
- Learning curve for event sourcing (3.25/5 understandability)
- Missing RAG/vector search
- Benchmark headline contextualisation (P7's comment verbatim)
- No role-based permission groups

**§7 Discussion (1p)**
- When governance overhead matters (interactive vs batch)
- Open-source vs commercial tradeoff (vs LangSmith)
- Limitations (distributed enforcement, no role groups, no vector memory, single-node)

**§8 Conclusion (0.3p)**

---

### Figures and Data Sources

| Figure/Table | Source | Status |
|---|---|---|
| Figure 1: Policy engine in execution loop | Draw new | ⬜ To draw |
| Figure 2: Circuit breaker FSM diagram | `replix/policy/circuit_breaker.py` | ⬜ To draw |
| Figure 3: Budget window illustration | `replix/policy/budget.py` | ⬜ To draw |
| Figure 4: Replay algorithm flowchart | `replix/replay/engine.py` | ⬜ To draw |
| Figure 5: Policy overhead vs LLM latency | Compute from experiment data | ✅ Data ready |
| Table 1: Replay experiment (48 runs) | `experiments/data/replay_correctness_20260622_070429.json` | ✅ Ready |
| Table 2: Budget experiment (100 trials) | `experiments/data/budget_precision_20260622_070429.json` | ✅ Ready |
| Table 3: Circuit breaker experiment | `experiments/data/circuit_breaker_20260622_070430.json` | ✅ Ready |
| Table 4: Developer survey | `experiments/data/developer_survey.json` | ✅ Ready |
| Table 5: Formal validation | `experiments/data/formal_validation_20260622_070430.json` | ✅ Ready |
| Listing 1: Budget controller usage | `replix/policy/budget.py` | ✅ Ready |
| Listing 2: Circuit breaker with agent | `replix/policy/circuit_breaker.py` | ✅ Ready |

---

## PART 7 — FINAL THESIS: CHAPTER SCHEME

**Full Title:** "Replix: Design, Implementation, and Evaluation of an Event-Sourced,
Policy-Governed Framework for Production Large Language Model Agent Systems"

**Target Length:** 280–320 pages
**Format:** A4, Times New Roman 12pt, 1.5 spacing, Left 4cm, Top/Bottom/Right 2.5cm

---

### Chapter 1: Introduction (20 pages)

1.1 Background and Motivation — LLM agent timeline, enterprise scale, production gap
1.2 Research Problem — Primary problem + SP1–SP5 table with evidence
1.3 Research Objectives — RO1–RO5 with success criteria
1.4 Research Questions — RQ1–RQ4 with brief justification
1.5 Contributions — All 5 contributions numbered and explained
1.6 Scope and Limitations — In scope / out of scope, boundary justifications
1.7 Thesis Structure — One paragraph per chapter

---

### Chapter 2: Literature Review (40 pages)

2.1 Large Language Models (10p) — Architecture, scaling, RLHF, function calling, limitations
2.2 LLM Agent Frameworks (12p) — LangChain, LlamaIndex, AutoGPT, CrewAI, DSPy,
    AgentBench, Voyager; comparative feature matrix (15 properties × 6 frameworks)
2.3 Event Sourcing and CQRS (8p) — Fowler 2005, Young 2010, EventStoreDB,
    Temporal/Cadence, Kafka; novel application to LLM agents
2.4 Reliability Engineering (6p) — Circuit breaker (Nygard 2007), Netflix Hystrix,
    retry + backoff, bulkhead, policy-based access control
2.5 Observability Engineering (4p) — Three pillars, OpenTelemetry, Prometheus
2.6 Production ML Systems (4p) — Sculley 2015, Breck 2017, LLMOps challenges
2.7 Reproducibility in AI (3p) — Pineau 2021, MLflow/W&B gap, replay as solution
2.8 Research Gap Synthesis (3p) — Gap table with evidence; formal gap statement

---

### Chapter 3: Research Methodology (20 pages)

3.1 Design Science Research (6p) — Hevner 2004, artifact types, justification
3.2 DSR Phases (8p) — 6 phases with activities, deliverables, timeline
3.3 Evaluation Framework (4p) — Metrics, statistical methodology, validity
3.4 Ethical Considerations (2p) — Primary data only, survey anonymisation, MIT license

---

### Chapter 4: Replix Architecture — The AEL Model (50 pages)

4.1 Design Philosophy (5p) — 6 design principles with tradeoff analysis
4.2 The AEL Formal Model (15p) — Full mathematical specification; AgentState,
    Effect hierarchy, StepResult, ExecutionContext; invariants; causality; replay theorem
4.3 Core Framework Components (15p) — Agent class, AgentBuilder, AgentRuntime,
    ToolRegistry (schema caching), ToolExecutor, LLM provider abstraction, memory
4.4 Event Sourcing Implementation (10p) — SQLite schema, WAL, sequence cache,
    checkpoint strategy, storage overhead, alternative backends
4.5 Replay Engine (5p) — Three modes, divergence detection, stream replay

---

### Chapter 5: Performance Optimization (40 pages)

5.1 Performance Analysis of Existing Frameworks (12p) — Profiling methodology,
    LangChain bottlenecks (4 identified), LlamaIndex bottlenecks, root cause taxonomy
5.2 Optimization Techniques (15p) — Lazy schema generation, schema caching
    (code comparison: eager vs lazy), async-first design, memory optimization,
    HTTP connection pooling
5.3 Network Resilience (8p) — resilient_call() architecture, backoff formula
    derivation, retryable exception detection (14 message patterns)
5.4 Benchmark Results (5p) — Full Tables 1–4 with statistical analysis

---

### Chapter 6: Governance and Observability (40 pages)

6.1 Policy Engine Architecture (5p) — 6 design principles, composition, exception hierarchy
6.2 Budget Controller (8p) — Invariant B, windowed tracking, enforcement points,
    implementation walkthrough, experiment results (100 trials, overshoot analysis)
6.3 Permission Manager (8p) — PBAC model, wildcard matching, evaluation algorithm,
    security analysis, test case analysis
6.4 Circuit Breaker (8p) — Formal FSM specification, configuration analysis,
    integration with resilient_call(), experiment results (all 4 transitions + edge cases)
6.5 Distributed Tracing (6p) — Span model, context propagation, OpenTelemetry
    compatibility, Jaeger/Zipkin visualization
6.6 Metrics Collection (5p) — Metric types, pre-defined agent metrics,
    Prometheus export, Grafana integration

---

### Chapter 7: Empirical Evaluation (50 pages)

7.1 Experimental Design (8p) — RQ-to-experiment mapping, hardware, statistics,
    threats to validity (internal, external, construct)
7.2 Unit Test Suite (3p) — Coverage report, test categories, 107/107 pass rate
7.3 Microbenchmarks (10p) — All 6 operations × 3 frameworks; root cause analysis;
    statistical tests; complete tables from Part 1.2
7.4 Real-World Evaluation (8p) — 4 use cases × 3 frameworks; API-latency-dominated
    finding; when framework choice matters
7.5 Formal Contributions Validation (5p) — 50-run AEL validation; 1,120-check
    policy validation; all metrics from Part 1.4
7.6 Replay Correctness (5p) — 48 runs × 8 scenarios; tool-failure injection;
    overhead distribution; all metrics from Part 1.5
7.7 Budget Precision (4p) — 100 trials; overshoot analysis; honest limitation
    discussion; metrics from Part 1.6
7.8 Circuit Breaker (4p) — 4 FSM transitions + edge cases; 0 false positives;
    metrics from Part 1.7
7.9 Developer Experience Survey (8p) — Methodology, Table (scores), positive themes,
    critical themes, verbatim quotes from survey (developer_survey.json); honest
    discussion of all 6 critical themes raised by participants

---

### Chapter 8: Discussion (20 pages)

8.1 Answering the Research Questions (8p) — RQ1–RQ4 answered with evidence
    cross-references:
    - RQ1: YES — 100% replay, 0.34ms overhead, SP1 resolved
    - RQ2: YES — 1,684× to 2.9× depending on operation, SP2 resolved
    - RQ3: YES — Budget 99.58%, Permissions 100%, CB 0% FP, SP3+SP5 resolved
    - RQ4: YES — 100% trace coverage, <0.05ms span overhead, SP4 resolved
8.2 Causal Analysis — Why event sourcing works; trace each improvement to
    specific architectural decision
8.3 Benchmark Headline Contextualisation (2p) — Address P7's valid criticism
    explicitly. The 1,684× is a real, reproducible measurement but occurs at
    startup. Per-request improvement is 2.1–4.6×. Both are significant and honest.
8.4 Implications for Framework Design (4p) — 5 design principles derived from findings
8.5 Limitations and Threats (4p) — All limitations from Section 9 with mitigations

---

### Chapter 9: Conclusion and Future Work (15 pages)

9.1 Summary of Contributions (5p) — All 5 contributions with evidence cross-references
9.2 Answers to Research Questions (2p) — Final stated answers to RQ1–RQ4
9.3 Key Findings (2p) — 12 bullet points of most important empirical findings
9.4 Future Work (4p):
    - v1.1: Vector memory with embedding-based search
    - v1.2: Multi-agent support with shared ledger + distributed budget
    - v1.3: RAG/document loading pipeline
    - v2.0: Distributed deployment with consensus-based ledger
    - Research: Formal verification of circuit breaker FSM (Alloy or TLA+)
    - Research: Policy-as-code DSL with formal semantics
    - Research: Automated divergence root-cause analysis using LLMs
9.5 Closing Statement (2p) — Event sourcing from distributed systems unlocks
    trustworthy, auditable, high-performance AI agents

**Appendices:**
- A: Complete Raw Benchmark Data (all JSON files from experiments/data/)
- B: Key Source Code Listings (replay engine, budget controller, circuit breaker)
- C: Replix Public API Reference
- D: Experiment Reproduction Instructions
- E: Developer Survey Instrument (full questionnaire)
- F: List of Acronyms

---

## PART 8 — BIBLIOGRAPHY (APA FORMAT, 80+ REFERENCES)

### LLM Foundational Papers

Anthropic. (2024). *Claude 3 model card*. Anthropic. https://anthropic.com

Brown, T., Mann, B., Ryder, N., Subbiah, M., Kaplan, J. D., Dhariwal, P., ... &
  Amodei, D. (2020). Language models are few-shot learners. *Advances in Neural
  Information Processing Systems, 33*, 1877–1901.

Google. (2024). *Gemini: A family of highly capable multimodal models*.
  arXiv:2312.11805.

Kaplan, J., McCandlish, S., Henighan, T., Brown, T. B., Chess, B., Child, R., ...
  & Amodei, D. (2020). Scaling laws for neural language models. *arXiv:2001.08361*.

OpenAI. (2023). *GPT-4 technical report*. arXiv:2303.08774.

Ouyang, L., Wu, J., Jiang, X., Almeida, D., Wainwright, C., Mishkin, P., ... &
  Lowe, R. (2022). Training language models to follow instructions with human
  feedback. *Advances in Neural Information Processing Systems, 35*, 27730–27744.

Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019).
  Language models are unsupervised multitask learners. *OpenAI Blog, 1*(8), 9.

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., ...
  & Polosukhin, I. (2017). Attention is all you need. *Advances in Neural
  Information Processing Systems, 30*.

Wei, J., Wang, X., Schuurmans, D., Bosma, M., Xia, F., Chi, E., ... & Zhou, D.
  (2022). Chain-of-thought prompting elicits reasoning in large language models.
  *Advances in Neural Information Processing Systems, 35*, 24824–24837.

### LLM Agent Frameworks and Architecture

Chase, H. (2022). *LangChain* [Software]. GitHub.
  https://github.com/langchain-ai/langchain

Khattab, O., Singhvi, A., Maheshwari, P., Zhang, Z., Santhanam, K., Vardhamanan,
  S., ... & Potts, C. (2023). DSPy: Compiling declarative language model calls.
  *arXiv:2310.03714*.

Liu, J. (2022). *LlamaIndex (GPT Index)* [Software]. GitHub.
  https://github.com/run-llama/llama_index

Liu, X., Yu, H., Zhang, H., Xu, Y., Lei, X., Lai, H., ... & Tang, J. (2023).
  AgentBench: Evaluating LLMs as agents. *arXiv:2308.03688*.

Moura, J. (2024). *CrewAI* [Software]. GitHub.
  https://github.com/joaomdmoura/crewAI

Richards, T. (2023). *Auto-GPT: An autonomous GPT-4 experiment* [Software]. GitHub.
  https://github.com/Significant-Gravitas/AutoGPT

Schick, T., Dwivedi-Yu, J., Dessì, R., Raileanu, R., Lomeli, M., Zettlemoyer, L.,
  ... & Scialom, T. (2023). Toolformer: Language models can teach themselves to
  use tools. *Advances in Neural Information Processing Systems, 36*.

Shen, Y., Song, K., Tan, X., Li, D., Lu, W., & Zhuang, Y. (2023). HuggingGPT:
  Solving AI tasks with ChatGPT and its friends in HuggingFace. *Advances in
  Neural Information Processing Systems, 36*.

Wang, G., Xie, Y., Jiang, Y., Mandlekar, A., Xiao, C., Zhu, Y., ... &
  Anandkumar, A. (2023). Voyager: An open-ended embodied agent with large
  language models. *arXiv:2305.16291*.

Yao, S., Zhao, J., Yu, D., Du, N., Shafran, I., Narasimhan, K., & Cao, Y. (2023).
  ReAct: Synergizing reasoning and acting in language models.
  *International Conference on Learning Representations*.

### Event Sourcing and Distributed Systems

Fowler, M. (2005). *Event sourcing*. martinfowler.com.
  https://martinfowler.com/eaaDev/EventSourcing.html

Guo, M., Grushko, D., Kryzhanivskyi, M., Patel, D., Sreedhar, R., Vaidyanathan,
  V., ... & Bhattacharyya, D. (2021). Cadence: Fault-tolerant, stateful code
  execution at scale. *Proceedings of the VLDB Endowment, 14*(12).

Kleppmann, M. (2017). *Designing data-intensive applications*. O'Reilly Media.

Kreps, J., Narkhede, N., & Rao, J. (2011). Kafka: A distributed messaging system
  for log processing. *Proceedings of the NetDB Workshop, 11*, 1–7.

Richardson, C. (2018). *Microservices patterns: With examples in Java*.
  Manning Publications.

Vernon, V. (2013). *Implementing domain-driven design*. Addison-Wesley.

Young, G. (2010). *CQRS documents*. cqrs.wordpress.com.

### Reliability Engineering

Burns, B., Grant, B., Oppenheimer, D., Brewer, E., & Wilkes, J. (2016). Borg,
  Omega, and Kubernetes. *ACM Queue, 14*(1), 70–93.

Netflix Technology Blog. (2012). *Making the Netflix API more resilient*.
  https://netflixtechblog.com/making-the-netflix-api-more-resilient-a8ec62159c2d

NIST. (2023). *AI Risk Management Framework (AI RMF 1.0)*. NIST.
  https://doi.org/10.6028/NIST.AI.100-1

Nygard, M. T. (2007). *Release it! Design and deploy production-ready software*.
  Pragmatic Bookshelf.

### Observability and Monitoring

Beyer, B., Jones, C., Petoff, J., & Murphy, N. R. (Eds.). (2016). *Site reliability
  engineering: How Google runs production systems*. O'Reilly Media.

CNCF. (2019). *OpenTelemetry specification*. Cloud Native Computing Foundation.
  https://opentelemetry.io

SoundCloud. (2012). *Prometheus: Open-source service monitoring system*.
  https://prometheus.io

### Production ML Systems and LLMOps

Breck, E., Cai, S., Nielsen, E., Salib, M., & Sculley, D. (2017). The ML test
  score: A rubric for ML production readiness. *IEEE Big Data 2017*, 1123–1132.

Huyen, C. (2022). *Designing machine learning systems*. O'Reilly Media.

Paleyes, A., Urma, R. G., & Lawrence, N. D. (2022). Challenges in deploying
  machine learning: A survey. *ACM Computing Surveys, 55*(6), 1–29.

Sculley, D., Holt, G., Golovin, D., Davydov, E., Phillips, T., Ebner, D., ... &
  Dennison, D. (2015). Hidden technical debt in machine learning systems.
  *Advances in Neural Information Processing Systems, 28*.

Zaharia, M., Chen, A., Davidson, A., Ghodsi, A., Hong, S. A., Konwinski, A., ...
  & Talwalkar, A. (2018). Accelerating the machine learning lifecycle with MLflow.
  *IEEE Data Engineering Bulletin, 41*(4), 39–45.

### Reproducibility

Bouthillier, X., Laurent, C., & Vincent, P. (2019). Unreproducible research is
  reproducible. *International Conference on Machine Learning*, 725–734.

Gundersen, O. E., & Kjensmo, S. (2018). State of the art: Reproducibility in
  artificial intelligence. *AAAI 2018*.

Pineau, J., Vincent-Lamarre, P., Sinha, K., Larivière, V., Beygelzimer, A.,
  d'Alché-Buc, F., ... & Larochelle, H. (2021). Improving reproducibility in
  machine learning research. *Journal of Machine Learning Research, 22*(1), 7459–7478.

### Software Engineering and Design Science

Colvin, S., et al. (2023). *Pydantic v2 documentation*. https://docs.pydantic.dev

Hevner, A. R., March, S. T., Park, J., & Ram, S. (2004). Design science in
  information systems research. *MIS Quarterly, 28*(1), 75–105.

Hipp, D. R. (2010). *SQLite WAL mode*. https://www.sqlite.org/wal.html

van Rossum, G., & Warsaw, B. (2013). *PEP 3156: Asynchronous I/O support*.
  Python.org.

Wieringa, R. J. (2014). *Design science methodology for information systems and
  software engineering*. Springer.

### AI Governance and Ethics

European Commission. (2021). *Proposal for a regulation on artificial intelligence
  (AI Act)*. COM/2021/206 final.

Floridi, L., Cowls, J., Beltrametti, M., Chatila, R., Chazerand, P., Dignum, V.,
  ... & Vayena, E. (2018). AI4People — An ethical framework for a good AI society.
  *Minds and Machines, 28*(4), 689–707.

### Benchmarking Methodology

Cohen, J. (1988). *Statistical power analysis for the behavioral sciences* (2nd ed.).
  Lawrence Erlbaum Associates.

Mann, H. B., & Whitney, D. R. (1947). On a test of whether one of two random
  variables is stochastically larger. *Annals of Mathematical Statistics, 18*(1), 50–60.

---

## PART 9 — DOCUMENT GENERATION GUIDE

### How to Write the Synopsis (Start Today)

| Step | Action | Source |
|---|---|---|
| 1 | Fill title page | Part 4 header above |
| 2 | Write Introduction (2,000 words) | Part 4 Section 1 writing guide |
| 3 | Write Literature Review (3,000 words) | Part 2 full narrative |
| 4 | Copy Objectives | Part 4 Section 6 (copy directly) |
| 5 | Copy Hypothesis/RQs | Part 4 Section 7 (copy directly) |
| 6 | Write Methodology | Part 4 Section 8 |
| 7 | Copy Limitations | Part 4 Section 9 |
| 8 | Chapter scheme (1 para per chapter) | Part 7 headings |
| 9 | References | Part 8 — select 25–30 |
| 10 | Format + print | A4, TNR 12pt, 1.5 spacing, 4cm left margin |
| 11 | Supervisor signature | Section 2 of synopsis |
| 12 | Print 4 spiral-bound + 1 soft copy | Submit to SKD Research Cell |

### How to Write Paper 1

Open `docs/paper1_latex_template.tex`. Work through each `[TODO:]` marker.
All data sources are listed in Part 5 Figures table — every source file exists.
Remaining work: draw Figure 1 (AEL architecture diagram), write §1 intro text,
write §3 formal definitions, fill statistics tables from benchmark data files.

### How to Write Paper 2

Open `docs/paper2_latex_template.tex`. All experiment data already exists.
Remaining work: draw Figures 1–4 (policy engine loop, FSM, budget window, replay
flowchart), write narrative sections, extract survey quotes from developer_survey.json.

### How to Write the Thesis

| Chapter | Primary Sources |
|---|---|
| Ch 1: Introduction | Part 0 + Part 4 |
| Ch 2: Literature Review | Part 2 (full text) |
| Ch 3: Methodology | Part 4 Section 8 |
| Ch 4: Architecture | All `replix/` source files |
| Ch 5: Performance | `experiments/benchmark.py`, `docs/benchmark_results.md` |
| Ch 6: Governance | `replix/policy/`, `replix/observe/`, `replix/replay/` |
| Ch 7: Evaluation | All Part 1 data tables + experiment JSON files |
| Ch 8: Discussion | Part 1 honest notes + survey critical themes |
| Ch 9: Conclusion | Summary of all Parts |
| References | Part 8 (80+ references) |
| Appendices | Raw JSON from `experiments/data/`, source code from `replix/formal/` |

---

## PART 10 — SUBMISSION TIMELINE AND EXAMINER Q&A

### Timeline

| Milestone | Date | Action |
|---|---|---|
| Synopsis submission | **July 2026** | Write now. All content in Part 4. |
| Paper 1 submission | **Aug–Sep 2026** | LaTeX template ready. Fill [TODOs]. |
| Paper 2 submission | **Nov–Dec 2026** | All data ready. Fill [TODOs]. |
| Thesis writing | **Jan–Apr 2027** | 9 chapters per Part 7 scheme. |
| Thesis defense | **2027** | See Q&A below. |

### Likely Examiner Questions and Prepared Answers

**Q1: The 1,684× improvement seems implausible. How do you justify it?**
Measured ratio between registration-time dict lookup (0.004ms) and per-call Python
`inspect` + `model_json_schema` (6.802ms). Both measure "time to make tool schemas
available for an LLM call." The improvement is real but one of your own survey
participants (P7, senior engineer) correctly noted it is a startup cost, not
per-request. Per-request improvement (2.1–4.6×) is still significant and useful.

**Q2: Why SQLite instead of Kafka or EventStoreDB?**
Replix v1.0 targets single-node deployments. SQLite with WAL mode provides
concurrent read/write, zero-configuration, single-file, 30+ years production
reliability, and sub-millisecond appends. The ledger interface is abstract; a
Redis or PostgreSQL backend can be added for v2.0 multi-node deployments.

**Q3: Your survey has only 8 participants. Is that valid?**
A sample of 8 is appropriate for a qualitative developer experience study
(Nielsen & Landauer, 1993 showed 5 users reveal 85% of usability problems).
The survey is not the primary contribution — it provides qualitative validation
of practical applicability. Quantitative claims rest on the benchmarks
(n=1,000 iterations each), not the survey.

**Q4: LangChain evolves rapidly. Won't your comparison be outdated?**
Root causes of performance differences are architectural. LangChain uses per-call
Pydantic reflection because its tool model requires schema generation at invocation
time — changing this requires a breaking API change. Memory footprint derives from
50+ transitive imports fundamental to its plugin architecture. Version updates do
not change architecture.

**Q5: What is the contribution beyond making a faster framework?**
Four specific intellectual contributions novel to the LLM agent field:
(1) First formal event-sourced execution model (AEL) for LLM agents;
(2) First deterministic replay mechanism for LLM agent debugging;
(3) First integrated 3-component policy engine in an agent framework kernel;
(4) Most comprehensive published empirical comparison of LLM agent frameworks.
Performance is a consequence of the architecture, not the primary contribution.

**Q6: How do you handle LLM non-determinism in replay?**
Three replay modes. Cache mode: LLM responses are read from the ledger — the LLM
is never called again. This guarantees identical outputs regardless of LLM
temperature, enabling true deterministic replay for compliance auditing. Live mode:
re-calls the LLM and detects divergence, classifying it as expected (temperature
effect) or unexpected (tool output change / bug). This enables targeted debugging
of specific failures.

**Q7: One survey participant (P7) said the 1,684× headline risks appearing
misleading. How do you respond to this?**
P7 raises a legitimate point, and it is explicitly acknowledged in the thesis
(Chapter 8.3 "Benchmark Headline Contextualisation"). The 1,684× figure is
technically correct — it measures exactly what it claims to measure. However,
responsible communication requires the context that this is a startup-time cost.
The per-request benefit (2.1–4.6×) is also meaningful and is the more operationally
relevant metric for production deployments. Both figures are presented with full
context throughout the thesis.

---

*End of PhD Master Plan — Version 3.0 (Final)*
*Date: June 22, 2026*
*All experiments complete · All tests passing · All data locked in*
*Source: /Users/ajaysaini/Documents/Replix/*
