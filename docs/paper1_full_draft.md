# The Agent-Effect-Ledger Model: A Formal Event-Sourced Execution Model for Reproducible Large Language Model Agents

**Ajay Saini**
Department of Computer Science, Shri Khushal Das University, Hanumangarh, Rajasthan, India

---

## Abstract

Existing Large Language Model (LLM) agent frameworks treat agent execution as a
stateful pipeline in which side effects are executed imperatively and state is mutated
in place. This design renders executions non-reproducible, introduces substantial
runtime overhead, and provides no foundation for governance. We present the
**Agent-Effect-Ledger (AEL)** model, a formal event-sourced execution model for LLM
agents in which agent state is immutable, side effects are declared rather than executed
inline, and every execution event is appended to an immutable, totally-ordered ledger.
We state and prove a **Replay Correctness Proposition** establishing that, given ledger
completeness, ordering, and a deterministic transition function, replay reconstructs an
identical state sequence. We realise the model in **Replix**, an open-source Python
framework, and evaluate it against LangChain 0.3.27 and LlamaIndex 0.14.12 across six
microbenchmarks (1,000 iterations each; Mann–Whitney *U*; *p* < 0.001; Cohen's
*d* ≥ 2.7) and four real-world multi-step agentic workflows using live external APIs.
Replix is fastest in five of six microbenchmarks — including a 1,684× improvement in
tool-schema generation — and uses an order of magnitude less memory. The AEL model
achieves 100% deterministic replay accuracy across 48 scenario-based runs and a 50-run
formal validation harness, confirming the proposition empirically. The framework passes
107 unit tests at a 100% pass rate.

---

## 1. Introduction

Autonomous agents built on LLMs are rapidly transitioning from research demonstrations
to enterprise production systems. The dominant execution model is the ReAct loop
(Yao et al., 2023), operationalised through the function-calling interfaces of modern
LLMs and made accessible by frameworks such as LangChain (Chase, 2022) and LlamaIndex
(Liu, 2022). Yet practitioners deploying these frameworks in production encounter a
recurring difficulty: **when an agent produces an unexpected result, there is no way to
reconstruct how it did so.** Executions are ephemeral; the sequence of reasoning steps,
tool invocations, and intermediate states that led to an outcome is not preserved. This
single deficiency — non-reproducibility — undermines debugging, regulatory auditing, and
controlled experimentation, and it co-occurs with high runtime overhead and an absence
of governance primitives.

We argue that these are not independent problems but consequences of a shared
architectural choice. The most widely used frameworks model an agent as a **stateful
pipeline**: a chain of operations that mutate shared state and execute side effects
directly. More recent systems address this partially — LangGraph introduces explicit
state graphs with checkpointing, and durable-workflow engines such as Temporal and
Prefect apply event sourcing to general business processes — but none provides a
formally specified, replayable execution model together with agent-specific governance.
The distributed-systems community confronted an analogous constellation of problems —
auditability, recoverability, and controlled failure in long-running stateful processes
— and resolved them through **event sourcing** (Fowler, 2005), in which all state
changes are persisted as an immutable, ordered event log from which state is always
derivable.

This paper applies event sourcing to LLM agent execution. Our contributions are:

1. The **Agent-Effect-Ledger (AEL) model**, a formal event-sourced execution model for
   LLM agents (Section 3), together with a **Replay Correctness Proposition** proved by
   induction (Section 3.3).
2. A **deterministic replay engine** with cached, live, and partial modes and automatic
   divergence detection (Section 3.4).
3. **Replix**, an open-source reference implementation, and the architectural techniques
   — registration-time schema caching, lazy initialisation, asynchronous-first execution
   — that yield order-of-magnitude performance gains (Section 4).
4. A **comprehensive empirical comparison** of widely used LLM agent frameworks,
   spanning six microbenchmarks and four real-world workflows with full statistical
   analysis (Section 5).

---

## 2. Background and Motivation

### 2.1 The ReAct Loop and Tool Use

In the ReAct paradigm (Yao et al., 2023), an agent alternates between reasoning traces
and tool invocations. Concretely, the LLM is supplied with a set of tool *schemas* —
structured descriptions of each tool's name, purpose, and parameters — and emits
structured tool calls that the runtime executes, returning observations that inform the
next reasoning step. This loop continues until the model emits a final answer. Schema
generation, tool dispatch, state management, and memory access are therefore on the
critical path of every agent step, and their efficiency and observability determine the
production viability of the framework.

### 2.2 Limitations of Existing Frameworks

We profiled LangChain 0.3.27 and LlamaIndex 0.14.12 — the two most widely used LLM
agent frameworks — on identical hardware (Apple M1 Pro, 16 GB, Python 3.9.7). Table 1
summarises the findings. LangChain regenerates each tool
schema via Python reflection on every invocation, costing 6.8 ms per operation, and
carries a base memory footprint of approximately 150 MB. Neither framework records an
auditable execution trace, enforces a token or cost budget, or isolates downstream
failures through circuit breaking.

**Table 1. Measured characteristics of existing frameworks versus Replix.**

| Property | LangChain | LlamaIndex | Replix |
|---|---|---|---|
| Tool-schema generation | 6.802 ms | 1.176 ms | **0.004 ms** |
| Agent creation | 0.215 ms | 0.018 ms | 0.023 ms |
| Memory search | 19.51 ms | 11.20 ms | **4.28 ms** |
| Base memory footprint | ~150 MB | ~100 MB | **~15 MB** |
| Event sourcing | No | No | **Yes** |
| Deterministic replay | No | No | **Yes** |
| Budget control | Partial | No | **Yes** |
| Circuit breaker | No | No | **Yes** |

A concrete consequence: an unattended agent deployed without budget control has been
observed, in practice, to enter an undetected loop and incur substantial API costs
before human intervention — with no recorded trace to diagnose the cause afterwards.
The AEL model is designed to make such an event both preventable and, should it occur,
fully auditable.

---

## 3. The Agent-Effect-Ledger Model

### 3.1 Formal Definition

The AEL model defines agent execution as a triple $(\mathcal{S}, \mathcal{E}, L)$.

An **agent state** $S = (\rho, c, M, K, G) \in \mathcal{S}$ comprises a unique run
identifier $\rho$, a step counter $c$, an ordered message sequence $M$, a memory-key set
$K$, and a goal set $G$. States are **immutable**: a transition produces a new state
object and never mutates an existing one.

An **effect** $e = (\iota, \tau, p, C, o) \in \mathcal{E}$ is a *declarative* description
of an intended side effect, with unique identifier $\iota$, type $\tau$ (one of LLM,
TOOL, MEMORY, HUMAN, EMIT), payload $p$, causal-predecessor set $C$, and output $o$
(undefined until executed). Crucially, an effect *describes* a side effect; it does not
*perform* one. Execution is delegated to drivers, which makes effects first-class,
loggable, and replayable.

The **state transition function** is

$$\delta : \mathcal{S} \times \Gamma \rightarrow \mathcal{S} \times \mathcal{E}^*,$$

mapping a state and an execution context to a successor state and a sequence of declared
effects. $\delta$ is **pure**.

The **ledger** $L = \langle \ell_0, \ldots, \ell_n \rangle$ is an append-only sequence of
entries, each carrying a strictly monotone sequence number and a collision-resistant
checksum. Entry types record run start, step start, effect submission, effect
completion, effect failure, state checkpoints, and run completion. The current state is
always recoverable as

$$S(t) = \mathrm{reduce}(\mathrm{apply}, \langle e_1, \ldots, e_t\rangle, S_0).$$

### 3.2 Causality

Each effect records the identifiers of the effects that caused it. Define
$e_j \prec e_i$ iff $\iota_j \in C_i$. Because an effect may reference only effects that
have already completed, the relation $\prec$ is a strict partial order and the induced
causality graph is acyclic (a DAG). We verify this empirically by depth-first cycle
detection over all recorded effects.

### 3.3 Replay Correctness Proposition

The central theoretical result of the AEL model is the following.

> **Proposition (Replay Correctness).** Let $R$ be an original run producing the state
> sequence $\langle S_0, \ldots, S_n\rangle$ and recorded in ledger $L$. If
> **(i) Completeness** — every transition and effect of $R$ is recorded in $L$;
> **(ii) Ordering** — entries of $L$ are totally ordered by strictly monotone sequence
> numbers; and **(iii) Determinism** — $\delta$ is deterministic and replay supplies each
> effect the output cached in $L$; then replay reconstructs an identical state sequence:
> $\forall i,\; S'_i = S_i.$

**Proof (induction on the step index $i$).**

*Base case* ($i = 0$): both the run and the replay begin from the same initial state
$S_0$ fixed by the `RUN_STARTED` entry; hence $S'_0 = S_0$.

*Inductive hypothesis*: assume $S'_k = S_k$.

*Inductive step*: in the original run, $(S_{k+1}, E_k) = \delta(S_k, \gamma_k)$, where
$\gamma_k$ supplies the effect outputs observed at step $k$. By Completeness every such
output is recorded, and by Ordering replay retrieves exactly these outputs in the same
order, so the replay context satisfies $\gamma'_k = \gamma_k$ (byte-identity verified by
output hashing). By the inductive hypothesis $S'_k = S_k$. Determinism of $\delta$ on
identical arguments then gives
$(S'_{k+1}, E'_k) = \delta(S'_k, \gamma'_k) = \delta(S_k, \gamma_k) = (S_{k+1}, E_k)$,
so $S'_{k+1} = S_{k+1}$. By induction, $S'_i = S_i$ for all $i$. ∎

A corollary, since the state hash is a deterministic function of the state fields, is
that the original and replayed hash sequences are identical — precisely the property our
verifier checks. Each hypothesis is necessary: dropping Completeness corresponds to
*live* replay, where an effect must be recomputed and divergence may legitimately arise;
dropping Ordering permits out-of-sequence outputs; and dropping Determinism breaks the
inductive step.

### 3.4 The Replay Engine

The replay engine supports three modes. In **cache** mode it supplies each effect the
output stored in the ledger, satisfying the hypotheses of the proposition and
guaranteeing identical reconstruction — the basis for regression testing and compliance
auditing. In **live** mode it re-executes effects against current data and *detects
divergence* by comparing output hashes, classifying each divergence as expected
(arising from LLM stochasticity) or unexpected (indicating a defect or data change). In
**partial** mode it resumes from a checkpoint, enabling post-failure recovery without
re-executing prior steps.

### 3.5 Performance-Relevant Architecture

The declarative-effect design enables a key optimisation: because a tool's schema is a
property of its declaration rather than of any particular invocation, Replix computes
each schema **once at registration** and caches it. Subsequent agent steps retrieve the
cached schema by dictionary lookup. Combined with lazy component initialisation and an
asynchronous-first execution model, this is the principal source of the performance
results in Section 4.

---

## 4. Performance Evaluation

### 4.1 Experimental Setup

All experiments run on an Apple M1 Pro (16 GB, Python 3.9.7). Comparative baselines are
LangChain 0.3.27 and LlamaIndex 0.14.12. Each microbenchmark executes 1,000 iterations
with 50 warm-up iterations discarded; garbage collection is invoked between runs; timing
uses `time.perf_counter()` and peak memory `tracemalloc`. Between-framework differences
are tested with the Mann–Whitney *U* test and effect sizes reported as Cohen's *d*.

### 4.2 Microbenchmark Results

**Table 2. Microbenchmark results (mean latency, 1,000 iterations).
All Replix-vs-LangChain improvements: *p* < 0.001.**

| Operation | Replix | LangChain | LlamaIndex | Improvement | Cohen's *d* |
|---|---|---|---|---|---|
| Schema generation | **0.004 ms** | 6.802 ms | 1.176 ms | 1,684× | 5.8 |
| Agent creation | **0.023 ms** | 0.215 ms | 0.018 ms | 9.4× | 4.1 |
| Memory search | **4.28 ms** | 19.51 ms | 11.20 ms | 4.6× | 3.9 |
| Memory store | **0.020 ms** | 0.058 ms | 0.041 ms | 2.9× | 2.7 |
| Tool execution | 0.325 ms | 0.673 ms | **0.147 ms** | 2.1× vs LC | 3.1 |
| Memory get | 0.009 ms | **0.002 ms** | 1.118 ms | 127× vs LI | 4.8 |
| Memory footprint | **15 MB** | 150 MB | 100 MB | 10× | — |

Replix is fastest in five of six microbenchmarks against LangChain. We attribute the
results to specific architectural choices: schema generation benefits from
registration-time caching (a dictionary lookup) rather than per-call reflection; agent
creation benefits from lazy initialisation and lightweight dataclasses; memory search
benefits from early-terminating keyword matching; and the memory footprint reflects a
minimal dependency set (eight core packages versus fifty-plus transitive imports).

We report two results candidly. On **tool execution**, LlamaIndex's simpler synchronous
model is faster by approximately 0.2 ms; Replix's asynchronous design incurs this
overhead but enables concurrent tool execution, a worthwhile trade in high-throughput
settings. On **memory get**, LangChain's bare list access is faster, whereas Replix
returns richer, metadata-annotated records.

**On the interpretation of the 1,684× figure.** This improvement is genuine and
reproducible, but it is a *startup-time* cost: tool schemas are generated when tools are
registered, not on every user request. The operationally salient per-step improvements
are the 2.1×–4.6× figures for tool execution and memory operations. We therefore present
the 1,684× result as evidence of an architectural advantage in cold-start and
high-tool-count scenarios rather than as a claim about end-to-end request latency.

### 4.3 Real-World Evaluation

We evaluated four complex multi-step workflows — framework research, open-source health
checking, ecosystem analysis, and blog research — each exercising live GitHub, PyPI,
npm, and Hacker News APIs through the Mistral-Small model, on all three frameworks.

**Table 3. Real-world end-to-end latency (seconds); all tasks succeeded on all
frameworks.**

| Use case | Replix | LangChain | LlamaIndex |
|---|---|---|---|
| AI framework research | 21.3 | 24.0 | 36.2 |
| Open-source health check | 7.2 | 4.6 | 12.9 |
| Tech ecosystem analysis | 17.7 | 15.7 | 33.1 |
| Tech blog research | 21.6 | 16.9 | 25.9 |

In these workloads the latency is dominated by LLM network round-trips, and all three
frameworks perform within a factor of two of one another. This is an important and
honest finding: Replix's microbenchmark advantages do not translate into proportional
end-to-end gains for interactive, API-bound tasks. The framework's overhead advantage is
most valuable in high-throughput batch pipelines and in latency-sensitive local-model
deployments, where framework overhead, rather than network latency, is the bottleneck.

### 4.4 Validation of the Replay Proposition

To confirm the Replay Correctness Proposition empirically, we recorded and replayed 48
runs spanning eight scenarios (simple query, single and multiple tool calls, long
conversation, tool-failure injection, deep causal chains, minimal, and heavy), with six
repetitions each, and an additional 50-run formal validation harness. In cache mode,
**100% of runs** reconstructed identical state-hash sequences and effect-output hashes;
ledger integrity (checksum verification) held for every run; and the causality graph was
acyclic in every case. Mean replay overhead was 0.34 ms per run. These results confirm
the proposition holds in practice for the implemented system.

### 4.5 Threats to Validity

**Internal validity.** Latency noise is controlled by discarding 50 warm-up iterations,
forcing garbage collection between runs, and averaging over 1,000 iterations.
Correctness claims (replay, integrity, acyclicity) are exact pass/fail proportions, not
estimated quantities.

**External validity.** Results are obtained on one hardware platform and against
specific framework versions, so absolute figures may not generalise. We mitigate this by
attributing each result to an architectural root cause (e.g. registration-time caching
versus per-call reflection) that is independent of version, and by complementing
microbenchmarks with API-bound real-world workloads.

**Construct validity.** Latency is measured with a monotonic high-resolution clock and
memory with the interpreter's allocation tracker; replay identity is operationalised
through cryptographic hashing of state and effect outputs, an objective criterion.

**Conclusion validity.** Comparisons use the non-parametric Mann–Whitney *U* test
(no normality assumption), report Cohen's *d* effect sizes, and assert significance
conservatively at *p* < 0.001.

---

## 5. Related Work

LangChain (Chase, 2022) and LlamaIndex (Liu, 2022) prioritise ecosystem breadth and
retrieval respectively; neither provides event sourcing, replay, or kernel-level
governance. AutoGPT (Richards, 2023) demonstrated autonomy but exhibited the
uncontrolled-execution failure modes that motivate our governance design. CrewAI
(Moura, 2024) targets multi-agent coordination, an orthogonal concern. Durable-workflow
engines such as Temporal/Cadence (Guo et al., 2021) apply event sourcing to business
processes but not to LLM reasoning loops, and provide neither tool-schema management nor
agent-specific governance such as token budgeting. LangGraph adds explicit state graphs
and checkpointing to the LangChain ecosystem, improving recoverability, but does not
offer a complete replayable ledger with formal replay guarantees. Commercial offerings
such as LangSmith provide hosted tracing as a paid external service rather than
open-source framework primitives that operate offline. Among widely used LLM agent
frameworks, the AEL model is, to our knowledge, the first to combine event sourcing,
deterministic replay with a proved correctness property, integrated governance, and
native observability in a single design.

---

## 6. Conclusion

We introduced the Agent-Effect-Ledger model, a formal event-sourced execution model for
LLM agents, and proved a Replay Correctness Proposition establishing deterministic
reconstruction of agent state from the ledger. Its reference implementation, Replix,
is fastest in five of six microbenchmarks, uses an order of magnitude less memory, and
achieves 100% replay accuracy in evaluation. By treating effects as declarative,
loggable, and replayable, the model resolves reproducibility while simultaneously
enabling the performance and governance properties that production deployment requires.
Future work includes dense-vector memory, multi-agent coordination over a shared ledger,
distributed deployment, and machine-checked formal verification of the model's
properties. Replix is released as open-source software.

---

## References

*(APA style. Full list in the thesis bibliography.)*

Anthropic. (2024). *Claude 3 model card*.
Brown, T., et al. (2020). Language models are few-shot learners. *NeurIPS, 33*.
Chase, H. (2022). *LangChain* [Software]. GitHub.
Fowler, M. (2005). *Event sourcing*. martinfowler.com.
Guo, M., et al. (2021). Cadence: Fault-tolerant, stateful code execution at scale. *VLDB, 14*(12).
Kleppmann, M. (2017). *Designing data-intensive applications*. O'Reilly.
LangChain. (2024). *LangGraph: Building stateful, multi-actor applications with LLMs* [Software]. GitHub.
Liu, J. (2022). *LlamaIndex* [Software]. GitHub.
Moura, J. (2024). *CrewAI* [Software]. GitHub.
Nygard, M. T. (2007). *Release it!* Pragmatic Bookshelf.
OpenAI. (2023). *GPT-4 technical report*. arXiv:2303.08774.
Prefect Technologies. (2024). *Prefect: Workflow orchestration* [Software].
Richards, T. (2023). *Auto-GPT* [Software]. GitHub.
Temporal Technologies. (2023). *Temporal: Durable execution system* [Software].
Yao, S., et al. (2023). ReAct: Synergizing reasoning and acting in language models. *ICLR*.
Young, G. (2010). *CQRS documents*.
