<!--
============================================================
SYNOPSIS — SHRI KHUSHAL DAS UNIVERSITY
Formatting for final typesetting (Word / LaTeX):
  Paper: A4, printed both sides
  Title: 16pt Bold
  Headings: 14pt Bold ; Sub-headings: 14pt
  Running text: 12pt Times New Roman
  Paragraph spacing: 1.5
  Margins: Left 4cm; Top/Bottom/Right 2.5cm
  Page numbering: properly numbered
  Bibliography style: APA
  Submit: 4 spiral-bound hard copies + 1 soft copy
============================================================
-->

# Agent-Effect-Ledger: A Formal Event-Sourced Execution Model for Governable and Reproducible Large Language Model Agents

### *Replix: Reference Implementation and Empirical Evaluation*

---

<div align="center">

**Synopsis submitted to**

**Shri Khushal Das University, Pilibanga, Hanumangarh**

In partial fulfillment of the requirements
For the Degree of **Doctor of Philosophy**

In the Subject of **Computer Science**

By

**Deependra Kumar Kumawat**

Enrolment No: ___________________________

Under the Supervision of

**(Name & Designation of Supervisor)**
___________________________

**SHRI KHUSHAL DAS UNIVERSITY**
**HANUMANGARH, RAJASTHAN**

Year: __________

</div>

---

<div style="page-break-after: always;"></div>

## 2. Supervisor Certificate

### CERTIFICATE BY THE SUPERVISOR

Certified that —

1. I am willing to guide the research work of **Deependra Kumar Kumawat** on the above subject if
   he is registered for Doctor of Philosophy in **Computer Science**.

2. To the best of my knowledge, the subject selected has not been studied and is not
   being studied so far in any university.

3. The present subject is of sufficient scope to keep the candidate engaged for three
   or more years towards his Ph.D. work.

4. The topic will lead to a valuable contribution. I have seen and approved the outline
   and bibliography, etc. submitted by the candidate.

5. Necessary facilities are available in the Department for the above research work
   (Certificate from Dean/HOD Department with regard to facilities available is enclosed).

6. The candidate is not under my close relationship (as the term close relationship has
   been defined in the examination ordinance of the University).

<br>

Signature of Scholar: _____________________ &nbsp;&nbsp;&nbsp;&nbsp; Name and Signature of Supervisor: _____________________

---

<div style="page-break-after: always;"></div>

## 3. Index

| S. No. | Section | Page |
|--------|---------|------|
| 1 | Title of the Proposed Research Work | 1 |
| 2 | Supervisor Certificate | 2 |
| 3 | Index | 3 |
| 4 | Introduction | 4 |
| 5 | Extensive Literature Review | 7 |
| 6 | Objectives | 12 |
| 7 | Hypothesis / Research Questions | 13 |
| 8 | Methodology to be Adopted (incl. Threats to Validity) | 14 |
| 9 | Limitations of Research Work | 18 |
| 10 | Chapter Scheme | 19 |
| 11 | References / Bibliography | 21 |

*(Page numbers to be finalised after typesetting.)*

---

<div style="page-break-after: always;"></div>

## 4. Introduction

### 4.1 Context: The Rise of Large Language Model Agents

Large Language Models (LLMs) such as GPT-4 (OpenAI, 2023), Claude 3 (Anthropic, 2024),
and Gemini (Google, 2024) have fundamentally reshaped artificial intelligence,
demonstrating sophisticated natural-language understanding, code generation, and
multi-step reasoning. A particularly significant development is the emergence of
**LLM agents** — systems that augment a language model with external tools, persistent
memory, and iterative planning so that the model can not merely answer questions but
also take actions in the world. The dominant execution paradigm for such agents is the
**ReAct** loop (Yao et al., 2023), in which the model alternates between reasoning
traces (*Thought*) and tool invocations (*Action*), incorporating the results
(*Observation*) into subsequent reasoning. Industry analysts project that autonomous
agents will drive a substantial fraction of routine operational decisions within the
present decade, and frameworks such as LangChain (Chase, 2022) and LlamaIndex
(Liu, 2022) have made the construction of such agents widely accessible.

### 4.2 The Production Deployment Problem

While existing frameworks excel at rapid prototyping, deploying LLM agents in
production enterprise environments exposes five interrelated and critical shortcomings.
These observations apply most directly to the **most widely used LLM agent frameworks**
(notably LangChain and LlamaIndex); more recent systems such as LangGraph, and durable-
workflow engines such as Temporal and Prefect, address some of these concerns partially,
as discussed in Section 5:

- **Reproducibility (SP1):** Agent executions are non-deterministic and leave no
  durable audit trail. When an agent produces an incorrect or harmful output, engineers
  cannot reconstruct the exact sequence of reasoning steps and tool calls that produced
  it, rendering debugging and regulatory auditing practically impossible.

- **Performance (SP2):** Existing frameworks introduce substantial overhead. Measured
  on identical hardware, LangChain requires approximately 6.8 milliseconds for a single
  tool-schema generation operation and occupies roughly 150 MB of base memory — one to
  two orders of magnitude above the theoretical minimum.

- **Governance (SP3):** No mainstream open-source framework provides first-class
  mechanisms for token-budget enforcement, capability-based permission control, or
  regulatory compliance. Uncontrolled agents have been documented to incur runaway API
  costs.

- **Observability (SP4):** Agent execution is effectively a black box; there is no
  native distributed tracing or metrics collection at the framework kernel level,
  hampering production monitoring and diagnosis.

- **Resilience (SP5):** Transient failures of downstream services are not isolated;
  in the absence of circuit-breaking mechanisms, a single failing tool API can trigger
  cascading retries that exhaust budgets and degrade the entire system.

### 4.3 The Central Insight

This research advances a single unifying thesis: the five shortcomings above are not
independent engineering inconveniences but symptoms of a common architectural root.
The most widely used frameworks model agent execution as a **stateful pipeline** in
which side effects are executed imperatively and state is mutated in place. The same
class of problems — auditability, reproducibility, and controlled failure — was solved a
decade earlier in the distributed-systems community through the **Event Sourcing**
pattern (Fowler, 2005), in which all changes to application state are persisted as an
immutable, ordered log of events from which the current state is always derivable. The
research hypothesis is therefore that applying event sourcing to LLM agent execution
simultaneously resolves reproducibility, performance, governance, observability, and
resilience.

The principal theoretical contribution is the **Agent-Effect-Ledger (AEL)** model, which
formalises agent execution as the triple

$$\mathrm{AEL} = (\mathcal{S}, \mathcal{E}, L),$$

where $\mathcal{S}$ is an immutable agent-state space, $\mathcal{E}$ is a set of
declaratively described effects, and $L$ is an append-only, totally-ordered ledger of
events. The state at any step $t$ is always recoverable by reduction over the ledger:

$$S_t = \mathrm{Reduce}(L_t, S_0),$$

where $L_t$ is the prefix of the ledger up to step $t$ and $S_0$ is the initial state.
A simplified view of the execution cycle is shown in Figure 1.

```
              ┌──────────────────────────────────────────────┐
              │                  AGENT                        │
              └──────────────────────────────────────────────┘
                                  │
                                  ▼
                 ┌──────────────────────────────────┐
                 │  State Transition  δ(Sₜ, γ)       │   (pure function)
                 └──────────────────────────────────┘
                                  │
                                  ▼
                 ┌──────────────────────────────────┐
                 │  Declarative Effects  E*          │   (LLM / tool / memory)
                 └──────────────────────────────────┘
                                  │
                                  ▼
                 ┌──────────────────────────────────┐
                 │  Append-only Ledger  L            │   (immutable, ordered)
                 └──────────────────────────────────┘
                          │                    │
              Sₜ = Reduce(Lₜ, S₀)              ▼
                          │            ┌──────────────────┐
                          └──────────► │  Replay Engine    │  (deterministic)
                                       └──────────────────┘

      Figure 1. The Agent-Effect-Ledger (AEL) execution cycle. Each step applies a
      pure transition δ, which declares effects; effects are logged to the ledger
      before and after execution; and state at any point is recoverable by reduction
      over the ledger, enabling deterministic replay.
```

### 4.4 The Proposed Model and Reference Implementation

The principal theoretical contribution of this work is the **Agent-Effect-Ledger (AEL)**
model, which formalises LLM agent execution as a triple of an immutable state space, a
set of declaratively described effects, and an append-only, totally-ordered ledger of
events. The model is accompanied by formal propositions — most importantly a **Replay
Correctness** proposition, proved by induction — establishing that, under completeness,
ordering, and determinism, replaying the ledger reconstructs an identical state sequence.

The model is realised in **Replix**, a production-oriented Python framework that serves
as the reference implementation and the vehicle for empirical evaluation. Replix
implements immutable agent state, declarative effects, an SQLite-backed event ledger
with write-ahead logging, a deterministic replay engine, an integrated policy engine
(budget, permissions, circuit breaker), and a native observability layer.

### 4.5 Summary of Key Results

Empirical evaluation establishes that Replix achieves a 1,684-fold improvement in tool
schema generation and a ten-fold reduction in memory footprint relative to LangChain,
with all microbenchmark improvements statistically significant (Mann–Whitney *U*,
*p* < 0.001; Cohen's *d* ≥ 2.7). The AEL model achieves 100% deterministic replay
accuracy across both a formal validation harness (50 runs) and a scenario-based
experiment (48 runs across eight scenarios, including failure injection). The policy
engine enforces budget limits with 99.58% tracking accuracy and zero false positives,
and the circuit breaker exhibits a 0% false-positive rate under healthy load. The
reference implementation passes 107 unit tests at a 100% pass rate. A developer
experience survey of eight mid-to-senior generative-AI engineers reports an overall
satisfaction of 4.1 out of 5.

### 4.6 Organisation of the Synopsis

The remainder of this synopsis presents an extensive literature review (Section 5),
the research objectives (Section 6), the hypothesis and research questions (Section 7),
the methodology (Section 8), the limitations of the work (Section 9), the proposed
chapter scheme of the thesis (Section 10), and the references (Section 11).

---

<div style="page-break-after: always;"></div>

## 5. Extensive Literature Review

### 5.1 Large Language Models and the Tool-Use Paradigm

The modern era of language modelling was inaugurated by the Transformer architecture
(Vaswani et al., 2017), whose self-attention mechanism enabled training at
unprecedented scale. Empirical scaling laws (Kaplan et al., 2020) demonstrated that
model capability improves predictably with parameters and data, motivating the
175-billion-parameter GPT-3 (Brown et al., 2020), which established few-shot learning
as a practical paradigm. The alignment of these models to human intent was achieved
through reinforcement learning from human feedback (Ouyang et al., 2022), yielding the
instruction-following behaviour central to contemporary assistants. Subsequent systems
— GPT-4 (OpenAI, 2023), Claude 3 (Anthropic, 2024), and Gemini (Google, 2024) —
extended reasoning, multimodality, and context length.

The capability most relevant to agents is **tool use** via the function-calling
interface introduced by OpenAI in 2023, whereby the model is supplied with structured
schemas describing available tools and emits structured invocations. The **ReAct**
framework (Yao et al., 2023) formalised the interleaving of reasoning and action that
became the canonical agent execution loop, and was complemented by work on
self-supervised tool learning (Toolformer; Schick et al., 2023) and multi-stage task
decomposition (HuggingGPT; Shen et al., 2023).

### 5.2 Existing LLM Agent Frameworks

**LangChain** (Chase, 2022) is the most widely adopted framework, offering composable
"chains", an extensive tool ecosystem, and broad provider support. Its strengths in
breadth are accompanied by documented weaknesses in production settings: high
per-operation overhead arising from per-call reflection, a large memory footprint, and
the absence of native auditing, budgeting, or fault isolation. **LlamaIndex** (Liu, 2022)
specialises in retrieval-augmented generation, providing sophisticated document
indexing and vector storage; its agent capabilities, added subsequently, remain
secondary to its retrieval focus. **AutoGPT** (Richards, 2023) demonstrated fully
autonomous goal-directed behaviour but also exposed the failure modes — unbounded
loops, uncontrolled expenditure, and unauditable execution — that motivate the present
research. **CrewAI** (Moura, 2024) addresses multi-agent role-based collaboration but
does not consider event sourcing, replay, or governance.

More recent systems partially address some of these concerns and must be acknowledged.
**LangGraph** models agent execution as an explicit state graph and offers checkpointing,
which improves recoverability relative to LangChain; however, it does not provide a
complete, replayable event ledger with formal replay guarantees, nor integrated budget
and circuit-breaking governance as kernel primitives. Durable-workflow engines such as
**Temporal** and **Prefect** (and the research system Cadence; Guo et al., 2021) apply
event sourcing and deterministic replay to general business processes, and are an
important conceptual precedent; they are not, however, LLM-agent frameworks and provide
neither tool-schema management, LLM-provider abstraction, nor agent-specific governance
such as token budgeting. The contribution of this research is therefore not the
invention of event sourcing, but its first principled application to LLM agent execution
through a formally specified model that simultaneously delivers reproducibility,
performance, governance, and observability. Systematic evaluation of agents has been advanced by AgentBench (Liu et al., 2023), and complementary directions
include declarative prompt optimisation (DSPy; Khattab et al., 2023) and lifelong skill
acquisition (Voyager; Wang et al., 2023). Across this landscape, no widely used LLM
agent framework simultaneously provides event sourcing, deterministic replay, integrated
governance, and native observability.

### 5.3 Event Sourcing and Command-Query Responsibility Segregation

Event sourcing, articulated by Fowler (2005), persists all state changes as an immutable
event sequence, deriving current state by reduction over the log. The complementary
Command-Query Responsibility Segregation pattern (Young, 2010) separates the write model
from read-side projections. These patterns underpin durable workflow engines such as
Temporal and Cadence (Guo et al., 2021), which treat long-running business processes as
replayable execution histories, and are foundational to the broader treatment of
data-intensive systems by Kleppmann (2017). The present work draws an explicit and, to
the best of the candidate's knowledge, previously unexplored analogy: an LLM agent
execution is a long-running, stateful workflow that merits the same durability and
auditability guarantees, and the AEL model is the first to apply event sourcing to this
domain.

### 5.4 Production Machine-Learning Systems and Reliability Engineering

The gap between research prototypes and production systems is well documented. Sculley
et al. (2015) demonstrated that the supporting governance and infrastructure code in
production machine-learning systems vastly exceeds the model code itself, and Breck et
al. (2017) formalised production-readiness criteria. From distributed systems, the
circuit-breaker pattern (Nygard, 2007), proven at scale in Netflix's Hystrix, isolates
failures to prevent cascades — a safeguard absent from existing agent frameworks.
Observability practice rests on the "three pillars" of logs, metrics, and traces
(Beyer et al., 2016), standardised by OpenTelemetry (CNCF, 2019). Enterprise deployments
are further constrained by regulatory regimes — the GDPR right to explanation, the EU
AI Act (2024), and sectoral audit requirements — that demand precisely the auditability
that event sourcing provides.

### 5.5 Reproducibility in Artificial-Intelligence Research

A substantial body of work documents a reproducibility crisis in machine learning
(Gundersen & Kjensmo, 2018; Pineau et al., 2021), establishing that a majority of
published results cannot be reproduced. For LLM agents the problem is acute, owing to
stochastic model outputs, time-varying tool responses, and ephemeral state. Existing
experiment-tracking tools such as MLflow (Zaharia et al., 2018) capture model-level
artefacts but not the agent-run-level sequence of reasoning and tool interaction that
determines a specific output. The AEL ledger addresses exactly this gap by recording
every effect with sufficient fidelity to support deterministic replay.

### 5.6 Identified Research Gap

The literature establishes that (i) the ReAct loop is the de-facto agent paradigm;
(ii) existing frameworks are unsuited to production on five axes; (iii) event sourcing
solves the analogous problems in distributed systems; and (iv) no prior work has applied
event sourcing to LLM agents or provided integrated governance and observability as
kernel primitives. This gap defines the research problem addressed by the thesis.

---

<div style="page-break-after: always;"></div>

## 6. Objectives

The overarching objective of this research is to design, formally characterise,
implement, and empirically evaluate an event-sourced execution model for LLM agents
that achieves production-grade reproducibility, performance, governance, observability,
and resilience. The specific objectives are:

1. **(RO1)** To formulate the **Agent-Effect-Ledger (AEL)** model as a formal
   event-sourced execution model for LLM agents, and to state and prove its core
   properties — in particular a Replay Correctness proposition by induction.

2. **(RO2)** To design and implement a **deterministic replay engine** supporting
   cached, live, and partial replay modes with automatic divergence detection.

3. **(RO3)** To achieve order-of-magnitude **performance improvements** over existing
   frameworks through registration-time schema caching, lazy initialisation, and an
   asynchronous-first execution model.

4. **(RO4)** To design and implement an integrated **policy engine** providing token-and-
   cost budget enforcement, capability-based permission control, and circuit-breaking
   fault isolation, with negligible per-operation overhead.

5. **(RO5)** To implement a **native observability layer** providing distributed tracing
   and metrics collection within the framework kernel.

6. **(RO6)** To **empirically validate** all of the above through microbenchmarks,
   real-world multi-step agent workflows, formal-property validation, governance
   experiments, and a developer-experience survey, using rigorous statistical methods.

---

## 7. Hypothesis / Research Questions

### 7.1 Principal Hypothesis

*An event-sourced agent execution model — comprising immutable state, declarative
effects, and an append-only ledger — will achieve statistically significant performance
improvements over pipeline-based frameworks, will guarantee deterministic replay of any
recorded execution, and will permit production-grade governance enforcement at
sub-millisecond overhead.*

### 7.2 Research Questions

- **RQ1.** Can event-sourcing principles be applied to LLM agent systems to enable
  deterministic replay and complete audit trails without prohibitive overhead?

- **RQ2.** What architectural patterns and optimisation techniques achieve
  order-of-magnitude performance improvements in LLM agent frameworks?

- **RQ3.** How can a policy-based governance framework provide production-grade control
  over budget, permissions, and fault isolation in LLM agents?

- **RQ4.** What observability mechanisms are required for effective monitoring and
  debugging of production LLM agent systems?

---

<div style="page-break-after: always;"></div>

## 8. Methodology to be Adopted

### 8.1 Method and Approach

The research adopts the **Design Science Research (DSR)** paradigm (Hevner et al., 2004),
which is appropriate when the central contribution is a designed artefact whose utility
is demonstrated through construction and rigorous evaluation. The AEL model constitutes
the design-theoretic contribution; the Replix framework is the instantiated artefact;
and the empirical study constitutes the evaluation.

### 8.2 Research Design

The work proceeds through six phases: (1) problem identification and literature review;
(2) formal model design (AEL) and proof of its properties; (3) core implementation
(event ledger, tools, providers, replay engine); (4) governance and observability
implementation; (5) empirical evaluation; and (6) synthesis, thesis writing, and
open-source release.

### 8.3 Data Sources

All data are **primary**, generated by executing the framework and its competitors under
controlled conditions. Comparative baselines are LangChain 0.3.27 and LlamaIndex 0.14.12.
Real-world evaluation employs live public Application Programming Interfaces (GitHub,
PyPI, npm, Hacker News) with the Mistral-Small language model. All raw measurements are
retained as machine-readable records.

### 8.4 Sampling Technique and Sample Size

- **Microbenchmarks:** each operation is executed for 1,000 iterations with 50 warm-up
  iterations discarded, across six operations and three frameworks.
- **Real-world evaluation:** four complex multi-step use-cases, each executed on three
  frameworks.
- **Formal validation:** 50 simulated runs (250 transitions, 750 effects); policy
  validation across 1,120 enforcement checks.
- **Replay correctness:** 48 runs spanning eight scenarios (six repetitions each),
  including a failure-injection scenario.
- **Budget precision:** 100 trials across five budget configurations.
- **Circuit-breaker:** all four finite-state-machine transitions plus 100 healthy calls.
- **Developer-experience survey:** purposive sample of eight mid-to-senior generative-AI
  engineers (3–9 years' experience), each with prior LangChain or LlamaIndex experience.

### 8.5 Data Analysis

Latency and memory measurements are summarised by mean, standard deviation, and the
95th and 99th percentiles. Between-framework differences are tested using the
**Mann–Whitney U** test, a non-parametric test that does not assume normality, and
effect sizes are reported using **Cohen's d**. Statistical significance is asserted at
*p* < 0.001. Correctness properties (replay accuracy, ledger integrity, causality
acyclicity, budget and circuit-breaker behaviour) are evaluated as exact pass/fail
proportions. Survey responses are analysed quantitatively (Likert means and ranges) and
qualitatively (thematic analysis of open-ended responses, including critical feedback).

### 8.6 Experimental Environment

All performance experiments are conducted on an Apple M1 Pro platform with 16 GB of
memory under Python 3.9.7, in an isolated process with garbage collection invoked
between measurements and peak memory captured via `tracemalloc`.

### 8.7 Threats to Validity

Following standard practice in empirical software-engineering research, the principal
threats to validity are identified and addressed as follows.

**Internal validity** concerns whether the measured effects are genuinely attributable to
the framework rather than to confounds. Measurement noise is mitigated by discarding 50
warm-up iterations, invoking garbage collection between runs, and averaging over 1,000
iterations. Correctness properties are evaluated as exact pass/fail proportions rather
than estimated quantities, eliminating measurement bias for those claims.

**External validity** concerns generalisability. Results are obtained on a single
hardware platform and against specific framework versions; absolute figures may not
generalise to other architectures or future releases. This threat is mitigated by
identifying the *architectural* root causes of each result (for example, per-call
reflection versus registration-time caching), which are properties of design rather than
of a particular version, and by complementing microbenchmarks with real-world,
API-bound workloads that reflect production conditions.

**Construct validity** concerns whether the measurements capture the intended concepts.
Latency is measured with a monotonic high-resolution clock and memory with the
interpreter's own allocation tracker, both standard instruments. Replay correctness is
operationalised through cryptographic hashing of state and effect outputs, providing an
objective and reproducible criterion for "identical" reconstruction.

**Conclusion validity** concerns the soundness of the statistical inferences.
Between-framework comparisons use the non-parametric Mann–Whitney *U* test, which makes
no normality assumption appropriate to skewed latency distributions; effect sizes are
reported via Cohen's *d*; and significance is asserted conservatively at *p* < 0.001.
The developer-experience survey is explicitly treated as a qualitative complement of
limited sample size, and no statistical generalisation is claimed from it.

---

<div style="page-break-after: always;"></div>

## 9. Limitations of Research Work

1. **Platform specificity.** Performance measurements are obtained on a single hardware
   platform (Apple M1 Pro); absolute figures and ratios may differ on other architectures.

2. **Framework-version dependence.** Comparative results reflect LangChain 0.3.27 and
   LlamaIndex 0.14.12 as available in early 2026; these frameworks evolve rapidly, though
   the architectural root causes of the measured differences are expected to persist.

3. **Single-node scope.** The reference implementation targets single-node deployments;
   distributed budget enforcement and multi-replica circuit breaking are identified as
   future work.

4. **Absence of vector retrieval.** The memory subsystem employs keyword-based similarity
   rather than dense-vector retrieval, so retrieval-augmented-generation workloads are
   outside the present scope.

5. **Single-agent focus.** Multi-agent coordination is not addressed.

6. **Survey scale.** The developer-experience survey is a purposive qualitative study of
   eight participants and is intended to complement, not substitute for, the quantitative
   evaluation.

---

## 10. Chapter Scheme

The proposed thesis is organised into nine chapters:

- **Chapter 1 — Introduction.** Background, problem statement (SP1–SP5), objectives,
  research questions, contributions, scope, and thesis organisation.

- **Chapter 2 — Literature Review.** Language models and tool use; agent frameworks;
  event sourcing and CQRS; reliability engineering; observability; production ML systems;
  reproducibility; and the synthesised research gap.

- **Chapter 3 — Research Methodology.** Design Science Research; the six-phase process;
  the evaluation framework; and ethical considerations.

- **Chapter 4 — The Agent-Effect-Ledger Model.** Design principles; the formal model and
  its propositions (including the Replay Correctness proof); core components; the event
  ledger; and the replay engine.

- **Chapter 5 — Performance Optimisation.** Analysis of existing-framework bottlenecks;
  optimisation techniques (schema caching, lazy initialisation, asynchronous design);
  network resilience; and benchmark results.

- **Chapter 6 — Governance and Observability.** The policy engine (budget, permissions,
  circuit breaker); distributed tracing; and metrics collection.

- **Chapter 7 — Empirical Evaluation.** Experimental design; the unit-test suite;
  microbenchmarks; real-world evaluation; formal-property validation; replay, budget,
  and circuit-breaker experiments; and the developer-experience survey.

- **Chapter 8 — Discussion.** Answers to the research questions; causal analysis of the
  results; contextualisation of headline figures; implications for framework design; and
  threats to validity.

- **Chapter 9 — Conclusion and Future Work.** Summary of contributions; key findings; and
  directions for future research, including distributed deployment, vector memory,
  multi-agent coordination, and formal verification of the policy machinery.

---

<div style="page-break-after: always;"></div>

## 11. References / Bibliography

*(APA style. Selected core references; the full thesis bibliography comprises 80+ works.)*

Anthropic. (2024). *Claude 3 model card*. Anthropic.

Beyer, B., Jones, C., Petoff, J., & Murphy, N. R. (Eds.). (2016). *Site reliability
engineering: How Google runs production systems*. O'Reilly Media.

Breck, E., Cai, S., Nielsen, E., Salib, M., & Sculley, D. (2017). The ML test score: A
rubric for ML production readiness and technical debt reduction. *Proceedings of the
IEEE International Conference on Big Data*, 1123–1132.

Brown, T., Mann, B., Ryder, N., Subbiah, M., Kaplan, J. D., Dhariwal, P., … Amodei, D.
(2020). Language models are few-shot learners. *Advances in Neural Information
Processing Systems, 33*, 1877–1901.

Chase, H. (2022). *LangChain* [Computer software]. GitHub.
https://github.com/langchain-ai/langchain

Cloud Native Computing Foundation. (2019). *OpenTelemetry specification*. CNCF.
https://opentelemetry.io

Cohen, J. (1988). *Statistical power analysis for the behavioral sciences* (2nd ed.).
Lawrence Erlbaum Associates.

European Commission. (2021). *Proposal for a regulation laying down harmonised rules on
artificial intelligence (Artificial Intelligence Act)*. COM/2021/206 final.

Fowler, M. (2005). *Event sourcing*. Retrieved from
https://martinfowler.com/eaaDev/EventSourcing.html

Google. (2024). *Gemini: A family of highly capable multimodal models*.
arXiv:2312.11805.

Gundersen, O. E., & Kjensmo, S. (2018). State of the art: Reproducibility in artificial
intelligence. *Proceedings of the AAAI Conference on Artificial Intelligence, 32*(1).

Guo, M., Grushko, D., Kryzhanivskyi, M., Patel, D., Sreedhar, R., Vaidyanathan, V., …
Bhattacharyya, D. (2021). Cadence: Fault-tolerant, stateful code execution at scale.
*Proceedings of the VLDB Endowment, 14*(12).

Hevner, A. R., March, S. T., Park, J., & Ram, S. (2004). Design science in information
systems research. *MIS Quarterly, 28*(1), 75–105.

Kaplan, J., McCandlish, S., Henighan, T., Brown, T. B., Chess, B., Child, R., … Amodei, D.
(2020). Scaling laws for neural language models. arXiv:2001.08361.

Khattab, O., Singhvi, A., Maheshwari, P., Zhang, Z., Santhanam, K., Vardhamanan, S., …
Potts, C. (2023). DSPy: Compiling declarative language model calls into self-improving
pipelines. arXiv:2310.03714.

Kleppmann, M. (2017). *Designing data-intensive applications: The big ideas behind
reliable, scalable, and maintainable systems*. O'Reilly Media.

Liu, J. (2022). *LlamaIndex* [Computer software]. GitHub.
https://github.com/run-llama/llama_index

Liu, X., Yu, H., Zhang, H., Xu, Y., Lei, X., Lai, H., … Tang, J. (2023). AgentBench:
Evaluating LLMs as agents. arXiv:2308.03688.

Moura, J. (2024). *CrewAI* [Computer software]. GitHub.
https://github.com/joaomdmoura/crewAI

Nygard, M. T. (2007). *Release it! Design and deploy production-ready software*.
Pragmatic Bookshelf.

OpenAI. (2023). *GPT-4 technical report*. arXiv:2303.08774.

Ouyang, L., Wu, J., Jiang, X., Almeida, D., Wainwright, C., Mishkin, P., … Lowe, R.
(2022). Training language models to follow instructions with human feedback. *Advances
in Neural Information Processing Systems, 35*, 27730–27744.

Pineau, J., Vincent-Lamarre, P., Sinha, K., Larivière, V., Beygelzimer, A.,
d'Alché-Buc, F., … Larochelle, H. (2021). Improving reproducibility in machine learning
research. *Journal of Machine Learning Research, 22*(1), 7459–7478.

Richards, T. (2023). *Auto-GPT: An autonomous GPT-4 experiment* [Computer software].
GitHub. https://github.com/Significant-Gravitas/AutoGPT

Schick, T., Dwivedi-Yu, J., Dessì, R., Raileanu, R., Lomeli, M., Zettlemoyer, L., …
Scialom, T. (2023). Toolformer: Language models can teach themselves to use tools.
*Advances in Neural Information Processing Systems, 36*.

Sculley, D., Holt, G., Golovin, D., Davydov, E., Phillips, T., Ebner, D., … Dennison, D.
(2015). Hidden technical debt in machine learning systems. *Advances in Neural
Information Processing Systems, 28*.

Shen, Y., Song, K., Tan, X., Li, D., Lu, W., & Zhuang, Y. (2023). HuggingGPT: Solving AI
tasks with ChatGPT and its friends in HuggingFace. *Advances in Neural Information
Processing Systems, 36*.

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., …
Polosukhin, I. (2017). Attention is all you need. *Advances in Neural Information
Processing Systems, 30*.

Wang, G., Xie, Y., Jiang, Y., Mandlekar, A., Xiao, C., Zhu, Y., … Anandkumar, A. (2023).
Voyager: An open-ended embodied agent with large language models. arXiv:2305.16291.

Yao, S., Zhao, J., Yu, D., Du, N., Shafran, I., Narasimhan, K., & Cao, Y. (2023). ReAct:
Synergizing reasoning and acting in language models. *Proceedings of the International
Conference on Learning Representations (ICLR)*.

Young, G. (2010). *CQRS documents*. Retrieved from
https://cqrs.wordpress.com/documents/cqrs-and-event-sourcing-synergy/

Zaharia, M., Chen, A., Davidson, A., Ghodsi, A., Hong, S. A., Konwinski, A., …
Talwalkar, A. (2018). Accelerating the machine learning lifecycle with MLflow. *IEEE
Data Engineering Bulletin, 41*(4), 39–45.

---

*Signature of Candidate: _____________________ &nbsp;&nbsp; Signature of Supervisor: _____________________*
