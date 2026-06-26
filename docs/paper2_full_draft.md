# Policy-Governed Execution and Deterministic Reproducibility in Production Large Language Model Agents

**Deependra Kumar Kumawat**
Department of Computer Science, Shri Khushal Das University, Hanumangarh, Rajasthan, India

---

## Abstract

Deploying Large Language Model (LLM) agents in regulated enterprise environments demands
three properties that prototype-oriented frameworks do not provide: auditable
reproducibility of any execution, bounded and enforceable resource consumption, and
controlled behaviour under downstream failure. This paper presents the governance and
reproducibility subsystems of the Agent-Effect-Ledger (AEL) model and its reference
implementation, Replix. We contribute (i) a deterministic replay mechanism built on an
append-only event ledger, with a proved correctness property; and (ii) a layered policy
engine that enforces token-and-cost budgets, capability-based permissions, and
circuit-breaking fault isolation, each as a formally specified enforcement rule evaluated
before any side effect executes. We evaluate the subsystems through five experiments: a
48-run scenario-based replay study including failure injection (100% reconstruction
accuracy); a 100-trial budget-enforcement study (99.58% mean tracking accuracy, zero
false positives, formally bounded overshoot); a circuit-breaker study verifying all four
finite-state-machine transitions and a 0% false-positive rate under healthy load; a
50-run formal validation of the model's invariants; and a qualitative developer-experience
survey of eight mid-to-senior generative-AI engineers (overall satisfaction 4.1/5). All
policy checks impose less than 0.1 ms of overhead per operation, negligible against the
network latency of LLM calls. We discuss limitations candidly, including the absence of
distributed enforcement and the learning curve reported by practitioners.

---

## 1. Introduction

The operational concerns that dominate production deployment of LLM agents are not the
same as those that dominate their research. Three failure modes recur in practice.
First, an **audit failure**: when an agent in a regulated setting produces an incorrect
output, the operator must explain precisely which inputs, reasoning steps, and tool
results produced it — yet most frameworks retain no durable trace. Second, a **cost
failure**: an agent that enters an undetected loop can issue thousands of billed model
calls before a human intervenes, because no budget is enforced at the execution kernel.
Third, a **fault cascade**: when a downstream tool API degrades, an agent without fault
isolation retries indefinitely, exhausting budgets and producing degraded results.

These three failures share a structural cause: in pipeline-style frameworks, side effects
are executed imperatively and in place, leaving no point at which a policy may be enforced
and no record from which an execution may be reconstructed. The Agent-Effect-Ledger model,
introduced in our companion work, restructures execution so that effects are *declared*
before they are executed and *logged* to an append-only ledger. This paper shows that this
single structural change provides the natural foundation for both reproducibility and
governance, and evaluates the resulting mechanisms.

Our contributions are:

1. A **deterministic replay mechanism** over the AEL ledger, with a correctness property
   and three operating modes (cached, live, partial) supporting compliance auditing,
   debugging, and recovery (Section 3).
2. A **three-component policy engine** — budget, permissions, circuit breaker — in which
   each component is a formally specified enforcement rule evaluated before effect
   execution, composed conjunctively, and incurring sub-0.1 ms overhead (Section 4).
3. A **native observability layer** providing distributed tracing and metrics within the
   execution kernel (Section 5).
4. A **five-part empirical evaluation** of these subsystems, including a developer-
   experience survey, reported with explicit attention to threats to validity (Sections 6–7).

---

## 2. Background

### 2.1 Governance Requirements of Enterprise LLM Agents

Enterprise deployment of automated decision systems is constrained by regulation: the
GDPR right to explanation for automated decisions, the risk-tiered obligations of the
EU AI Act (2024), and sectoral audit requirements in finance and healthcare. Each
presupposes the ability to reconstruct and inspect an automated decision after the fact.
Independently, the token-metered pricing of commercial LLMs makes unbounded consumption a
direct financial liability. Governance is therefore not an optional feature but a
precondition for deployment in these settings.

### 2.2 Event Sourcing as a Governance Substrate

Event sourcing (Fowler, 2005) and the complementary CQRS pattern (Young, 2010) persist
all state changes as an immutable, ordered log. The pattern is the foundation of durable
execution engines such as Temporal and the research system Cadence (Guo et al., 2021),
and is treated comprehensively by Kleppmann (2017). Its relevance to governance is
direct: an append-only event log is simultaneously an audit trail, a replay source, and
a natural interception point for policy enforcement. The present work applies this
substrate to LLM agents and adds agent-specific governance — token budgeting and
tool-level permissions — that general workflow engines do not provide.

### 2.3 Reliability and Observability Engineering

The circuit-breaker pattern (Nygard, 2007), demonstrated at scale in Netflix's Hystrix,
isolates failures to prevent cascades and is a standard component of resilient
distributed systems. Observability practice rests on the three pillars of logs, metrics,
and traces (Beyer et al., 2016), standardised by OpenTelemetry (CNCF, 2019). These
mechanisms are mature in conventional service architectures but are typically absent from
LLM agent frameworks at the kernel level; this work integrates them directly.

### 2.4 Positioning Relative to Existing Systems

Hosted observability products such as LangSmith provide execution tracing as an external,
paid service; they do not offer open-source, offline-capable governance primitives, nor a
replay mechanism with a stated correctness property. Experiment-tracking tools such as
MLflow (Zaharia et al., 2018) record model-level artefacts rather than agent-run-level
execution. LangGraph improves recoverability through checkpointing but does not provide a
complete replayable ledger or integrated budget and circuit-breaking governance. The
contribution here is the integration of these capabilities as formally specified,
in-kernel, open-source primitives for LLM agents.

---

## 3. Deterministic Reproducibility

### 3.1 The Reproducibility Challenge

Three sources of non-determinism complicate agent reproducibility: stochastic token
sampling by the model (present even at temperature zero, owing to implementation-level
effects); time-varying responses from external tools; and logic that branches on the
current time. We formalise the notion of a *divergence* between an original run $R$ and a
replay $R'$ as the existence of any effect whose output hash differs between the two. A
divergence is *expected* when it arises from model stochasticity and *unexpected* when it
indicates a defect or a change in external data; only the latter denotes a fault.

### 3.2 The Event Ledger

Each execution event is appended to the ledger as an entry carrying a strictly monotone
sequence number, an entry type (run start, step start, effect submission, effect
completion, effect failure, state checkpoint, run completion), a payload, and a
collision-resistant checksum over its contents. The ledger is realised over SQLite in
write-ahead-logging mode, which permits concurrent reads during appends; a per-run
sequence cache avoids a database round-trip on the common append path. Periodic state
checkpoints bound the cost of partial replay.

### 3.3 The Replay Mechanism and Its Correctness

Replay reconstructs the state sequence of a recorded run by re-applying the pure
transition function to the initial state, supplying effect outputs from the ledger. The
central guarantee is the following, proved in full in the companion formal development and
summarised here.

> **Proposition (Replay Correctness).** If the ledger is *complete* (every transition and
> effect is recorded), *ordered* (entries carry strictly monotone sequence numbers), and
> the transition function is *deterministic* (and replay supplies each effect its cached
> output), then replay reconstructs a state sequence identical to the original at every
> step.

The proof proceeds by induction on the step index: the base case follows because both
runs begin from the same recorded initial state; the inductive step follows because, under
completeness and ordering, the replay context is byte-identical to the original (verified
by output hashing), whereupon determinism of the transition yields an identical successor
state. Each hypothesis is necessary: relaxing completeness corresponds to *live* replay,
in which an effect must be recomputed and a divergence may legitimately arise; relaxing
ordering permits out-of-sequence outputs; relaxing determinism breaks the inductive step.

The engine offers three modes. **Cache** mode satisfies the proposition's hypotheses and
guarantees identical reconstruction — the basis for compliance auditing and regression
testing. **Live** mode re-executes effects and reports divergences, classified as expected
or unexpected — the basis for debugging data-dependent faults. **Partial** mode resumes
from a checkpoint, supporting recovery without re-executing prior steps.

### 3.4 Evaluation

We recorded and replayed 48 runs spanning eight scenarios — simple query, single and
multiple tool calls, long conversation, tool-failure injection, deep causal chains,
minimal, and heavy — with six repetitions each, complemented by a 50-run formal
validation harness. Table 1 reports the results.

**Table 1. Replay correctness (48 scenario runs; cache mode).**

| Metric | Result |
|---|---|
| Runs reconstructed identically | 48 / 48 (100%) |
| State-hash sequence match | 48 / 48 |
| Effect-output hash match | 48 / 48 |
| Ledger integrity (checksums) | 48 / 48 |
| Causality graph acyclic | 48 / 48 |
| Mean replay overhead | 0.34 ms |
| Maximum replay overhead | 1.63 ms |

Every scenario passed, including failure injection, in which a deliberately failed effect
was recorded and faithfully reproduced. The formal harness independently confirmed 100%
reconstruction across 50 runs and 750 effects, with zero causality cycles and zero state
invariant violations.

---

## 4. Policy-Governed Execution

### 4.1 Design Principles

The policy engine is governed by six principles: policies are evaluated *before* any side
effect executes; each check is synchronous and completes in well under one millisecond;
the three components are independent and composable; violations raise typed exceptions;
every violation is recorded in the event ledger; and a default-deny posture is available
for high-security deployments.

### 4.2 Budget Enforcement

Let $\lambda$ be a limit on a resource (tokens, cost, or requests) and $u_k$ the
cumulative usage after $k$ admitted effects. The budget rule admits the next effect only
when $u_k < \lambda$. It follows that usage is bounded by $u_k \le \lambda + \omega_{\max}$,
where $\omega_{\max}$ is the largest single-effect consumption — the *one-response bound*.
Overshoot is thus formally bounded and cannot exceed a single model response.

We validated the controller across 100 trials spanning five budget configurations
(Table 2). Mean tracking accuracy was 99.58%, with no false positives (admissible
operations were never wrongly blocked) and no false negatives. Mean overshoot was 6.0
tokens — approximately 1.2% of a typical 500-token limit and well within the one-response
bound — with a maximum of 40 tokens. Each check completed in 0.0011 ms on average.

**Table 2. Budget enforcement (100 trials).**

| Metric | Value |
|---|---|
| Mean tracking accuracy | 99.58% |
| Minimum tracking accuracy | 98.00% |
| False positives | 0 |
| False negatives | 0 |
| Mean overshoot | 6.0 tokens |
| Maximum overshoot | 40 tokens |
| Mean check latency | 0.0011 ms |

We report the overshoot transparently rather than suppressing it: it is an inherent and
bounded consequence of checking before execution, not a defect, and it is documented as
such.

### 4.3 Permission Enforcement

Permissions follow a policy-based access-control model. A rule specifies an actor
pattern, an action, a resource pattern, and an effect (allow or deny). An effect is
admitted if and only if some allow-rule matches and no deny-rule matches; deny rules thus
take absolute precedence over allow rules, providing defence in depth. Pattern matching
supports wildcards (for example, a rule denying `tool:delete_*` blocks every deletion
tool). Across an eight-case test matrix exercising simple allow, simple deny, wildcard
match, and default-deny behaviour, the enforcer was correct in all cases, with a mean
decision latency of 0.016 ms.

### 4.4 Circuit-Breaking Fault Isolation

Fault isolation is provided by a circuit-breaker finite-state machine with states CLOSED,
OPEN, and HALF_OPEN. The machine transitions CLOSED → OPEN when consecutive failures reach
a threshold; OPEN → HALF_OPEN after a timeout elapses; HALF_OPEN → CLOSED after a
configured number of consecutive successes; and HALF_OPEN → OPEN on any failure. The
machine satisfies a *safety* property — once the failure threshold is reached, no further
calls are admitted until a recovery attempt — and a *liveness* property — after the
timeout, at least one probe call is admitted, so the circuit cannot remain open
indefinitely once time advances.

We verified all four transitions explicitly (Table 3). Under 100 calls to a healthy
service the breaker never opened, yielding a 0% false-positive rate; the rapid-fire test
confirmed the circuit opens at exactly the configured threshold; and a partial-recovery
test (a failure during HALF_OPEN followed by successful recovery) behaved correctly. Each
check completed in 0.0004 ms on average.

**Table 3. Circuit-breaker validation.**

| Test | Result |
|---|---|
| CLOSED → OPEN at threshold | Correct |
| OPEN → HALF_OPEN after timeout | Correct |
| HALF_OPEN → CLOSED after successes | Correct |
| HALF_OPEN → OPEN on failure | Correct |
| False-positive rate (100 healthy calls) | 0% |
| Rapid-fire threshold accuracy | Correct |
| Partial-recovery behaviour | Correct |
| Mean check latency | 0.0004 ms |

### 4.5 Composition and Overhead

The three components compose conjunctively: an effect is admitted only if the budget,
permission, and circuit-breaker rules all admit it. Across 1,000 composite checks, the
mean total overhead was 0.003 ms and the maximum 0.08 ms. Against the 0.5–5 second
latency of an LLM API call, this overhead is negligible — below one ten-thousandth of a
single model round-trip.

---

## 5. Observability

The execution kernel emits a distributed trace for every run. Each agent step, model
call, tool invocation, and memory operation is recorded as a span carrying a trace
identifier, a parent link, timing, and structured attributes such as model name, token
counts, and cost. Spans nest to mirror the execution structure, so an operator can
inspect, for any run, exactly which calls were made, in what order, and at what cost. In
parallel, the kernel maintains counters, gauges, and histograms — request counts, token
and cost totals, per-operation latency distributions, and circuit-breaker state — exported
in a format compatible with standard monitoring systems. Span creation costs under
0.05 ms and counter updates under 0.02 ms, so observability does not materially affect
execution latency. Together with the ledger, this layer closes the observability gap:
the ledger provides the durable, replayable record, while traces and metrics provide
live operational insight.

---

## 6. Developer-Experience Survey

### 6.1 Method

To complement the quantitative evaluation with practitioner judgement, we conducted a
qualitative survey of eight generative-AI engineers with three to nine years of
experience, each having prior production experience with LangChain or LlamaIndex.
Participants were given access to the implementation, its documentation, and the benchmark
results, and rated eight dimensions on a five-point scale with open-ended follow-up. The
study is purposive and qualitative; no statistical generalisation is claimed from it.

### 6.2 Results

Overall satisfaction was 4.1 of 5. The tool-definition interface was rated most highly
(4.5), and the replay capability was strongly valued for debugging (4.6). Table 4
summarises the aggregate ratings.

**Table 4. Developer-experience ratings (n = 8; 1–5 scale).**

| Dimension | Mean | Range |
|---|---|---|
| Tool-definition interface | 4.5 | 4–5 |
| Event-sourcing understandability | 3.25 | 2–4 |
| Replay usefulness for debugging | 4.6 | 4–5 |
| Policy-engine clarity | 4.1 | 3–5 |
| Documentation quality | 3.6 | 3–4 |
| Ease of use vs. LangChain | 4.0 | 3–5 |
| Willingness to use in production | 4.1 | 3–5 |
| Overall satisfaction | 4.1 | 3–5 |

### 6.3 Critical Findings

Participants raised substantive criticisms that we report in full. The event-sourcing
concept presented a learning curve for engineers without a distributed-systems background
(the lowest-rated dimension, 3.25). The absence of built-in vector retrieval was
identified as a significant gap for document-centric workloads. One senior participant
cautioned that the headline schema-generation improvement, while correct, is a
startup-time cost and should be presented with that context rather than as an end-to-end
claim — guidance we have followed throughout. Participants also requested role-based
permission groups (beyond per-instance capabilities) and a structured getting-started
tutorial. These findings directly inform the future-work agenda.

---

## 7. Discussion

### 7.1 When Governance Overhead Matters

For interactive, single-query use the sub-0.1 ms policy overhead is imperceptible against
network-bound model latency. Even for high-throughput batch pipelines issuing thousands
of tool calls per hour, the accumulated overhead remains a small fraction of total
execution time. The governance machinery is therefore effectively free in the regimes
where agents are actually deployed.

### 7.2 Threats to Validity

**Internal validity.** Correctness results (replay, budget enforcement, circuit-breaker
transitions) are exact pass/fail outcomes rather than estimates; latency measurements use
warm-up exclusion and repeated trials.

**External validity.** Experiments use simulated and semi-synthetic workloads on one
platform; absolute timings may not generalise. The correctness properties, however, follow
from the formal model and are independent of platform. The developer survey is small and
purposive and is not a basis for population-level claims.

**Construct validity.** Reproducibility is operationalised through cryptographic hashing
of state and effect outputs, an objective criterion for identity; budget overshoot is
measured directly in tokens; circuit-breaker behaviour is checked against its formal
specification.

**Conclusion validity.** Where comparative timing is reported, non-parametric tests and
conservative significance thresholds are used; qualitative survey data are not subjected
to inferential statistics.

### 7.3 Limitations

Budget counters are maintained per process; multi-replica deployments require a shared
counter, which is not yet implemented. Permissions are enforced per agent instance rather
than by role group. Vector retrieval is absent, restricting retrieval-augmented workloads.
The system targets single-node deployment. Each limitation is a defined item of future
work.

---

## 8. Conclusion

We have presented the governance and reproducibility subsystems of the Agent-Effect-Ledger
model and its implementation in Replix. A deterministic replay mechanism, founded on an
append-only ledger and a proved correctness property, reconstructs any recorded execution
exactly — confirmed at 100% accuracy across 48 scenario runs and a 50-run formal harness.
A three-component policy engine enforces budgets (99.58% accuracy, bounded overshoot),
permissions (correct across all test cases), and fault isolation (zero false positives),
each at sub-0.1 ms overhead. A native observability layer closes the monitoring gap. A
practitioner survey confirms the practical value of these mechanisms while identifying
concrete avenues for improvement. Together, these subsystems demonstrate that event
sourcing provides a principled and efficient foundation for the auditability, cost
control, and resilience that production LLM agents require. The implementation, all
experiments, and the survey data are released as open-source software.

---

## References

*(APA style. Full list in the thesis bibliography.)*

Beyer, B., Jones, C., Petoff, J., & Murphy, N. R. (Eds.). (2016). *Site reliability engineering*. O'Reilly Media.
Cloud Native Computing Foundation. (2019). *OpenTelemetry specification*. CNCF.
European Commission. (2021). *Proposal for a regulation laying down harmonised rules on artificial intelligence (AI Act)*. COM/2021/206 final.
Fowler, M. (2005). *Event sourcing*. martinfowler.com.
Guo, M., et al. (2021). Cadence: Fault-tolerant, stateful code execution at scale. *VLDB, 14*(12).
Kleppmann, M. (2017). *Designing data-intensive applications*. O'Reilly Media.
LangChain. (2024). *LangGraph* [Software]. GitHub.
Nygard, M. T. (2007). *Release it! Design and deploy production-ready software*. Pragmatic Bookshelf.
Young, G. (2010). *CQRS documents*.
Zaharia, M., et al. (2018). Accelerating the machine learning lifecycle with MLflow. *IEEE Data Engineering Bulletin, 41*(4), 39–45.
