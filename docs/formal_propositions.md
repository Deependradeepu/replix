# Formal Propositions of the Agent-Effect-Ledger (AEL) Model

This document states and proves the core formal properties of the AEL model.
These propositions provide the theoretical foundation for the thesis and both
research papers.

---

## Preliminaries: Definitions

**Definition 1 (Agent State).**
An agent state $S$ is a tuple
$$S = (\rho, c, M, K, G)$$
where $\rho$ is a globally unique run identifier, $c \in \mathbb{N}$ is the step
counter, $M$ is an ordered sequence of messages, $K$ is a finite set of memory
keys, and $G$ is a set of goals. The space of all states is $\mathcal{S}$.

**Definition 2 (Effect).**
An effect $e$ is a tuple
$$e = (\iota, \tau, p, C, o)$$
where $\iota$ is a unique effect identifier, $\tau$ is the effect type, $p$ is the
declarative payload, $C \subseteq \mathcal{I}$ is the set of causal-predecessor
identifiers, and $o$ is the output (undefined until execution completes). The space
of all effects is $\mathcal{E}$.

**Definition 3 (Ledger).**
A ledger $L = \langle \ell_0, \ell_1, \ldots, \ell_n \rangle$ is a finite sequence
of entries, each $\ell_i = (\sigma_i, \theta_i, p_i, \chi_i)$ where $\sigma_i$ is a
strictly monotone sequence number ($\sigma_i < \sigma_{i+1}$), $\theta_i$ is the
entry type, $p_i$ is the payload, and $\chi_i = H(\sigma_i, \theta_i, p_i)$ is a
collision-resistant checksum under hash function $H$.

**Definition 4 (State Transition Function).**
The transition function
$$\delta : \mathcal{S} \times \Gamma \rightarrow \mathcal{S} \times \mathcal{E}^*$$
maps a state $S$ and execution context $\gamma \in \Gamma$ to a successor state
$S'$ and a (possibly empty) sequence of declared effects. $\delta$ is **pure**: it
has no side effects and depends only on its arguments.

**Definition 5 (Replay).**
Given ledger $L$ recorded from an original run $R$, the replay function
$\textit{replay}(L)$ reconstructs a state sequence
$\langle S'_0, S'_1, \ldots, S'_n \rangle$ by re-applying $\delta$ to the initial
state $S_0$ using the effect outputs cached in $L$.

---

## Proposition 1 (Determinism of the Transition Function)

**Statement.** For any state $S \in \mathcal{S}$ and context $\gamma \in \Gamma$,
the transition $\delta(S, \gamma)$ always yields the same successor state and the
same sequence of declared effects.

**Proof.** $\delta$ is defined as a pure function over immutable inputs
(Definition 4). $S$ is immutable (state transitions produce new objects via
`model_copy`, never mutating in place — invariant I3). The context $\gamma$ supplies
all external inputs (including cached effect outputs during replay). Since $\delta$
contains no reads of mutable global state, no clock reads, and no nondeterministic
sampling, by referential transparency the output is uniquely determined by
$(S, \gamma)$. $\blacksquare$

---

## Proposition 2 (Causality Acyclicity)

**Statement.** The causal-precedence relation induced by the `caused_by` sets of a
run's effects is a strict partial order; equivalently, the causality graph is a
Directed Acyclic Graph (DAG).

**Proof.** Define $e_j \prec e_i$ iff $\iota_j \in C_i$ (i.e. $e_j$ is a causal
predecessor of $e_i$). By construction, an effect $e_i$ may only reference
identifiers of effects that have already completed at the time $e_i$ is created
(the runtime appends `EFFECT_COMPLETED` for a predecessor before the successor's
`EFFECT_SUBMITTED`). Therefore $e_j \prec e_i \implies t(e_j) < t(e_i)$, where
$t(\cdot)$ is the strictly increasing creation timestamp. A cycle
$e_{i_1} \prec e_{i_2} \prec \cdots \prec e_{i_1}$ would imply
$t(e_{i_1}) < t(e_{i_1})$, a contradiction. Hence no cycle exists and the graph is
a DAG. $\blacksquare$

*Empirical confirmation:* verified by DFS cycle detection over 50 runs / 750
effects with zero cycles (`verify_causality_is_dag`).

---

## Proposition 3 (Replay Correctness) — Central Result

**Statement.** Let $R$ be an original run that produced the state sequence
$\langle S_0, S_1, \ldots, S_n \rangle$ and was recorded in ledger $L$. If

1. **(Completeness)** every state transition and effect of $R$ is recorded in $L$;
2. **(Ordering)** the entries of $L$ are totally ordered by strictly monotone
   sequence numbers; and
3. **(Determinism)** the transition function $\delta$ is deterministic
   (Proposition 1) and replay supplies each effect the cached output recorded in $L$;

then replay reconstructs an identical state sequence:
$$\forall i \in \{0, 1, \ldots, n\} : \; S'_i = S_i .$$

**Proof (by induction on the step index $i$).**

*Base case ($i = 0$).* Both the original run and the replay begin from the same
initial state $S_0$ (the `RUN_STARTED` entry fixes $\rho$ and the empty initial
state). Hence $S'_0 = S_0$.

*Inductive hypothesis.* Assume $S'_k = S_k$ for some $k \geq 0$.

*Inductive step ($k \rightarrow k+1$).* In the original run, the successor state was
produced by
$$(S_{k+1}, E_k) = \delta(S_k, \gamma_k),$$
where $\gamma_k$ contains the effect outputs observed at step $k$. By Completeness,
every effect in $E_k$ and its output $o$ is recorded in $L$; by Ordering, replay
retrieves exactly these outputs in the same order, so the replay context
$\gamma'_k$ satisfies $\gamma'_k = \gamma_k$ (the cached outputs are byte-identical,
verified by `output_hash`). By the inductive hypothesis $S'_k = S_k$. Therefore
$$(S'_{k+1}, E'_k) = \delta(S'_k, \gamma'_k) = \delta(S_k, \gamma_k) = (S_{k+1}, E_k),$$
where the middle equality follows from Determinism (Proposition 1) applied to
identical arguments. In particular $S'_{k+1} = S_{k+1}$.

By induction, $S'_i = S_i$ for all $i \in \{0, \ldots, n\}$. $\blacksquare$

**Corollary 3.1 (Hash Identity).** Since $S'_i = S_i$ for all $i$, and the state
hash $H_S$ is a deterministic function of the state fields (invariant I4),
$H_S(S'_i) = H_S(S_i)$ for all $i$. This is the property checked empirically by
`AELReplayVerifier`, which observed 100% agreement over 48 runs across 8 scenarios
and 50 runs in the formal validation harness.

**Remark (Necessity of the hypotheses).** Each hypothesis is necessary:
- Without **Completeness**, a missing effect output forces replay to recompute it,
  re-introducing nondeterminism (this is precisely *live* replay mode, where
  divergence is expected and detected).
- Without **Ordering**, effects could be supplied out of sequence, changing
  $\gamma'_k$ and hence $S'_{k+1}$.
- Without **Determinism**, identical inputs could yield different successors,
  breaking the inductive step.

---

## Proposition 4 (Budget Safety)

**Statement.** Let $\lambda$ be a budget limit on resource $r$ and let $u_k$ be the
cumulative usage of $r$ after $k$ admitted effects. If the budget check is evaluated
before each effect execution and admits an effect only when $u_k < \lambda$, then at
all times
$$u_k \leq \lambda + \omega_{\max},$$
where $\omega_{\max}$ is the maximum usage of any single effect (the *one-response
bound*).

**Proof.** The check admits the $(k{+}1)$-th effect only if $u_k < \lambda$. After
execution, $u_{k+1} = u_k + \omega_{k+1}$ where $\omega_{k+1} \leq \omega_{\max}$.
Thus $u_{k+1} < \lambda + \omega_{\max}$. Once $u_k \geq \lambda$, no further effect
is admitted, so usage cannot increase beyond $u_k \leq \lambda + \omega_{\max}$.
$\blacksquare$

*Empirical confirmation:* across 100 trials, average overshoot was 6.0 tokens and
maximum 40 tokens, both within the one-response bound; 0 false positives and 0
false negatives.

---

## Proposition 5 (Circuit Breaker Liveness and Safety)

**Statement.** The circuit breaker FSM satisfies:
(a) **Safety** — once $F_\theta$ consecutive failures occur in the CLOSED state, no
further calls are admitted until a recovery attempt; and
(b) **Liveness** — after the timeout $\tau$ elapses, at least one probe call is
admitted (the circuit cannot remain OPEN forever in the presence of elapsed time).

**Proof.**
*(a) Safety.* In CLOSED, the failure counter increments on each failure and resets on
success. When it reaches $F_\theta$, the FSM transitions to OPEN, where `can_execute`
returns false. No transition out of OPEN is possible except the time-triggered
OPEN $\rightarrow$ HALF\_OPEN. Hence calls are blocked until that transition.

*(b) Liveness.* The state accessor evaluates: if the current state is OPEN and
$(\text{now} - t_{\text{last\_failure}}) \geq \tau$, it transitions to HALF\_OPEN and
resets the half-open call counter to $0$. In HALF\_OPEN, `can_execute` returns true
while the half-open counter is below $\textit{half\_open\_max\_calls} \geq 1$. Since
real time is monotone and unbounded, the timeout condition eventually holds, so a
probe is eventually admitted. $\blacksquare$

*Empirical confirmation:* all four FSM transitions verified; 0/100 false positives
under healthy load; rapid-fire threshold and partial-recovery cases correct.

---

## Summary

| Proposition | Property | Empirical Validation |
|---|---|---|
| 1 | Transition determinism | Implicit in 100% replay |
| 2 | Causality is a DAG | 50/50 runs, 750 effects, 0 cycles |
| 3 | **Replay correctness (induction)** | **100%: 48/48 + 50/50 runs** |
| 3.1 | State hash identity | 100% hash agreement |
| 4 | Budget safety (one-response bound) | 100 trials, overshoot ≤ 40 tokens |
| 5 | Circuit breaker safety + liveness | All transitions + 0 false positives |

These propositions elevate the work from an engineering artifact to a formally
grounded contribution: the AEL model is not merely implemented and benchmarked,
but its central guarantees are proved and then empirically confirmed.
