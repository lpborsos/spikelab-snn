# SpikeLab SNN 0.4.0 Product Requirements Document

**Document status:** Future requirements approved for planning; numerical design proposed, not approved for implementation\
**Document revision:** 1.1\
**Target release:** `0.4.0`\
**Date:** 2026-09-17\
**Decision owner:** Repository maintainer\
**Prerequisite:** Completed release evidence for [0.3.0](PRD-0.3.0.md)\
**Release date:** Unspecified

## 1. Purpose and endpoint

The project pillar is **"to perform mathematical simulation or inference and training of spiking neural networks at its most simple basic form to demonstrate understanding of the mathematics"**.

Version `0.4.0` completes that bounded demonstration with six additions: Hebbian learning, pair-based spike-timing-dependent plasticity (STDP), reward-modulated STDP, adaptive thresholds, refractory periods, and recurrent connections. Each addition needs a small worked example whose equations, intermediate values, and output can be inspected. Recurrence includes both forward simulation and explicit gradients with respect to feedback weights. A recurrent forward pass alone does not complete that requirement.

Complete step-by-step calculations accompany this PRD: [local learning and neuron-state examples](../worked-examples-0.4.0.md) cover Hebbian learning, STDP, reward modulation, adaptive thresholds, and refractory periods; [recurrent examples](../worked-recurrence-0.4.0.md) cover forward feedback, temporal gradients, weight application, and final inference. Every method explains the selected formulas and values, the role of each parameter/hyperparameter/state, every substituted calculation, and its final outcome. These examples instantiate proposed conventions, not implemented or approved numerical behavior.
This is the intended project endpoint, subject to the release evidence below. It is not a platform-building milestone. `0.5.0` is deferred optional work, not a prerequisite for completing the project. Future nanoSpikeGPT and cyberspike, including the idea of detecting malicious activity in real packet captures, are motivations only. This release neither implements those systems nor establishes language-model capability, security-detection effectiveness, scale, deployment readiness, or biological fidelity.

## 2. Authority, baseline, and readiness

The current [mathematical specification](../math-spec.md), [architecture](../architecture.md), [ADR-0001](../adr/0001-core-design.md), and [ADR-0002](../adr/0002-encoding-inputs-and-clock.md) govern existing `0.2.0` behavior. The [0.2.0 PRD](PRD-0.2.0.md) defines the encoding/input expansion. These references do not already authorize the equations proposed here.

Existing `0.2.0` functionality includes encoding, dense fixed-weight LIF simulation, hard and soft reset, decoders, and trace persistence. The [0.3.0 PRD](PRD-0.3.0.md) records the completed explicit two-layer training foundation, with [release acceptance approved on 2026-10-17](../plans/SPL03-032.md#release-completion). The six additions in this document remain unimplemented proposals. This release must consume the completed evidence and actual interfaces; `0.3.0` completion does not authorize any `0.4.0` mathematics or implementation.

### 2.1 Blocking mathematical gate

All equations in Sections 5 through 9 are **candidate conventions pending maintainer approval**. Their precision makes a decision review possible; it does not make them normative. Before numerical implementation:

1. The `0.3.0` release criteria are complete, including explicit temporal differentiation, surrogate/reset convention, and frozen-weight inference evidence; see [the completion record](../plans/SPL03-032.md#release-completion).
1. Complete SPL04-001: record a maintainer decision on every candidate convention, with accepted ADR coverage and explicit implementation authorization. Address changes to ADR-0001's original feedforward/fixed-weight boundary explicitly; preserve its dependency, ownership, and baseline simulation rules.
1. Complete SPL04-002: review the supplied full walkthroughs and synchronize approved equations, indexing, validation, examples, and affected architecture/API contracts into the authoritative math and design documents. Approve the concrete fixtures and numerical tolerance policy rather than leaving example derivations to implementation.
1. If any proposal is changed or rejected, update this PRD and affected tasks before implementation. An unresolved choice blocks its numerical work; an implementation must not settle it implicitly.

Approval must specifically cover STDP pairing and equality, reward timing and absence of eligibility state, when a weight update takes effect, adaptive-state update order, refractory current disposal, recurrent delay, and the temporal derivative convention. No automatic clipping, normalization, weight decay, or stabilization is implied.

## 3. Scope and boundaries

### Required outcomes

| ID       | Outcome                                            | Observable completion                                                                                                                  |
| -------- | -------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| SPL04-G1 | Explain three local learning rules                 | A learner can reconstruct each weight delta from identified spike events, constants, and, where applicable, reward.                    |
| SPL04-G2 | Separate calculation from application              | A walkthrough returns a proposal without changing any caller-owned weights; a separate application returns new weights.                |
| SPL04-G3 | Explain two independent neuron extensions          | Tiny traces show exactly how adaptive state or a refractory counter changes spike timing.                                              |
| SPL04-G4 | Explain recurrent forward and backward computation | A one-step delayed two-neuron example exposes feedback current and nonzero temporal gradients for feedback weights.                    |
| SPL04-G5 | Infer with learned weights                         | A saved, learned parameter set can be loaded and used in frozen-weight inference with the same forward equations and auditable traces. |
| SPL04-G6 | Finish the mathematical demonstration              | Release evidence connects equations, examples, implementation, tests, and known limitations without requiring a later release.         |

### Required constraints

- NumPy is the only core numerical runtime dependency. Use CPU, unbatched, time-major arrays and explicit arithmetic, without autograd or an SNN framework runtime.
- Preserve `0.2.0` input/encoding, LIF, decoding, configuration, error, and serialization contracts for existing callers. An opt-in extension must not change a legacy run.
- Keep weights oriented `(output, input)`, spikes Boolean, and numerical traces `float64`. Refractory counters are integer state. All arithmetic inputs and derived numerical outputs must be finite; reject invalid/nonrepresentable results, rather than repairing them silently.
- Use an injected local NumPy generator only where randomness is actually needed. The required hand-worked examples use supplied deterministic spikes and weights. Never touch global RNG state.
- No caller-owned input, parameter, initial-state, reward, or trace array is mutated. Published numerical results own read-only arrays.
- Basic learning and recurrent-gradient examples keep threshold and leak fixed. Adaptive thresholds are an explicitly selected runtime-state extension, not threshold training.
- Demonstrate each local rule separately. Do not require local-rule/BPTT combinations, adaptive/refractory gradients, or a Cartesian product of all extensions and encoders.

### Non-goals

There is no RL environment, agent, policy/value function, reward predictor, delayed-credit benchmark, dataset service, live capture, packet parser, event-camera adapter, GPU/backend work, batching, optimizer framework, arbitrary graph engine, connection-delay distribution, architecture search, or biological simulator. No accuracy, energy, throughput, or scaling claim is a release criterion. No threshold/leak training is added by this release's basic examples. There is no requirement for unsupervised rules to optimize the `0.3.0` supervised loss or improve a classification metric.

## 4. Shared teaching and execution contract

### 4.1 Terms and shapes

A **local update** uses pre/post spike events at a synapse, optionally multiplied by a supplied reward. It is not called a loss gradient. A **gradient** is an explicit derivative or declared surrogate derivative of the `0.3.0` objective. A **proposal** contains the computed delta and its evidence but has no parameter side effect. **Application** constructs new parameter values. **Inference** runs the selected forward model with weights held fixed and no learning update.

| Quantity         | Shape                     | Meaning                                                                          |
| ---------------- | ------------------------- | -------------------------------------------------------------------------------- |
| `X`, `S`         | `(T, N_in)`, `(T, N_out)` | Presynaptic and postsynaptic Boolean spike trains.                               |
| `W`, `Delta_W`   | `(N_out, N_in)`           | Feedforward weights and proposed changes.                                        |
| `r`              | `(T,)`                    | Explicit finite scalar reward per timestep, shared by the demonstrated synapses. |
| `a`, `theta_eff` | `(N_out,)` per step       | Adaptive offset state and effective threshold.                                   |
| `c`              | `(N_out,)` per step       | Integer refractory counter at entry to a step.                                   |
| `R`              | `(N_out, N_out)`          | Feedback weights: row is receiver, column is previous-step sender.               |

All spike arithmetic converts Boolean events to zero/one at numerical boundaries. Input and output timelines share step indices. STDP time constants below are measured in **steps**, not milliseconds. Existing `timestep_ms` metadata must not silently rescale these rules. A physical-time STDP variant is outside this release.

### 4.2 One-record update order

The minimum learning unit is one short, complete spike record:

1. Validate the record, constants, parameter shapes, and initial state.
1. Run its forward pass with one fixed parameter snapshot. Collect input/output spikes and the ordinary simulation traces.
1. Compute local per-step contributions and their total from that completed record. The conceptual event order below remains observable even though this computation can be offline.
1. Return the proposal and all values needed to explain it. Do not apply it in this operation.
1. If explicitly requested, compute `W_new = W_old + Delta_W` in newly owned storage. Gradient-based recurrence instead uses the approved `0.3.0` optimizer convention, with the proposed signed update recorded separately from the gradient.
1. A subsequent training or inference record starts from its declared initial state and uses `W_new` only if the caller supplies it. A prior forward trace must not be rewritten to look as though it used new weights.

There are no within-record weight changes, hidden online updates, implicit epochs, or cross-record spike-pair history. The public workflow must label before, proposed, and after weights distinctly. Local rules may use prespecified pre/post trains for isolated arithmetic examples, but the end-to-end example must use postsynaptic spikes actually produced by the forward model.

## 5. Proposed local learning equations

### 5.1 Hebbian coincidence rule

Use the simplest unnormalized binary coincidence rule:

```text
H[t,j,i] = eta * S[t,j] * X[t,i]
Delta_W[j,i] = sum_t H[t,j,i]
W_new = W_old + Delta_W
```

`eta` is a finite nonnegative scalar. Zero means an exact no-update case. This rule has neither depression nor a homeostatic term; it does not mean covariance learning or Oja's rule. Negative initial weights remain valid. Weight growth is visible and unbounded by design for the bounded example; no clipping or normalization may be added without a separate approved requirement.

Required fixture: one neuron, `W_old=[[0.6]]`, `theta=1`, `beta=1`, hard reset, zero initial membrane, and `X[:,0]=[1,1]`. The unchanged forward equations give `U_pre=[0.6,1.2]`, `S=[0,1]`, and `U_post=[0.6,0]`. With `eta=0.5`, contributions are `[0,0.5]`, so `W_new=[[1.1]]`. The proposal alone leaves `W_old` at `0.6`. Fresh one-step inference on `[1]` is silent with `W_old` and spikes with `W_new`.

### 5.2 Pair-based STDP

Use all-to-all pairs within a single finite record, rather than nearest-neighbor pairing. For a pre-event at `t_pre` and a post-event at `t_post`, let `d=t_post-t_pre`:

```text
K(d) = +A_plus  * exp(-d / tau_plus)   if d > 0
K(d) = -A_minus * exp( d / tau_minus)  if d < 0
K(0) = 0
Delta_W[j,i] = sum over all X[t_pre,i] and S[t_post,j] events of K(d)
```

`A_plus` and `A_minus` are finite nonnegative weight increments, not additional learning rates. `tau_plus` and `tau_minus` are finite positive values in steps. Every ordered pre/post pair contributes exactly once. Equal-time events contribute zero to each other, but each may still pair with older events. There is no nearest-neighbor exclusion, cutoff window, spike multiplicity within a bin, or pair crossing a record boundary.

To make timing and reward modulation unambiguous, define the contribution at the step when each pair closes:

```text
C[t,j,i] = S[t,j] * sum_{u < t} X[u,i] * A_plus  * exp(-(t-u)/tau_plus)
           - X[t,i] * sum_{v < t} S[v,j] * A_minus * exp(-(t-v)/tau_minus)
Delta_W[j,i] = sum_t C[t,j,i]
```

Both sums use strictly earlier events; neither includes events newly recorded at `t`. This is equivalent to the pair sum, not a second algorithm. No eligibility-state optimization is required for the tiny examples.

Required fixtures:

- Reuse the actual forward trace from Section 5.1. With `A_plus=A_minus=1.2` and `tau_plus=tau_minus=1`, only `(t_pre=0,t_post=1)` contributes. The same-time pair `(1,1)` contributes zero. `Delta_W=1.2*exp(-1)`, and fresh one-step inference with `0.6+1.2*exp(-1)` crosses threshold `1`.
- Supply isolated pre events at `{0,2}` and post events at `{1,2}`. The pair ledger contains `+A*exp(-1)`, `+A*exp(-2)`, `-A*exp(-1)`, and zero for equal-time events when constants are symmetric. The total is `A*exp(-2)`. This distinguishes all-to-all pairing from nearest-neighbor pairing and tests a step containing both pre and post spikes.
- A single post-before-pre pair produces a negative delta; an all-silent record produces zero. Repeated records start with empty event history.

### 5.3 Reward-modulated STDP without delayed eligibility

For the same `C[t]`, propose immediate modulation at pair closure:

```text
C_reward[t,j,i] = r[t] * C[t,j,i]
Delta_W[j,i] = sum_t C_reward[t,j,i]
```

`r[t]` is supplied for that step and applied after its pre/post events determine `C[t]`. Rewards do not affect the forward spikes in this record. Both positive and negative finite rewards are accepted. Zero reward suppresses the closed pairs' contribution; it does not delay it. A reward delivered later cannot retroactively affect older pairs. All-ones reward must exactly reproduce the pair-based rule under the same arithmetic order.

No eligibility state is needed for this convention: there is no delayed credit assignment. Event history used to identify STDP pairs is not a decaying reward-eligibility variable. An eligibility trace, its decay, delayed reward schedule, or reward baseline would be a separate mathematical design and is excluded. The ADR must approve this deliberately narrow interpretation of reward-modulated STDP rather than imply that an RL algorithm has been implemented.

Required fixture: use Section 5.2's forward-generated pair. Compare reward at closure `r[1]=+1`, `0`, and `-1`: deltas are respectively `+1.2*exp(-1)`, zero, and `-1.2*exp(-1)`. An otherwise identical three-step supplied spike fixture with `r[1]=0,r[2]=1` and no pair closing at step `2` produces zero, demonstrating that late reward has no effect. Report the supplied reward sequence alongside the pair ledger and learned weights.

## 6. Proposed adaptive-threshold extension

Add exactly one floating-point state vector, the adaptive threshold offset `a`. Base threshold `theta_0` and leak `beta` remain fixed. Initial offset is explicitly zero in required examples; a supplied initial offset must be finite and nonnegative.

```text
a[-1] = a_initial
theta_eff[t] = theta_0 + a[t-1]
U_pre[t] = beta * U_post[t-1] + I[t]
S[t] = U_pre[t] >= theta_eff[t]
U_post[t] = reset(U_pre[t], S[t], theta_eff[t])
a[t] = rho * a[t-1] + kappa * S[t]
```

`rho` is finite in `[0,1]`; `kappa` is finite and nonnegative. Threshold equality still fires. Adaptation affects the next step, never the spike that created it. The state decays after the comparison in this candidate convention. Hard reset sets a spiking membrane to zero; soft reset subtracts the same effective threshold used for that step's comparison. Do not introduce an adaptation current, trainable `rho/kappa`, or a second adaptation state.

Required isolated fixture: `theta_0=1`, `beta=0`, hard reset, zero initial states, constant current `I=[1,1,1]`, `rho=0.5`, `kappa=1`. Effective thresholds are `[1,2,1.5]`, spikes `[1,0,0]`, and post-step offsets `[1,0.5,0.25]`. The fixed-threshold baseline emits `[1,1,1]`. With `kappa=0` and `a_initial=0`, the full trace must reduce to the existing LIF trace. `rho=0` and `rho=1`, plus a soft-reset effective-threshold case, defend update ordering and boundaries.

Trace the offset before/after the step and the effective threshold; these are runtime state and derived values, not learned weights. No gradient through adaptation is required. Independent inference with fixed weights must preserve the selected adaptive forward equations and reset adaptive state at record boundaries.

## 7. Proposed refractory extension

Use one nonnegative integer counter per neuron, with configured nonnegative integer duration `K`. Reject Boolean and fractional durations. The required examples initialize counters to zero. `c[t]` means the number of blocked steps remaining **at entry** to step `t`:

```text
if c[t] > 0:
    U_pre[t] = 0
    S[t] = False
    U_post[t] = 0
    c[t+1] = c[t] - 1
else:
    U_pre[t] = beta * U_post[t-1] + I[t]
    S[t] = U_pre[t] >= theta
    U_post[t] = reset(U_pre[t], S[t], theta)
    c[t+1] = K if S[t] else 0
```

This is per-neuron pseudocode for a vectorized masked transition. Synaptic current `I[t]` is still calculated and recorded during blocked steps, but discarded rather than integrated or saved. Blocked pre/post membrane values are clamped to zero by the declared model, not by an error-repair policy. No leak-only evolution or current backlog is implied. A spike at step `t` blocks exactly `t+1` through `t+K`; firing is allowed again at `t+K+1`.

The firing step itself uses the selected ordinary reset. For soft reset with `K>0`, its residual is visible at the firing step and then discarded when the next blocked step clamps the membrane. With `K=0`, no blocked step occurs and the existing hard/soft-reset trace is preserved exactly. Threshold and leak stay fixed; combination with adaptation is not required.

Required isolated fixture: `theta=1`, `beta=0`, hard reset, `K=2`, and five unit-current steps. Entry counters are `[0,2,1,0,2]`, spikes `[1,0,0,1,0]`, and pre-reset membranes `[1,0,0,1,0]`. Include `K=0`, `K=1`, a refractory interval extending past record end, and a soft-reset residual-disposal case. New records restart the counter; blocked spikes must not appear even under a large positive current.

## 8. Proposed one-step recurrent model

### 8.1 Forward dynamics and topology

Add one feedback matrix for a tiny recurrent layer with external input. Feedback always uses the complete previous-step spike vector:

```text
S[-1] = 0
I_external[t] = W @ X[t]
I_feedback[t] = R @ S[t-1]
I[t] = I_external[t] + I_feedback[t]
U_pre[t] = beta * U_post[t-1] + I[t]
S[t] = U_pre[t] >= theta
U_post[t] = reset(U_pre[t], S[t], theta)
```

There is no same-step feedback, neuron-order update, algebraic loop, or configurable delay. `R[j,k]` connects sender `k` to receiver `j` one step later. Use a dense two-neuron layer as the required topology; zero entries simply represent zero weights, not a trainable connectivity-mask system. Finite positive, negative, and zero feedback values are valid. Self-connections may be represented by diagonal entries with the same delay, but the required forward fixture uses only reciprocal off-diagonal weights.

Required forward fixture: `W=[[1],[0]]`, `R=[[0,1],[1,0]]`, `theta=[1,1]`, `beta=[0,0]`, hard reset, and `X[:,0]=[1,0,0,0]`. Output rows are `[[1,0],[0,1],[1,0],[0,1]]`; feedback current at step zero is zero. Capture external and feedback current separately as well as their sum. This fixture tests orientation, delay, equality, and absence of same-step cascading. A non-symmetric feedback fixture must additionally catch matrix transposition. `R=0` must reduce to the corresponding feedforward model. Feedback spike state restarts at zero for each record.

### 8.2 Explicit temporal gradients for feedback weights

Reuse the accepted `0.3.0` loss, surrogate derivative, reset derivative, and explicit reverse-time differentiation. Keep `theta`, `beta`, and initial states fixed. Do not replace recurrence with a detached previous-spike input while describing the result as full temporal differentiation.

For `delta_I[t]`, the total surrogate adjoint of the current after accounting for all future dependencies:

```text
dL/dR = sum_t outer(delta_I[t], S[t-1])
dL/dW = sum_t outer(delta_I[t], X[t])
```

In the reverse pass, each step must add `R.T @ delta_I[t+1]` to the spike adjoint at `t` before applying that step's approved surrogate derivative. The membrane-state path through `beta` and the approved reset derivative must also remain present. For the final step the future contribution is zero. Initial spikes are fixed zeros, so step zero has no direct feedback-weight contribution. Weight sharing accumulates contributions across the whole unrolled record; it is not a final-step-only gradient.

The hard-reset fixture in Section 8.1 proves forward recurrence only. The training example must use the approved `0.3.0` training reset. Under that PRD's accepted soft-reset-through-spike convention and mean-rate squared-error objective, the candidate one-layer reverse recurrence is:

```text
rates = sum_t S[t] / T
L = sum_j (rates[j] - y[j])**2 / (2 * N_out)
g[t] = 1 / (1 + abs(U_pre[t] - theta))**2
delta_I[T] = 0
q[t] = (rates - y) / (N_out * T) + R.T @ delta_I[t+1]
delta_I[t] = g[t] * q[t] + (1 - theta * g[t]) * beta * delta_I[t+1]
```

Here `y` is the explicit target rate vector, and `t` runs backwards from `T-1` to zero. This spells out the two future paths: feedback through spikes and membrane persistence through the differentiated soft reset. The formulas for `dL/dR` and `dL/dW` above then accumulate current adjoints. This is a proposed extension of the accepted `0.3.0` mathematics; the recurrent extension still requires separate approval.

The [complete recurrent walkthrough](../worked-recurrence-0.4.0.md) supplies the hand-unrolled forward, loss, surrogate factors, current adjoints, per-step feedback-weight contributions, summed gradients, applied update, and final inference now. SPL04-002 must review it against the final accepted `0.3.0` symbols and conventions before numerical work. If those conventions change, update both affected mathematical contracts and every dependent calculation before coding. The fixture must retain a nonzero feedback-weight gradient and a downstream temporal contribution that would disappear if feedback were detached.

Verification must distinguish the discontinuous hard-spike forward map from its surrogate derivative. Ordinary finite differences of hard spike counts are not proof of surrogate-gradient correctness. Follow the `0.3.0` verification contract: compare independently derived, short hand-unrolled surrogate calculations against per-step and accumulated production gradients. Optional finite differences may check a named smooth subexpression or surrogate primitive only; identify that function, constants, perturbations, and tolerances, and do not present the result as verification of the complete hard-spiking recurrent model. Do not change inference into a smooth-spike model to make a numerical check pass.

An application returns new `R` values and, only if selected by the approved example, new `W` values. Frozen-weight inference then runs the identical hard-spike recurrent forward equations with the updated matrices. Neither local learning of feedback weights nor combining recurrence with adaptive/refractory neurons is a release requirement.

## 9. Minimal product boundaries and demonstrations

### 9.1 Numerical API

Reuse the approved `0.3.0` separation between forward computation, derivative/update calculation, and parameter application. Add only the types/functions needed to express the six additions. Public names must be chosen against the actual released package in SPL04-003; this PRD does not claim new APIs exist.

The required consumer operations are:

- Compute a Hebbian, STDP, or reward-STDP proposal from validated traces and rule constants, with an inspectable contribution ledger.
- Apply an explicitly supplied proposal to its intended parameter snapshot, producing fresh parameters. Reject incompatible shapes and nonfinite results; never silently clip or apply to a different-shaped network.
- Run an explicitly selected adaptive, refractory, or delayed recurrent forward model and inspect its added state/current traces.
- Compute recurrent gradients using the `0.3.0` differentiation boundary, inspect the proposed update, apply it, and infer using fixed updated parameters.

Numerical modules cannot parse arguments, write artifacts, plot, or import optional references. Extend the existing neuron/network boundaries and the actual `0.3.0` training modules; do not create a backend interface, plugin registry, generic event bus, or optimizer hierarchy.

### 9.2 CLI and examples

Provide one small runnable example per required feature, plus a shared learned-weight inference walkthrough. They may share ordinary helper functions but must remain independently understandable. Fixtures above bound example size; longer sequences are not required for completion.

Reuse the `0.3.0` teaching command if it provides the necessary selection/output boundary. Otherwise add one narrow CLI route that selects a packaged demonstration and writes/prints its inspectable result; settle spelling in SPL04-003. Do not add a second numerical implementation in the CLI or require a new flag family for every matrix entry. Existing `0.2.0` invocations remain valid and unchanged. Python examples and CLI demonstrations must invoke the same numerical operations.

The smallest complete learning walkthrough must run actual baseline LIF spikes, calculate a local proposal, show that the original model is unchanged, explicitly apply the proposal, save/reload the learned weights, and perform fresh frozen-weight inference. Use the Hebbian fixture in Section 5.1 as the required deterministic case; STDP and reward-STDP examples also show their proposed and applied values. The recurrent example independently completes calculate-gradient, propose-update, apply, and infer.

Inference uses the same hard-spike forward equations as its training forward pass, with learning disabled and weights fixed for the whole record. A loaded model must include all forward settings needed to reproduce its result, not merely an anonymous matrix. Fresh state is the default required demonstration; state continuation is not added by this release.

### 9.3 Evidence and persistence

Reuse the current JSON metadata/NPZ numerical split and the accepted `0.3.0` learned-parameter format. Any extension must have an explicit versioned schema contract and leave old artifacts readable. Existing strict legacy trace loaders must not simply accept unknown arrays to accommodate new state.

For local learning, save or print the old weights, per-step contributions, pair identities for the short STDP examples, reward when used, summed proposal, applied weights, and before/after inference traces. For gradient learning, keep gradients distinct from signed parameter updates. For neuron extensions, include state traces and effective threshold or blocked-step mask. For recurrence, include `W`, `R`, separate current components, gradient contributions, and the final inference trace. Store large numerical arrays in NPZ, not duplicate JSON arrays; tiny console tables are acceptable for teaching.

Record release/schema version, selected rule/model, constants, initialization, input spikes or reproducible encoding details, and local RNG seed where used. No pickle. A reader must be able to recompute the worked examples without treating a rounded plot or prose claim as authoritative evidence.

## 10. Epics and user stories

All implementation stories are **planned and blocked by the mathematical gate**. No story is marked implemented by this document.

| Epic                                         | Story                                                                                   | User outcome                                                            | Owning tasks                |
| -------------------------------------------- | --------------------------------------------------------------------------------------- | ----------------------------------------------------------------------- | --------------------------- |
| SPL04-E1: Approve mathematics and boundaries | SPL04-S1: As a maintainer, I can approve every new equation before it becomes behavior. | Accepted ADR/math synchronization and preserved baseline contracts.     | SPL04-001 through SPL04-003 |
| SPL04-E2: Local learning                     | SPL04-S2: As a learner, I can reconstruct a Hebbian change.                             | Coincidence ledger, pure proposal, explicit application.                | SPL04-004, SPL04-007        |
| SPL04-E2: Local learning                     | SPL04-S3: As a learner, I can reconstruct every STDP pair.                              | Causal/anti-causal/equal-time pair evidence and all-to-all sum.         | SPL04-005, SPL04-007        |
| SPL04-E2: Local learning                     | SPL04-S4: As a learner, I can see exactly which reward modifies a pair.                 | Positive/zero/negative immediate modulation and late-reward exclusion.  | SPL04-006, SPL04-007        |
| SPL04-E3: Neuron state extensions            | SPL04-S5: As a learner, I can explain an adaptive threshold at each step.               | One-state adaptive trace and fixed-model reduction.                     | SPL04-008                   |
| SPL04-E3: Neuron state extensions            | SPL04-S6: As a learner, I can identify every refractory blocked step.                   | Counter/current/membrane trace and zero-duration reduction.             | SPL04-009                   |
| SPL04-E4: Recurrence                         | SPL04-S7: As a learner, I can follow a feedback spike and its gradient.                 | Delayed forward trace, explicit temporal adjoints, and feedback update. | SPL04-010 through SPL04-012 |
| SPL04-E5: Demonstrate and finish             | SPL04-S8: As a reviewer, I can reproduce learned-weight inference.                      | Runnable examples and reloadable numerical evidence.                    | SPL04-013 through SPL04-015 |
| SPL04-E5: Demonstrate and finish             | SPL04-S9: As a maintainer, I can close the project at 0.4.0.                            | Release evidence covers all six features and records limitations.       | SPL04-016 through SPL04-018 |

## 11. Dependency-ordered implementation tasks

Paths below identify affected ownership, not files created by this planning work. `0.3 training modules` means the actual modules delivered by [PRD-0.3.0.md](PRD-0.3.0.md), whose final paths must be recorded in SPL04-003. No upstream task IDs are assumed. All numerical tasks inherit SPL04-001 and SPL04-002 even when only direct dependencies are listed.

| Task      | Deliverable and observable acceptance                                                                                                                                                                                                                                                               | Dependencies                                     | Affected modules/documents                                                                                                      | Required evidence                                                                                                                                                                                                |
| --------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| SPL04-001 | Resolve the Section 2 gate with explicit maintainer approval, accepted ADR coverage, and review of every proposed convention. Record alternatives, including nearest-neighbor pairing and delayed eligibility, and why they are not selected. No numerical work starts with an unresolved decision. | Completed 0.3.0 release evidence                 | `docs/adr/`, this PRD, existing ADR references                                                                                  | Decision record naming approved equations, rejected alternatives, and preserved 0.2 contracts.                                                                                                                   |
| SPL04-002 | Review the supplied local-learning, neuron-state, and recurrent walkthroughs; synchronize approved math, terminology, state ownership, complete recurrent reverse recurrence, numerical tolerance policy, and hand fixtures. Every equation in code-bound tasks has a normative source.             | SPL04-001                                        | `docs/math-spec.md`, `docs/architecture.md`, `docs/glossary.md`, this PRD, worked-example companions                            | Independently checked equation-to-fixture table reviewed against the accepted ADR and 0.3 derivative contract; approved changes update all substituted calculations and outcomes, not only the formula headings. |
| SPL04-003 | Pin minimal API, module, CLI, and versioned artifact boundaries against the delivered 0.3 implementation; distinguish proposal/application and old/new parameters. Specify validation/error ownership and unsupported feature combinations explicitly.                                              | SPL04-002                                        | `docs/public-api.md`, `docs/architecture.md`, `types.py`, existing 0.3 training interfaces, `cli.py`, `serialization.py` design | Interface/shape/state/schema contract showing no change to legacy invocations or artifact interpretation.                                                                                                        |
| SPL04-004 | Implement the pure Hebbian coincidence proposal with the Section 5.1 ledger. Silent inputs and zero rate give zero deltas; caller arrays remain unchanged.                                                                                                                                          | SPL04-003                                        | 0.3 training boundary with a small local-rule module if needed, `validation.py`, `types.py`; focused tests                      | Exact hand delta and observable nonmutation; finite/shape/dtype rejection cases.                                                                                                                                 |
| SPL04-005 | Implement all-to-all pair STDP and closure-step contributions, including equality exclusion and per-record history reset.                                                                                                                                                                           | SPL04-003                                        | Local-rule numerical boundary, `validation.py`; focused tests                                                                   | Full pair ledger for Section 5.2; pre/post reversal changes sign as specified; equal-time and multiple-pair cases.                                                                                               |
| SPL04-006 | Implement immediate reward modulation of the same closure contributions without eligibility state or an RL dependency.                                                                                                                                                                              | SPL04-005                                        | Local-rule numerical boundary, `validation.py`; focused tests                                                                   | All-ones equivalence, positive/zero/negative modulation, late reward exclusion, malformed reward rejection.                                                                                                      |
| SPL04-007 | Reuse or minimally extend 0.3 parameter application for local proposals. Apply exactly once into new storage; old parameters and proposals remain intact; reject nonfinite resulting weights without partial application.                                                                           | SPL04-004, SPL04-005, SPL04-006                  | 0.3 parameter/update boundary, public types; focused tests                                                                      | Old/proposed/new matrices for all three rules, independent repeated applications, and real invalid-update failure.                                                                                               |
| SPL04-008 | Implement opt-in single-state adaptation, tracing effective thresholds and state. Preserve baseline when disabled and for zero adaptation from zero initial offset.                                                                                                                                 | SPL04-003                                        | `neurons/`, `simulation.py`, `types.py`, `validation.py`; focused tests                                                         | Section 6 full trace, equality, decay endpoints, and effective-threshold soft reset.                                                                                                                             |
| SPL04-009 | Implement opt-in refractory counter with declared blocked current/membrane handling and exact duration. Preserve ordinary hard/soft reset when duration is zero.                                                                                                                                    | SPL04-003                                        | `neurons/`, `simulation.py`, `types.py`, `validation.py`; focused tests                                                         | Section 7 full trace, duration boundaries, record restart, and residual disposal.                                                                                                                                |
| SPL04-010 | Implement delayed recurrent current and state with clear matrix orientation and trace decomposition. No same-step feedback.                                                                                                                                                                         | SPL04-003                                        | `network.py`, `simulation.py`, `types.py`, `validation.py`; focused tests                                                       | Section 8 alternating trace, non-symmetric orientation, zero-feedback reduction, and record restart.                                                                                                             |
| SPL04-011 | Extend explicit reverse-time computation to feedback weights, accumulating shared-weight contributions and future spike feedback while retaining the membrane/reset path.                                                                                                                           | SPL04-010; accepted 0.3 temporal differentiation | Actual 0.3 gradient/loss modules, recurrent forward trace boundary; focused tests                                               | Independent hand-unrolled nonzero feedback gradient, delayed downstream contribution, and per-step/accumulated agreement within declared tolerances under the approved surrogate convention.                     |
| SPL04-012 | Calculate a recurrent training proposal, explicitly apply it to new parameter values, and run frozen-weight inference with updated feedback weights.                                                                                                                                                | SPL04-011, SPL04-007                             | 0.3 training/application boundary, `network.py`, `simulation.py`; integration coverage                                          | Old/new feedback weights, gradient versus signed update, unchanged originals, full inference trace, and finite declared loss values. No universal loss-decrease claim.                                           |
| SPL04-013 | Support round-trip evidence and learned-model loading for the selected extensions under the versioned schema contract. Keep numerical arrays authoritative and old formats readable.                                                                                                                | SPL04-007 through SPL04-010, SPL04-012           | `serialization.py`, public types, 0.3 learned-parameter persistence; integration coverage                                       | Reloaded learned weights/settings reproduce the inference trace; bad shapes, missing required new state, and schema conflicts fail explicitly; old artifacts still load.                                         |
| SPL04-014 | Deliver the six small runnable Python demonstrations and the shared actual-forward local-learning-to-inference walkthrough. Keep individual examples independent of unsupported combinations.                                                                                                       | SPL04-013                                        | `examples/`, packaged presets/resources only where needed, numerical APIs                                                       | Recorded invocations with pair/contribution/state/gradient tables, learned parameter round trip, and output spikes matching approved fixtures.                                                                   |
| SPL04-015 | Expose the same demonstrations through the narrow CLI boundary fixed in SPL04-003. No formula or update logic in argument handlers.                                                                                                                                                                 | SPL04-014                                        | `cli.py`, shared application boundary, installed example resources; CLI integration coverage                                    | Actual installed CLI runs produce the expected learned-weight and state evidence; invalid selection/settings give documented failure without partial artifacts.                                                  |
| SPL04-016 | Close behavioral regression gaps across local rules, neuron states, recurrence, persistence, and CLI while preserving 0.2/0.3 contracts. No tests that merely echo mocks or pin private wiring.                                                                                                     | SPL04-015                                        | Existing unit/integration tests, `docs/verification.md`                                                                         | Release matrix in Section 12 mapped to observable assertions and actual example runs, including global RNG and caller-owned array safety.                                                                        |
| SPL04-017 | Publish accurate equations-to-code guidance, example commands, API contracts, limitations, and changelog. State what remains unsupported and that reward modulation is not RL.                                                                                                                      | SPL04-016                                        | Existing README, `docs/public-api.md`, `docs/limitations.md`, `docs/verification.md`, changelog, this PRD                       | Reviewer can reproduce each numerical demonstration using documented commands and distinguish implemented behavior from deferred plans.                                                                          |
| SPL04-018 | Collect canonical repository verification, packaging, installed examples/CLI evidence, and maintainer endpoint review. Close release only if all six features and learned inference are evidenced.                                                                                                  | SPL04-017                                        | Release metadata and existing release/evidence records                                                                          | Commands/results, release artifact identity, completed task statuses, known limitations, and explicit decision that no 0.5 work is required.                                                                     |

SPL04-004/005, SPL04-008, SPL04-009, and SPL04-010 can proceed independently after the gate and interface task, with ownership coordinated for shared trace types. Dependency ranges in the table are inclusive. No estimates or delivery dates are implied.

## 12. Verification requirements for implementation

This section specifies future implementation evidence. Authoring this PRD does not run checks or establish that any acceptance criterion has passed.

| Contract                      | Minimum discriminating evidence                                                                                                                                                                                                     |
| ----------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Hebbian arithmetic            | Exact per-step coincidence values; no-event/zero-rate no-update; applied weights change the declared inference spike.                                                                                                               |
| STDP arithmetic               | Positive, negative, same-time, and multiple-pair examples; full ledger matches closure-step sum; no cross-record pairing.                                                                                                           |
| Reward timing                 | All-ones equivalence, negative sign reversal, zero modulation, and late reward without eligibility has no retroactive effect.                                                                                                       |
| Proposal/application          | Calling calculation cannot change a later simulation using the original parameters. Application changes a newly constructed model only. Errors do not leave partially changed caller data.                                          |
| Adaptation                    | Every effective threshold and state value in the hand example; zero-adaptation baseline; decay endpoints; equality and soft reset use the same threshold.                                                                           |
| Refractory state              | Exact blocked interval, discarded current, zero-duration baseline, soft-reset residual disposal, and independent record reset.                                                                                                      |
| Recurrence                    | Separate current traces, one-step delay, no neuron-order cascade, non-symmetric orientation, zero-feedback baseline.                                                                                                                |
| Temporal gradient             | Nonzero feedback gradient, shared-weight sum over time, an identifiable future-feedback adjoint, and agreement with independent hand-unrolled surrogate arithmetic. Optional smooth-subexpression checks are identified separately. |
| Frozen-weight inference       | Before/after parameter provenance, same forward equations, no update during inference, fresh states, and trace equality after learned-model reload.                                                                                 |
| Boundaries                    | Wrong orientations, lengths, dtypes, nonfinite inputs/results, invalid durations/time constants, and unsupported combinations have explicit failures.                                                                               |
| Reproducibility and ownership | Repeated deterministic examples match; seeded optional stochastic inputs use only a local generator; inputs, initial state, rewards, parameters, and prior results remain unchanged.                                                |
| Existing behavior             | Relevant 0.2 and completed 0.3 behavioral regressions, old CLI invocations, and legacy artifact loading remain valid.                                                                                                               |

Tests must assert numerical behavior, state transitions, public errors, or reproducible end-to-end outcomes. They must not prove a surrogate derivative by finite-differencing the hard-spike objective, assert merely that a training function ran, or infer correctness from a plot. The release uses the repository's canonical formatting, linting, typing, non-reference tests/coverage, build, and relevant installed smoke gates as documented at implementation time. Optional external reference comparisons are not production dependencies and do not override approved equations.

## 13. Completion criteria and limitations

`0.4.0` is complete only when:

1. The math gate has passed, every implementation task has evidence, and approved documentation matches shipped behavior.
1. All six additions are independently demonstrated with the stated mathematical scope. A missing feedback gradient, absent reward-timing policy, or unevidenced refractory counter is incomplete work.
1. Local and gradient-based workflows visibly distinguish calculation, proposed updates, application, and frozen-weight inference; learned parameters round-trip and reproduce the chosen inference trace.
1. Basic examples retain fixed threshold/leak, while independent adaptive and refractory examples explain their runtime states without pretending those states are trained parameters.
1. Existing `0.2.0` contracts and completed `0.3.0` behavior remain intact, and the canonical implementation verification gates pass.
1. The maintainer can inspect the equations, source, hand examples, executable results, and limitations without requiring a larger application or later release.

Local plasticity here is a short-record teaching calculation, not a stability or convergence result. Immediate reward modulation does not solve delayed credit assignment. Surrogate gradients are explicitly chosen approximations to a discontinuous spike function. Adaptive/refractory conventions represent selected discrete models, not universal biological definitions. Recurrence is a small dense one-step feedback example, not support for arbitrary recurrent architectures. `0.5.0`, nanoSpikeGPT, and cyberspike remain optional future projects and supply no missing acceptance evidence for this endpoint.
