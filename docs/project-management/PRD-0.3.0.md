# SpikeLab SNN 0.3.0 Product Requirements Document

**Document status:** Future scope approved; mathematical design and implementation authorization pending\
**Document revision:** 1.0\
**Target release:** `v0.3.0`\
**Date:** 2026-09-17\
**Owner:** Repository maintainer\
**Required baseline before implementation:** Completed `0.2.0` release evidence and [its PRD](PRD-0.2.0.md)\
**Related:** [Original roadmap](PRD.md#27-future-roadmap), [math specification](../math-spec.md), [architecture](../architecture.md), [definition of done](../definition-of-done.md)

This PRD authorizes planning, not numerical implementation. The maintainer approved training fundamentals as the `0.3.0` scope. The equations below are concrete proposals for review, not accepted extensions of the current mathematical specification. An accepted ADR, synchronized normative mathematics, and explicit implementation authorization are blocking prerequisites. No API, example, test result, or release capability described here is claimed to exist already. Completing this document does not authorize tagging, pushing, or publishing.

This prerequisite does not assert that `0.2.0` is already release-complete. Its [release evidence plan](../plans/SPL02-001.md) records local verification and the remaining remote CI prerequisite; that record, not this future PRD, determines baseline readiness.

## 1. Purpose and release boundary

The project pillar is **"to perform mathematical simulation or inference and training of spiking neural networks at its most simple basic form to demonstrate understanding of the mathematics"**.

Version `0.3.0` should let a learner follow an input through two trainable dense projections, calculate a surrogate gradient by hand, follow that gradient backward through layers and time, apply plain SGD once, and observe a small bounded learning run. Inference must then use the resulting weights with exactly the same hard-spike forward equations. A transparent ANN calculation supplies the comparison already requested by the original roadmap. It is not a benchmark competition.

The minimum teaching network has one input channel, one hidden LIF neuron, and one output LIF neuron, with two trainable weight matrices. A one-timestep example introduces the chain rule. A three-timestep example introduces full backpropagation through time (BPTT). A slightly larger asymmetric fixture exists only to expose orientation and accumulation mistakes that scalar examples cannot detect.

The release remains NumPy-only at runtime, CPU-based, unbatched, and offline. There is no framework/autograd runtime, GPU backend, dataset acquisition, or general training infrastructure. Earlier inference and encoding behavior remains unchanged.

## 2. Authority, readiness, and completion

1. The current [math specification](../math-spec.md) remains authoritative for `0.2.0` behavior, including `>=` threshold comparison, leak before current integration, reset behavior, time-major Boolean spikes, output-by-input weight orientation, physical encoder clocks, and independent sequential records.
1. This PRD approves the bounded teaching requirements. It does not silently approve a surrogate derivative, reset derivative, objective, or multilayer timing convention.
1. `SPL03-001` records completed baseline evidence. `SPL03-002` obtains maintainer decisions and an accepted ADR, synchronizes the normative math and architecture, and records implementation authorization. Numerical implementation tasks depend on both.
1. If review changes a proposed equation or fixture, update this PRD, the ADR, math specification, expected arithmetic, and dependent tasks before implementation. A developer must not select a different derivative or objective merely to make a demo learn.
1. Implementation readiness is not release completion. Completion requires all observable behavior and evidence in Sections 9–12. A green unit suite alone is insufficient.

No release date is promised. `0.4.0` may build on the completed evidence from this release, but its learning rules and neuron changes are not prerequisites for `0.3.0`.

## 3. Goals, epics, and user stories

| Epic    | Goal                                                      | Stories          | Observable outcome                                                                                                                             |
| ------- | --------------------------------------------------------- | ---------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| EP03-01 | Establish an approved, inspectable mathematical contract. | US03-01, US03-02 | A reviewer can reproduce one forward/backward step and the temporal recurrence from equations and numbers.                                     |
| EP03-02 | Train the smallest meaningful multilayer SNN.             | US03-03, US03-04 | Both weight matrices receive verified gradients; one applied update returns new parameters; a bounded run improves its declared toy objective. |
| EP03-03 | Carry trained parameters into frozen inference.           | US03-05          | In-memory and reloaded weights reproduce the same hard-spike forward traces without training inputs or state.                                  |
| EP03-04 | Teach, verify, and release without overstating results.   | US03-06, US03-07 | Runnable examples, an explicit ANN baseline, unchanged legacy behavior, and linked release evidence.                                           |

| Story   | User need                                                                                                      | Acceptance reference      |
| ------- | -------------------------------------------------------------------------------------------------------------- | ------------------------- |
| US03-01 | As a learner, I can distinguish the hard spike used in the forward pass from the surrogate used only backward. | FR03-01, FR03-02, EV03-01 |
| US03-02 | As a learner, I can see how reset and earlier membrane state affect gradients.                                 | FR03-02, EV03-02          |
| US03-03 | As a learner, I can compute a loss, gradients, and proposed updates without changing the supplied network.     | FR03-03, FR03-06          |
| US03-04 | As a learner, I can explicitly apply SGD and reproduce a short learning run.                                   | FR03-03, EV03-03          |
| US03-05 | As a user, I can save trained weights and perform inference in a fresh process.                                | FR03-04, FR03-05, EV03-04 |
| US03-06 | As a learner, I can compare the SNN chain rule with an explicit ANN calculation.                               | FR03-07, EV03-05          |
| US03-07 | As a maintainer, I can identify the approved equations, regression coverage, and known limitations.            | FR03-06, FR03-08, EV03-06 |

## 4. Scope and exclusions

### Required scope

- Exactly two dense trainable projections with an intervening spiking hidden layer and spiking output layer. Sizes are validated positive dimensions, not hardcoded scalar arithmetic; the teaching fixtures remain tiny.
- Explicit forward traces, a single approved surrogate, a single approved loss, full-sequence BPTT, and fixed-learning-rate plain SGD.
- Separate non-mutating gradient/proposed-update calculation, explicit update application, and frozen inference.
- Fixed thresholds and leak coefficients in both layers. Membrane is runtime state, not a learned parameter.
- Direct Boolean input for training examples. Existing encoders can produce that input through their existing APIs, but encoding is outside the differentiated graph.
- Minimal Python operations, one bounded training CLI flow, one frozen inference CLI flow, a small TOML contract, and lossless trained-parameter persistence.
- Handwritten one-step and short-sequence examples, bounded repeated learning, an asymmetric gradient oracle, and the ANN mathematical baseline.

### Explicit non-goals

No learnable thresholds, leak factors, biases, initial states, encoders, or surrogate parameters. No optimizer abstraction, momentum, Adam, schedules, clipping, regularization, automatic early stopping, hyperparameter search, minibatches, cross-record gradients, train/validation pipelines, data loaders, arbitrary-depth graph engine, recurrent connections, autograd, convolution, sparse operations, delayed synapses, or large datasets. Temporal membrane dependence is not recurrent connectivity.

STDP, adaptive thresholds, and refractory behavior belong to separate `0.4.0` planning. No Cartesian product of training with every encoder, decoder, reset policy, or later neuron extension is required. Legacy inference retains both hard and soft reset. The proposed new training path supports soft reset only; unsupported training reset requests must fail explicitly rather than silently switching modes.

No live packet capture, malicious-activity detector, language model, event-camera adapter, neuromorphic export, or production deployment is included. Future nanoSpikeGPT and cyberspike work motivates learning the mathematics, not a claim that these demonstrations establish capability or suitability for those projects. `0.5.0` and data/hardware-oriented work remain deferred.

## 5. Mathematical design proposals: approval required

Every subsection in this section is **proposed**, except the explicitly preserved `0.2.0` equations. `SPL03-002` must resolve and approve the entire contract, including concrete fixture values and tolerances, before numerical code is written. The proposal deliberately chooses one convention at each decision point rather than adding selectable variants.

### 5.1 Shapes, layers, and timing

Let input `X` have Boolean shape `(T, E)`, hidden width be `H`, and output width be `O`. Let `W1` have shape `(H, E)` and `W2` shape `(O, H)`. Each layer has fixed float64 vectors `theta_l`, `beta_l`, and initial state of its own width. Currents and both membrane traces have shape `(T, width)` and dtype float64; spikes have the same shape and dtype bool. Each gradient has exactly its weight matrix's shape and dtype float64. Targets have shape `(O,)`.

Proposed new inter-layer convention: at each timestep, compute the entire hidden update first, then feed its current-timestep Boolean spikes to the output layer. There is no inter-layer one-step delay:

```text
A1[t] = X[t]
I1[t] = W1 @ A1[t]
U1_pre[t] = beta1 * U1_post[t-1] + I1[t]
S1[t] = U1_pre[t] >= theta1
U1_post[t] = U1_pre[t] - theta1 * S1[t]

A2[t] = S1[t]
I2[t] = W2 @ A2[t]
U2_pre[t] = beta2 * U2_post[t-1] + I2[t]
S2[t] = U2_pre[t] >= theta2
U2_post[t] = U2_pre[t] - theta2 * S2[t]
```

The LIF update and soft-reset arithmetic are preserved from `0.2.0`; applying them in this two-layer same-timestep order is new and needs approval. Boolean spikes are interpreted as zero or one in numerical products. The forward pass never substitutes a smooth spike, during training or inference.

### 5.2 One surrogate and reset differentiation

Proposed surrogate, using membrane distance `z = U_pre - theta`:

```text
g(z) = 1 / (1 + abs(z))**2
backward substitute: dS/dU_pre := g(z)
```

The slope scale is fixed at one for this teaching release, not learned or exposed as a family of functions. This is a chosen backward rule, not the true derivative of the hard threshold. At threshold equality, the forward spike is true and the surrogate value is one.

Proposed reset rule: differentiate the soft-reset expression through its spike dependence, using the same surrogate. Do not detach reset:

```text
dU_post/dU_pre := 1 - theta * g(U_pre - theta)
```

This derivative may be negative for some permitted thresholds. Do not clamp it. The ADR must explicitly accept this consequence, compare it with detached reset as an alternative, and state why the chosen rule is used. Detached reset and hard-reset backward variants are not additional release modes.

### 5.3 Loss and target meaning

Proposed objective: mean output spike rate against a supplied target rate vector, with mean half-squared error across outputs:

```text
r[j] = sum_t S2[t,j] / T
L = sum_j (r[j] - y[j])**2 / (2 * O)
dL/dS2[t,j] = (r[j] - y[j]) / (O * T)
```

Require finite float64 target rates `0 <= y[j] <= 1` and exact shape `(O,)`, not class IDs or implicit one-hot vectors. The loss uses hard forward spikes. Therefore it can be flat or discontinuous as weights change; surrogate gradients need not be true descent directions. Neither every SGD step nor every user input is guaranteed to lower this loss. No hidden auxiliary membrane objective may be added to rescue learning.

### 5.4 Reverse recurrence and matrix gradients

The following proposal makes the temporal and layer paths explicit. Let `D_l[t]` denote the loss adjoint of `U_l_pre[t]` under the surrogate convention, and `Q_l[t]` the adjoint arriving through the future post-reset state. Iterate timesteps backward and, within each timestep, output before hidden:

```text
D_l[T] = 0
Q_l[t] = beta_l * D_l[t+1]
B2[t] = (r - y) / (O * T)
B1[t] = W2.T @ D2[t]
D_l[t] = Q_l[t] + g(U_l_pre[t] - theta_l) * (B_l[t] - theta_l * Q_l[t])
G1 = sum_t outer(D1[t], X[t])
G2 = sum_t outer(D2[t], S1[t])
```

All weights in this recurrence are the weights that generated the cached forward trace, not partially updated values. The hidden-layer gradient contains the same-timestep downstream projection and its own temporal state path. Both matrix gradients sum shared-weight contributions across every timestep exactly once.

Proposed initial/truncation convention: each sequence begins at a fixed supplied finite initial state, default zero. Initial state is treated as constant; no derivative is propagated into a prior sequence or into an initial-state parameter. Full BPTT spans all `T` timesteps, including the final timestep's loss contribution. There is no truncation window or state carry between repeated iterations: each iteration replays the same input from the same initial state with the current weight values. No backward graph or hidden state is reused across iterations.

### 5.5 Plain SGD and parameter ownership

Proposed update:

```text
W1_new = W1 - learning_rate * G1
W2_new = W2 - learning_rate * G2
```

The learning rate is finite and strictly positive. Both gradients are computed before either update is applied. The teaching walkthrough returns the loss, gradients, and proposed new weights without modifying the network, inputs, target, initial state, or trace. A separate explicit application operation produces new owned parameter values. It does not mutate the original network or caller arrays. No optimizer state is needed.

A bounded repeated run performs exactly its declared positive integer number of updates, then computes an additional final forward/loss report. There is no adaptive stopping, undisclosed restart, best-weight substitution, or seed search. Reject non-finite arithmetic with a diagnostic rather than clipping, continuing with corrupted parameters, or changing learning rate silently.

### 5.6 ANN mathematical comparison

Proposed baseline: use the temporal mean of the same Boolean input as a static feature vector `a`, the same two matrix dimensions, one tanh hidden activation, a linear output, and the same target vector:

```text
a = mean_t X[t]
h = tanh(W1 @ a)
o = W2 @ h
L_ann = sum_j (o[j] - y[j])**2 / (2 * O)
e = (o - y) / O
G2_ann = outer(e, h)
G1_ann = outer((W2.T @ e) * (1 - h**2), a)
```

The baseline also uses one explicit plain-SGD update. It must show all intermediate values and derivatives in an executable NumPy example without a neural-network framework. The SNN represents time and resets; the ANN collapses time to an average, has continuous outputs rather than spike rates, and has no temporal gradient. Shared dimensions or initialization do not imply equivalent models or comparable accuracy. No ANN training framework or performance ranking is required. These baseline equations and target interpretation also require `SPL03-002` approval.

## 6. Functional requirements

### FR03-01: Two-layer forward simulation and frozen inference

Expose one shared two-layer forward calculation used by training and inference. Return each layer's input, current, pre-reset membrane, Boolean output, and post-reset membrane, with explicit layer names and time indices. Inference requires only parameters, input spikes, and fixed initial state. It must not require targets, surrogate evaluation, a learning rate, or a backward trace. It never applies updates or modifies parameters.

Keep the existing single-layer simulation and `SimulationResult` contract intact. A new two-layer result may compose the existing representation or use an explicitly versioned representation, but it must not relabel legacy arrays or alter their meanings. Do not introduce an arbitrary-depth execution graph.

### FR03-02: Transparent backward calculation

Expose the approved loss and backward calculation as pure numerical operations over the matching forward result and parameters. Reject mismatched dimensions and prevent stale traces from being silently paired with different parameters. The API design must either keep the matching parameter snapshot with the result or make forward-plus-backward a single operation; no public mutable cache registry is permitted.

The diagnostic result must identify the target, output rate, scalar loss, surrogate values, temporal adjoints, layer adjoints, per-timestep weight-gradient contributions, summed matrix gradients, learning rate, and proposed new matrices. It must distinguish the original and proposed parameters and mark that no update has been applied. Diagnostic detail is for tiny explicit teaching runs, not mandatory retention of every trace across a long training history.

### FR03-03: One update and bounded learning

Provide three distinct observable stages: frozen forward, gradient/proposed-update walkthrough, and explicit SGD application. A learner can inspect the first two without changing any parameters. The applied operation returns new parameters; subsequent forward execution uses those values only when the caller selects them.

The repeated learning example reuses a fixed three-timestep Boolean input and target, fixed thresholds/leak/initial state, and a predeclared update count of at most 100. `SPL03-002` must approve exact input, initialization, learning rate, count, expected initial/final loss, output rates, and tolerances from independent arithmetic. It must choose a nontrivial fixture with nonzero contributions to both weight matrices and a demonstrable temporal path. The declared final hard-forward loss must be strictly below the initial loss, and at least one output spike or output rate must change toward the target. The final state is the last iterate, not the best of a run.

This requirement establishes a reproducible teaching example, not universal convergence. Loss plateaus and occasional increases must be reported honestly. A failed candidate fixture is resolved during mathematical design, not by weakening assertions after implementation.

### FR03-04: Minimal Python, CLI, and TOML surfaces

Public Python scope is limited to constructing the two-layer parameters/settings, performing frozen forward inference, obtaining loss/gradients/proposed updates, explicitly applying one SGD update, and saving/loading trained parameters. The fixed-count teaching loop may remain example/application orchestration rather than a general-purpose public trainer class. Final names and signatures are chosen in `SPL03-003`; names in this PRD describe behavior, not existing APIs.

Provide two explicit CLI flows, with final command names fixed in the same task:

1. A training demonstration reads one TOML configuration, prints the one-step or short-sequence walkthrough, performs its declared bounded updates only when that mode is selected, and optionally saves the final model.
1. Frozen inference reads a saved trained model and one direct Boolean input configuration, prints normal forward results, and never trains. It must work in a fresh process with no target or learning configuration.

The training TOML contract contains only two dense matrices, fixed per-layer thresholds/leaks/initial states, direct Boolean spikes, the approved soft-reset convention, target rates, learning rate, and update count or explicit walkthrough mode. Require an explicit mode so requesting a walkthrough cannot silently apply updates. Initial state may omit values only to select documented zero vectors. Explicitly document defaults and reject incompatible fields. All numerical fields obey the Python validation contract.

The CLI needs configuration and output/model-path arguments, not per-cell weight overrides, optimizer selection, callbacks, encoder expansion, or a train/evaluate command framework. Existing command names, legacy TOML meanings, override precedence, exit-code mapping, and independent sequential inference remain unchanged. Training does not reuse sequential dataset mode or change its reset/RNG semantics.

### FR03-05: Minimal trained-model persistence

Save both learned weight matrices plus the fixed architecture dimensions, thresholds, leak, reset convention, initial-state convention, and schema/package versions required to reproduce inference. Preserve arrays losslessly in NPZ with `allow_pickle=False`; use JSON for metadata, consistent with the existing persistence boundary. Record the source training settings and environment in accompanying evidence, without making inference depend on them.

A trained-model artifact is not a renamed simulation trace and not a resumable optimizer checkpoint. It need not save a training tape, Python object, global RNG state, or arbitrary executable code. Use an explicit model schema separate from the legacy result schema. Loading validates required fields, array names, orientations, dtypes, finite values, layer-width agreement, and metadata agreement before constructing parameters. Reject malformed, unsupported-schema, missing, or inconsistent artifacts. Preserve existing overwrite/output allocation conventions rather than overwriting artifacts implicitly.

Required round trip: apply the declared update(s), run frozen inference, save, start a fresh process, load, run the same input, and compare both layers' forward traces. Loading must not reinitialize or retrain weights. Existing result artifacts remain loadable under their existing contract.

### FR03-06: Validation, ownership, and deterministic behavior

- Require positive non-Boolean integer dimensions and `T`; reject empty sequences, a batch axis, ambiguous ranks, transposed matrices, and mismatched widths rather than reshaping or broadcasting them silently.
- Preserve strict Boolean input spikes, float64 model/trace/gradient representations, finite inputs, positive thresholds, and `0 <= beta <= 1`. Scalar threshold/leak normalization may follow existing validated construction; arbitrary array broadcasting is not allowed.
- Validate target shape and range, positive finite learning rate, and positive non-Boolean integer update count before running. A walkthrough is a separate mode, not a zero-step loophole. Reject unsupported reset settings and inconsistent model/loss configuration explicitly.
- Reject non-finite intermediate currents, membranes, gradients, losses, or proposed/applied weights with useful diagnostics. Do not hide overflow, silently clip, or return a partially updated network.
- Inputs, targets, weights, fixed hyperparameters, supplied states, and prior results stay unchanged after success and failure. Stored result/parameter arrays are owned and read-only according to existing conventions; later caller mutation cannot rewrite an earlier result.
- Training and gradient calculation on explicit inputs and weights are deterministic and consume no randomness. If an example uses random initialization or existing stochastic encoding, use one explicitly injected local `numpy.random.Generator`, record its seed and generated spikes/weights, and never access or alter global RNG state. The primary hand-derived fixtures use explicit values instead.
- Same inputs, parameters, settings, and environment reproduce gradients and final weights. Do not promise bitwise identity across all platforms, BLAS versions, or future NumPy versions.

### FR03-07: Teaching examples and ANN baseline

Supply executable examples that call the package's numerical operations, not a second production implementation hidden in scripts. The independent scalar oracle is verification-only and remains separate from the teaching entry points. Examples must have explicit expected numbers and derivations, not merely print nonempty arrays.

| Example                       | Required teaching content                                                                                                                                    | Bound                                                                |
| ----------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------- |
| One-step chain rule           | Two projections, hard spikes, approved surrogate, loss, both matrix gradients, proposed updates, original values unchanged.                                  | `E=H=O=1`, `T=1`.                                                    |
| Full BPTT                     | Every forward timestep, reset dependence, future-state and downstream-layer adjoints, per-step contributions and summed gradients.                           | `E=H=O=1`, `T=3`.                                                    |
| Applied and repeated learning | One explicit applied update followed by the separately declared fixed-count run; initial/final hard-forward outcomes and honest loss history.                | Same tiny topology and a design-approved run of at most 100 updates. |
| Frozen trained inference      | Before/after training comparison and exact same-weights equivalence between the training forward and frozen inference paths; save/reload in another process. | Same short input, no training state needed.                          |
| ANN comparison                | Static input reduction, tanh/linear forward arithmetic, exact chain rule, plain SGD update, and explanation of temporal information lost.                    | Same small matrix dimensions, no dataset benchmark.                  |

The one-step and BPTT fixtures need not be the same numeric initialization if different values make the mathematics clearer. The ANN example need not reproduce the SNN spike outputs. No full matrix of every encoder combined with every training mode is required.

### FR03-08: Public documentation and limitations

At implementation time, update the README, public API examples, math specification, architecture, verification guide, limitations, glossary, definition of done, accepted ADR, and release notes/changelog as applicable. State what changed from fixed weights to explicitly trainable weights without rewriting historical `0.1.0`/`0.2.0` scope. Distinguish accepted equations, implemented functionality, verified outcomes, and future work. Document exact runnable commands only after their interfaces exist.

## 7. Verification contract

### 7.1 What a surrogate check can establish

A finite difference of the actual hard-spike forward loss is **not** a valid numerical check of this surrogate gradient. Away from threshold crossings that loss may be locally constant; at a crossing it may be discontinuous. Agreement with its finite difference is neither required nor a valid reason to zero or alter the surrogate gradient.

Required backward evidence uses independently derived scalar arithmetic for the specified backward convention, including reset and time paths, and an asymmetric hand/scalar oracle. Check matrix orientation, each timestep contribution, and the summed gradients against those independent values. The oracle must not call the production backward helper or copy its vectorized recurrence as its only basis.

If finite differences are used at all, they may check the smooth ANN baseline or a separately defined smooth surrogate primitive whose mathematical derivative is `g`. Such a check must identify the different function being differentiated and cannot be presented as proof that the hard-spike SNN has that derivative. A fully smoothed forward network is a different model, not a replacement verification target for this release.

### 7.2 Required behavioral cases

- One-step arithmetic demonstrates a gradient through the hidden spike into `W1`, as well as a gradient for `W2`.
- A three-step fixture has nonzero earlier-time contributions that affect a final gradient. Removing temporal adjoints, accidentally detaching reset, or truncating the sequence must change the expected result.
- An asymmetric oracle, for example `E=2`, `H=2`, `O=2`, `T=3` with unequal entries and target values, catches matrix transposition, output-normalization, layer-order, and missing/duplicated timestep errors. Exact fixture values are approved in the math task.
- Threshold equality, just-below/just-above threshold, `beta=0`, `beta=1`, silent input, negative/zero weights, and a nonzero supplied initial state have explicit expected observable behavior. `T=1` has no future contribution; silence does not justify assuming every gradient is zero when initial state is nonzero.
- Target and learning-rate boundaries, malformed shapes/dtypes, non-finite inputs and overflow, unsupported reset choices, and invalid counts fail before any update or output artifact is committed.
- Gradient and update results preserve caller ownership and deterministic repeated execution. Inference leaves both original and trained weights unchanged.
- Legacy handwritten golden traces, encoder boundary/clock/channel-layout behavior, decoding ties, package exports, CLI/config behavior, independent sequential records, and existing persistence remain unchanged. Add targeted regressions where shared code actually changes; do not require every old encoder in every new training combination.

Use the repository's unit/integration quality standards when these tests are implemented. Tests should fail on plausible numerical or consumer-visible regressions, not inspect source text, private wiring, or copied fields alone.

## 8. Architecture and affected modules

These are task boundaries, not instructions to create empty files or claims about implemented APIs.

| Area                 | Existing modules/documents                                    | Planned responsibility                                                                                                                                 |
| -------------------- | ------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Core contracts       | `types.py`, `validation.py`, `exceptions.py`, `network.py`    | Two explicitly named weight matrices, validated fixed settings, owned result types, typed errors; preserve old interfaces.                             |
| Forward execution    | `neurons/lif.py`, `simulation.py`, `network.py`               | Reuse approved LIF arithmetic and add the bounded two-layer execution path without altering single-layer semantics.                                    |
| Backward/SGD         | Proposed `src/spikelab_snn/training.py`                       | One loss, one surrogate backward recurrence, gradient/proposal calculation, and pure SGD parameter construction. No trainer/optimizer class hierarchy. |
| Application boundary | `config.py`, `configured.py`, `cli.py`                        | Small separate training/inference configuration and orchestration, no numerical formulas in CLI/TOML parsing.                                          |
| Persistence          | `serialization.py`                                            | Explicit trained-model schema and safe round-trip loading; old result schema unchanged.                                                                |
| Teaching/release     | `examples/`, `tests/`, `docs/`, `README.md`, package metadata | Runnable worked examples, independent evidence, public exports/docs, release record.                                                                   |

Core numerical modules may depend on NumPy, public numerical types, and validation, not on CLI, files, serializers, or plotting. The ANN baseline belongs in a small executable teaching example and verification support, not a general ANN subsystem. Existing optional plotting may show completed results but is not required for release acceptance. Do not add visualization infrastructure merely to display loss history.

## 9. Ordered implementation tasks

Every task below is planned, not started by this PRD. All IDs use the release-specific `SPL03` namespace. Dependencies denote completion evidence, not merely an existing file. Sibling tasks may proceed independently only after their shared numerical/API contract is approved.

### EP03-01: Mathematical readiness

| ID        | Task and affected modules                                                                                                                                                                                                                              | Dependencies                                                            | Acceptance and required evidence                                                                                                                                                                                                                                                                                                                                                                                             |
| --------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| SPL03-001 | Record the completed `0.2.0` baseline and a release-specific implementation/evidence plan in `docs/plans/`; identify shared APIs and legacy artifacts that must remain unchanged.                                                                      | Completed `0.2.0` release evidence, not the existence of its PRD alone. | Baseline version/commit, linked regression/release evidence, outstanding blockers, requirement-to-task map, and explicit distinction between readiness and completion. No claim that this document supplies missing baseline proof.                                                                                                                                                                                          |
| SPL03-002 | Review all Section 5 proposals; derive exact one-step, three-step, repeated-learning, asymmetric, and ANN fixtures; record an accepted ADR and synchronize `math-spec.md`, architecture, and this PRD. Obtain maintainer implementation authorization. | SPL03-001.                                                              | Maintainer approval names same-timestep propagation, surrogate, differentiated soft reset, loss normalization, BPTT terminal/initial conditions, SGD ownership, ANN equations, fixtures, and tolerances. Independent arithmetic demonstrates both matrix gradients, a nonzero temporal path, and bounded final hard-loss improvement before production numerical implementation. Unresolved decisions block dependent tasks. |
| SPL03-003 | Freeze the small Python result/operation contract, CLI command names/modes, TOML fields, diagnostic trace schema, and trained-model schema; document module boundaries and failure behavior.                                                           | SPL03-002.                                                              | Approved interface table separates frozen forward, gradient/proposal, application, and persistence; preserves legacy schemas and commands; specifies exact shapes/dtypes, ownership, stale-trace prevention, and unsupported-mode errors. No generic optimizer/trainer or arbitrary-depth network API.                                                                                                                       |

### EP03-02: Numerical implementation

| ID        | Task and affected modules                                                                                                                                                               | Dependencies | Acceptance and required evidence                                                                                                                                                                                                                                                                                                |
| --------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| SPL03-010 | Implement validated two-layer parameters/results and the common frozen forward path in `types.py`, `validation.py`, `network.py`, `simulation.py`, and `neurons/lif.py` only as needed. | SPL03-003.   | Approved traces match the one-step/three-step and asymmetric arithmetic at every layer/timestep; fixed-weight inference is immutable; threshold/leak/reset boundaries and old single-layer traces retain their expected values.                                                                                                 |
| SPL03-011 | Implement the single surrogate, approved rate loss, full BPTT, and diagnostic gradient/proposal result in `training.py`.                                                                | SPL03-010.   | Independent scalar derivation matches per-step and summed gradients for both matrices; reset and temporal contributions are visible and nonzero in their designated fixture; deterministic calculation leaves all caller inputs unchanged. No invalid hard-forward finite-difference gate.                                      |
| SPL03-012 | Implement explicit pure SGD application and the small fixed-count orchestration used by examples/CLI.                                                                                   | SPL03-011.   | One update equals the approved arithmetic, uses both pre-update gradients, and returns new parameters. The predeclared final iterate meets the bounded-learning criterion, reports initial/final loss and output change, and reinitializes membrane each iteration. Invalid/overflowing calculations produce no partial update. |

### EP03-03: Frozen inference delivery

| ID        | Task and affected modules                                                                                                                          | Dependencies          | Acceptance and required evidence                                                                                                                                                                                                                                                                                                                                    |
| --------- | -------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| SPL03-020 | Implement trained-model save/load in `serialization.py` using the approved distinct schema.                                                        | SPL03-010, SPL03-012. | Lossless round trip preserves both matrices and inference settings; a fresh process reproduces both layers' traces. Malformed arrays/metadata/schema and overwrite conflicts fail explicitly. Existing result artifacts still load unchanged.                                                                                                                       |
| SPL03-021 | Add the minimal training and frozen inference TOML/CLI flows in `config.py`, `configured.py`, and `cli.py`; keep numerical work in core functions. | SPL03-012, SPL03-020. | Python and CLI runs of the same approved config produce equivalent numerical results. Walkthrough mode does not apply updates; applied mode performs exactly the stated count; inference needs no target and never trains. Bad fields, shapes, and modes use documented errors/exit codes without committed artifacts. Legacy command/config behavior is unchanged. |

### EP03-04: Teaching and release evidence

| ID        | Task and affected modules                                                                                                                                                                            | Dependencies                                                  | Acceptance and required evidence                                                                                                                                                                                                                                                                                               |
| --------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| SPL03-030 | Add the bounded executable teaching inventory and worked arithmetic under `examples/` and public docs, including the explicit ANN baseline.                                                          | SPL03-011, SPL03-012, SPL03-021.                              | Every Section 6 example runs through the installed package where applicable and exposes its expected quantities. ANN forward, derivatives, and update match independent smooth arithmetic; comparison explains rate/static and temporal differences without ranking performance. Examples include exact reproducible commands. |
| SPL03-031 | Add focused unit/integration regressions for the approved mathematical and consumer contracts; update affected existing tests.                                                                       | SPL03-010 through SPL03-012, SPL03-020, SPL03-021, SPL03-030. | Section 7 cases and EV03-01 through EV03-06 have linked evidence. Numerical oracle does not call production backward code; tests exercise actual CLI, persistence, and nonmutation behavior rather than mock echoes. Canonical legacy suite remains passing.                                                                   |
| SPL03-032 | Synchronize README/public API/math/architecture/glossary/verification/limitations/definition of done and release notes; complete release gate and package metadata for `0.3.0` only when authorized. | SPL03-031 and all prior task evidence.                        | Complete Section 10 evidence ledger, canonical repository verification, built-package teaching/CLI smoke results, and explicit maintainer completion decision. Record failures/limitations rather than marking the release complete from task count. Publishing/tagging remains separately authorized.                         |

## 10. Release evidence ledger

Each evidence entry must record the exact command or calculation, fixture/config, source revision, Python/NumPy/environment information, expected result, actual result, and where the output can be inspected. A proposed acceptance criterion is not recorded evidence.

| ID      | Required evidence                                                         | Completion condition                                                                                                                                                                                                                     |
| ------- | ------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| EV03-01 | One-step written derivation and executable gradient/proposal walkthrough. | Forward hard spikes, loss, surrogate values, both nonzero matrix gradients, and proposed weights match approved arithmetic; original parameters remain unchanged.                                                                        |
| EV03-02 | Three-step BPTT and asymmetric independent oracle.                        | Every local/temporal contribution and summed gradient matches approved values and tolerances; the temporal/reset paths demonstrably affect the answer.                                                                                   |
| EV03-03 | One applied SGD update and the fixed-count learning run.                  | Applied values match the proposal, all reported values stay finite, the declared final hard-forward loss improves, and output changes toward the target with no hidden restart or best-iterate selection.                                |
| EV03-04 | Same-weights frozen inference and fresh-process saved-model reload.       | Training-forward and inference traces agree for both layers, loaded weights/settings are unchanged, and inference succeeds with no target/training settings.                                                                             |
| EV03-05 | ANN worked comparison.                                                    | Explicit forward, exact smooth gradients, and update match independent arithmetic; prose identifies why this is not an equivalent temporal model or benchmark.                                                                           |
| EV03-06 | Legacy, validation, ownership, determinism, and application checks.       | Existing contracts remain passing; malformed input and artifact cases fail correctly; caller arrays/global RNG remain unchanged; installed examples and both CLI flows run as documented.                                                |
| EV03-07 | Final repository/release gate.                                            | Formatting, documentation checks, lint, typing, non-reference tests/coverage, build, and applicable platform CI satisfy the current canonical verification guide; all previous evidence is linked and maintainer completion is recorded. |

At implementation completion, use the current [verification guide](../verification.md) and [definition of done](../definition-of-done.md) for exact commands rather than maintaining a competing command list here. Tests do not replace the actual one-update, repeated-learning, and fresh-process inference demonstrations.

## 11. Acceptance gates

### Ready to implement

- `0.2.0` completion evidence is recorded, not assumed from the roadmap.
- Scope is still bounded to the requirements above.
- The maintainer has accepted the new mathematical ADR, concrete fixtures/tolerances, synchronized normative math, and implementation authorization.
- Public contracts, module ownership, and evidence dependencies are explicit.
- No unresolved choice remains for loss, surrogate, reset differentiation, layer timing, initialization, truncation, or update semantics.

### Release complete

- Every required story and functional requirement is implemented and linked to evidence.
- Both matrices learn through the specified layer and temporal paths; one applied update and the bounded repeated-learning outcome are demonstrated.
- Frozen inference uses the same hard-spike forward equations and final learned weights, both in memory and after safe reload.
- The ANN mathematical baseline and all teaching examples are runnable and explained without framework delegation.
- Legacy contracts, shapes/dtypes, numerical boundaries, ownership, deterministic behavior, package exports, CLI/TOML, and artifact errors have applicable evidence.
- Public documentation accurately describes the delivered limits; canonical checks and applicable CI pass; no failed evidence is represented as success.
- Maintainer completion is explicit. A tag or publication requires separate authorization.

## 12. Risks and limitations after delivery

| Risk or limitation                                                         | Required treatment                                                                                                                                                                 |
| -------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| A surrogate is mistaken for the true derivative of a hard spike.           | Label the substitution in equations, diagnostics, examples, and verification; prohibit hard-forward finite differences as its correctness oracle.                                  |
| A tiny network hides transpose, normalization, or accumulation errors.     | Retain the small asymmetric oracle alongside the scalar teaching examples.                                                                                                         |
| A demonstration learns only after undeclared tuning.                       | Approve exact fixtures, count, rate, expected values, and tolerances before production implementation; retain the full bounded loss history.                                       |
| Reset or sequence state is silently detached or carried across iterations. | Specify the recurrence and constant initial state explicitly; require evidence that temporal/reset contributions affect gradients.                                                 |
| Training becomes a general-purpose framework.                              | Keep two projections, one loss, one surrogate, plain SGD, direct inputs, and bounded example orchestration; reject abstractions or additional modes not needed by these contracts. |
| A toy improvement is described as model quality.                           | Report only the declared fixture outcome. No generalization, classification accuracy, biological realism, energy advantage, or production-readiness claim follows.                 |
| Future projects are treated as deliverables.                               | nanoSpikeGPT and cyberspike remain separate future work. This release supplies mathematical understanding, not language modeling or real-pcap threat-detection evidence.           |

A successful `0.3.0` teaches explicit multilayer surrogate-gradient training and frozen inference. It does not establish broad convergence, scalable training, useful learned representations, validated malicious-activity detection, or deployment readiness. Further releases must justify their own mathematical changes and evidence rather than inheriting those claims from this teaching demonstration.
