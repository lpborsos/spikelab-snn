# ADR-0003: Explicit two-layer surrogate training and frozen inference

## Status

Accepted on 2026-10-13. The maintainer selected option A: approve this ADR's concrete numerical tolerances and authorize numerical implementation conditional on completing EP03-01. The mathematical directions and supplied teaching fixtures were already approved on 2026-10-12 in [SPL03-001](../plans/SPL03-001.md). [SPL03-002](../plans/SPL03-002.md) records the decision and synchronization; SPL03-003 freezes the interfaces. This work stops at EP03-01 and does not itself execute EP03-02, release, tagging, or publication.

Subsequent implementation: EP03-02 implements this unchanged numerical decision;
EP03-03 adds configuration, CLI, and model persistence under the maintainer's
ordered task requests. [SPL03-012](../plans/SPL03-012.md) and
[SPL03-021](../plans/SPL03-021.md) link implementation and verification. The
approval paragraph above records the earlier EP03-01 boundary. EP03-04's
[teaching inventory](../plans/SPL03-030.md) and
[regressions](../plans/SPL03-031.md) now verify this unchanged decision.
[Release completion](../plans/SPL03-032.md#release-completion) was approved by the maintainer on 2026-10-17 after the release gates passed. EP03-04 and all `0.3.0` acceptance criteria are complete; `0.3.0` is not tagged or published, and neither action is authorized.

## Date

2026-10-13

## ADR Dependencies

Depends on accepted [ADR-0001](0001-core-design.md), accepted [ADR-0002](0002-encoding-inputs-and-clock.md), and the completed `0.2.0` baseline. [SPL03-003](../plans/SPL03-003.md) freezes the interfaces after this mathematical decision. EP03-01/02/03/04 and SPL03-030/031/032 are complete; SPL03-032 records the release gates and maintainer completion approval.

## Context

The next release must demonstrate both inter-layer and temporal gradients without delegating the learning rule to framework autograd. Two dense projections with a spiking hidden layer and output layer are sufficient. One applied update is real training; a proposed update is not. A successful toy run does not imply general convergence or useful application accuracy.

This extends ADR-0001's fixed-weight release boundary only for the new explicitly selected two-layer training operations. Existing single-layer APIs, hard and soft reset modes, encoders, sequential behavior, and artifacts remain unchanged. NumPy-only CPU execution, time-major arrays, caller ownership, and inward dependency direction remain binding. Recurrence and neuron extensions belong to `0.4.0`, not this decision.

## Decision

### Forward model and shapes

Use exactly two trainable matrices: `W1` of shape `(H,E)` and `W2` of shape `(O,H)`, with positive dimensions and direct Boolean input `X` of shape `(T,E)`. Model arrays are float64. Each layer has fixed positive thresholds `theta`, decay `0 <= beta <= 1`, and supplied finite initial post-reset state, default zero. All per-layer settings have that layer's width; only documented scalar threshold/decay normalization is permitted.

At each timestep finish the hidden layer before the output layer. Set `A1[t]=X[t]` and `A2[t]=S1[t]`. For each layer:

```text
I_l[t] = W_l @ A_l[t]
U_l_pre[t] = beta_l * U_l_post[t-1] + I_l[t]
S_l[t] = U_l_pre[t] >= theta_l
U_l_post[t] = U_l_pre[t] - theta_l * S_l[t]
```

Index `-1` denotes the supplied initial state, not a previous record. Boolean spikes mean zero or one in products. Training and frozen inference use this same hard-spike forward calculation. The new path supports soft reset only; inference requires no target, learning rate, or backward state.

### Loss and backward rule

Require finite target rates `y` with exact shape `(O,)` and values in `[0,1]`:

```text
r = sum_t S2[t] / T
L = sum_j (r[j] - y[j])**2 / (2 * O)
g(z) = 1 / (1 + abs(z))**2
```

Use `g(U_pre-theta)` only as the substituted backward spike derivative, with scale fixed at one. At threshold equality the hard spike is true and `g=1`. Differentiate the soft reset through the spike: `dU_post/dU_pre := 1-theta*g`. A negative reset derivative is permitted and must not be clamped or detached.

Run backward over all timesteps, output before hidden at each timestep:

```text
D_l[T] = 0
Q_l[t] = beta_l * D_l[t+1]
B2[t] = (r - y) / (O * T)
B1[t] = W2.T @ D2[t]
D_l[t] = Q_l[t] + g(U_l_pre[t] - theta_l) * (B_l[t] - theta_l * Q_l[t])
G1 = sum_t outer(D1[t], X[t])
G2 = sum_t outer(D2[t], S1[t])
```

The same parameter snapshot generates both forward traces and both gradients. Initial states are constants, not trainable parameters. There is no truncation, preceding-record gradient, delayed inter-layer propagation, or omitted final loss contribution. Hard-forward finite differences do not validate this substituted derivative.

### Proposal, application, and repeated learning

For finite positive `eta`, propose `W1_new=W1-eta*G1` and `W2_new=W2-eta*G2`. Compute both gradients before either application. Gradient/proposal inspection has no parameter side effects; explicit application constructs new owned parameters. Validate shapes, dtypes, ranges, and finite intermediate/results; failures must not partially apply an update.

A fixed-count run takes a positive non-Boolean integer count, replays the same input from the same initial states with each new parameter pair, and reports an extra final forward/loss result after the last update. No adaptive stopping, best-iterate substitution, clipping, hidden restart, optimizer state, or alternative objective is permitted.

### Architecture and interfaces

Keep validated parameters/results in the existing numerical type/network boundaries, forward orchestration in `simulation.py`, and backward/proposal/application arithmetic in the release's small `training.py` boundary. Reuse LIF arithmetic without changing legacy semantics. Configuration and CLI call the numerical operations; they do not own equations. Persistence consumes parameters and never trains.

[SPL03-003](../plans/SPL03-003.md) freezes exact signatures and schemas. Its combined forward/backward proposal operation accepts no public cached trace and retains the matching owned parameter snapshot in diagnostics; no mutable public cache registry is permitted. Keep numerical parameters, diagnostics, explicit application, and frozen inference separately inspectable; avoid a general trainer/optimizer abstraction.

Save actual computed float64 arrays losslessly in NPZ loaded with `allow_pickle=False`, with JSON model metadata under a schema distinct from legacy simulation results. Save both matrices, thresholds, leaks, initial states, dimensions, conventions, and schema/package versions needed for inference. Training history/environment belongs in accompanying evidence, not required inference state. Exact filenames and field contracts belong to SPL03-003.

### Teaching fixtures and approved tolerance policy

Retain all fixtures in [the worked examples](../worked-examples-0.3.0.md): scalar one-step, scalar three-step and exactly two updates, one-step asymmetric, three-step asymmetric, and final frozen inference. Use original fractions and unrounded arithmetic to form the independent oracle, not displayed decimals fed into later steps.

The maintainer approved the following policy on 2026-10-13:

- For the approved short float64 teaching fixtures, compare currents, membranes, rates/loss, surrogate/reset terms, adjoints, per-step and summed gradients, proposed/applied weights, and numerical inference traces with `rtol=1e-12`, `atol=1e-14` against independently calculated full-precision reference values. The bound is `abs(actual-reference) <= 1e-14 + 1e-12*abs(reference)` for each finite value; no NaN equality.
- Exact rational fractions require exact equality. Twelve-place decimal transcription checks allow at most `5e-13` absolute rounding error, evaluated with exact decimal/rational arithmetic. If comparing float64 directly with a parsed twelve-place display is unavoidable, allow `5.1e-13` absolute error with zero relative tolerance for these fixtures. Display checks are not implementation gradient oracles or permission to round stored values.
- Shapes, dtypes, Boolean spikes, discrete modes/counts, and threshold decisions require exact agreement. Never add tolerance to `>=`, alter a spike to make an approximate check pass, or infer a tolerance-dependent dead zone.
- NPZ round trips preserve actual parameter array bits exactly. Same-environment repeated execution with the same operation order must reproduce results exactly; the tolerance is not permission for nondeterminism. Cross-environment numerical trace comparisons use the fixture tolerance while still requiring exact spikes. No universal bitwise guarantee across platforms or BLAS versions is made.
- These limits apply to the bounded fixtures, not an unsupported promise for arbitrarily long sequences or large magnitudes. Any future fixture needing a different bound requires an explicit justified review, not automatic widening after a failure. Non-finite values are errors regardless of tolerance.

## Alternatives considered

- **Detached reset:** Removes spike dependence from the temporal state derivative and can simplify training. Rejected for this teaching scope because it hides the selected reset path and disagrees with the approved calculations. Differentiated reset can be negative; that consequence is intentional.
- **Delayed inter-layer propagation or truncated BPTT:** Can suit other models or reduce retained history. Rejected because they change the approved same-timestep/full-sequence mathematical example.
- **Smooth forward spikes, membrane loss, or framework autograd:** Can make ordinary differentiability or tooling easier. Rejected because they replace the hard-spike rate objective or conceal the explicit learning rule. The surrogate is a declared backward convention, not the actual derivative of the hard threshold.
- **Selectable losses/optimizers/surrogates:** Increase flexibility but expand validation, teaching, and API scope. One loss, one surrogate, and plain SGD are enough for the required demonstration.
- **Universal bitwise oracle equality:** Stronger than an error bound but confuses harmless operation-order/platform rounding with mathematical defects. Exact checks remain appropriate for spikes, ownership, deterministic replay, and saved array bits; tight explicit float64 bounds govern independently evaluated numerical fixtures.

## Consequences

Every layer/time contribution remains inspectable, and learned parameters can be used without training state. Diagnostic teaching traces consume memory proportional to timesteps and the recorded gradient contributions; they are not mandatory unbounded training history. The hard loss may plateau or increase even when a surrogate gradient is nonzero. Only the declared fixture's final improvement is a release guarantee.

No batching, recurrence, trainable thresholds/leaks/initial states, global RNG, generic graph engine, new runtime dependency, or deployment capability is introduced. Legacy behavior is preserved rather than migrated to a new schema or renamed API.

## Migration and validation

The accepted decision is synchronized into the normative math and architecture, and SPL03-003's interface freeze completes EP03-01. SPL03-010 onward implemented those contracts. The original ADR acceptance established implementation readiness only; subsequent implementation and [release-completion evidence](../plans/SPL03-032.md#release-completion) establish delivered training, CLI flows, and trained-model persistence.

Link EV03-01 through EV03-04, EV03-06, and EV03-07 to independent arithmetic, boundary/error/ownership checks, actual installed examples and CLI execution, lossless model reload in a fresh process, canonical verification, and maintainer completion. Preserve all legacy regression evidence. Release authorization, tagging, and publication remain separate from this mathematical decision.
