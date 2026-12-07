# SpikeLab SNN Mathematical Specification

**Status:** Normative for completed `0.3.0`, including preserved `v0.2.0` behavior and EP03-02/03 numerical and application paths; `0.3.0` is not tagged or published\
**Sources:** [Original PRD](project-management/PRD.md), Section 10; [0.2.0 PRD](project-management/PRD-0.2.0.md), Sections 10 and 11; [ADR-0002](adr/0002-encoding-inputs-and-clock.md); [ADR-0003](adr/0003-explicit-two-layer-training.md).

Code, tests, examples, and documentation must follow this specification. Changing an equation, comparison operator, indexing rule, array orientation, dtype convention, or update order requires maintainer approval and an ADR.

## Teaching contract and future mathematics

The guiding pillar is to perform mathematical simulation or inference and training of spiking neural networks at its most simple basic form to demonstrate understanding of the mathematics. Each new rule must name its variables, shapes, units or step-based interpretation, initial conditions, operation order, and boundary conventions, and include a short worked calculation with intermediate values.

The existing `0.2.0` equations remain unchanged. The `0.3.0` directions and reviewed fixtures were approved on 2026-10-12; the concrete tolerances and conditional numerical implementation authorization were approved on 2026-10-13 in [ADR-0003](adr/0003-explicit-two-layer-training.md). EP03-01 completed readiness; EP03-02 implements the training section below and EP03-03 exposes it through configuration, CLI, and inference-only model persistence without new equations. The [0.4.0 extension PRD](project-management/PRD-0.4.0.md) still contains proposed choices requiring its own approval.

Learning specifications must distinguish hard-spike forward behavior from a substituted backward derivative; define the loss, reset differentiation, inter-layer timing, temporal boundary conditions, and parameter update order. A surrogate gradient is not claimed to be the exact derivative of the discontinuous forward model. Local plasticity specifications must define event pairing, ties, reward timing, and whether updates are accumulated or applied during a run. Recurrence must identify its feedback delay and gradient paths.

For every teaching example, distinguish fixed hyperparameters, mutable simulation state, learnable parameters, proposed updates, and applied updates. Inference uses the same forward equations with weights frozen. A single applied learning update is real training; a frozen calculation of that update is a demonstration without parameter learning.

Complete calculations are written in the [multilayer training walkthroughs](worked-examples-0.3.0.md), [local-learning and neuron-state walkthroughs](worked-examples-0.4.0.md), and [recurrent learning walkthrough](worked-recurrence-0.4.0.md). They include reasons for the formulas and chosen values, full substituted arithmetic, and final outcomes. The approved `0.3.0` fixtures illustrate the normative training section below without changing legacy equations; the `0.4.0` conventions remain proposed.

## Symbols, indexing, and shapes

Timestep indices are zero-based: `t = 0, ..., T - 1`.

| Symbol   | Meaning                     | Shape           |
| -------- | --------------------------- | --------------- |
| `v`      | Raw static input values     | `(N_in,)`       |
| `X`      | Encoded input spike train   | `(T, N_in)`     |
| `W`      | Dense weights               | `(N_out, N_in)` |
| `theta`  | Firing thresholds           | `(N_out,)`      |
| `beta`   | Membrane decay factors      | `(N_out,)`      |
| `I`      | Synaptic current trace      | `(T, N_out)`    |
| `U_pre`  | Membrane trace before reset | `(T, N_out)`    |
| `S`      | Output spike train          | `(T, N_out)`    |
| `U_post` | Membrane trace after reset  | `(T, N_out)`    |

All spike trains are time-major. Scalars supplied for `theta` or `beta` may be broadcast during validated construction, but the stored representation is always a vector of length `N_out`.

## Dtypes and value constraints

- Spike arrays use `numpy.bool_`. `True` means one spike occurred; `False` means no spike occurred.
- Weights, currents, thresholds, decay factors, and membrane traces use `numpy.float64` by default.
- Numeric inputs must be finite. Reject NaN and positive or negative infinity.
- `T` must be a positive integer.
- `theta` must be finite and strictly positive.
- `beta` must be finite and satisfy `0 <= beta <= 1`.
- The MVP emits at most one spike per neuron per timestep.

Validation must occur before simulation or encoding. No operation silently clips, reshapes, transposes, or changes caller-owned arrays.

## Dense synaptic projection

For each timestep:

```text
I[t] = W @ X[t]
```

`W` is oriented as outputs by inputs. Positive, zero, and negative weights are valid. There is no bias or constant-current term in `v0.1.0`.

## Discrete LIF neuron

### Initial state

```text
U_post[-1] = U_initial
```

The default is a zero vector:

```text
U_initial = 0
```

A supplied initial state must be finite and have shape `(N_out,)`.

### Update order

For every timestep, compute in this exact order:

```text
U_pre[t] = beta * U_post[t-1] + I[t]
S[t] = U_pre[t] >= theta
U_post[t] = reset(U_pre[t], S[t], theta)
```

Leak is applied to the previous post-reset membrane before current is integrated. Threshold equality produces a spike because the comparison is `>=`.

### Hard reset

```text
U_post[t] = where(S[t], 0, U_pre[t])
```

### Soft reset

```text
U_post[t] = U_pre[t] - S[t] * theta
```

Boolean spikes are treated as zero or one in the soft-reset expression. If the remaining membrane is still at or above threshold, the neuron does not emit another spike until the next timestep.

## Rate encoding

Inputs are either normalized to `[0, 1]` or accompanied by an explicit finite `max_expected_value > 0`.

When a maximum is supplied:

```text
p[i] = v[i] / max_expected_value
```

Strict mode, which is the default, requires `0 <= p[i] <= 1` and raises on violations. Explicit `clip=True` clips probabilities to `[0, 1]`; clipping never occurs implicitly.

Use an injected local `numpy.random.Generator`. For every timestep and channel, draw independently:

```text
R[t, i] ~ Uniform(0, 1)
X[t, i] = R[t, i] < p[i]
```

The comparison is strictly `<`. Encoders never read or modify NumPy's global random state.

## Linear latency encoding

Inputs are finite raw values in the inclusive configured range `[min_expected_value, max_expected_value]`, which defaults to `[0.0, 1.0]`. Both bounds must be finite real numbers, not booleans, with `min_expected_value < max_expected_value` and a finite representable difference.

Normalize each input using the configured bounds, then compute the timestep for each positive normalized value:

```text
u[i] = (v[i] - min_expected_value) / (max_expected_value - min_expected_value)
spike_index[i] = floor(((1 - u[i]) * (T - 1)) + 0.5)
```

This is explicit round-half-up behavior. Larger values never spike later than smaller values above the minimum; the raw maximum spikes at index `0`. Each channel above the minimum emits exactly one spike.

Zero handling refers to normalized zero (`u = 0`), the raw minimum, not necessarily raw `0`:

- `zero_policy="none"` is the default and emits no spike.
- `zero_policy="last"` emits one spike at index `T - 1`.

Non-finite inputs and values outside the configured range raise `EncodingError`. Invalid configuration bounds raise `ConfigurationError`. There is no clipping or observed-data auto-ranging; the default range preserves normalized-input behavior.

For raw `v = [2, 3]`, range `[0, 5]`, and `T = 6`, normalization gives `[0.4, 0.6]` and spike indices `[3, 2]`, or one-based steps `[4, 3]`. With `zero_policy="last"`, the raw minimum spikes at index `5`.

## Reciprocal latency encoding

`scale` must be finite and strictly positive. For strictly positive finite inputs:

```text
one_based_time[i] = ceil(scale / v[i])
spike_index[i] = one_based_time[i] - 1
```

Non-positive input handling is explicit:

- `non_positive_policy="no_spike"` is the default.
- `non_positive_policy="error"` rejects the input.

An index below zero is invalid. An index greater than `T - 1` follows an explicit `out_of_range_policy`:

- `"error"` is the default.
- `"clip"` emits at index `T - 1`.
- `"no_spike"` emits no spike.

For `v = [2, 3]`, `scale = 6`, and `T = 6`, the spike indices are `[2, 1]`.

## Spike-count decoding

For each output neuron:

```text
count[j] = sum_t S[t, j]
```

Return every count. The winner is the lowest index with the maximum count. Return all tied indices as metadata, including the all-zero case.

## First-spike decoding

For each output neuron, return the earliest timestep containing `True`. A neuron that never spikes has `None` in serialized output.

The winner is the lowest neuron index with the earliest first spike. Return every tied winner index as metadata. If no neuron spikes, the winner is `None` and the tie list is empty.

## Parameter categories

Public summaries keep these categories separate:

- **Parameters:** fixed weights.
- **Hyperparameters:** thresholds and decay factors.
- **Runtime state:** membrane potential.
- **Inputs and outputs:** spike trains.

No summary may combine them into a single ambiguous parameter count.

## Required invariant tests

Implementations must directly test:

- array orientation with a non-symmetric weight matrix;
- threshold equality under `>=`;
- `beta = 0` and `beta = 1`;
- hard and soft reset traces;
- one-spike-per-neuron-per-timestep behavior;
- rate-encoder seed reproducibility without global RNG mutation;
- round-half-up boundaries;
- every explicit zero, non-positive, clipping, and out-of-range policy;
- count and first-spike ties, including no-spike outputs;
- the handwritten example at every timestep.

## Version 0.2.0 input and encoding extensions

Sections 10 and 11 of the [0.2.0 PRD](project-management/PRD-0.2.0.md) provide matching worked examples. Existing Bernoulli, latency, LIF, reset, and decoding equations above are unchanged.

### Typed inputs and channel dimensions

Let `F` denote source features, `K` population centers, and `E` encoded channels. Simulation input is Boolean `(T, E)` and weights are `(O, E)`; the original core notation `N_in` denotes `E`.

| Input             | Shape or schema                                                                             | Applicable method                                          | Encoded width                |
| ----------------- | ------------------------------------------------------------------------------------------- | ---------------------------------------------------------- | ---------------------------- |
| Static `values`   | Finite `(F,)`                                                                               | Existing encoders, Poisson, population, rank, burst, phase | `F`, or `F*K` for population |
| Sampled `samples` | Finite `(T+1, F)`                                                                           | Delta                                                      | `2F`                         |
| Signed `events`   | Relative `time_ms`, source `channel`, polarity `+1/-1`; explicit positive `channel_count=F` | Direct                                                     | `2F`                         |
| Boolean `spikes`  | Strict Boolean `(T, E)`                                                                     | Direct passthrough                                         | Already `E`                  |

Exactly one payload is supplied. ON/OFF columns are `[f0.ON, f0.OFF, f1.ON, f1.OFF, ...]`. Population columns are feature-major in supplied center order, index `f*K+k`. Direct Boolean matrices have identity encoded channels with unavailable upstream provenance; do not infer raw features or polarity. Weights must explicitly match the encoded width. No replication or automatic inhibitory sign assignment occurs.

### Physical clock and binning

Physical methods require an explicit finite positive `dt = timestep_ms`; step-only methods do not. `D = T*dt` must be finite. `beta` remains a per-step decay, with no time-constant conversion.

```text
window = [0, D)
bin k = [k*dt, (k+1)*dt)
k = floor(time_ms / dt)
X[k, e] = any in-window event in that bin and channel
```

Events at zero are valid; events at `D` are outside the window. Input events may be unsorted or empty with explicit dimensions. Reject non-finite/negative timestamps, unknown channels, non-integer channels/polarities, and externally supplied events outside the window. Polarity `+1` selects ON, `-1` selects OFF. Internally generated late events are omitted rather than made to fit. Same-bin collisions merge into Boolean occupancy; multiplicity is not retained.

The window check precedes bin-index conversion. If float64 division rounds an already in-window timestamp's index up to `T`, use the final bin `T-1`. This roundoff correction applies to external and generated events; it never admits a timestamp at or beyond `D`.

For Poisson, burst, and phase, normalized magnitude is `s = value / max_expected_value` when a positive maximum is supplied, otherwise `s = value`. Require finite `s` in `[0,1]` without clipping or inferred scaling.

### Adjacent delta

For finite samples `A`:

```text
delta[t,f] = A[t+1,f] - A[t,f]
X[t,2*f]   = delta[t,f] >= delta_threshold
X[t,2*f+1] = delta[t,f] <= -delta_threshold
```

The threshold is finite and positive. `T+1` samples yield exactly `T` transition rows, without a leading silent row. Differences must remain representable and finite. Constant signals are silent; repeated subthreshold changes do not accumulate against a historical event baseline.

Configured delta metadata includes `row_alignment = "row k: samples[k] -> samples[k+1] (no leading silent row)"`. The zero-based output row describes a transition, not the initial sample.

### Continuous-arrival Poisson

```text
lambda_hz = s * max_rate_hz
wait_ms ~ Exponential(mean = 1000 / lambda_hz)
arrival_ms[n] = sum(wait_ms[0:n+1])
```

`max_rate_hz` is finite and positive. Zero rate is silent. Positive-rate channels use independent continuous arrival schedules beginning at relative time zero, then bin the arrivals. No initial or final spike is forced. For a fixed-rate channel, the probability of occupied bin is `1-exp(-lambda_hz*dt/1000)`; this identity is not an alternate occupied-bin implementation. The local generator advances across calls, but elapsed schedules restart per record.

### Gaussian population

For supplied finite ordered centers `mu[k]`:

```text
response[f,k] = exp(-0.5 * ((value[f] - mu[k]) / width[f,k])**2)
```

Width is either a finite positive scalar `sigma`, shared by all neurons, or a finite positive matrix `sigmas` of exact shape `(F,K)`. Supplying both is an error; supplying neither selects scalar `1.0`. Centers need not be sorted and their order is never changed.

Responses are continuous strengths, not spike arrays. Flatten them feature-major and apply exactly one of:

- linear TTFS with fixed response range `[0,1]`, existing full-window half-up mapping and `none`/`last` zero policy;
- Bernoulli rate with probability equal to the response, without normalization or clipping;
- continuous-arrival Poisson with rate equal to response times stage `max_rate_hz`.

Population output parameters are separate from representation parameters. Stochastic output requires a local seed/generator; only Poisson output requires physical timing.

### Competition rank

```text
rank[f] = 1 + count(values[j] > values[f])
spike_index[f] = rank[f] - 1
```

All finite signed activations, including zero, participate. Ties share a timestep and leave competition-rank gaps: `[3,3,0,-1]` maps to indices `[0,0,2,3]`. Each feature emits once. Reject any schedule with an index `>=T`; do not compress ranks or clip late indices.

### Fixed-count burst / ISI

```text
isi_ms = isi_max_ms - s * (isi_max_ms - isi_min_ms)
event_ms[n] = n * isi_ms,  n = 0, ..., burst_spikes - 1
```

The count is a positive integer; both ISI bounds are finite and positive with `isi_min_ms <= isi_max_ms`. Magnitude zero still generates the slowest burst; magnitude one uses the shortest interval. Bin in-window physical times, without rounding the interval before repetition. A one-event burst fires at zero. Counts after Boolean binning can be smaller because of collisions or finite-window truncation.

Evaluate the ISI expression in the written order; algebraic rearrangements can change floor-bin occupancy at floating-point boundaries. At `s=1`, use `isi_min_ms` directly so cancellation against a much larger maximum cannot erase the specified endpoint.

### Repeating phase

For positive normalized magnitude:

```text
offset_ms = (1-s) * period_ms
event_ms[n] = offset_ms + n * period_ms,  n >= 0
```

The period is finite and positive. Magnitude one fires at `0, P, 2P, ...`. Zero policy `none` is silent by default. Policy `period` starts zero magnitude at `P`, followed by `2P, 3P, ...`; the first delay is not wrapped modulo the period to zero. Keep the half-open window and bin continuous event times, not a rounded period.

### Independent datasets

Each record starts from its own first sample/event origin and the configured initial membrane. Delta differences do not bridge records, and phase, burst, and Poisson schedules restart at relative zero. Only the local RNG stream advances across records. Parse and encode the entire dataset before simulation, output, or artifact allocation. Replay of a later stochastic record requires the preceding ordered records or its saved spike trace, not merely the original seed.

## Version 0.3.0 two-layer supervised training

This section is approved under ADR-0003 and implemented by EP03-02's Python numerical operations, with EP03-03 configuration/CLI and model persistence. Exactly two matrices learn: `W1` with shape `(H,E)` and `W2` with shape `(O,H)`. Dimensions and `T` are positive non-Boolean integers. Input `X` has strict Boolean shape `(T,E)`. Each layer's finite float64 thresholds, decay factors, and initial post-reset membrane have shape `(H,)` or `(O,)`; thresholds are positive and decay lies in `[0,1]`. Initial states default to zero and remain fixed. Weights are finite float64 and may be negative or zero. No batching, recurrence, biases, trainable neuron settings, or encoder gradients are defined.

### Forward order and frozen inference

At each `t=0,...,T-1`, finish the hidden layer before the output layer. Use the current hidden spikes immediately, not after a delay:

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

Index `-1` denotes the supplied initial post-reset state, not a previous record. Spikes are Boolean and act as zero/one in products; all current and membrane traces are float64 with shape `(T,layer_width)`. This path supports soft reset only. Existing single-layer hard and soft reset remain unchanged. Frozen inference and training use the same forward calculation; inference receives neither targets nor learning/backward settings and never applies updates.

### Rate objective and surrogate

Targets `y` are finite float64 rates of exact shape `(O,)`, with each value in `[0,1]`, not class IDs or inferred one-hot labels:

```text
r[j] = sum_t S2[t,j] / T
L = sum_j (r[j] - y[j])**2 / (2 * O)
dL/dS2[t,j] = (r[j] - y[j]) / (O * T)
g(z) = 1 / (1 + abs(z))**2
backward substitute: dS/dU_pre := g(U_pre - theta)
dU_post/dU_pre := 1 - theta * g(U_pre - theta)
```

The surrogate's scale is fixed at one and used only backward. At threshold equality the hard spike is true and `g=1`. Differentiate soft reset through its spike dependence; do not detach or clamp the reset derivative, even when negative. The hard-forward loss can be flat or discontinuous and need not decrease after every surrogate update. No smooth forward substitution or auxiliary objective is permitted.

### Full reverse recurrence

Let `D_l[t]` be the adjoint of pre-reset membrane and `Q_l[t]` the contribution arriving through future post-reset state. Iterate time backward, output before hidden:

```text
D_l[T] = 0
Q_l[t] = beta_l * D_l[t+1]
B2[t] = (r - y) / (O * T)
B1[t] = W2.T @ D2[t]
D_l[t] = Q_l[t] + g(U_l_pre[t] - theta_l) * (B_l[t] - theta_l * Q_l[t])
C1[t] = outer(D1[t], X[t])
C2[t] = outer(D2[t], S1[t])
G1 = sum_t C1[t]
G2 = sum_t C2[t]
```

`g`, `Q`, `B`, and `D` have per-layer trace shape `(T,layer_width)`, `C1` has `(T,H,E)`, and `C2` has `(T,O,H)`. `G1` and `G2` match their respective weight shapes. All numerical diagnostics are float64. The terminal zero is a boundary condition, not an extra simulated timestep. Include every timestep exactly once, including the final loss contribution; `T=1` has zero future contribution.

Use the same unchanged parameter snapshot for the forward trace, downstream projection, and both matrix gradients. Initial states are constants: do not differentiate them as parameters or connect gradients to previous records. Full BPTT has no truncation window. Independently derived scalar arithmetic and asymmetric fixtures verify the declared backward rule; finite differences of the hard-spike loss are not its derivative oracle.

### Proposed and applied SGD

For finite strictly positive non-Boolean learning rate `eta`:

```text
W1_new = W1 - eta * G1
W2_new = W2 - eta * G2
```

Calculate both gradients before either update. Gradient/proposal inspection leaves parameters, inputs, targets, settings, initial states, and prior results unchanged. Explicit application returns new owned parameters; fixed settings remain the same. Reject malformed shapes/dtypes, unsupported reset choices, and non-finite inputs or intermediate/results before exposing a partially applied update. Stored arrays are owned and read-only under the existing ownership convention.

A repeated run performs exactly a declared positive non-Boolean integer number of updates. Each iteration starts from the same supplied initial states with the current weights and same input; no trace or membrane state carries between iterations. An extra final forward/loss report evaluates the last applied weights. No adaptive stopping, best-iterate selection, silent clipping, rate changes, or hidden restart is permitted. Explicit inputs and weights consume no randomness.

### Approved teaching evidence and tolerances

The [worked examples](worked-examples-0.3.0.md) supply the exact fixtures and intermediate calculations. The scalar three-step run starts with `W1=W2=4/5`, all input spikes true, thresholds 1, decay `1/2`, zero initial states, target 1, learning rate `1/2`, and exactly two updates. Loss must follow `1/2, 2/9, 0`, with output trains `[0,0,0]`, `[0,0,1]`, `[1,1,1]`. One-step scalar and asymmetric one-/three-step examples additionally expose the layer and matrix/time paths. These are bounded teaching outcomes, not convergence guarantees.

- Full-precision independent references for the short float64 fixtures use `rtol=1e-12`, `atol=1e-14`: `abs(actual-reference) <= 1e-14 + 1e-12*abs(reference)` per finite numerical value. This covers forward traces, rates/loss, surrogate/reset terms, adjoints, per-step/summed gradients, updates, and frozen-inference traces. NaNs do not compare equal.
- Exact fractions, shapes, dtypes, Boolean spikes, counts, modes, and threshold decisions require exact agreement. Never apply tolerance to `>=`.
- Twelve-place decimal transcription permits `5e-13` absolute rounding error evaluated with exact rational/decimal arithmetic. If comparing float64 directly with parsed display decimals is unavoidable, use `rtol=0`, `atol=5.1e-13` for these fixtures. Printed values are not implementation gradient oracles or continuation weights.
- Persistence preserves the actual computed parameter array bits exactly. Same-environment deterministic replay with identical operation order is exact; cross-environment numerical comparisons use the fixture bound with exact spikes. Do not promise universal cross-platform/BLAS bitwise training identity.
- These bounds do not cover arbitrary lengths or magnitudes. A different fixture tolerance requires justified review, never automatic widening after a failure. Non-finite arithmetic always fails.

The [executable inventory](worked-examples-0.3.0.md#executable-inventory) now
checks these approved fixtures through installed package operations, including
both applied iterations and fresh-process inference. [SPL03-031](plans/SPL03-031.md)
links the independent rational oracle and boundary regressions; no equations or
tolerances changed during teaching delivery. [Release completion](plans/SPL03-032.md#release-completion)
records successful platform CI and maintainer approval on 2026-10-17, not authorization to tag or publish. Completion does not imply a general convergence result.
