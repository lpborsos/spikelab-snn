# SpikeLab SNN Mathematical Specification

**Status:** Normative for `v0.1.0`\
**Source requirement:** `docs/project-management/PRD.md`, Section 10

Code, tests, examples, and documentation must follow this specification. Changing an equation, comparison operator, indexing rule, array orientation, dtype convention, or update order requires maintainer approval and an ADR.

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
