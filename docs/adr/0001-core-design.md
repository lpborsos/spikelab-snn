# ADR-0001: NumPy-Based, Time-Major Feedforward Core

## Status

Accepted

## Date

2026-08-30

## Decision owners

Repository maintainer

## Context

SpikeLab SNN must demonstrate spiking-neural-network mechanics clearly enough for learners and reviewers to inspect every timestep. The `v0.1.0` schedule is limited to four focused weekends, and the MVP intentionally excludes training, recurrence, batching, GPU execution, and biological detail beyond a discrete leaky integrate-and-fire model.

A core design is needed before implementing public types, encoders, neurons, and simulation. Without one, array orientation, update ordering, state ownership, dependency direction, and optional-library boundaries could diverge across tasks.

### Constraints

- Python 3.11 or newer.
- NumPy is the only core runtime dependency.
- CPU-only, unbatched, feedforward execution.
- Fixed weights and one discrete LIF neuron model.
- Deterministic, trace-level verification.
- No production dependency on an SNN framework.

## Decision

Build the simulator as a typed NumPy package with these contracts:

1. Arrays are time-major. Spike trains use `(timesteps, features)`.
1. Dense weights use `(output_neurons, input_features)`, with current calculated as `I[t] = W @ X[t]`.
1. Spike arrays use `numpy.bool_`; floating-point model arrays use `numpy.float64` by default.
1. The simulation loops over timesteps and vectorizes across neurons. The main path contains no per-neuron Python loop.
1. Each LIF step applies decay to the previous post-reset state, integrates current, compares with `>=`, emits at most one spike, and then applies hard or soft reset.
1. Simulation results own immutable or read-only traces and never mutate caller-owned arrays.
1. Numerical modules are independent of CLI, file serialization, plotting, and optional reference implementations.
1. NumPy is the only core runtime dependency. Matplotlib is isolated in the `viz` extra; reference frameworks, if introduced, are development-only and separately marked.
1. Configuration uses TOML through Python's standard-library `tomllib` and maps into immutable typed objects.
1. JSON stores human-readable metadata and NPZ stores authoritative numerical arrays; pickle is prohibited.

The normative equations and edge policies live in `docs/math-spec.md`. Module boundaries and dependency direction live in `docs/architecture.md`.

### Explicit linear-latency range extension

SPL-047 extends the SPL-012 / FR-011 linear-latency contract with configured
`min_expected_value` and `max_expected_value` bounds, defaulting to `[0.0, 1.0]`.
Finite raw inputs are normalized against that inclusive range before the existing half-up
timing formula. Bounds must be finite real non-boolean values with a positive finite width.
The zero policy applies to the raw minimum, where the normalized value is zero.

The range is configuration, not a statistic inferred from the observed input. Auto-ranging
would make a channel's spike time depend on other supplied values; clipping would conceal
domain errors. Both are excluded. Python, TOML, CLI overrides, and serialized metadata share
the same explicit bounds. Existing normalized callers keep their behavior without migration,
and simulation update ordering and dependencies are unchanged.

## Architecture

```text
encoders ---> boolean input spikes
                     |
                     v
              dense NumPy projection
                     |
                     v
              vectorized LIF step
                     |
                     v
             immutable trace result
                /       |       \
          decoders  serializers  visualization
```

The outer CLI and configuration adapters depend inward on the numerical core. The numerical core never depends outward on presentation or I/O.

## Alternatives considered

### High-level SNN framework as the production core

Examples include snnTorch or Norse.

- **Advantages:** Existing neuron implementations, training support, GPU support, and ecosystem integration.
- **Disadvantages:** Hides the mechanics this portfolio project is intended to demonstrate, adds a large runtime dependency, and expands scope toward training.
- **Reason rejected:** Conflicts with the educational goal and MVP dependency policy. Such frameworks may only validate selected behavior in optional tests.

### PyTorch tensor core without a high-level SNN framework

- **Advantages:** Familiar tensor API, future autograd and GPU path, broad ML ecosystem.
- **Disadvantages:** Adds substantial runtime weight and encourages premature training, batching, and device abstractions.
- **Reason rejected:** NumPy is sufficient for fixed-weight CPU simulation and keeps the implementation smaller and more inspectable.

### Object-per-neuron simulation

- **Advantages:** Direct object-oriented mapping from conceptual neurons to code.
- **Disadvantages:** Requires Python loops over neurons, scatters state, complicates trace collection, and scales poorly.
- **Reason rejected:** Vectorized neuron state is simpler, faster, and directly matches the mathematical specification.

### Feature-major spike arrays

- **Advantages:** Can align with some matrix layouts and framework conventions.
- **Disadvantages:** Makes timestep inspection less direct and increases transpose pressure at simulation boundaries.
- **Reason rejected:** Time-major arrays make the timestep loop and trace displays explicit.

### `numpy.uint8` spike arrays

- **Advantages:** Represents spikes directly as numeric zero and one.
- **Disadvantages:** Allows values other than zero and one and weakens the public meaning of a spike as a yes/no event.
- **Reason rejected:** `numpy.bool_` expresses the invariant directly while NumPy still supports counting and numeric use.

## Consequences

### Positive

- Equations map directly to small NumPy operations.
- Trace arrays are easy to inspect, serialize, plot, and test.
- Boolean spike arrays make binary state explicit.
- The core remains lightweight and deterministic.
- Optional plotting and reference libraries cannot contaminate core imports.
- Future tasks receive fixed shape, dtype, state, and dependency contracts.

### Negative

- No batching, GPU acceleration, autograd, recurrence, or training in `v0.1.0`.
- Supporting another backend later will require an explicit architectural decision rather than a transparent swap.
- The timestep loop limits some vectorization across time, but preserves state-transition clarity.
- Boolean spikes may be cast during arithmetic; code must keep those conversions explicit at numerical boundaries.

### Risks and mitigations

- **Array orientation mistakes:** Test with non-symmetric matrices and assert every public shape.
- **Update-order drift:** Keep equations normative and defend each timestep with golden tests.
- **Mutation through NumPy views:** Own stored result arrays and expose them read-only.
- **Optional dependency leakage:** Test that core installation and imports succeed without visualization or reference extras.
- **Premature abstraction:** Add modules only with their owning task; do not create a backend or plugin layer.

## Migration plan

This is the initial architecture. SPL-010 and later tasks implement against these contracts. Any existing scaffold code remains presentation-only and does not require migration.

## Validation criteria

The decision is correctly implemented when:

- all public spike arrays use `numpy.bool_`;
- all documented shapes and weight orientation are enforced;
- the golden handwritten example matches every expected trace;
- the simulation performs no per-neuron Python loop;
- caller-owned arrays remain unchanged;
- importing the core package requires no visualization or reference dependency;
- Ruff, mypy, non-reference tests with at least 90% coverage, and package build checks pass on the required CI matrix.

## Dependencies and related decisions

- **Depends on:** None.
- **Enables:** SPL-010 through SPL-044.
- **Related requirements:** PRD Sections 9, 10, 13, 17, 18, and 19.
- **Related documents:** `docs/math-spec.md`, `docs/architecture.md`, `docs/project-management/PRD.md`.
