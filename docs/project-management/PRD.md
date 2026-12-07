# SpikeLab SNN — Product Requirements Document

**Document status:** Historical core requirements; future scope defined in release-specific PRDs\
**Version:** 1.1\
**Target release:** `v0.1.0`\
**Project type:** Open-source educational software library and portfolio project\
**Working product name:** SpikeLab SNN\
**Recommended repository name:** `spikelab-snn`\
**Recommended Python distribution name:** `spikelab-snn`\
**Recommended import package:** `spikelab_snn`
**Primary implementation language:** Python 3.11+\
**Planned implementation window:** Four weekends of concentrated work\
**Owner:** Repository maintainer

> **Naming note:** “SpikeLab” is already used by UC Santa Cruz's public neuroscience project. Use “SpikeLab SNN” as the product name, `spikelab-snn` for the repository, Python distribution, and CLI, and `spikelab_snn` for the import package.

______________________________________________________________________

## 1. Executive Summary

SpikeLab SNN is a small, from-scratch spiking neural network simulator intended to demonstrate practical understanding of core artificial-neural-network and spiking-neural-network concepts without relying on a high-level SNN framework for its implementation.

The project-wide guiding pillar is **to perform mathematical simulation or inference and training of spiking neural networks at its most simple basic form to demonstrate understanding of the mathematics**. The fixed-weight MVP below is the first stage, not a permanent exclusion of learning. Each later stage must retain explicit equations, short worked examples, observable intermediate values, and independently verified results.

The [0.3.0 PRD](PRD-0.3.0.md) records completed two-layer learning and its [release acceptance](../plans/SPL03-032.md#release-completion); the [0.4.0 PRD](PRD-0.4.0.md) defines future learning scope. These do not change this document's `0.1.0` acceptance history. Completion of `0.3.0` does not authorize tagging or publication.

The original `0.1.0` scope provides:

- deterministic and stochastic spike encoders;
- a vectorized leaky integrate-and-fire neuron layer;
- hard-reset and soft-reset behavior;
- a feedforward weighted synaptic layer;
- timestep-by-timestep simulation traces;
- spike-count and first-spike decoders;
- command-line demonstrations and reproducible configuration files;
- visualizations of spike trains and membrane-potential traces;
- a corrected, executable reproduction of the maintainer's handwritten two-input/two-neuron example;
- comprehensive unit, integration, mathematical-regression, and command-line tests;
- documentation written for both human reviewers and coding agents.

The MVP does **not** train a model. Weights, thresholds, leak values, inputs, and encoding parameters are supplied explicitly. This is intentional: the project is designed to prove understanding of SNN mechanics, numerical conventions, software design, testing, and reproducibility rather than gradient-based optimization.

The core library will use NumPy and run entirely on a CPU. A GPU is not required. Optional development-only comparison tests may validate selected behavior against an established SNN library, but the production implementation must not call that library.

______________________________________________________________________

## 2. Research and Specification Basis

This PRD follows established PRD practice by explicitly documenting purpose, target users, goals, assumptions, features, user stories, success criteria, scope, non-goals, risks, and acceptance criteria.

It also adds agent-oriented engineering controls:

- a concise repository-level `AGENTS.md`;
- explicit repository layout and commands;
- mathematical invariants;
- testable acceptance criteria;
- task IDs and dependency ordering;
- a definition of ready and definition of done;
- requirements-to-tests traceability;
- restrictions on dependency, API, and mathematical changes;
- mandatory verification steps for each task.

Technical conventions were informed by official documentation for:

- snnTorch spike encoding, LIF neurons, output decoding, and surrogate-gradient tutorials;
- PyTorch reproducibility guidance;
- pytest testing practices;
- the Python Packaging User Guide;
- OpenAI Codex `AGENTS.md` and agentic engineering guidance;
- Atlassian product-requirements guidance.

The project remains an original educational implementation. Reference libraries are used to validate concepts and selected outputs, not as production dependencies or sources to copy.

______________________________________________________________________

## 3. Problem Statement

Many introductory SNN portfolio repositories are either:

1. thin wrappers around a tutorial or high-level framework;
1. training notebooks that obscure the timestep mechanics;
1. mathematically ambiguous about update ordering, reset behavior, and tensor orientation; or
1. difficult for reviewers to reproduce.

A hiring reviewer should be able to inspect SpikeLab SNN and determine that the author understands:

- how static values become spike trains;
- how weighted input becomes synaptic current;
- how membrane state evolves over time;
- how thresholds produce discrete spikes;
- how reset and leak conventions change behavior;
- how output spike trains can be decoded;
- how SNN state differs from trainable parameters and hyperparameters;
- how to turn mathematical requirements into tested software.

The project must expose those mechanisms directly and make every important numerical choice explicit.

______________________________________________________________________

## 4. Product Vision

Create a compact, rigorous, inspectable SNN simulation library that a learner can understand and an experienced engineer can trust.

A reviewer should be able to clone the repository, run one command, reproduce the handwritten example, inspect every timestep, and verify the implementation through tests in less than ten minutes.

______________________________________________________________________

## 5. Goals

### G-1 — Demonstrate SNN fundamentals

Implement spike encoding, weighted integration, leak, thresholding, resetting, state tracing, and decoding without delegating the core behavior to an SNN framework.

### G-2 — Make the mathematics executable

Define equations, shapes, indexing, update order, comparison operators, reset semantics, and edge-case behavior precisely enough that independent implementations produce the same output.

### G-3 — Provide a strong portfolio artifact

Present clean architecture, typed APIs, tests, documentation, CI, examples, release metadata, limitations, and reproducible results.

### G-4 — Support reliable agentic engineering

Make implementation tasks small, ordered, testable, and constrained so coding agents can work independently without inventing requirements.

### G-5 — Stay within four weekends

Keep the MVP deliberately limited to a CPU-based, unbatched, feedforward simulator with fixed weights and one neuron model.

______________________________________________________________________

## 6. Non-Goals

The following are explicitly outside `v0.1.0`:

- gradient-based training;
- surrogate-gradient backpropagation;
- spike-timing-dependent plasticity;
- learnable weights, thresholds, or leak constants;
- convolutional or recurrent SNNs;
- batched simulation;
- GPU/CUDA support;
- neuromorphic-hardware deployment;
- biological realism beyond a simplified discrete LIF model;
- real-time event-camera ingestion;
- ANN-to-SNN conversion;
- distributed simulation;
- graphical desktop or web interfaces;
- claiming measured energy efficiency;
- comparing CPU/GPU energy consumption with neuromorphic hardware;
- implementing Hodgkin–Huxley, Izhikevich, adaptive LIF, or conductance-based neurons;
- publishing to PyPI as a mandatory MVP requirement.

These exclusions are scope controls, not judgments about future value.

______________________________________________________________________

## 7. Target Users and Reviewers

### 7.1 Primary persona — AI/ML hiring reviewer

Needs to determine quickly whether the author understands AI fundamentals and can build correct, maintainable software.

**Needs:**

- clear README;
- immediate runnable example;
- mathematical explanation;
- tests proving correctness;
- explicit limitations;
- no exaggerated performance or energy claims.

### 7.2 Secondary persona — SNN learner

Wants to inspect how values move through an SNN one timestep at a time.

**Needs:**

- readable APIs;
- small examples;
- plots and trace tables;
- terminology glossary;
- predictable errors for invalid input.

### 7.3 Secondary persona — Agentic software engineer

Receives a task and must modify the repository without relying on hidden context.

**Needs:**

- authoritative mathematical specification;
- task IDs and dependencies;
- repository conventions;
- build, lint, type-check, and test commands;
- acceptance criteria;
- definition of done;
- clear prohibitions against silent behavioral changes.

### 7.4 Maintainer persona

Needs a project that can be completed and polished within four weekends.

**Needs:**

- controlled scope;
- low dependency count;
- deterministic tests;
- straightforward release process;
- small, independently mergeable tasks.

______________________________________________________________________

## 8. User Stories

### US-1 — Encode values with rate coding

As a learner, I want to convert normalized values or values with an explicit maximum expected value into Bernoulli spike trains so I can understand frequency-based encoding.

### US-2 — Encode values with latency coding

As a learner, I want to convert values into single-spike timelines so I can see how magnitude can be represented by spike timing.

### US-3 — Simulate a LIF layer

As a learner, I want to observe synaptic current, membrane potential, spikes, and reset state at every timestep.

### US-4 — Compare reset modes

As a learner, I want to run the same input with hard and soft reset so I can observe their behavioral differences.

### US-5 — Decode output spikes

As a learner, I want spike-count and first-spike summaries so I can connect output spike trains to downstream decisions.

### US-6 — Reproduce the handwritten example

As the maintainer, I want one command to execute the corrected two-input/two-neuron example and produce the expected timelines and traces.

### US-7 — Run from a configuration file

As a reviewer, I want to execute a complete simulation without editing source code.

### US-8 — Verify correctness

As a reviewer, I want automated tests for every mathematical rule and each timestep of the reference example.

### US-9 — Extend safely

As an agentic engineer, I want documented interfaces and invariants so I can add an encoder or decoder without altering existing behavior.

______________________________________________________________________

## 9. Product Decisions

These decisions are authoritative for `v0.1.0`.

| Decision             | Selected approach                                 | Rationale                                                                    |
| -------------------- | ------------------------------------------------- | ---------------------------------------------------------------------------- |
| Core framework       | NumPy                                             | Makes mechanics visible and avoids high-level SNN abstraction.               |
| Execution device     | CPU                                               | Sufficient for the intended simulation size and four-weekend scope.          |
| Training             | None                                              | Fixed weights better isolate inference mechanics.                            |
| Array convention     | Time-major                                        | Simplifies timestep inspection: `(timesteps, features)`.                     |
| Weight convention    | `(output_neurons, input_features)`                | Matches common dense-layer notation `I[t] = W @ x[t]`.                       |
| Simulation batching  | Unbatched                                         | Prevents shape complexity from obscuring fundamentals.                       |
| Neuron model         | Discrete LIF                                      | Smallest model that demonstrates temporal state, leak, threshold, and reset. |
| Reset modes          | Hard and soft                                     | Demonstrates the two common simplified reset semantics.                      |
| Randomness           | Injected local RNG                                | Avoids hidden global state and supports reproducibility.                     |
| Configuration        | TOML                                              | Human-readable and parseable with Python 3.11 standard library.              |
| Output storage       | JSON metadata plus NPZ arrays                     | Human-readable summaries and lossless numerical traces.                      |
| Core visualization   | Matplotlib optional extra                         | Keeps plotting out of the minimal installation.                              |
| Public API stability | Stable within `0.1.x` except documented bug fixes | Allows examples and tests to remain reliable.                                |
| Bias term            | Not implemented in MVP                            | Avoids conflating ANN bias with SNN threshold.                               |

______________________________________________________________________

## 10. Mathematical Specification

This section is normative. Code, tests, examples, and documentation must agree with it.

### 10.1 Indexing and shapes

- Timestep indices are zero-based: `t = 0 ... T-1`.
- Raw static input vector: `v`, shape `(N_in,)`.
- Encoded input spike train: `X`, shape `(T, N_in)`.
- Weight matrix: `W`, shape `(N_out, N_in)`.
- Threshold vector: `theta`, shape `(N_out,)`.
- Leak/decay vector: `beta`, shape `(N_out,)`.
- Synaptic current: `I`, shape `(T, N_out)`.
- Pre-reset membrane trace: `U_pre`, shape `(T, N_out)`.
- Output spike train: `S`, shape `(T, N_out)`.
- Post-reset membrane trace: `U_post`, shape `(T, N_out)`.

Scalar `theta` and `beta` inputs may be broadcast to all output neurons during validated construction, but stored internal representations must be vectors.

### 10.2 Numeric types

- Weights, currents, thresholds, beta values, and membrane traces use `numpy.float64` by default.
- Spike arrays use `numpy.bool_` consistently across the public API: `True` means a spike occurred and `False` means no spike occurred.
- All numeric inputs must be finite.
- NaN and infinity must be rejected with a descriptive exception.

### 10.3 Synaptic current

For each timestep:

```text
I[t] = W @ X[t]
```

No bias or constant-current term is included in `v0.1.0`.

### 10.4 LIF update order

Initial state:

```text
U_post[-1] = U_initial
```

Default initial membrane potential:

```text
U_initial = 0
```

For each timestep `t`:

```text
U_pre[t] = beta * U_post[t-1] + I[t]
S[t] = 1 when U_pre[t] >= theta, otherwise 0
```

The threshold comparison is `>=`, not `>`.

### 10.5 Hard reset

```text
U_post[t] = where(S[t] == 1, 0, U_pre[t])
```

The reset value is exactly zero in the MVP.

### 10.6 Soft reset

```text
U_post[t] = U_pre[t] - S[t] * theta
```

Only one output spike may occur per neuron per timestep. If a soft-reset membrane remains above threshold after subtraction, it is not allowed to emit additional spikes until the next timestep.

### 10.7 Leak constraints

```text
0 <= beta <= 1
```

Interpretation:

- `beta = 0`: no temporal memory;
- `beta = 1`: no membrane decay;
- values between zero and one: partial retention.

Values outside this range must be rejected in the MVP.

### 10.8 Threshold constraints

Thresholds must be finite and strictly positive:

```text
theta > 0
```

### 10.9 Rate encoding

Inputs may be supplied either:

1. already normalized to `[0, 1]`; or
1. with an explicit positive `max_expected_value`.

When a maximum is provided:

```text
p[i] = v[i] / max_expected_value
```

Default validation is strict:

```text
0 <= p[i] <= 1
```

Out-of-range probabilities raise an error. An explicit `clip=True` option may clip probabilities to `[0,1]`, but clipping must never occur silently.

For each timestep and input channel, generate an independent uniform random value:

```text
R[t, i] ~ Uniform(0, 1)
X[t, i] = 1 when R[t, i] < p[i], otherwise 0
```

The comparison operator is `<`.

A local `numpy.random.Generator` must be used. No encoder may read or modify NumPy's global random state.

### 10.10 Linear latency encoding

The recommended latency encoder accepts finite raw values within explicit inclusive bounds
`[min_expected_value, max_expected_value]`, defaulting to `[0.0, 1.0]`. Bounds must be finite
real non-boolean numbers with `min_expected_value < max_expected_value` and a finite
representable width.

Normalize using the configured range, then map each positive normalized input:

```text
u[i] = (v[i] - min_expected_value) / (max_expected_value - min_expected_value)
spike_index[i] = floor(((1 - u[i]) * (T - 1)) + 0.5)
```

Rules:

- larger values never spike later than smaller values above the minimum;
- the raw maximum (`u = 1`) spikes at index `0`;
- the raw minimum (`u = 0`) produces no spike by default;
- every channel above the minimum emits exactly one spike;
- `zero_policy="last"` makes the raw minimum spike at `T-1`, but the default is `zero_policy="none"`;
- non-finite inputs and values outside the inclusive range raise `EncodingError`;
- invalid configuration bounds raise `ConfigurationError`;
- no clipping or observed-data auto-ranging occurs.

The rounding method must be implemented explicitly and tested. Use round-half-up rather than depending on Python's banker's rounding.

Raw `[2,3]` with range `[0,5]` and `T=6` normalizes to `[0.4,0.6]`, producing zero-based
indices `[3,2]`, or one-based steps `[4,3]`. Default bounds preserve normalized-input behavior.

### 10.11 Reciprocal latency encoding

This encoder exists to reproduce the original handwritten example and to illustrate that encoding formulas are design choices.

For strictly positive values:

```text
one_based_time[i] = ceil(scale / v[i])
spike_index[i] = one_based_time[i] - 1
```

Rules:

- `scale` must be positive;
- non-positive values produce no spike by default or raise under strict mode;
- indices below zero are invalid;
- values producing indices beyond `T-1` follow an explicit policy: `error`, `clip`, or `no_spike`;
- default out-of-range policy is `error`.

### 10.12 Spike-count decoding

```text
count[j] = sum_t S[t, j]
```

The decoder returns all counts. An optional winner is the index with the largest count.

Tie policy:

- default: lowest output index;
- ties must also be returned explicitly in metadata.

### 10.13 First-spike decoding

For each output neuron, return the earliest timestep where a spike occurred.

- no-spike result: `None` in serialized output;
- winner: neuron with the smallest first-spike index;
- tie policy: lowest output index, with tied indices reported.

### 10.14 Parameters, hyperparameters, and state

The library must clearly distinguish:

- **weights:** fixed model parameters in the MVP;
- **threshold and beta:** fixed neuron hyperparameters in the MVP;
- **membrane potential:** dynamic state, not a parameter;
- **spike trains:** inputs or outputs, not parameters.

The parameter-summary utility must report these categories separately rather than combining all stored values into one ambiguous count.

______________________________________________________________________

## 11. Reference Handwritten Example

The repository must contain a corrected executable version of the original notes.

### 11.1 Raw input

```text
v = [2, 3]
T = 6
```

### 11.2 Reciprocal latency encoding

```text
scale = 6
```

Expected input spike train, time-major:

```text
X = [
  [0, 0],
  [0, 1],
  [1, 0],
  [0, 0],
  [0, 0],
  [0, 0],
]
```

Equivalent channel-major display:

```text
input_1 = [0, 0, 1, 0, 0, 0]
input_2 = [0, 1, 0, 0, 0, 0]
```

### 11.3 Network configuration

To use the standard `(outputs, inputs)` convention:

```text
W = [
  [ 0.5, 1.5],
  [-1.0, 2.0],
]

theta = [0.1, 0.5]
beta = [0.5, 0.5]
reset = "hard"
U_initial = [0.0, 0.0]
```

### 11.4 Expected output spikes

Time-major:

```text
S = [
  [0, 0],
  [1, 1],
  [1, 0],
  [0, 0],
  [0, 0],
  [0, 0],
]
```

Channel-major:

```text
node_A = [0, 1, 1, 0, 0, 0]
node_B = [0, 1, 0, 0, 0, 0]
```

Spike counts:

```text
[2, 1]
```

### 11.5 Required trace verification

A golden integration test must assert, at every timestep:

- input spikes;
- synaptic current;
- pre-reset membrane potential;
- output spike;
- post-reset membrane potential.

The documentation must explain that applying leak before integration differs in trace timing from the original handwritten leak-after-step description, although the selected example produces the same output spikes.

______________________________________________________________________

## 12. Functional Requirements

### FR-001 — Project installation

The project must install in editable mode from a fresh virtual environment using the documented command.

**Acceptance criteria:**

- `python -m pip install -e ".[dev,viz]"` succeeds;
- `python -c "import spikelab_snn"` exits successfully;
- the CLI entry point is available.

### FR-002 — Core type and shape validation

The library must validate dimensions, lengths, dtypes, finite values, thresholds, leak values, and timesteps before simulation.

**Acceptance criteria:**

- shape mismatches raise a project-specific exception;
- error messages identify the incompatible dimensions;
- NaN and infinity are rejected;
- `T <= 0` is rejected.

### FR-010 — Rate encoder

Implement a vectorized, reproducible rate encoder.

**Acceptance criteria:**

- accepts normalized values or explicit maximum expected value;
- uses independent random draws per timestep and channel;
- same seed and input produce identical output;
- different seeds normally produce different output;
- strict and clipping behavior are both tested;
- output shape is `(T, N_in)` and values are binary.

### FR-011 — Linear latency encoder

Implement deterministic, single-spike latency encoding with explicit raw input ranges.

**Acceptance criteria:**

- accepts inclusive raw bounds through `min_expected_value` and `max_expected_value`, defaulting to `0.0` and `1.0`;
- rejects boolean, non-finite, unordered, equal, or non-representable-width bounds;
- rejects non-finite inputs and inputs outside the configured range without clipping or observed-data auto-ranging;
- normalizes by `(value - min_expected_value) / (max_expected_value - min_expected_value)`;
- inputs above the minimum create exactly one spike per channel;
- larger inputs never spike later than smaller inputs above the minimum;
- normalized zero (the raw minimum) follows the configured policy, defaulting to no spike;
- raw `[2,3]` with range `[0,5]` and `T=6` produces indices `[3,2]` (one-based steps `[4,3]`);
- Python, TOML, CLI overrides, and serialized configuration preserve the same bounds;
- round-half-up behavior has boundary tests;
- output is deterministic.

### FR-012 — Reciprocal latency encoder

Implement the explicit reciprocal formula used by the reference example.

**Acceptance criteria:**

- `[2,3]`, scale `6`, and `T=6` produce spike indices `[2,1]`;
- non-positive inputs follow the selected policy;
- out-of-range indices follow the selected policy;
- no silent clipping occurs.

### FR-020 — LIF neuron layer

Implement a vectorized layer of independent LIF neurons.

**Acceptance criteria:**

- follows the normative update equation exactly;
- accepts scalar or per-neuron beta and threshold values;
- stores normalized vectors internally;
- supports hard and soft reset;
- exposes pre-reset and post-reset traces;
- prevents more than one spike per neuron per timestep.

### FR-021 — Dense synaptic projection

Compute weighted synaptic current from input spikes.

**Acceptance criteria:**

- uses `W @ X[t]` under the documented orientation;
- supports positive, zero, and negative weights;
- rejects incompatible dimensions;
- contains no implicit bias.

### FR-022 — Simulation engine

Run a complete feedforward simulation across all timesteps.

**Acceptance criteria:**

- accepts an encoded spike train and network configuration;
- resets state at the beginning of each run unless an initial state is supplied;
- returns an immutable or effectively immutable result object;
- records input, current, pre-reset membrane, spikes, and post-reset membrane;
- does not mutate caller-provided arrays.

### FR-030 — Spike-count decoder

Return spike counts, winner, and ties.

**Acceptance criteria:**

- exact counts are returned;
- zero-spike outputs are supported;
- deterministic tie handling is documented and tested.

### FR-031 — First-spike decoder

Return first-spike times, winner, and ties.

**Acceptance criteria:**

- earliest spike is detected correctly;
- no-spike neurons serialize as `null`/`None`;
- ties are reported.

### FR-040 — Parameter summary

Report weights, static hyperparameters, and dynamic state separately.

**Acceptance criteria:**

- weight count equals `N_out * N_in`;
- thresholds and beta are labeled hyperparameters;
- membrane values are labeled runtime state;
- no total is presented as “trainable parameters” because training is not implemented.

### FR-050 — TOML configuration loader

Load and validate simulation configurations.

**Acceptance criteria:**

- uses `tomllib` on supported Python versions;
- rejects unknown required enum values;
- provides file and field context in errors;
- does not execute code or dynamically import classes from config values.

### FR-051 — Result serialization

Save human-readable metadata and numerical traces.

**Acceptance criteria:**

- summary JSON contains configuration, seed, shapes, spike counts, first-spike times, and package version;
- arrays are saved losslessly to NPZ;
- each artifact-producing CLI run atomically allocates a unique `<epoch-nanoseconds>-<run-name>` directory and never replaces a prior run;
- direct serialization does not overwrite existing files unless `force=True`;
- output paths are printed by the CLI.

### FR-060 — Command-line interface

Provide a stable CLI named `spikelab-snn`.

Required commands:

```text
spikelab-snn demo handwritten
spikelab-snn encode rate
spikelab-snn encode latency
spikelab-snn simulate --config <file>
spikelab-snn inspect --result <file>
```

**Acceptance criteria:**

- every command supports `--help`;
- invalid input exits nonzero with a useful message;
- commands are covered by integration tests;
- the handwritten demo requires no external data or network connection.

### FR-061 — Handwritten demonstration

Provide one command that runs the reference example.

**Acceptance criteria:**

- outputs the expected input timelines;
- outputs node spike trains `[0,1,1,0,0,0]` and `[0,1,0,0,0,0]`;
- outputs counts `[2,1]`;
- optionally saves trace CSV/JSON/NPZ and plots;
- command output states the selected update and reset conventions.

### FR-062 — Consistent compact CLI tables

Present every successful human-readable leaf command as compact ASCII tables while preserving
undecorated JSON or JSON Lines under `--json`.

**Acceptance criteria:**

- encode, demo, configured simulation, sequential simulation, and inspect use the same ASCII
  border and cell style;
- timeline output uses descriptive headers and one `S<sample>-T<timeline>` row per input or
  output channel;
- timeline rows show the input value, input spikes, output spikes, spike count, and first-spike
  time where those values apply;
- sequential human output streams every sample and timeline through one table with one header;
- sequential artifact names appear once per sample, with the artifact root reported once;
- no third-party runtime dependency is added.

### FR-063 — Runtime simulation encoder selection

Allow the handwritten demo and configured simulations to select any supported encoder at
invocation time without editing the underlying TOML configuration.

**Acceptance criteria:**

- `demo handwritten` and `simulate` accept `--encode` with rate, linear-latency, and
  reciprocal-latency choices;
- `temporal` is a documented CLI alias for reciprocal latency;
- mode-specific seed, normalization, clipping, scale, and latency-policy arguments are explicit
  and validated;
- linear latency exposes `--min-expected-value`, `--max-expected-value`, and `--zero-policy`;
  omitted bounds retain an existing linear configuration or handwritten preset, and partial
  overrides change only supplied bounds; switching from another configured encoder starts
  with `[0.0, 1.0]` defaults;
- one effective encoder configuration drives encoding, reports, sequential random streams,
  artifact metadata, and inspection;
- switching modes never introduces automatic data-dependent normalization or silent clipping;
- standalone encode-only commands remain available.

### FR-064 — Automatic rate seeds and encoder-specific examples

Make stochastic simulation overrides convenient without hiding the value required to reproduce
them, and provide directly runnable handwritten configurations for every encoder domain.

**Acceptance criteria:**

- a rate override generates a 128-bit seed from operating-system entropy when neither `--seed`
  nor an existing rate configuration supplies one;
- the effective configuration, human and JSON output, sequential manifest, and result summary
  report the generated seed;
- rerunning with the reported seed reproduces the same rate-encoded input and network output;
- separate `handwritten-rate.toml`, `handwritten-linear-latency.toml`, and
  `handwritten-reciprocal-latency.toml` files execute complete simulations, with the rate
  configuration demonstrating raw values through an explicit expected maximum and the linear
  configuration using raw `[2,3]`, range `[0,5]`, and `zero_policy="last"` without changing its traces;
- the former ambiguous `handwritten.toml` path is removed and all callers are migrated;
- simulation input overrides and observed-data auto-ranging are not added.

### FR-065 — Atomic sequential input validation

Validate every sequential input vector against structural and encoder-domain rules before
simulating, reporting, or persisting any sample.

**Acceptance criteria:**

- JSON arrays, JSON Lines files, and standard-input JSON Lines are consumed and validated in
  their entirety before the first sample is simulated;
- a malformed, shape-invalid, non-finite, or encoder-invalid later vector emits no sample output
  and creates no dataset artifact directory;
- valid datasets preserve source order and one continuous encoder random stream;
- failures retain the established configuration or encoding exit code and diagnostic.

### FR-066 — Effective rate settings visibility

Expose the effective rate normalization maximum alongside the other human-readable simulation
settings.

**Acceptance criteria:**

- rate simulation JSON reports include `max_expected_value`;
- human rate simulation settings tables include `Max expected value`;
- configured and command-line-overridden maxima report the effective numeric value;
- non-rate settings tables do not show an inapplicable rate field.

### FR-070 — Raster visualization

Plot input and output spike trains.

**Acceptance criteria:**

- time is on the horizontal axis;
- neuron/channel is on the vertical axis;
- empty spike trains render without failure;
- plotting does not mutate simulation data;
- headless rendering works in CI.

### FR-071 — Membrane visualization

Plot pre-reset and/or post-reset membrane traces with threshold lines.

**Acceptance criteria:**

- supports multiple neurons;
- clearly distinguishes trace types in labels;
- saves PNG output;
- does not claim biological voltage units.

### FR-080 — Examples

Provide executable examples rather than notebook-only logic.

Required examples:

1. handwritten reciprocal-latency simulation;
1. seeded rate encoding of `[0.4, 0.6]`;
1. hard-reset versus soft-reset comparison;
1. negative inhibitory weight example.

**Acceptance criteria:**

- every example is executable from the repository root;
- core logic lives in the package, not duplicated in examples;
- examples are tested or exercised by CI.

### FR-090 — Optional reference validation

Provide development-only tests comparing selected behavior with an established implementation where conventions can be aligned exactly.

**Acceptance criteria:**

- reference dependency is optional and excluded from core installation;
- test names state which conventions are being compared;
- mismatched conventions are documented rather than hidden;
- the production package never imports the reference library.

______________________________________________________________________

## 13. Non-Functional Requirements

### NFR-001 — Correctness

- Mathematical behavior must match Section 10.
- Floating-point comparisons in tests use explicit tolerances.
- The reference example must be verified at each timestep.

### NFR-002 — Determinism

- Stochastic functions require an injected generator or explicit seed path.
- Tests must never depend on global RNG state.
- Same version, configuration, and seed should reproduce the same output on the same NumPy/Python environment.
- Documentation must acknowledge that bit-for-bit reproducibility is not guaranteed across every future dependency version or platform.

### NFR-003 — Maintainability

- All public functions and classes have type annotations and docstrings.
- Functions should remain small and single-purpose.
- Mathematical operations should be implemented in named functions rather than hidden in CLI code.
- Public behavior changes require tests and documentation updates.

### NFR-004 — Portability

- Support Windows and Linux.
- Core features require no GPU, network, database, or system service.
- File paths use `pathlib`.

### NFR-005 — Performance

- Core timestep operations must be vectorized across neurons.
- No Python loop may iterate over individual neurons in the main simulation path.
- A loop over timesteps is acceptable and preferred for readability.
- Provide a non-gating benchmark script for a representative simulation such as 100 inputs, 100 outputs, and 1,000 timesteps.
- Record benchmark environment and results; do not enforce a flaky wall-clock threshold in CI.

### NFR-006 — Usability

- A new reviewer can run the handwritten example within ten minutes of cloning.
- Error messages identify the field or array that failed validation.
- README examples must be copy-paste executable.

### NFR-007 — Test quality

- Minimum line coverage: 90% for `src/spikelab_snn`.
- Mathematical branches, reset modes, encoder policies, errors, and tie handling require direct tests.
- Tests must be isolated and order-independent.
- Slow or optional-reference tests use pytest markers.

### NFR-008 — Documentation quality

- Equations use consistent notation.
- Every public API has one minimal example.
- Limitations and differences from biological neurons are explicit.
- No energy-efficiency claim is made from spike count alone.

### NFR-009 — Security and dependency hygiene

- Do not deserialize pickle files.
- Do not execute code from configuration.
- Do not permit arbitrary class import paths in TOML.
- Keep runtime dependencies minimal.
- Any new runtime dependency requires an architecture decision record.
- CI should include dependency vulnerability scanning if it can be configured without destabilizing the schedule.

### NFR-010 — Agent compatibility

- Repository instructions must fit in a concise root `AGENTS.md`.
- Detailed requirements remain in this PRD and focused documents.
- Agents must be able to discover all verification commands without asking the maintainer.

______________________________________________________________________

## 14. Public API Requirements

The exact internal implementation may vary, but the MVP should expose an API equivalent to the following.

```python
from spikelab_snn.encoding import (
    LinearLatencyEncoder,
    RateEncoder,
    ReciprocalLatencyEncoder,
)
from spikelab_snn.network import DenseLIFNetwork
from spikelab_snn.decoding import FirstSpikeDecoder, SpikeCountDecoder
from spikelab_snn.simulation import simulate
```

### 14.1 Encoder interface

```python
class Encoder(Protocol):
    def encode(self, values: NDArrayFloat, timesteps: int) -> SpikeArray:
        ...
```

Stochastic encoders must accept a `numpy.random.Generator` during construction or invocation.

### 14.2 Network configuration

```python
@dataclass(frozen=True)
class DenseLIFNetwork:
    weights: NDArrayFloat
    threshold: NDArrayFloat
    beta: NDArrayFloat
    reset_mode: ResetMode
    initial_membrane: NDArrayFloat
```

Construction must validate and defensively copy mutable input arrays.

### 14.3 Simulation result

```python
@dataclass(frozen=True)
class SimulationResult:
    input_spikes: SpikeArray
    synaptic_current: NDArrayFloat
    membrane_pre_reset: NDArrayFloat
    output_spikes: SpikeArray
    membrane_post_reset: NDArrayFloat
    metadata: Mapping[str, object]
```

Immutability may be implemented with frozen dataclasses and read-only NumPy arrays or an equivalent documented approach.

### 14.4 Exceptions

Required project-specific exceptions:

```text
SpikeLabSNNError
ConfigurationError
ShapeError
EncodingError
SimulationError
SerializationError
```

Exceptions should preserve original causes when wrapping lower-level errors.

______________________________________________________________________

## 15. CLI and Configuration Specification

### 15.1 Example configuration

```toml
[simulation]
timesteps = 6

[input]
values = [2.0, 3.0]

[encoder]
type = "reciprocal_latency"
scale = 6.0
out_of_range = "error"
non_positive = "no_spike"

[network]
weights = [
  [0.5, 1.5],
  [-1.0, 2.0],
]
threshold = [0.1, 0.5]
beta = [0.5, 0.5]
reset_mode = "hard"
initial_membrane = [0.0, 0.0]

[output]
directory = "artifacts/handwritten"
save_json = true
save_npz = true
save_plots = true
```

### 15.2 CLI output contract

Human-readable output should include:

- encoder type;
- raw input values;
- input and output shapes;
- network dimensions;
- beta, threshold, and reset mode;
- spike-count vector;
- first-spike vector;
- paths to saved artifacts;
- package version and seed when applicable.

`--json` should emit machine-readable output without decorative text.

### 15.3 Exit codes

- `0`: success;
- `2`: usage or configuration error;
- `3`: simulation/validation failure;
- `4`: serialization/output failure;
- unexpected internal failures may use `1` but should not be swallowed.

______________________________________________________________________

## 16. Visualization and Output Artifacts

A successful simulation may create:

```text
artifacts/<epoch-nanoseconds>-<run-name>/
├── summary.json
├── traces.npz
├── input_spikes.csv
├── output_spikes.csv
├── membrane_pre_reset.csv
├── membrane_post_reset.csv
├── raster_input.png
├── raster_output.png
└── membrane.png
```

### Output rules

- CSV files are optional convenience exports; NPZ is authoritative for arrays.
- JSON must not contain large duplicated arrays by default.
- Metadata must include configuration fields required to reproduce the run.
- Timestamps may be included, but they must not affect deterministic numerical outputs.
- CLI run directories are atomically allocated siblings of the configured output path; its final path component supplies `<run-name>`.
- Config files should be copied into the artifact directory when permitted.

______________________________________________________________________

## 17. Repository Structure

```text
spikelab-snn/
├── AGENTS.md
├── CHANGELOG.md
├── CONTRIBUTING.md
├── LICENSE
├── README.md
├── SECURITY.md
├── pyproject.toml
├── .gitignore
├── .github/
│   ├── workflows/
│   │   └── ci.yml
│   ├── pull_request_template.md
│   └── ISSUE_TEMPLATE/
├── docs/
│   ├── project-management/
│   │   └── PRD.md
│   ├── architecture.md
│   ├── math-spec.md
│   ├── verification.md
│   ├── limitations.md
│   ├── glossary.md
│   ├── adr/
│   │   └── 0001-core-design.md
│   └── plans/
├── examples/
│   ├── handwritten-rate.toml
│   ├── handwritten-linear-latency.toml
│   ├── handwritten-reciprocal-latency.toml
│   ├── rate_encoding.py
│   ├── reset_comparison.py
│   └── inhibitory_weight.py
├── benchmarks/
│   └── benchmark_dense_lif.py
├── src/
│   └── spikelab_snn/
│       ├── __init__.py
│       ├── cli.py
│       ├── config.py
│       ├── types.py
│       ├── exceptions.py
│       ├── encoding/
│       │   ├── __init__.py
│       │   ├── rate.py
│       │   └── latency.py
│       ├── neurons/
│       │   ├── __init__.py
│       │   └── lif.py
│       ├── network.py
│       ├── simulation.py
│       ├── decoding.py
│       ├── serialization.py
│       └── visualization.py
└── tests/
    ├── conftest.py
    ├── unit/
    ├── integration/
    ├── golden/
    └── reference/
```

The structure may be simplified during scaffolding, but responsibilities must remain separated.

______________________________________________________________________

## 18. Engineering Standards

### 18.1 Tooling

Recommended tools:

- Ruff for Python linting and formatting;
- mdformat with GitHub Flavored Markdown support for Markdown formatting;
- mypy for static type checking;
- pytest and pytest-cov for tests and coverage;
- build for distribution verification;
- GitHub Actions for CI.

### 18.2 Required commands

The final repository must document and support commands equivalent to:

```bash
python -m pip install -e ".[dev,viz]"
ruff format --check .
mdformat --check .
ruff check .
mypy src/spikelab_snn
pytest -m "not reference" --cov=spikelab_snn --cov-fail-under=90
python -m build
spikelab-snn demo handwritten
```

A single convenience command such as `make ci`, `just ci`, or `python scripts/ci.py` may be added, but it must call transparent underlying tools.

### 18.3 Code conventions

- Use the `src/` package layout.
- Use `pathlib.Path` for paths.
- Use frozen dataclasses for value objects where practical.
- Do not expose mutable global state.
- Do not mutate caller arrays.
- Use explicit validation at public boundaries.
- Prefer vectorized NumPy operations across neurons.
- Avoid premature abstraction and generic plugin systems.
- Avoid optional behavior not specified in this PRD.
- Public docstrings use a consistent style.
- Comments explain mathematical intent, not obvious syntax.

### 18.4 Dependency rules

- Core runtime dependency target: NumPy only.
- Matplotlib is an optional `viz` extra.
- Development dependencies are isolated in a `dev` extra.
- snnTorch or another reference framework may appear only in a `reference` extra.
- No dependency may be added merely to avoid writing a small amount of straightforward project code.

______________________________________________________________________

## 19. Testing Strategy

### 19.1 Unit tests

Required unit-test groups:

- input validation;
- scalar-to-vector broadcasting;
- rate encoder determinism;
- independent random-draw dimensions;
- probability clipping and strict errors;
- linear latency boundaries;
- reciprocal latency boundaries;
- dense-current orientation;
- LIF integration;
- hard reset;
- soft reset;
- inhibitory weights;
- spike-count ties;
- first-spike ties and no-spike behavior;
- serialization round trips;
- read-only result behavior.

### 19.2 Golden mathematical tests

The handwritten example is a mandatory golden test.

The test must contain explicit expected arrays rather than deriving expected values with the production implementation.

### 19.3 Property and invariant tests

At minimum, parameterized tests must verify:

- spikes are binary;
- latency encoding emits at most one spike per channel;
- hard-reset state is zero immediately after a spike;
- soft-reset state equals pre-reset state minus threshold after a spike;
- beta zero removes dependence on earlier state;
- zero weights produce zero synaptic current;
- simulation does not mutate inputs;
- output shapes are stable.

A property-testing dependency is optional and not required for MVP.

### 19.4 Integration tests

- load each example TOML;
- execute each CLI command;
- save and reload simulation output;
- render plots using a headless backend;
- verify nonzero exit codes for invalid configurations.

### 19.5 Optional reference tests

Reference tests must be marked:

```text
@pytest.mark.reference
```

They must be excluded from the default test command and run in a separate CI job if implemented.

### 19.6 CI matrix

Minimum recommended matrix:

- Ubuntu with Python 3.11 and 3.12;
- Windows with one supported Python version.

The maintainer may expand the matrix after MVP but must not spend the first four weekends debugging unsupported combinations.

______________________________________________________________________

## 20. Documentation Requirements

### README.md

Must include:

- one-sentence purpose;
- project status;
- installation;
- 60-second quick start;
- handwritten example output;
- architectural diagram;
- feature list;
- explicit non-goals;
- test/CI badges;
- limitations;
- license;
- citation/acknowledgment of conceptual reference materials.

### docs/math-spec.md

Must mirror Section 10 and become the canonical mathematical reference after implementation begins.

### docs/architecture.md

Must document:

- component boundaries;
- data flow;
- array orientations;
- module responsibilities;
- serialization format;
- extension points;
- dependency direction.

### docs/verification.md

Must explain:

- how the golden example was calculated;
- how tests map to equations;
- what optional reference comparisons do and do not prove;
- reproducibility limitations.

### docs/limitations.md

Must state:

- simplified discrete neuron model;
- no training;
- no biological unit system;
- no hardware energy measurement;
- no claim of general-purpose SNN framework completeness;
- fixed timestep and single-spike-per-step assumptions.

### AGENTS.md

Must remain concise and include:

- repository map;
- required setup and verification commands;
- authoritative documents;
- core mathematical invariants;
- “do not” rules;
- dependency policy;
- definition of done;
- requirement to update tests/docs alongside behavior.

Detailed task instructions belong in `docs/plans/`, not in an oversized `AGENTS.md`.

______________________________________________________________________

## 21. Agentic Engineering Workflow

### 21.1 Authoritative source order

When instructions conflict, agents must use this precedence:

1. explicit current task requirements;
1. `docs/math-spec.md` for numerical behavior;
1. this PRD for product scope and acceptance criteria;
1. `docs/architecture.md` for code organization;
1. root `AGENTS.md` for workflow and conventions;
1. existing implementation where it does not conflict with the above.

An agent must stop and report a conflict rather than silently choosing a new mathematical convention.

### 21.2 Definition of Ready

A task is ready when:

- its task ID exists in the implementation plan;
- dependencies are complete;
- acceptance criteria are explicit;
- affected modules are identifiable;
- required test type is specified;
- no unresolved mathematical decision blocks it.

### 21.3 Per-task execution loop

For each task, the agent must:

1. read `AGENTS.md`, the PRD section, and relevant math/architecture sections;
1. inspect existing code and tests;
1. write or update a short plan in `docs/plans/<task-id>.md` for work larger than one file;
1. implement the smallest complete change;
1. add or update tests;
1. update documentation when public behavior changes;
1. run focused tests;
1. run the full required quality gate;
1. inspect the diff for accidental scope expansion;
1. report changed files, commands run, results, assumptions, and remaining risks.

### 21.4 Prohibited agent behavior

Agents must not:

- change equations, indexing, comparison operators, or update order without an ADR and maintainer approval;
- add training features during MVP tasks;
- add a framework dependency to replace core implementation;
- silently clip invalid inputs;
- introduce global RNG state;
- weaken tests to make a failing implementation pass;
- commit generated artifacts or large binary files without approval;
- implement unrelated refactors in the same task;
- claim biological fidelity or energy savings not measured by the project.

### 21.5 Pull-request expectations

Each pull request should:

- address one task or tightly coupled group;
- reference requirement IDs;
- state observable behavior changes;
- list tests and commands run;
- include screenshots only for visualization changes;
- identify any deviation from the PRD;
- leave CI green.

______________________________________________________________________

## 22. Implementation Plan

Estimated total effort: approximately 48–64 focused hours across four weekends. Estimates are planning aids, not promises.

### Weekend 1 — Specification, scaffold, and encoding

#### SPL-001 — Repository scaffold

**Deliverables:**

- `pyproject.toml`;
- `src/` layout;
- test layout;
- Ruff, mypy, pytest configuration;
- base CI;
- license, README skeleton, PRD, and AGENTS skeleton.

**Dependencies:** none\
**Acceptance:** FR-001 and initial engineering commands pass.

#### SPL-002 — Math and architecture specifications

**Deliverables:**

- `docs/math-spec.md`;
- `docs/architecture.md`;
- ADR-0001 documenting core decisions;
- array shape and dtype conventions.

**Dependencies:** SPL-001\
**Acceptance:** no mathematical behavior remains implicit.

#### SPL-010 — Core types, validation, and exceptions

**Deliverables:**

- array aliases/protocols;
- project exceptions;
- finite/shape/timestep validation;
- immutable configuration objects.

**Dependencies:** SPL-002\
**Acceptance:** FR-002.

#### SPL-011 — Rate encoder

**Deliverables:**

- rate encoder;
- seed/generator support;
- strict/clip modes;
- unit tests and example.

**Dependencies:** SPL-010\
**Acceptance:** FR-010.

#### SPL-012 — Latency encoders

**Deliverables:**

- linear latency encoder;
- reciprocal latency encoder;
- policy enums;
- boundary tests.

**Dependencies:** SPL-010\
**Acceptance:** FR-011 and FR-012.

**Weekend 1 exit gate:**

- clean install;
- lint/type/test commands run;
- all encoder tests pass;
- no simulation engine yet.

### Weekend 2 — LIF mechanics and golden example

#### SPL-020 — Dense synaptic projection

**Deliverables:**

- validated weight orientation;
- vectorized current calculation;
- positive/negative/zero weight tests.

**Dependencies:** SPL-010\
**Acceptance:** FR-021.

#### SPL-021 — LIF layer

**Deliverables:**

- pre-reset update;
- threshold comparison;
- hard reset;
- soft reset;
- initial state handling;
- isolated timestep tests.

**Dependencies:** SPL-020\
**Acceptance:** FR-020.

#### SPL-022 — Simulation engine and result object

**Deliverables:**

- timestep loop;
- trace recording;
- immutable result;
- no-input-mutation tests.

**Dependencies:** SPL-021\
**Acceptance:** FR-022.

#### SPL-023 — Golden handwritten example

**Deliverables:**

- example config;
- expected arrays;
- timestep-level golden test;
- explanation of corrected weight orientation and update order.

**Dependencies:** SPL-012, SPL-022\
**Acceptance:** Section 11 and FR-061 numerical requirements.

**Weekend 2 exit gate:**

- golden example passes;
- hard and soft reset tests pass;
- core numerical coverage is complete.

### Weekend 3 — Decoding, CLI, outputs, and visualization

#### SPL-030 — Decoders and parameter summary

**Deliverables:**

- spike-count decoder;
- first-spike decoder;
- tie metadata;
- parameter/hyperparameter/state summary.

**Dependencies:** SPL-022\
**Acceptance:** FR-030, FR-031, FR-040.

#### SPL-031 — TOML configuration

**Deliverables:**

- config schema and loader;
- enums and validation;
- useful config errors.

**Dependencies:** SPL-012, SPL-022\
**Acceptance:** FR-050.

#### SPL-032 — Serialization

**Deliverables:**

- summary JSON;
- trace NPZ;
- optional CSV;
- overwrite policy;
- round-trip tests.

**Dependencies:** SPL-022, SPL-030\
**Acceptance:** FR-051.

#### SPL-033 — CLI

**Deliverables:**

- required subcommands;
- human and JSON output;
- exit-code behavior;
- integration tests.

**Dependencies:** SPL-031, SPL-032\
**Acceptance:** FR-060 and FR-061.

#### SPL-034 — Visualization

**Deliverables:**

- raster plot;
- membrane plot;
- threshold display;
- headless tests.

**Dependencies:** SPL-022\
**Acceptance:** FR-070 and FR-071.

**Weekend 3 exit gate:**

- full handwritten demo works from CLI;
- artifacts save correctly;
- plots render;
- integration tests pass.

### Weekend 4 — Portfolio polish and release readiness

#### SPL-040 — Examples and benchmark

**Deliverables:**

- four required examples;
- benchmark script;
- recorded non-gating results.

**Dependencies:** SPL-033, SPL-034\
**Acceptance:** FR-080 and NFR-005.

#### SPL-041 — Documentation completion

**Deliverables:**

- full README;
- glossary;
- limitations;
- verification document;
- architecture diagram;
- public API examples.

**Dependencies:** all core features\
**Acceptance:** Section 20.

#### SPL-042 — Agent and contributor workflow

**Deliverables:**

- final AGENTS.md;
- CONTRIBUTING.md;
- PR template;
- issue templates;
- definition-of-done checklist.

**Dependencies:** SPL-041\
**Acceptance:** Section 21.

#### SPL-043 — Quality and release gate

**Deliverables:**

- coverage at or above 90%;
- Windows/Linux CI;
- package build verification;
- changelog;
- tagged `v0.1.0` candidate;
- final repository-name/package-name collision check.

**Dependencies:** all tasks\
**Acceptance:** Section 24 release criteria.

#### SPL-044 — Optional reference comparison

**Deliverables:**

- selected convention-aligned comparison tests;
- optional dependency group;
- documentation of differences.

**Dependencies:** SPL-043\
**Priority:** stretch; may be deferred without blocking MVP.\
**Acceptance:** FR-090.

#### SPL-045 — Compact CLI table output

**Deliverables:**

- shared dependency-free ASCII table presentation;
- consistent human output for every successful leaf command;
- preserved machine-readable JSON and JSON Lines output;
- CLI integration tests and command-line documentation.

**Dependencies:** SPL-033, SPL-043\
**Acceptance:** FR-062.

#### SPL-046 — Runtime encoder selection

**Deliverables:**

- shared validated encoder override arguments;
- handwritten reciprocal-latency and seeded-rate simulation presets;
- configured single and sequential simulation overrides;
- effective-configuration artifact metadata;
- CLI integration tests and command-line documentation.

**Dependencies:** SPL-011, SPL-012, SPL-033, SPL-045\
**Acceptance:** FR-063.

#### SPL-047 — Automatic rate seeds and handwritten configurations

**Deliverables:**

- operating-system-generated and fully reported rate override seeds;
- three encoder-specific handwritten TOML configurations;
- explicit linear-latency expected ranges across the encoder, configuration, serialization,
  and CLI, extending `SPL-012` / `FR-011` while retaining default normalized behavior;
- migrated examples, tests, CI, and documentation.

**Dependencies:** SPL-012, SPL-046\
**Acceptance:** FR-011, FR-064.

#### SPL-048 — Atomic sequential input validation

**Deliverables:**

- whole-source validation and encoding before sequential simulation side effects;
- regression coverage for late rate-domain and malformed-record failures;
- updated sequential CLI documentation.

**Dependencies:** SPL-046, SPL-047\
**Acceptance:** FR-065.

#### SPL-049 — Effective rate settings visibility

**Deliverables:**

- effective maximum in rate simulation reports and human settings tables;
- CLI regression coverage and command-line documentation.

**Dependencies:** SPL-046, SPL-047\
**Acceptance:** FR-066.

______________________________________________________________________

## 23. Requirements Traceability Matrix

| Requirement | Primary task    | Required verification           |
| ----------- | --------------- | ------------------------------- |
| FR-001      | SPL-001         | Fresh-environment install test  |
| FR-002      | SPL-010         | Validation unit tests           |
| FR-010      | SPL-011         | Seeded encoder tests            |
| FR-011      | SPL-012         | Boundary and monotonicity tests |
| FR-012      | SPL-012         | `[2,3]` reference test          |
| FR-020      | SPL-021         | Timestep/reset tests            |
| FR-021      | SPL-020         | Matrix orientation tests        |
| FR-022      | SPL-022         | Simulation integration tests    |
| FR-030      | SPL-030         | Count/tie tests                 |
| FR-031      | SPL-030         | Latency/no-spike tests          |
| FR-040      | SPL-030         | Category-count tests            |
| FR-050      | SPL-031         | Valid/invalid TOML tests        |
| FR-051      | SPL-032         | Serialization round trip        |
| FR-060      | SPL-033         | CLI integration tests           |
| FR-061      | SPL-023/SPL-033 | Golden CLI test                 |
| FR-062      | SPL-045         | CLI table integration tests     |
| FR-063      | SPL-046         | Encoder override CLI tests      |
| FR-064      | SPL-047         | Seed replay and example tests   |
| FR-065      | SPL-048         | Atomic rejection CLI tests      |
| FR-066      | SPL-049         | Rate settings CLI tests         |
| FR-070      | SPL-034         | Headless raster render test     |
| FR-071      | SPL-034         | Headless membrane render test   |
| FR-080      | SPL-040         | CI executes examples            |
| FR-090      | SPL-044         | Marked reference tests          |

______________________________________________________________________

## 24. MVP Release Criteria

`v0.1.0` is releasable only when all mandatory conditions are true:

- core installation succeeds from a clean environment;
- all mandatory functional requirements pass;
- all non-reference tests pass on required CI platforms;
- line coverage is at least 90%;
- Ruff formatting and linting pass;
- mypy passes for the production package;
- package build succeeds;
- handwritten demo produces exact expected output spikes and counts;
- all required example scripts run;
- README quick start works exactly as written;
- math, architecture, verification, and limitation documents are complete;
- no core runtime dependency beyond NumPy is required;
- no known critical or high-severity dependency vulnerability remains unaddressed;
- no unresolved conflict exists between code and mathematical specification;
- repository and distribution names have been checked for avoidable collision;
- changelog contains the release summary.

Optional reference-framework tests do not block release.

______________________________________________________________________

## 25. Success Metrics

### Portfolio success

- A reviewer can understand the project purpose from the README in under two minutes.
- A reviewer can reproduce the handwritten example in under ten minutes.
- The repository visibly demonstrates mathematical correctness, testing, documentation, CI, and scope discipline.

### Engineering success

- All release criteria pass.
- The golden example is verified at each timestep.
- The project remains within the four-weekend MVP scope.
- No training framework is required for core operation.

### Educational success

A user can use the repository to explain:

- rate versus latency encoding;
- weights versus thresholds;
- leak and membrane memory;
- hard versus soft reset;
- inhibitory weights;
- output spike-count and first-spike decoding;
- parameters versus hyperparameters versus runtime state.

No download count, star count, or benchmark ranking is required for project success.

______________________________________________________________________

## 26. Risks and Mitigations

| Risk                                             | Impact                             | Mitigation                                                                                         |
| ------------------------------------------------ | ---------------------------------- | -------------------------------------------------------------------------------------------------- |
| Ambiguous LIF update ordering                    | Incorrect or irreproducible traces | Normative equation, explicit pre/post-reset traces, golden tests.                                  |
| Weight-orientation confusion                     | Incorrect outputs                  | Standardize `(outputs, inputs)` and test non-symmetric matrices.                                   |
| Random tests become flaky                        | Unreliable CI                      | Local seeded generator and deterministic expected arrays.                                          |
| Scope expands into training                      | Four-weekend deadline missed       | Training is a documented non-goal; defer to later release.                                         |
| Project resembles tutorials                      | Weak portfolio signal              | From-scratch core, corrected handwritten example, trace-level tests, architecture and limitations. |
| Overengineering abstractions                     | Slower delivery                    | One neuron model, one layer type, no plugin system.                                                |
| Misleading energy claims                         | Credibility loss                   | Report spike counts only as activity metrics, not measured energy.                                 |
| Name collision                                   | Confusion or packaging failure     | Publish under distinct repository/distribution name.                                               |
| Optional reference library differs by convention | False failures                     | Align exact conventions and document differences.                                                  |
| Notebook/source drift                            | Incorrect demos                    | Keep source of truth in package and executable scripts; notebooks optional.                        |

______________________________________________________________________

## 27. Future Roadmap

After inserting [encoding expansion](PRD-0.2.0.md) as `v0.2.0`, the maintainer approved the following future scope. The release-specific PRDs own epics, stories, tasks, dependencies, and acceptance criteria. Scope is approved for planning; numerical proposals need their mathematical decision gates before implementation. Release dates remain unspecified.

### `v0.3.0` — Training fundamentals

- A custom surrogate-gradient backward rule with an explicit hard-spike forward calculation.
- The smallest multilayer dense SNN and short sequence that demonstrate gradients between layers and through time.
- Frozen proposed updates, plain gradient-descent updates, and inference with learned weights.
- Independent backward-rule checks.

See [PRD-0.3.0](PRD-0.3.0.md). Keep thresholds and leak fixed in the basic training examples; do not add a general-purpose training framework.

### `v0.4.0` — Additional learning and neuron behavior

- Hebbian learning, pair-based STDP, and reward-modulated STDP.
- Adaptive thresholds and refractory periods as separately explained state rules.
- One-step delayed recurrent connections, including forward behavior and gradients for feedback weights.

See [PRD-0.4.0](PRD-0.4.0.md). Retain all six demonstrations, but do not require every learning rule to combine with every neuron feature.

### `v0.5.0` — Deferred ideas, not a required release

The former data and hardware-oriented scope remains an optional idea list. No implementation or release is currently required:

- event-camera dataset adapter;
- batched PyTorch backend;
- ANN-to-SNN conversion experiment;
- neuromorphic intermediate representation export.

`v0.4.0` is the intended project completion point: a from-scratch simulator that explains inference and learning through small, explicit, verifiable mathematical examples. Reusable equations, parameter/state contracts, and learned-weight inference can inform future nanoSpikeGPT (a spiking version of NanoGPT) and cyberspike (training on real pcap data to detect malicious network activity). This project does not implement those applications or establish their production suitability.

Future work remains separate from `v0.1.0` and `v0.2.0` acceptance. Deferred adapters, backends, conversion, and export must not become hidden prerequisites for completing `v0.4.0`.

______________________________________________________________________

## 28. Final Definition of Done

A task is done only when:

- its acceptance criteria are satisfied;
- production code is typed and documented;
- focused tests exist and pass;
- relevant full-suite checks pass;
- public behavior is reflected in documentation;
- no caller-owned input is mutated unexpectedly;
- no new unapproved dependency or scope appears;
- the diff contains no unrelated change;
- the task plan or tracker is updated;
- the agent or engineer reports verification commands and results.

The project is done when all mandatory tasks and release criteria are complete, not merely when the demonstration appears to work.

______________________________________________________________________

## 29. External Reference Set

Future engineers should consult the current official versions of these sources when implementing or validating behavior:

- Atlassian, “How to create a product requirements document (PRD)”;
- OpenAI, “Best practices” for Codex;
- OpenAI, “Custom instructions with AGENTS.md”;
- OpenAI, “Harness engineering: leveraging Codex in an agent-first world”;
- snnTorch, “Tutorial 1 — Spike Encoding”;
- snnTorch, “Tutorial 2 — The Leaky Integrate-and-Fire Neuron”;
- snnTorch, “Tutorial 3 — A Feedforward Spiking Neural Network”;
- snnTorch, “Tutorial 5 — Training Spiking Neural Networks”;
- PyTorch, “Reproducibility”;
- pytest, “Good Integration Practices”;
- Python Packaging User Guide, “Writing your pyproject.toml.”

Reference behavior must not override this PRD unless the maintainer deliberately changes the mathematical specification through an ADR.
