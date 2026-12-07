# SpikeLab SNN 0.2.0 Product Requirements Document

**Document status:** Complete; maintainer confirmation recorded on 2026-10-12\
**Document revision:** 1.4\
**Target release:** `v0.2.0`\
**Date:** 2026-09-17\
**Product:** SpikeLab SNN\
**Distribution and CLI:** `spikelab-snn`\
**Import package:** `spikelab_snn`\
**Implementation language:** Python 3.11+\
**Owner:** Repository maintainer\
**Baseline:** Existing `0.1.0` program and [original PRD](PRD.md)

This is the version-specific PRD for the encoding expansion agreed during the maintainer's design interview. It records the supplied teaching examples, final decisions, revisions, implementation requirements, acceptance criteria, and release boundaries without requiring access to that conversation.

The maintainer authorized implementation after approving these requirements and confirmed `0.2.0` complete on 2026-10-12. [The release task plan](../plans/SPL02-001.md) records that decision alongside the historical implementation and verification evidence. Completion does not authorize or establish tagging, pushing, or publishing a release.

## 1. Executive Summary

Version `0.2.0` expands SpikeLab SNN from three static-vector encoders to the encoding and input methods in the maintainer's examples:

1. Direct/event-native input, through offline timestamped events or an already-binned spike matrix.
1. Delta / ON-OFF encoding of adjacent sampled values.
1. Existing Bernoulli rate encoding.
1. Continuous-arrival Poisson rate encoding.
1. Existing linear latency / time-to-first-spike (TTFS) encoding.
1. Gaussian population representation followed by one of three explicitly supported spike encoders.
1. Rank-order encoding.
1. Fixed-count burst / inter-spike-interval (ISI) encoding.
1. Periodic phase encoding.

Existing reciprocal latency remains available. It is not replaced by linear TTFS or removed merely because it is absent from the new comparison table.

Every supported encoder hyperparameter must be available through the CLI and TOML. All methods must work through the Python API, standalone encoding, handwritten demonstrations, configured single simulation, and configured sequential simulation. Each method must have a handwritten example configuration; population examples must cover its three supported output choices.

The numerical simulator remains a CPU-based, unbatched, feedforward, fixed-weight, discrete LIF simulator. The expansion changes how input spikes are obtained, not the LIF equations or the meaning of its per-step decay factor.

This release follows the project-wide pillar: **to perform mathematical simulation or inference and training of spiking neural networks at its most simple basic form to demonstrate understanding of the mathematics**. Encoding is the input stage of that teaching sequence. Its explicit worked examples and unchanged LIF core support later learning demonstrations; this does not add training to `0.2.0`.

## 2. Research and Specification Basis

### 2.1 Authority and baseline

The sources for this release are:

- The maintainer's worked examples and subsequent explicit interview decisions, recorded in Sections 9, 10, 11, and Appendix A.
- The [original PRD](PRD.md) for unchanged baseline requirements.
- [Mathematical specification](../math-spec.md) for existing numerical contracts.
- [Architecture](../architecture.md), [public API](../public-api.md), and [definition of done](../definition-of-done.md) for existing organization and engineering controls.
- The implementation and existing examples where they do not conflict with these requirements.

The existing mathematical specification is currently labeled normative for `v0.1.0`. This PRD defines intended `v0.2.0` extensions; it does not silently rewrite that specification. Before changing numerical interfaces, the implementation plan must synchronize the math specification and architecture and record the required ADR. Unchanged equations remain authoritative throughout.

### 2.2 Roadmap conflict resolved

The original roadmap tentatively assigned `v0.2` to training fundamentals. The maintainer assigned **`v0.2.0` to this encoding expansion instead**. The [0.3.0 PRD](PRD-0.3.0.md) now plans minimal multilayer and temporal gradient demonstrations, and the [0.4.0 PRD](PRD-0.4.0.md) plans local learning and neuron extensions. `0.4.0` is the intended project endpoint; the former `0.5.0` data/hardware scope is deferred, not a required release.

Training, surrogate gradients, ANN-to-SNN conversion, and learnable parameters remain excluded from `0.2.0`. These roadmap assignments do not set release dates or authorize future implementation. The original PRD's core requirements and release acceptance history remain unchanged.

### 2.3 Examples versus universal definitions

The supplied formulas define the selected teaching algorithms. Terms such as population, burst, and phase coding encompass other algorithms in research; those alternatives are not automatically in scope.

Existing Bernoulli and latency conventions take precedence over incidental differences in the teaching notation. In particular, Bernoulli retains strict `<`, and linear TTFS retains explicit round-half-up. External references inform explanation but do not replace these decisions.

## 3. Problem Statement

The current program exposes Bernoulli rate, linear latency, and reciprocal latency encoding of static feature vectors. It does not provide the requested sampled-signal encoders, event record ingestion, population channel expansion, or a conversion between physical timestamps and simulation steps.

Adding encoder classes alone would be incomplete. The expansion also crosses input validation, raw-versus-encoded dimensions, configuration, CLI overrides, sequential processing, reports, persistence, and executable examples.

The main failure risks are:

- treating every input as a static vector even when its entries represent successive samples;
- confusing Gaussian response strengths with spikes;
- matching expanded channels to the wrong weight columns;
- silently assigning physical units to existing step-only simulations;
- treating zero phase as unambiguously different from one full cycle;
- exposing a parameter in Python but not in CLI/TOML;
- changing sequential runs into continuous stateful streams without authorization.

## 4. Product Vision

A learner should be able to select an encoding method, supply its inputs and parameters without editing source code, inspect the resulting input spikes, run the unchanged LIF network, and understand why the timelines differ.

The program must expose numerical choices rather than hide them behind automatic scaling, implicit input reshaping, weight replication, or arbitrary encoder composition.

## 5. Goals

| ID     | Goal                                  | Observable outcome                                                                                       |
| ------ | ------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| G02-01 | Cover the requested methods           | Every method in Section 1 has an executable path and a worked example.                                   |
| G02-02 | Preserve mathematical clarity         | Formulas, shapes, units, indices, boundaries, and zero policies are explicit.                            |
| G02-03 | Provide complete configuration access | Each supported hyperparameter can be set in CLI or TOML.                                                 |
| G02-04 | Support assembled simulations         | Single and sequential simulation use the same effective encoding contract.                               |
| G02-05 | Preserve existing behavior            | Existing encoder outputs, LIF traces, and valid step-only configurations remain valid.                   |
| G02-06 | Keep population stages separate       | Gaussian representation is independent of the selected temporal spike generator.                         |
| G02-07 | Produce a reviewable release          | Requirements map to tasks, behavioral evidence, examples, documentation, and the full verification gate. |

The original four-weekend estimate is not a schedule for this expansion. This PRD makes no new delivery-time commitment.

## 6. Non-Goals

The following are outside `0.2.0`:

- Training, backpropagation, surrogate gradients, STDP, or learnable weights, thresholds, and leak values.
- New neuron models, recurrence, batching, GPU execution, or a replacement SNN framework.
- Live event-camera ingestion, hardware drivers, real-time scheduling, or neuromorphic deployment.
- Simulation of an event camera, microphone, tactile sensor, or brightness-threshold sensor.
- Tokenization, embeddings, or domain-specific feature extraction.
- Arbitrary encoder composition, plugins, population-plus-burst, or population-plus-phase.
- Automatic population-center generation from a range and count.
- Automatic expansion, repetition, sign assignment, or learning of network weights.
- Continuous chunk processing, cross-record delta history, or membrane-state continuation in sequential mode.
- A physical membrane model based on `tau_membrane_ms`, a `leak_mode` switch, or automatic conversion of `beta`.
- A default physical timescale for every simulation.
- New TTFS earliest/latest firing-window controls, selectable rounding, or new clamping policies.
- Burst-count coding, adaptive burst duration, or other burst variants beyond the supplied fixed-count ISI formula.
- A user-selectable Poisson sampling algorithm or preservation of continuous arrivals as a new authoritative simulation tensor.
- A config-free network-construction CLI, a GUI, unrelated plotting repairs, or unrelated artifact-schema redesign.
- Claims of biological fidelity, measured energy savings, or universal superiority of an encoding method.

## 7. Target Users and Reviewers

### 7.1 SNN learner

Needs side-by-side worked examples, predictable parameter meanings, and a clear distinction between feature values, response strengths, spike channels, weights, and state.

### 7.2 Research-oriented user

Needs explicit temporal resolution, reproducible randomness, documented discretization loss, and selectable phase-zero behavior without changing source code.

### 7.3 Maintainer and implementation engineer

Needs a self-contained specification with release-scoped IDs, dependency ordering, exact edge behavior, and no requirement to reconstruct the interview.

### 7.4 Reviewer

Needs executable examples, consumer-visible numerical evidence, unchanged baseline behavior, and an honest statement of what is proposed versus implemented.

## 8. User Stories

| ID      | Story                                                                                                                     |
| ------- | ------------------------------------------------------------------------------------------------------------------------- |
| US02-01 | As a user with existing spikes or offline events, I can simulate them without inventing a static-value encoder.           |
| US02-02 | As a user with sampled signals, I can encode adjacent changes as separate ON and OFF channels.                            |
| US02-03 | As a learner, I can compare Bernoulli yes/no sampling with continuous Poisson arrivals.                                   |
| US02-04 | As an existing user, I can retain linear and reciprocal latency behavior.                                                 |
| US02-05 | As a user, I can represent each value through Gaussian populations and select TTFS, Bernoulli, or Poisson output.         |
| US02-06 | As a user, I can supply shared or individually specified population widths without putting configuration into input data. |
| US02-07 | As a learner, I can inspect feature firing order independently of magnitude-based latency.                                |
| US02-08 | As a learner, I can encode magnitude through burst spacing or phase within a repeating cycle.                             |
| US02-09 | As a user, I can choose whether phase-encoded zero is silent or follows the literal one-period-delay formula.             |
| US02-10 | As a CLI user, I can override TOML encoder settings explicitly, including turning Boolean settings off.                   |
| US02-11 | As a dataset user, I can run independent sequential examples with one reproducible advancing random stream.               |
| US02-12 | As a reviewer, I can run a handwritten configuration for each supported method and inspect matching artifacts.            |

## 9. Product Decisions

### 9.1 Final decision table

| Decision              | Selected approach                                                                                   |
| --------------------- | --------------------------------------------------------------------------------------------------- |
| Release allocation    | Encoding expansion is `0.2.0`; training is excluded.                                                |
| Existing encoders     | Preserve Bernoulli, linear latency, and reciprocal latency contracts.                               |
| Direct input          | Offline signed timestamped events and already-binned Boolean matrices; no sensor simulator.         |
| Delta alignment       | `N` samples yield `N - 1` transition rows; no leading silent row.                                   |
| Physical clock        | Explicit `timestep_ms` only when the encoder or input uses physical units; no implicit default.     |
| Physical binning      | Floor-based half-open bins; same-channel collisions become Boolean occupancy.                       |
| Poisson algorithm     | Exponential waiting-time arrivals followed by binning, not direct occupancy sampling.               |
| Population outputs    | Exactly linear TTFS, Bernoulli rate, and Poisson rate.                                              |
| Population centers    | Explicit ordered center list; list length determines neurons per feature.                           |
| Population widths     | Mutually exclusive shared scalar `sigma` or separate per-neuron `sigmas`; shared default `1.0`.     |
| Expanded layout       | Feature-major groups with fixed encoder-specific internal order; part of the input/model schema.    |
| Weight mapping        | Explicit weights for encoded channels; OFF does not automatically mean inhibition.                  |
| TTFS window           | Existing full simulation window and rounding; no new earliest/latest parameters.                    |
| Rank ties             | Supplied strict-greater rank formula; equal values share ranks.                                     |
| Burst                 | Configurable fixed spike count, magnitude-dependent ISI, first spike at zero.                       |
| Phase zero            | `zero_policy="none"` by default; `"period"` preserves the literal first-period delay.               |
| Sequential state      | Independent examples; reset physical origins, delta history, and membrane state per record.         |
| Sequential randomness | One advancing local RNG stream across records.                                                      |
| CLI precedence        | Explicit CLI values override TOML; omitted values retain TOML; defaults apply to unresolved fields. |
| CLI validation        | No need to repeat encoder selection for matching parameter overrides; reject irrelevant arguments.  |
| Examples              | Complete per-method handwritten simulations with deterministic expectations or fixed-seed evidence. |

### 9.2 Design tree

```text
0.2.0 encoding expansion
  Input form
    Static feature vector -> rate / latency / population / rank / burst / phase
    Sampled signal -> adjacent delta -> ON/OFF channels
    Event records -> physical-time binning -> ON/OFF channels
    Boolean spike matrix -> validated passthrough
  Temporal representation
    Step-only -> no physical conversion required
    Physical units -> explicit timestep_ms -> floor bins -> Boolean occupancy
  Population representation
    Explicit centers + shared sigma or complete sigmas matrix
      Linear TTFS
      Bernoulli rate
      Continuous-arrival Poisson rate
  Integration
    Fixed encoded-channel mapping -> explicit matching weights -> unchanged LIF
    CLI + TOML -> one effective configuration
    Single run or independent sequential records
    Reports + persisted traces + handwritten examples
```

### 9.3 What is a parameter and what is a fixed convention?

User-selectable numerical settings are hyperparameters. Examples include delta threshold, expected maximum, Gaussian centers and widths, Poisson maximum rate, burst count and ISIs, phase period, and documented zero policies.

Channel order, Boolean dtype, floor-based physical binning, TTFS half-up rounding, adjacent-sample delta alignment, and the Poisson generation algorithm are fixed model/input conventions. They are documented and tested, not added as selectable switches.

Physical event times, Gaussian responses, generated spike trains, and membrane potentials are data or state, not extra hyperparameters.

## 10. Mathematical and Input Specification

### 10.1 Symbols, shapes, and invariants

Use distinct dimensions for raw features and encoded channels:

| Symbol | Meaning                                  | Shape or units                |
| ------ | ---------------------------------------- | ----------------------------- |
| `T`    | Simulation step count                    | Positive integer              |
| `F`    | Original feature or source-channel count | Positive integer              |
| `K`    | Population centers per original feature  | Positive integer              |
| `E`    | Encoded input-channel count              | Positive integer              |
| `O`    | Output-neuron count                      | Positive integer              |
| `v`    | Static feature values                    | `(F,)`                        |
| `A`    | Delta sampled values                     | `(T + 1, F)`                  |
| `R`    | Population response strengths            | `(F, K)`                      |
| `X`    | Encoded input spikes                     | `(T, E)`, `numpy.bool_`       |
| `W`    | Dense network weights                    | `(O, E)`, `numpy.float64`     |
| `S`    | Output spikes                            | `(T, O)`, `numpy.bool_`       |
| `dt`   | Explicit physical timestep               | Milliseconds, when applicable |
| `D`    | Physical simulation duration             | `T * dt` milliseconds         |
| `P`    | Phase period                             | Milliseconds                  |

`T` always counts output spike rows consumed by the simulator. It is not the number of delta input samples and is not a physical duration.

Numerical inputs must be finite. Configuration counts exclude booleans and must satisfy their integer bounds. Floating-point calculations use `float64` by default. Inputs are not silently clipped, transposed, flattened, or mutated. Existing explicitly requested rate clipping and reciprocal-latency policies remain valid exceptions to strict domain handling.

Existing output traces, resets, decoding conventions, and weight orientation remain unchanged:

```text
I[t] = W @ X[t]
U_pre[t] = beta * U_post[t - 1] + I[t]
S[t] = U_pre[t] >= theta
Hard reset: U_post[t] = where(S[t], 0, U_pre[t])
Soft reset: U_post[t] = U_pre[t] - S[t] * theta
```

There is at most one output spike per neuron per step. Caller-owned arrays remain unchanged.

### 10.2 Why not every input is the same kind of vector

For the static encoders, `[2, 3]` represents two simultaneous feature values. For the delta teaching example, `[2.0, 2.1, 2.7, 1.9, 2.0, 2.7]` represents one feature observed at six successive sample positions. The numbers may have the same container type, but their meaning differs.

The canonical multi-feature delta input is a time-major matrix. Its one-feature form has one column, rather than relying on an ambiguous interpretation of a rank-one array. The teaching notation in Section 11 displays that column as a list for readability.

Tokenization usually produces token IDs, which are categorical labels rather than meaningful amplitudes. An embedding or another feature-extraction step would normally produce values suitable for these numerical encoders. SpikeLab SNN does not implement that upstream process in this release.

Native events are different again: their spike-like information already exists. Timestamp and polarity fields describe events; they are not Gaussian widths, weights, or static feature magnitudes.

### 10.3 Optional physical timing

Step-only encoders and direct Boolean matrices do not need physical units. The three existing encoders must remain usable with only their existing step-based settings. Rank-order and delta encoding also do not inherently require milliseconds. Population requires physical timing only when its chosen output stage does.

Poisson rates in Hz, burst ISIs in milliseconds, phase periods in milliseconds, and event timestamps require an explicit finite `timestep_ms > 0`. There is no default value inferred from the presence of these methods. Omitting a required conversion is a configuration error.

When supplied:

```text
dt = timestep_ms
D = T * dt
physical_time_at_step_start(k) = k * dt
```

The product must be finite and representable. Duration is derived, not a second independently configurable setting that can contradict `T` and `dt`.

A physical event at time `t_ms` belongs to bin:

```text
k = floor(t_ms / dt)
bin k covers [k * dt, (k + 1) * dt)
valid event window: 0 <= t_ms < D
```

An event exactly at `D` is outside the window. Do not round physical timestamps to the nearest step or move an endpoint event into the final bin.

Examples:

- `dt = 2 ms`: a `26 ms` interval spans `13` steps.
- `T = 100`, `dt = 2 ms`: the simulation window is `[0, 200 ms)`.
- `dt = 1 ms`: an event at `10 ms` has zero-based index `10`.

Multiple arrivals for the same encoded channel in a bin produce one `True`. Different polarity channels remain distinct, even when their source channel and timestamp match. Larger bins and high rates can lose event multiplicity and within-bin timing. This is intentional Boolean occupancy, not a count tensor or an event-driven simulator.

Externally supplied events outside the configured window are invalid input and must be rejected. Internally generated Poisson, burst, and phase schedules contribute only their events inside the window. In particular, a burst can be partially visible without moving late events into the last bin.

Adding `dt` does not reinterpret `beta`. It remains a per-step decay factor. Keeping `beta` fixed while changing physical step duration changes its physical interpretation. The possible future relation `beta = exp(-dt / tau_membrane_ms)` is explanatory only; neither that conversion nor a membrane time-constant API is included.

### 10.4 Normalization and random-number ownership

Bernoulli retains its existing normalization and explicit clipping behavior. For the new scalar-magnitude Poisson, burst, and phase encoders:

```text
s = v                         if input is already normalized
s = v / max_expected_value    when an explicit maximum is supplied
0 <= s <= 1
```

The maximum must be finite and positive. Reject out-of-range values rather than introducing observed-data auto-ranging or silent clipping. Linear latency retains its existing configurable minimum and maximum range instead of being rewritten to use this rule. Rank-order uses ordering directly; delta uses differences in the input's own units; population uses Gaussian distances in the same units as its centers and widths.

Every stochastic path uses an injected local `numpy.random.Generator` or a local generator created from an effective seed. Global RNG state is prohibited. Existing seed/generator validation and reproducibility scope remain applicable.

Generated convenience seeds must be exposed wherever the existing CLI supports seed generation. Handwritten stochastic configurations must contain explicit seeds. A sequential dataset uses one advancing stream, not one reseeded generator per record. Reproduction is scoped to the same input order, effective configuration, implementation, and compatible Python/NumPy environment.

### 10.5 Direct / event-native input

Support two mutually exclusive input forms:

1. A time-major Boolean matrix of shape `(T, E)`, passed through after validation.
1. Offline signed event records with an explicit original channel count `F`.

An event record has:

```json
{"time_ms": 10.0, "channel": 0, "polarity": 1}
```

- `time_ms`: finite relative time in the simulation window.
- `channel`: integer original source-channel index in `[0, F)`.
- `polarity`: `1` for ON or `-1` for OFF, not a Boolean.
- The total source-channel count is supplied separately, including for empty event collections.

Unsorted input is accepted; chronological sorting is not a semantic requirement for Boolean occupancy. Invalid fields, invalid channel indices, invalid polarities, negative timestamps, and events at or beyond `D` are rejected. An empty event list produces a correctly sized silent matrix.

For signed events, `E = 2 * F`, and the fixed channel mapping is:

```text
encoded_channel(feature, ON)  = 2 * feature
encoded_channel(feature, OFF) = 2 * feature + 1
```

Direct Boolean matrices already describe encoded channels and must not undergo a second polarity expansion. Integer 0/1 matrices shown in teaching tables are display notation; the Python spike-array contract remains Boolean. JSON/TOML Boolean input uses Boolean values.

For direct Boolean input, the only known input dimension is the already-encoded width `E`. Use identity channel labels by column index and mark original feature count, polarity, center, and width provenance as unavailable where applicable. Do not infer an original `F`, divide the width into assumed ON/OFF pairs, or invent upstream encoding metadata. Its columns still map directly to the supplied weight columns.

The software does not convert log-brightness changes to sensor events in direct mode. The threshold example in Section 11.1 explains the source of events, not an additional implemented sensor encoder or a `C` hyperparameter for event ingestion.

### 10.6 Delta / ON-OFF encoding

For `N` successive samples of each of `F` features:

```text
T = N - 1
change[k, f] = A[k + 1, f] - A[k, f]
ON[k, f] = change[k, f] >= delta_threshold
OFF[k, f] = change[k, f] <= -delta_threshold
```

`delta_threshold` is finite, strictly positive, expressed in the input's units, and configurable through CLI/TOML. The first sample provides the initial comparison value and has no output row. Require at least two samples; configured simulation requires exactly `T + 1` rows.

`E = 2 * F`, using the same ON-then-OFF feature-major ordering as signed event ingestion. A positive threshold prevents one finite difference from simultaneously satisfying both polarities.

Compare adjacent samples, not the last emitted-event baseline. Subthreshold changes do not accumulate. A large change produces one ON or OFF Boolean spike, not one spike per threshold crossing. Do not add an initial-baseline argument, a leading-silence option, or a timestamped irregular-sample mode.

Output row `k` represents transition `A[k] -> A[k + 1]`; it is not a claim that a spike occurred at the initial sample's acquisition time. This alignment must be labeled in examples and metadata rather than hidden by prepending a row.

### 10.7 Bernoulli rate encoding

Preserve:

```text
p = s
U[t, f] ~ Uniform(0, 1)
X[t, f] = U[t, f] < p[f]
```

The maintainer's teaching example originally wrote `<=`. The final decision explicitly retains the program's strict `<`: probability zero must not spike if a draw is exactly zero. The supplied non-boundary draw example produces the same illustrated train under either comparison.

Parameters remain seed/generator, optional `max_expected_value`, and explicit `clip`. Step count controls the number of draws; no `timestep_ms` is required. No rate-in-Hz interpretation is silently assigned to Bernoulli probabilities.

### 10.8 Poisson rate encoding

For normalized magnitude `s` and finite positive `max_rate_hz`:

```text
lambda_hz = s * max_rate_hz
waiting_time_seconds = -ln(U) / lambda_hz
```

Generate exponential inter-arrival times with a local RNG, accumulate event times from the start of the window, convert seconds to milliseconds, and apply Section 10.3. Sampling a mathematically equivalent exponential variate through NumPy is allowed; replacing the process with per-bin Bernoulli occupancy is not the selected algorithm.

A zero rate produces no arrivals and must not divide by zero. Exponential sampling must handle its random variates safely without fabricating a spike at time zero or accepting non-finite timestamps. Do not add an arbitrary positive input threshold that would suppress small valid rates.

For validation and explanation, the exact probability of at least one event in a bin is:

```text
p_occupied = 1 - exp(-lambda_hz * timestep_ms / 1000)
```

This is an analytical property of the generated process, not a second user-selectable encoding mode. It is not approximated by `lambda_hz * dt_seconds` at high rates.

Direct occupancy draws would produce the same distribution of occupied bins for this constant-rate setting, but not the same seeded sample or explicit arrival-time construction. They were considered and not selected. High rates can incur more generation work and more collapsed arrivals; document this tradeoff without switching algorithms silently.

### 10.9 Linear latency / TTFS and retained reciprocal latency

For linear TTFS:

```text
s = (v - min_expected_value) / (max_expected_value - min_expected_value)
index = floor((1 - s) * (T - 1) + 0.5)
one_based_step = index + 1
```

The configured range, strict input validation, full-window mapping, half-up rounding, and `zero_policy="none"|"last"` remain unchanged. The raw minimum is silent by default; `"last"` gives it the final bin. No physical clock, earliest/latest firing indices, selectable rounding, or new clipping policy is needed.

For reciprocal latency, retain:

```text
index = ceil(scale / v) - 1
```

Retain its positive scale, non-positive-input policy, and out-of-range policy. Its existing reference example, API, configuration, CLI compatibility, and tests remain in scope as regressions, not as a new algorithm.

### 10.10 Gaussian population representation

For each original feature `f` and center `j`:

```text
R[f, j] = exp(-(v[f] - centers[j])**2 / (2 * width[f, j]**2))
```

Centers are a nonempty explicit ordered finite list of length `K`, shared as the center arrangement for each feature. `K` is derived from that list; there is no independent neuron-count argument or automatic center-generation mode. Preserve supplied center order rather than sorting it.

The responses are strengths in `[0, 1]`, not spikes. Do not normalize them to sum to one or divide them by a raw-input expected maximum. Inputs, centers, and widths use the same underlying feature units.

Widths are encoder configuration, separate from the input vector or sampled matrix:

| Argument | Value                                    | Rule                                                    |
| -------- | ---------------------------------------- | ------------------------------------------------------- |
| `sigma`  | One finite positive scalar               | Shared by every expanded population neuron.             |
| `sigmas` | Finite positive matrix of shape `(F, K)` | One explicit width for every feature-and-center neuron. |

The two arguments are mutually exclusive. Supplying both explicit forms is an error. If neither is supplied, use shared `sigma = 1.0`. Apply that default only after resolving explicit arguments, so it does not falsely conflict with `sigmas`.

A per-neuron matrix must have exactly one row per original feature and one column per center. Do not repeat a single row automatically, treat a one-item list as an undocumented broadcast, or use a partial matrix with fallback values. For one input feature, the matrix still has shape `(1, K)`.

The example of independently specified widths for two features and three centers is:

```toml
sigmas = [
  [0.5, 1.0, 1.5],
  [0.8, 0.9, 1.2],
]
```

`E = F * K`, with:

```text
encoded_channel(f, j) = f * K + j
```

The channel map is part of the model/input schema, not a user-selectable hyperparameter. Network weights must explicitly have `E` columns.

### 10.11 Population spike-generation stage

Exactly three combinations are supported:

| Output stage   | Mapping from each response `r`                                              |
| -------------- | --------------------------------------------------------------------------- |
| Linear TTFS    | Existing full-window linear latency on the fixed response range `[0, 1]`.   |
| Bernoulli rate | `p = r`, followed by existing strict-`<` independent sampling.              |
| Poisson rate   | `lambda_hz = r * max_rate_hz`, followed by continuous arrivals and binning. |

Flatten response channels only according to the documented feature-major schema. Keep representation settings (`centers`, `sigma`/`sigmas`) separate from output-stage settings (`zero_policy`, `max_rate_hz`, stochastic seed). The shared step count and optional physical conversion belong to the run clock.

Population TTFS uses the existing linear minimum-response policy and half-up rounding. Exact zero responses, including representable underflow of very small Gaussians, follow that policy; no arbitrary response cutoff is added. Population Bernoulli and Poisson do not require a second response-normalization maximum because the responses are already normalized strengths.

For a center response of `1.0`, TTFS spikes at the first step; Bernoulli spikes on every step; Poisson has rate `max_rate_hz` and remains stochastic. A high response is not a deterministic guarantee of a Poisson spike in a finite window.

The implementation may use ordinary explicit composition internally, but must whitelist these combinations. No dynamic class imports, plugin registry, arbitrary pipeline grammar, population-plus-phase, or population-plus-burst is included.

### 10.12 Rank-order encoding

For finite activations `a`:

```text
rank[i] = 1 + count(a[j] > a[i])
index[i] = rank[i] - 1
```

Larger activations fire earlier. Equal activations fire together and leave rank gaps: `[0.9, 0.9, 0.4]` has ranks `[1, 1, 3]`. Do not break ties by feature index or compress them into distinct consecutive ranks.

The formula orders finite values directly, including zero and negative values; it has no magnitude normalization or added silence threshold. If any scheduled index is outside the configured window, reject the configuration/input combination instead of truncating the order or inventing a rescaling. Extra trailing simulation steps are silent.

### 10.13 Burst / ISI encoding

Use the supplied fixed-count scheme:

```text
isi_ms = isi_max_ms - s * (isi_max_ms - isi_min_ms)
event_time_ms(m) = m * isi_ms, for m = 0 through burst_spikes - 1
```

Parameters:

- `burst_spikes`: positive integer.
- `isi_min_ms`, `isi_max_ms`: finite positive values with `isi_min_ms <= isi_max_ms`.
- Optional input `max_expected_value` under Section 10.4.
- Explicit `timestep_ms` and shared step count.

The first event is at zero. The spike count is configured, not itself a function of input magnitude. Zero normalized input uses the longest ISI and still generates a burst. Do not import the phase-zero silence policy into this method.

Generate each physical time from the formula, then bin it. Do not round an interval once and repeatedly add the rounded number of steps, which can drift from the physical schedule. Apply the common finite-window and collision rules. The number of visible Boolean spikes can be smaller than `burst_spikes` because of late events or collisions.

### 10.14 Phase encoding

For positive normalized magnitude `s`:

```text
phi = 2 * pi * (1 - s)
phase_offset_ms = (1 - s) * period_ms
event_time_ms(n) = phase_offset_ms + n * period_ms, for n >= 0
```

`period_ms` is finite and positive. Cycles start at the beginning of each independent example. Use milliseconds for the configured period rather than adding a redundant frequency control. Retain only events in `[0, D)` and bin each physical event independently.

Phase-specific zero policies are:

| Policy   | Behavior at normalized zero                                                         |
| -------- | ----------------------------------------------------------------------------------- |
| `none`   | Default. No spikes.                                                                 |
| `period` | Literal formula. First event at `period_ms`, then `2 * period_ms`, `3 * period_ms`. |

Both policies use the same formula for positive values. Maximum input produces events at `0`, `P`, `2P`. Under `period`, zero produces events at `P`, `2P`, `3P`, not an event at zero. Do not apply modulo first and erase that initial delay.

Phase is circular: zero phase and one complete revolution refer to the same position in a cycle. Consequently, zero under `period` and maximum input differ at onset but share later cycle boundaries. The `none` policy distinguishes absent magnitude by silence. Neither policy is declared universally biologically correct; the policy is explicit because use cases differ.

Finite step resolution can also merge phases of nearby positive values. The zero policy does not eliminate all quantization loss.

### 10.15 Single and sequential simulation

A single simulation consumes one complete input of the selected kind. A sequential dataset is an ordered collection of independent examples using a common network, clock configuration, and encoder settings.

Each record resets:

- membrane state to the configured initial membrane;
- delta sample history to that record's first sample;
- phase origin to that record's start;
- burst schedule to that record's start;
- Poisson elapsed arrival time to that record's start.

Only the local RNG stream advances across records. No previous sample's membrane, phase offset, or final delta value carries into the next record. Event timestamps are relative to each record's own window.

Retain the current validate-before-effects contract: parse and validate all records and their encoding domains before emitting sample results or creating dataset artifacts. A malformed later record must not leave successful earlier sample artifacts. This remains offline processing, not an online stream guarantee.

All records must fit the configured dimensions and step count. In particular, delta records have `T + 1` sample rows. Variable-duration records and per-record hyperparameter overrides are not added.

## 11. Worked Examples and Handwritten Acceptance Basis

These examples reproduce all supplied numerical teaching scenarios. Channel-major trains below are presentation; the arrays passed into simulation remain time-major Boolean matrices.

Illustrative random draws are not claimed to be the output of a particular seed. Executable stochastic examples must use real local seeded generation, not substitute the handpicked draws below into production.

### 11.1 Direct / event-native: brightness changes explain sensor events

The conceptual event-camera rule supplied by the maintainer is:

```text
L = log brightness
C = 0.2
p = +1 when delta_L >= C
p = -1 when delta_L <= -C
p =  0 when abs(delta_L) < C
```

| Time (ms) | Log-brightness change | Comparison        | Event |
| --------- | --------------------- | ----------------- | ----- |
| 10        | 0.25                  | `0.25 >= 0.2`     | ON    |
| 20        | 0.04                  | `abs(0.04) < 0.2` | None  |
| 30        | -0.30                 | `-0.30 <= -0.2`   | OFF   |
| 40        | 0.18                  | `abs(0.18) < 0.2` | None  |

The simplified signed observation timeline is `[+1, 0, -1, 0]`. The actual supplied event stream needs only `[(10 ms, ON), (30 ms, OFF)]`.

For one original channel, the event input is:

```json
{
  "channel_count": 1,
  "events": [
    {"time_ms": 10.0, "channel": 0, "polarity": 1},
    {"time_ms": 30.0, "channel": 0, "polarity": -1}
  ]
}
```

With `T = 5` and `timestep_ms = 10`, the window is `[0, 50 ms)` and the time-major matrix is:

```text
          ON OFF
index 0:   0   0
index 1:   1   0
index 2:   0   0
index 3:   0   1
index 4:   0   0
```

This five-bin matrix is a rasterization example, not the original four observation positions. The distinction prevents an accidental one-step timestamp shift.

In `0.2.0`, the sensor events are supplied directly. The brightness table is retained as conceptual context; generating these events from brightness is not part of direct ingestion. Real event cameras and event-native microphones or tactile sensors may use more complex mechanisms.

### 11.2 Delta / ON-OFF: six samples, five transitions

Input samples and threshold:

```text
values = [2.0, 2.1, 2.7, 1.9, 2.0, 2.7]
delta_threshold = 0.5
```

| Transition   | Difference | Result   |
| ------------ | ---------- | -------- |
| `2.0 -> 2.1` | `+0.1`     | No spike |
| `2.1 -> 2.7` | `+0.6`     | ON       |
| `2.7 -> 1.9` | `-0.8`     | OFF      |
| `1.9 -> 2.0` | `+0.1`     | No spike |
| `2.0 -> 2.7` | `+0.7`     | ON       |

```text
ON  = [0, 1, 0, 0, 1]
OFF = [0, 0, 1, 0, 0]

X = [
  [0, 0],
  [1, 0],
  [0, 1],
  [0, 0],
  [1, 0],
]
```

The executable sampled matrix is `[[2.0], [2.1], [2.7], [1.9], [2.0], [2.7]]`, and `T = 5`. Do not prepend a silent row. The initial six-step recommendation was explicitly replaced with this five-transition rule.

Unlike event-native ingestion, this method creates events from ordinary sampled values. It represents changes, not absolute magnitude, and is useful when signals are often steady.

### 11.3 Bernoulli rate: supplied illustrative draws

```text
x = 3
max_expected_value = 5
s = 3 / 5 = 0.6
p = 0.6
U = [0.23, 0.88, 0.41, 0.12, 0.75, 0.59]
```

| Draw | Normative comparison | Spike |
| ---- | -------------------- | ----- |
| 0.23 | `0.23 < 0.6`         | 1     |
| 0.88 | `0.88 >= 0.6`        | 0     |
| 0.41 | `0.41 < 0.6`         | 1     |
| 0.12 | `0.12 < 0.6`         | 1     |
| 0.75 | `0.75 >= 0.6`        | 0     |
| 0.59 | `0.59 < 0.6`         | 1     |

Result: `[1, 0, 1, 1, 0, 1]`.

The original illustration used `<=`; no listed draw equals `0.6`, so its result is unchanged. The implemented boundary remains strict `<`. Information is carried primarily by spike frequency over the observation window, not by exact positions of these particular draws.

The existing handwritten rate file uses raw `[2, 3]`, maximum `5`, and seed `7`. Preserve that executable example rather than replacing its random output with the handpicked one-channel illustration.

### 11.4 Poisson rate: six expected events per second

```text
x = 3
max_expected_value = 5
s = 0.6
max_rate_hz = 10
lambda_hz = 0.6 * 10 = 6 Hz
waiting_time_seconds = -ln(U) / 6
```

Arrivals are random, with a mean rate of six events per second. This does not promise exactly six events in each second or at least one event in a short window.

The selected implementation samples successive waiting times and bins the arrivals. Bernoulli instead asks a random yes/no question at each step using a configured probability.

The interview's physical-probability example is also retained:

```text
lambda_hz = 100
timestep_ms = 1
dt_seconds = 0.001
p_occupied = 1 - exp(-100 * 0.001)
           = 1 - exp(-0.1)
           approximately 0.095162582
```

The program uses this relationship as a mathematical property, not as its Poisson generation algorithm. The executable Poisson handwritten file must specify a seed, physical resolution, and a sufficiently explanatory window. A silent finite sample is valid and must not trigger a retry until a spike appears.

### 11.5 Linear latency / TTFS: larger input fires earlier

```text
v = [2, 3]
min_expected_value = 0
max_expected_value = 5
T = 6
s = [0.4, 0.6]
one_based_time = 1 + (1 - s) * (T - 1)
```

For input `2`:

```text
1 + (1 - 0.4) * 5 = 4
train = [0, 0, 0, 1, 0, 0]
```

For input `3`:

```text
1 + (1 - 0.6) * 5 = 3
train = [0, 0, 1, 0, 0, 0]
```

Zero-based indices are `[3, 2]`. The time-major matrix is:

```text
X = [
  [0, 0],
  [0, 0],
  [0, 1],
  [1, 0],
  [0, 0],
  [0, 0],
]
```

Non-integral results use the existing half-up rule. The full window is the mapping range. This is one spike's timing relative to stimulus start, rather than rate coding's repeated stochastic spikes.

### 11.6 Gaussian population: one value, five response strengths

```text
x = 3
centers = [1, 2, 3, 4, 5]
sigma = 1
r[j] = exp(-(x - centers[j])**2 / (2 * sigma**2))
```

| Center | Calculation               | Response                 |
| ------ | ------------------------- | ------------------------ |
| 1      | `exp(-4 / 2) = exp(-2)`   | Approximately `0.135335` |
| 2      | `exp(-1 / 2) = exp(-0.5)` | Approximately `0.606531` |
| 3      | `exp(0)`                  | `1.0`                    |
| 4      | `exp(-1 / 2) = exp(-0.5)` | Approximately `0.606531` |
| 5      | `exp(-4 / 2) = exp(-2)`   | Approximately `0.135335` |

Thus `R` is approximately `[0.135, 0.607, 1.0, 0.607, 0.135]`. These numbers are not a spike train. The strongest response is the neuron centered on `3`.

#### Population plus linear TTFS

For `T = 6`:

```text
one_based_time[j] = 1 + floor((1 - r[j]) * 5 + 0.5)
one_based_times = [5, 3, 1, 3, 5]

center 1: [0, 0, 0, 0, 1, 0]
center 2: [0, 0, 1, 0, 0, 0]
center 3: [1, 0, 0, 0, 0, 0]
center 4: [0, 0, 1, 0, 0, 0]
center 5: [0, 0, 0, 0, 1, 0]

X = [
  [0, 0, 1, 0, 0],
  [0, 0, 0, 0, 0],
  [0, 1, 0, 1, 0],
  [0, 0, 0, 0, 0],
  [1, 0, 0, 0, 1],
  [0, 0, 0, 0, 0],
]
```

#### Population plus Bernoulli

Use each response directly as its spike probability. For the center neuron, `p = 1`, so its six-step train is `[1, 1, 1, 1, 1, 1]`. Neighboring neurons have probabilities approximately `0.607`; their particular trains depend on the seed.

The earlier interview display `[1, 0, 0, 0, 0, 0]` for the center neuron was the TTFS case, not its Bernoulli case.

#### Population plus Poisson

Use `lambda[j] = r[j] * max_rate_hz`. With maximum `10 Hz`, rates are approximately `[1.35335, 6.06531, 10.0, 6.06531, 1.35335] Hz`. The center neuron is still stochastic, despite having response `1.0`.

Population represents a value through a pattern across neurons, which can be useful for joint angle, velocity, position, orientation, or distance. This release uses ordinary Gaussian distance; it does not introduce a special circular-distance kernel for orientation.

#### Widths and dimensionality

A single raw feature with five centers becomes five spike channels, so network weights need five input columns. Two raw features with three centers each become six channels:

```text
feature0.center0, feature0.center1, feature0.center2,
feature1.center0, feature1.center1, feature1.center2
```

A shared `sigma = 1.0` supplies all six widths. Alternatively, the separate `2 x 3` matrix in Section 10.10 supplies every width explicitly. It is not concatenated onto the input values.

### 11.7 Rank-order: which neuron fires first

```text
activations = [0.2, 0.9, 0.6, 0.4]
order = N2 -> N3 -> N4 -> N1
ranks = [4, 1, 2, 3]
T = 4

N1 = [0, 0, 0, 1]
N2 = [1, 0, 0, 0]
N3 = [0, 1, 0, 0]
N4 = [0, 0, 1, 0]
```

The time-major matrix is:

```text
X = [
  [0, 1, 0, 0],
  [0, 0, 1, 0],
  [0, 0, 0, 1],
  [1, 0, 0, 0],
]
```

The relative order carries the code. Conceptually, firing at `[1, 2, 3, 4] ms` or `[10, 30, 70, 100] ms` could carry that same order. Those alternative physical schedules are explanatory, not additional configurable scheduling modes. The selected encoder uses rank as the one-based step.

### 11.8 Burst / ISI: magnitude controls spacing

```text
x = 3
max_expected_value = 5
s = 0.6
isi_min_ms = 10
isi_max_ms = 50
burst_spikes = 4
isi_ms = 50 - 0.6 * (50 - 10) = 26
```

The four physical events are `[0, 26, 52, 78] ms`.

For `x = 5`, `s = 1`, the interval is `10 ms` and events are `[0, 10, 20, 30] ms`. Larger magnitude gives a tighter burst without changing its configured count.

With `timestep_ms = 2`, the first example has indices `[0, 13, 26, 39]`. A `T = 50` window covers `100 ms` and includes all four. A `T = 30` window covers `60 ms` and includes only `[0, 26, 52] ms`; the event at `78 ms` is not moved into the final bin.

At zero input, the same formula gives `50 ms` spacing and events `[0, 50, 100, 150] ms`. In a `[0, 100 ms)` window only the first two are visible. This demonstrates both literal zero behavior and endpoint exclusion.

ISI measures spacing between individual spikes. Fixed-count bursts differ from estimating average rate over a longer window. Other burst schemes may vary count or duration, but this release implements only the selected formula.

### 11.9 Phase: timing within a repeating cycle

```text
x = 3
max_expected_value = 5
s = 0.6
period_ms = 100
phi = 2 * pi * (1 - 0.6) = 0.8 * pi
phase_offset_ms = (1 - 0.6) * 100 = 40
```

Events occur at `40`, `140`, `240`, and `340 ms` within a `400 ms` window. Each has the same phase because, for example, `240 mod 100 = 40 ms`.

With `timestep_ms = 10` and `T = 40`, indices are `[4, 14, 24, 34]`.

For a `100 ms` period and `[0, 400 ms)` window:

| Input   | Policy   | Event times (ms)     |
| ------- | -------- | -------------------- |
| Maximum | Either   | `[0, 100, 200, 300]` |
| Zero    | `none`   | `[]`                 |
| Zero    | `period` | `[100, 200, 300]`    |

An event at `400 ms` is outside this window. Under `period`, zero and maximum have the same later phases but differ at onset. Under `none`, zero remains silent. The user explicitly selected both policies with `none` as the default.

Latency measures time relative to the beginning of a stimulus. Phase measures position relative to a repeating cycle. Biological phase precession, in which preferred phase shifts across cycles with a changing represented variable, is related but is not the static periodic formula implemented here.

### 11.10 Existing reciprocal handwritten reference retained

The existing corrected example is still required:

```text
v = [2, 3]
T = 6
scale = 6
input channel 0 = [0, 0, 1, 0, 0, 0]
input channel 1 = [0, 1, 0, 0, 0, 0]
W = [[0.5, 1.5], [-1.0, 2.0]]
theta = [0.1, 0.5]
beta = [0.5, 0.5]
initial_membrane = [0.0, 0.0]
reset_mode = hard
output neuron 0 = [0, 1, 1, 0, 0, 0]
output neuron 1 = [0, 1, 0, 0, 0, 0]
output counts = [2, 1]
```

Retain its timestep-level golden evidence for all five traces. The weight orientation and leak-before-integration convention are not changed to match an informal handwritten ordering.

### 11.11 Overall comparison

| Method                | Information carried                                    | Example representation                                    |
| --------------------- | ------------------------------------------------------ | --------------------------------------------------------- |
| Direct/event-native   | An event already produced by a sensor/source           | `(time, channel, ON/OFF)`                                 |
| Delta / ON-OFF        | Direction of a threshold-crossing adjacent change      | ON or OFF spike                                           |
| Bernoulli rate        | Per-step probability and resulting frequency           | `[1, 0, 1, 1, 0, 1]` for supplied illustrative draws      |
| Poisson rate          | Average stochastic arrival rate                        | `lambda = 6 Hz`                                           |
| Linear latency / TTFS | First-spike time relative to input onset               | One-based step `3`                                        |
| Population            | Pattern across neurons with different preferred values | `[0.135, 0.607, 1, 0.607, 0.135]` before spike generation |
| Rank-order            | Relative firing order                                  | `N2 -> N3 -> N4 -> N1`                                    |
| Burst / ISI           | Spacing within a configured burst                      | `[0, 26, 52, 78] ms`                                      |
| Phase                 | Position within a repeating cycle                      | `0.8 * pi`, or `40 ms` into a `100 ms` period             |

The dimensions being used are whether a spike occurs, how often it occurs, when it occurs, which neuron fires, which neuron fires first, how spikes are spaced, and where spikes occur relative to a cycle. These categories overlap. Population describes which neurons represent a value; its selected output stage describes how those neurons spike.

## 12. Functional Requirements

IDs are scoped to this release and do not renumber the original PRD.

### FR02-001: Preserve the baseline and distinguish dimensions

- Existing valid step-only configurations require no physical timing field.
- Existing Bernoulli, linear, reciprocal, LIF, reset, and decoder contracts remain valid.
- Validate network width against `E`, not raw feature count `F`, for expanded encoders.
- Expose input kind, encoded channel count, fixed channel mapping, and raw feature count where known; direct Boolean passthrough must not invent upstream provenance.
- Do not mutate input values, centers, sigma matrices, weights, or pre-encoded spikes.

### FR02-002: Optional clock and common physical binning

- Require explicit positive finite `timestep_ms` only when physical-unit input/encoding needs it.
- Derive finite duration from step count and timestep; retain zero-based steps.
- Apply floor bins, endpoint exclusion, and same-channel Boolean collision merging.
- Reject invalid external timestamps; bound internally generated schedules by the run window.
- Do not change `beta`, introduce `tau_membrane_ms`, or relabel step-only runs as milliseconds.

### FR02-010: Direct/event-native input

- Support both forms in Section 10.5 through API, configuration, and CLI.
- Empty event lists retain the configured source-channel count and produce silence.
- ON/OFF events occupy separate encoded channels; direct Boolean matrices are not expanded again.
- Unsorted valid events are accepted; invalid event fields and window violations produce typed errors.
- No brightness-threshold or hardware-ingestion implementation is added.

### FR02-011: Delta encoding

- Implement adjacent differences and inclusive thresholds exactly.
- Six supplied samples produce the five explicit rows in Section 11.2.
- Enforce `T + 1` sampled rows and feature-major ON/OFF channel order.
- Constant signals are silent; equality at either threshold spikes in the matching channel.
- Do not accumulate subthreshold changes or add a leading silent row.

### FR02-012: Continuous-arrival Poisson

- Use normalized magnitude times configurable maximum rate in Hz.
- Generate exponential inter-arrivals with a local RNG and bin them using explicit resolution.
- Zero rate is silent; no forced first spike, retries for nonempty output, or global RNG mutation.
- Same seed/configuration/input order reproduces the same trace in the supported environment.
- Same-bin multiple arrivals become one Boolean spike without changing the algorithm.

### FR02-013: Gaussian population and supported output stages

- Compute the Gaussian response matrix with explicit ordered centers.
- Accept only the mutually exclusive width forms and exact dimensions in Section 10.10.
- Preserve separate representation and spike-generation configuration.
- Support exactly TTFS, Bernoulli, and Poisson output stages.
- Reproduce the five-neuron TTFS matrix in Section 11.6.
- Require explicit expanded weights and report the feature/center mapping.

### FR02-014: Rank-order encoding

- Reproduce Section 11.7 with rank-based steps.
- Equal activations share competition ranks, including the gaps.
- Reject insufficient windows instead of truncating or compressing the schedule.
- Do not require physical time or add a probability mapping.

### FR02-015: Burst / ISI encoding

- Expose burst count, minimum/maximum ISI, normalization maximum, and required physical resolution.
- Produce the physical schedules in Section 11.8 before binning.
- Preserve a first event at zero, including for zero magnitude.
- Handle finite-window truncation and collisions using the shared rules, not late-event clipping.

### FR02-016: Phase encoding

- Expose period, normalization maximum, required resolution, and phase-specific zero policy.
- Produce the phase example and both zero-policy rows in Section 11.9.
- Default to `none`; `period` must not wrap its first zero-input event to time zero.
- Restart the cycle origin per independent example.

### FR02-020: Typed input and configuration coverage

- Support static values, sampled matrices, signed event records, and Boolean spike matrices without ambiguous implicit interpretation.
- Each hyperparameter in Section 15 must have Python, CLI, and TOML access appropriate to its mode.
- Reject incompatible fields, non-finite values, invalid shapes, and mutually exclusive explicit options.
- Keep network and output configuration in the established simulation configuration structure.
- Do not evaluate code or import arbitrary classes from configuration values.

### FR02-021: CLI override parity

- Explicit CLI values override TOML; omitted values retain TOML settings.
- Parameter-only overrides do not require repeating `--encode` when the selected encoder is already known.
- Boolean options are reversible; an unset option must not be confused with explicit false.
- Reject irrelevant options rather than silently ignoring them.
- Use one effective configuration for encoding, simulation, reports, artifacts, and inspection.
- Keep existing valid commands and documented aliases; add new modes without unrelated command renames.

### FR02-022: Independent sequential processing

- Every new input kind and encoder works for a complete single record and for a dataset of independent records.
- Preserve source order, per-record state reset, common dimensions, and one advancing stochastic stream.
- Validate the whole dataset before sample reports or artifact creation, including later encoding-domain failures.
- Preserve existing static-vector JSON/JSONL inputs while adding explicit record forms for other input kinds.

### FR02-023: Reports, artifacts, and inspection

- Save the effective encoder and population-stage parameters, seed, input kind, dimensions, channel map, and applicable clock metadata.
- Preserve the five authoritative NPZ arrays, their dtypes, and their time-major shapes.
- Describe missing physical timing as unspecified, not as a generated default.
- Keep ON/OFF and feature/center identity visible in human reports and inspection.
- Record each sequential sample's own raw input representation, not the fallback example from the base TOML.
- Preserve atomic artifact allocation and non-pickle loading.

### FR02-024: Handwritten demonstrations and example files

- Provide the complete inventory in Section 17.
- Each example has explicit valid network weights for its encoded channel count.
- Deterministic methods have explicit expected input spikes; stochastic methods have real seeded reproducibility evidence.
- Execute examples through the package rather than duplicate numerical algorithms in scripts.
- Exercise each mode and each population output choice in single and sequential simulation.
- Keep the existing corrected reciprocal golden example intact.

### FR02-030: Version-specific release integration

- When implementation is authorized, update the program's package/version surfaces consistently to `0.2.0` as part of release work.
- Update math, architecture, public API, glossary, limitations, verification, README, and changelog to match the completed behavior.
- Document the intentional CLI override change and the expanded input/weight schema.
- Do not declare release completion merely because this PRD exists or a version string has changed.

## 13. Non-Functional Requirements

| ID       | Requirement                                                                                                                                          |
| -------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| NFR02-01 | Correctness: deterministic formulas, indexing, shapes, ownership, and boundaries have consumer-visible evidence.                                     |
| NFR02-02 | Reproducibility: local RNG only; no random test depending on luck or universal cross-version bitwise guarantees.                                     |
| NFR02-03 | Maintainability: numerical logic stays outside CLI/persistence; explicit typed interfaces instead of a generic plugin system.                        |
| NFR02-04 | Portability: retain supported Python, Linux, and Windows behavior; offline core operation.                                                           |
| NFR02-05 | Dependencies: NumPy remains the only core runtime dependency; Matplotlib stays optional.                                                             |
| NFR02-06 | Performance: vectorize across features where appropriate; do not change the selected Poisson algorithm merely to optimize it.                        |
| NFR02-07 | Resource transparency: document dense spike-matrix cost, population expansion, sequential prevalidation memory, and high-rate Poisson cost.          |
| NFR02-08 | Usability: errors identify parameter, input kind, shape, or event; generated seed and units are discoverable.                                        |
| NFR02-09 | Test quality: at least 90% production line coverage; behavioral assertions, not source-text or mock-forwarding checks.                               |
| NFR02-10 | Scientific restraint: disclose quantization, phase endpoint ambiguity, and the distinction between encoder time units and a biological neuron model. |

No new benchmark wall-clock threshold or biological fidelity target is introduced.

## 14. Public API and Architecture Requirements

### 14.1 Preserve the simulation boundary

All input paths ultimately produce `(T, E)` Boolean spikes consumed by the existing simulation/network boundary. The simulator must not learn how to tokenize text, parse event files, calculate Gaussians, or generate Poisson arrivals.

Do not force event records or sampled matrices through the existing rank-one static-vector validator. Extend typed input handling explicitly while retaining the existing static encoder behavior.

### 14.2 Representation and output separation

Population response calculation and temporal spike generation are separate responsibilities. The public contract must make response strengths distinguishable from spikes and retain their fixed mapping to source features and centers.

The internal class/function arrangement may reuse existing numerical components. It must not create a second implementation of Bernoulli or linear TTFS inside population coding. The selected Poisson component is shared by standalone and population Poisson behavior.

### 14.3 Validation and ownership

Use existing project exception categories: configuration, shape, encoding, simulation, and serialization errors. Errors preserve lower-level causes where applicable. Reject invalid explicit configuration before generating output artifacts.

Input arrays, event collections, centers, per-neuron widths, and weights remain caller-owned and unchanged. Results retain the existing owned/read-only trace behavior. Channel maps are stable metadata, not mutable hidden encoder state.

### 14.4 Architecture migration

The current architecture states that encoders accept static vectors and preserve input width. `0.2.0` deliberately extends that contract with typed input forms and explicit `F` versus `E`. The math/architecture synchronization and ADR must record this change before implementations depend on it.

No LIF equation, threshold comparison, reset rule, weight orientation, bias policy, or output decoder is revised by this extension.

## 15. CLI and TOML Configuration Specification

### 15.1 Surface requirements and naming

New syntax in this section is the target `0.2.0` interface, not a claim that the current `0.1.0` executable already accepts it. Retain existing canonical encoder names and command aliases. New canonical mode names are `direct`, `delta`, `poisson`, `population`, `rank_order`, `burst`, and `phase`.

Extend standalone `encode` handling for every new mode while retaining existing `encode rate` and `encode latency`. Standalone encoding must support CLI-supplied parameters and TOML-supplied encoder/input settings. Simulation retains `simulate --config FILE`; network construction does not move to a new collection of CLI flags.

`demo handwritten --encode MODE` must select a complete built-in example for the mode. Population additionally selects its supported output stage. Both direct forms must be demonstrable even if the default direct demo uses event records.

### 15.2 Hyperparameter inventory

The table lists logical TOML/API settings. CLI flags use the established kebab-case equivalents, with population-output flags clearly scoped to the output stage.

| Area                      | Settings                                                         | Defaults and restrictions                                                                     |
| ------------------------- | ---------------------------------------------------------------- | --------------------------------------------------------------------------------------------- |
| Run clock                 | `timesteps`, `timestep_ms`                                       | Positive step count; no default physical timestep; require conversion only where needed.      |
| Direct events             | Explicit source `channel_count` and event records                | Input schema, not a sensor threshold; event timestamps need the physical clock.               |
| Direct matrix             | Boolean `spikes`                                                 | Exactly `(T, E)`; no physical clock required.                                                 |
| Delta                     | `delta_threshold`                                                | Required positive finite scalar; sample length determines transitions.                        |
| Bernoulli                 | `seed`, `max_expected_value`, `clip`                             | Preserve existing seed handling, optional maximum, and `clip=false`.                          |
| Linear TTFS               | `min_expected_value`, `max_expected_value`, `zero_policy`        | Existing `[0, 1]` defaults and `none`/`last`; fixed full-window half-up mapping.              |
| Reciprocal                | `scale`, `non_positive`, `out_of_range`                          | Preserve existing required scale and `no_spike`/`error` defaults.                             |
| Poisson                   | `seed`, `max_expected_value`, `max_rate_hz`                      | Required positive maximum rate; optional normalization maximum; physical clock required.      |
| Population representation | `centers`, `sigma`, `sigmas`                                     | Required center list; shared width default `1.0`; width forms mutually exclusive.             |
| Population output         | `type`, stage `seed`, TTFS `zero_policy`, Poisson `max_rate_hz`  | Output type explicit; only applicable stage settings accepted; responses already in `[0, 1]`. |
| Rank-order                | No method-specific numerical hyperparameters                     | Step count and finite activations; fixed rank formula.                                        |
| Burst                     | `max_expected_value`, `burst_spikes`, `isi_min_ms`, `isi_max_ms` | Required count and ISI bounds; optional normalization maximum; physical clock required.       |
| Phase                     | `max_expected_value`, `period_ms`, `zero_policy`                 | Required period; `none` default or `period`; physical clock required.                         |

Example values such as maximum rate `10 Hz`, burst count `4`, or period `100 ms` are teaching configurations, not undeclared library defaults. Do not infer parameter values from observed data.

### 15.3 Override rules

1. Determine the selected encoder from explicit CLI selection or the supplied configuration/preset.
1. Apply explicit, mode-compatible CLI parameter values over configured values.
1. Preserve configured values for omitted CLI fields within the same mode.
1. When switching modes, do not carry incompatible old-mode fields into the new mode. Use declared defaults and require missing mandatory settings.
1. Distinguish unset from explicit false. Provide a way to turn configured Boolean options off.
1. Apply defaults only after explicit fields are resolved, then validate the complete effective encoding configuration.
1. Reject irrelevant options, malformed values, and mutually exclusive explicit width forms. A default shared sigma must not count as an explicit conflict with a supplied per-neuron matrix.
1. Use the effective configuration everywhere; do not encode with CLI values while serializing the original TOML values.

Repeating `--encode` is not necessary to change a parameter of the encoder already selected by the file. Existing valid invocations remain valid. Explicit attempts to pass irrelevant options must no longer succeed merely because one standalone handler ignores them.

These rules govern encoder/input/clock configuration. They do not promise that malformed TOML syntax or invalid network configuration can be repaired by an encoder override.

### 15.4 Input fields

A complete configured example selects exactly one applicable input payload:

| Payload                       | Meaning                                                   |
| ----------------------------- | --------------------------------------------------------- |
| `values`                      | Static feature vector.                                    |
| `samples`                     | Time-major delta sample matrix.                           |
| `events` with `channel_count` | Offline signed events with explicit source-channel count. |
| `spikes`                      | Already-binned Boolean matrix.                            |

Population `sigmas` belongs to the encoder table, never to an input payload. The fixed channel map is derived from input kind and encoder structure and is persisted with the effective model configuration.

Existing sequential static vector lists remain accepted. New sampled/event/spike records must use explicitly named payloads rather than overloading an arbitrary nested numeric list. JSON arrays, JSONL files, and stdin JSONL remain the dataset transports. One record is one complete example, not one sample row of a continuous signal.

### 15.5 Complete target population example

The following is a complete proposed handwritten population-TTFS configuration using the supplied Gaussian example and a simple explicit readout network. It does not require physical timing.

```toml
[simulation]
timesteps = 6

[input]
values = [3.0]

[encoder]
type = "population"
centers = [1.0, 2.0, 3.0, 4.0, 5.0]
sigma = 1.0

[encoder.output]
type = "linear_latency"
zero_policy = "none"

[network]
weights = [[1.0, 1.0, 1.0, 1.0, 1.0]]
threshold = 0.5
beta = 0.0
reset_mode = "hard"
initial_membrane = 0.0

[output]
directory = "artifacts/handwritten-population-linear-latency"
save_json = true
save_npz = true
save_plots = false
```

For this additional readout example, the input is the matrix in Section 11.6. Synaptic current is `[1, 0, 2, 0, 2, 0]`; output spikes are `[1, 0, 1, 0, 1, 0]`; output count is `3`. This simple network is an explicit illustrative choice, not a required network for all population users.

### 15.6 Complete target delta example

```toml
[simulation]
timesteps = 5

[input]
samples = [[2.0], [2.1], [2.7], [1.9], [2.0], [2.7]]

[encoder]
type = "delta"
delta_threshold = 0.5

[network]
weights = [[1.0, -1.0]]
threshold = 0.5
beta = 0.0
reset_mode = "hard"
initial_membrane = 0.0

[output]
directory = "artifacts/handwritten-delta"
save_json = true
save_npz = true
save_plots = false
```

The current is `[0, 1, -1, 0, 1]`; output spikes are `[0, 1, 0, 0, 1]`. The negative OFF weight is explicit in this example. It is not automatically assigned by the encoder.

### 15.7 Complete target direct-event example

```toml
[simulation]
timesteps = 5
timestep_ms = 10.0

[input]
channel_count = 1
events = [
  {time_ms = 10.0, channel = 0, polarity = 1},
  {time_ms = 30.0, channel = 0, polarity = -1},
]

[encoder]
type = "direct"

[network]
weights = [[1.0, -1.0]]
threshold = 0.5
beta = 0.0
reset_mode = "hard"
initial_membrane = 0.0

[output]
directory = "artifacts/handwritten-direct-events"
save_json = true
save_npz = true
save_plots = false
```

Equivalent already-binned input uses the following input table and does not require `timestep_ms`:

```toml
[input]
spikes = [
  [false, false],
  [true, false],
  [false, false],
  [false, true],
  [false, false],
]
```

Do not include both payload forms in one effective input.

### 15.8 Physical and stage configuration examples

These are encoder-table fragments, not complete simulation files. Each physical method also requires the shared clock and an appropriate complete input/network/output configuration.

```toml
[encoder]
type = "poisson"
seed = 7
max_expected_value = 5.0
max_rate_hz = 10.0
```

```toml
[encoder]
type = "burst"
max_expected_value = 5.0
burst_spikes = 4
isi_min_ms = 10.0
isi_max_ms = 50.0
```

```toml
[encoder]
type = "phase"
max_expected_value = 5.0
period_ms = 100.0
zero_policy = "none"
```

The alternative phase behavior changes only `zero_policy = "period"`. Population output tables remain distinct from representation parameters:

```toml
[encoder.output]
type = "rate"
seed = 7
```

```toml
[encoder.output]
type = "poisson"
seed = 7
max_rate_hz = 10.0
```

### 15.9 Error and presentation compatibility

Retain the existing exit-code categories: success `0`, usage/configuration `2`, encoding/simulation validation `3` where applicable, and serialization/output `4`. Preserve useful underlying causes rather than swallowing exceptions.

Human output uses the existing compact table style. Machine output remains undecorated JSON for single/standalone results and JSON Lines for sequential results. Expanded input rows must not be falsely paired with one raw scalar or output neuron by a coincidental index; use their explicit channel identity and distinguish non-applicable cells.

## 16. Visualization, Output Artifacts, and Replay

Continue to use JSON metadata and the existing five-array NPZ contract. Do not introduce count-valued spike arrays, extra authoritative event-time arrays, or pickled payloads.

Persist enough information to interpret and reproduce the complete run:

- effective encoder type and population output type;
- normalization settings and applicable policies;
- centers and selected sigma form;
- source input kind and its values, samples, events, or spike matrix through the established input/configuration representation;
- `E`, `O`, known `F`, channel layout, and explicit network configuration; direct Boolean input uses identity channels and explicitly unavailable upstream provenance;
- step count, optional physical timestep, and derived duration when available;
- stochastic seed and version;
- existing counts, first-spike indices, trace shapes, and artifact paths.

First-spike indices remain step indices. Physical labels may accompany them when a clock is present, but units must be explicit and must not replace existing fields ambiguously. Delta rows are transitions, as defined in Section 10.6.

The replay unit for sequential stochastic generation remains the complete ordered dataset with its initial seed. A later sample's seed alone does not promise independent regeneration of the same random input because preceding records consumed part of the stream. Saved spike traces remain directly inspectable. Per-record RNG checkpoints or a new resume feature are not added.

Existing raster and membrane consumers must accept valid expanded arrays without misleading channel or time labels. This release does not include an unrelated visualization redesign or repair of pre-existing output flags. Matplotlib remains optional, and the LIF membrane is not labeled in biological voltage units.

## 17. Repository and Handwritten Example Inventory

The original PRD remains at `docs/project-management/PRD.md`. This release's requirements live at `docs/project-management/PRD-0.2.0.md`.

Affected implementation boundaries include `encoding/`, `types.py`, `validation.py`, `config.py`, `cli.py`, `sequential.py`, and relevant serialization/reporting consumers. The dense projection and LIF update must not acquire encoder-specific behavior. Existing test directories and module conventions should be reused rather than copied from an idealized scaffold.

Required complete handwritten configuration inventory after implementation:

| File under `examples/`                       | Purpose                                                                   |
| -------------------------------------------- | ------------------------------------------------------------------------- |
| `handwritten-rate.toml`                      | Preserve the existing seeded Bernoulli example.                           |
| `handwritten-linear-latency.toml`            | Preserve the existing raw `[2, 3]` full-window TTFS example.              |
| `handwritten-reciprocal-latency.toml`        | Preserve the corrected original golden reference.                         |
| `handwritten-direct-events.toml`             | Offline ON/OFF events at `10` and `30 ms`.                                |
| `handwritten-direct-spikes.toml`             | Equivalent Boolean-matrix passthrough without a required physical clock.  |
| `handwritten-delta.toml`                     | Six supplied samples, five transitions, explicit ON/OFF weights.          |
| `handwritten-poisson.toml`                   | `x = 3`, maximum `5`, maximum rate `10 Hz`, explicit seed and clock.      |
| `handwritten-population-linear-latency.toml` | Five Gaussian responses mapped to the supplied TTFS trains.               |
| `handwritten-population-rate.toml`           | Same population representation with seeded Bernoulli output.              |
| `handwritten-population-poisson.toml`        | Same representation with seeded Poisson output and explicit clock.        |
| `handwritten-rank-order.toml`                | Four supplied activations and exact firing order.                         |
| `handwritten-burst.toml`                     | Four spikes with `26 ms` spacing for input `3/5`.                         |
| `handwritten-phase.toml`                     | `40 ms` phase within `100 ms` cycles and documented zero-policy override. |

Keep the existing `sequential.toml` example. Add or document small independent-record datasets exercising every new input kind and population output stage; do not require a duplicate sequential configuration for every single-run file when the same complete configuration can be reused.

Each file must be directly runnable from the repository root once implemented, with explicit weights matching its encoded width. Input event/signal data should be inline for these small examples; external fixtures are justified only where an actual file-input path needs demonstration. No real sensor, download, network connection, or generated binary is required.

These paths are planned deliverables, not files created by authoring this PRD.

## 18. Engineering Standards

- Retain NumPy-only core runtime behavior, typed Python, local RNG injection, and non-mutation guarantees.
- Reuse numerical components and error conventions; do not duplicate formulas across CLI, population, and sequential paths.
- Implement strict input-kind and encoded-width validation before running a network.
- Keep configuration deterministic and non-executable.
- Treat channel order and sigma dimensions as part of the stable model schema.
- Reject incorrect inputs rather than add silent clipping, fallback data, or dynamic auto-ranging.
- Avoid speculative plugin systems, alternative Poisson engines, and flags for fixed conventions.
- Update existing tests that depend on genuinely changed contracts; do not weaken numerical evidence or retain tests that merely pin incidental wording.
- Do not mix unrelated refactors, plotting fixes, or broad packaging changes into encoder tasks.

The canonical implementation verification gate remains:

```bash
ruff format --check .
mdformat --check .
ruff check .
mypy src/spikelab_snn
pytest -m "not reference" --cov=spikelab_snn --cov-fail-under=90
python -m build
```

Focused behavioral checks precede the full gate. A documentation-only change must report its actual documentation checks and must not imply that new runtime paths have been exercised before they exist.

## 19. Testing Strategy

### 19.1 Numerical behavior and boundary evidence

| Area              | Required evidence                                                                                                                                         |
| ----------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Existing encoders | Existing exact traces, strict Bernoulli boundary, TTFS half-up and zero policy, reciprocal policies.                                                      |
| Clock             | No required clock for step-only paths; positive explicit clock for physical modes; interior boundary, zero, final endpoint, collision behavior.           |
| Direct events     | Empty but dimensioned input, unsorted events, same-bin merging, simultaneous opposite polarities, invalid channels and timestamps.                        |
| Delta             | Supplied five transitions, positive/negative equality, constant signal, non-accumulating subthreshold changes, exact row count.                           |
| Poisson           | Seeded reproducibility, zero rate, generated arrival binning, collisions, no forced event, no global RNG mutation.                                        |
| Population        | Gaussian values, scalar/per-neuron widths, mutually exclusive arguments, complete matrix shape, feature-major mapping, all three output stages.           |
| Rank              | Supplied ordering, tied competition ranks, negative/zero finite values, insufficient window rejection.                                                    |
| Burst             | Supplied schedules, zero magnitude, one-spike burst, equal ISI bounds, late-event truncation, fractional-bin schedules without cumulative rounding drift. |
| Phase             | Supplied schedule, default zero silence, `period` initial delay, maximum input, final endpoint, fractional-bin periodic timing.                           |
| Expanded network  | Explicit non-symmetric weights that reveal channel swaps; ON/OFF labels do not choose weight signs.                                                       |
| Ownership         | No mutation of input arrays, center lists converted to arrays, sigma matrices, spike arrays, or weights.                                                  |

Tests must defend observable behavior and plausible bugs. Expected mathematical values must not be computed by the production encoder under test. A probabilistic identity is not a license for a flaky exact-count assertion. Deterministic seeded examples, independently derived schedules, and carefully bounded statistical checks may be used where they answer a real uncertainty.

### 19.2 Integration and configuration evidence

For each mode and population output combination, verify:

- Python encoding feeds the unchanged real network and simulation.
- TOML configuration and equivalent CLI overrides produce the same effective behavior.
- Single and sequential CLI paths work with the appropriate input kind.
- An omitted physical timestep succeeds for step-only modes and fails for physical modes that need it.
- Parameter-only overrides work without repeating `--encode`.
- Explicit false can override true; irrelevant arguments and explicit sigma conflicts fail.
- Expanded widths and channel labels survive reporting, persistence, and inspection.
- A later invalid dataset record produces no earlier sample output or artifact directory.
- Independent state resets coexist with a continuously advancing RNG stream.

Assert numerical results or consumer-visible errors, not merely that parsing returned a particular object or a mock received arguments.

### 19.3 Handwritten and regression evidence

Run every configuration in Section 17. Deterministic examples must assert their explicit input timelines and meaningful downstream currents/spikes. Retain the existing reciprocal all-five-trace golden test. Expanded-channel integration needs a non-symmetric weight case, not only an all-ones network that cannot detect reordered columns.

Stochastic examples must use real seeded execution. The illustrative Bernoulli draws in Section 11.3 are a teaching calculation, not a seed oracle. Do not replace a naturally silent Poisson run or fake timestamps to match an attractive display.

Exercise both phase zero policies, direct payload forms, and sigma forms even when the default handwritten file uses only one. Dataset tests must execute real assembled components and verify source order, numerical independence, and RNG continuation.

### 19.4 Release verification

Run the full repository gate, clean installation/build checks, actual CLI smoke commands, and supported Linux/Windows CI. Optional reference tests stay separately marked and cannot redefine the selected formulas. Coverage remains at least 90%; coverage alone is not sufficient evidence of correct behavior.

## 20. Documentation Requirements

During implementation, update:

- `README.md`: `0.2.0` scope, command coverage, parameter overrides, input kinds, and copy-paste example invocations.
- `docs/math-spec.md`: all new formulas, input dimensions, physical-time rules, population stages, and zero policies while preserving unchanged LIF behavior.
- `docs/architecture.md`: typed inputs, `F` versus `E`, response/spike separation, channel provenance, and effective-configuration flow.
- `docs/public-api.md`: supported encoder/input APIs and all parameter forms.
- `docs/glossary.md`: event-native versus delta, TTFS versus rank, population responses versus spikes, ISI versus rate, and phase versus latency.
- `docs/limitations.md`: optional encoder time units do not make LIF physically calibrated; Boolean collisions, finite windows, phase ambiguity, and offline independent datasets.
- `docs/verification.md`: worked calculations and example/requirement evidence.
- `CHANGELOG.md`: the completed release's additions, preserved behaviors, and intentional CLI/schema changes.
- Relevant contributor/context references: identify this release-specific PRD without replacing the original release history.

Keep Appendix A's final decisions consistent if an approved change revises the PRD. Do not restore an earlier superseded recommendation simply because it appeared first in the conversation.

## 21. Engineering Workflow and Readiness

### 21.1 Source precedence

Follow repository source precedence: explicit maintainer requirements; normative math specification; the applicable version-specific PRD for scope and acceptance; architecture; repository workflow; compatible implementation conventions.

For this expansion, use this PRD rather than future training requirements. Report any conflict between current math/architecture text and the intended extension. The first implementation task resolves those conflicts through synchronized documentation and an ADR; it does not silently reinterpret existing equations.

### 21.2 Definition of ready

An implementation task is ready only when its ID is in Section 22, its prerequisites are complete, its affected modules and acceptance requirements are explicit, required test types are identified, and no mathematical conflict blocks it.

For work spanning more than one file, create or update `docs/plans/<task-id>.md`. Implementation starts only after maintainer authorization; this PRD-authoring task does not itself satisfy that authorization.

### 21.3 Task execution and closure

Read relevant contracts and existing implementation, implement the smallest complete change, add focused behavioral evidence, update affected documentation, run focused checks and the full gate, and report paths, commands, results, assumptions, and risks.

Each component task closes against its allocated deliverable and required evidence in Section 22. For example, a numerical encoder task may complete after its numerical/API evidence passes, allowing its downstream configuration and CLI tasks to begin. A requirement spanning several tasks remains open until all of its owning tasks have supplied their evidence.

The complete encoder feature and release are not done while their CLI, TOML, sequential, artifact, or example paths are missing. This end-to-end rule does not create a dependency from an earlier numerical component task back to its downstream integration tasks. Do not change unrelated code to accommodate a convenient example.

## 22. Version 0.2.0 Implementation Plan

Task IDs deliberately differ from `SPL-001` through `SPL-049` in the original plan. Each numerical task includes its focused unit evidence; assembled paths receive integration evidence in their owning tasks. [The release task plan](../plans/SPL02-001.md) records current completion and verification rather than changing the acceptance criteria below.

| Task      | Deliverable and affected area                                                                                                 | Dependencies                                                                | Requirements                            | Required evidence                                                                    |
| --------- | ----------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------- | --------------------------------------- | ------------------------------------------------------------------------------------ |
| SPL02-001 | Synchronize math/architecture, record ADR for input expansion and optional physical clock, establish release task references. | Maintainer implementation authorization                                     | FR02-001, FR02-002, FR02-030            | Cross-document contract review; no unresolved numerical conflict.                    |
| SPL02-002 | Typed input forms, raw/encoded dimensions, fixed channel maps, shape/clock validation in shared types/validation.             | SPL02-001                                                                   | FR02-001, FR02-002, FR02-020            | Shape, ownership, channel identity, and time-boundary unit evidence.                 |
| SPL02-010 | Direct event rasterization and Boolean passthrough under `encoding/` or the corresponding typed input boundary.               | SPL02-002                                                                   | FR02-010                                | Event schema, empty input, collision, and endpoint cases.                            |
| SPL02-011 | Adjacent delta encoder and ON/OFF expansion.                                                                                  | SPL02-002                                                                   | FR02-011                                | Supplied five-row result, threshold equality, and non-accumulation.                  |
| SPL02-012 | Continuous-arrival Poisson component shared by standalone and population use.                                                 | SPL02-002                                                                   | FR02-012                                | Seeded arrivals, zero rate, binning, and RNG ownership.                              |
| SPL02-013 | Gaussian responses, explicit centers, scalar/matrix widths, and the three supported population outputs.                       | SPL02-002, SPL02-012                                                        | FR02-013                                | Gaussian calculation, width validation, channel mapping, and each output stage.      |
| SPL02-014 | Rank-order encoder.                                                                                                           | SPL02-002                                                                   | FR02-014                                | Supplied order, ties, and insufficient-window error.                                 |
| SPL02-015 | Fixed-count burst / ISI encoder.                                                                                              | SPL02-002                                                                   | FR02-015                                | Physical schedules, zero input, collisions, and finite-window behavior.              |
| SPL02-016 | Phase encoder and both zero policies.                                                                                         | SPL02-002                                                                   | FR02-016                                | Repeating schedule, onset distinction, zero silence, and endpoints.                  |
| SPL02-020 | TOML/input schemas, stage-separated configuration, encoder construction, and effective-configuration serialization.           | SPL02-010, SPL02-011, SPL02-012, SPL02-013, SPL02-014, SPL02-015, SPL02-016 | FR02-020, FR02-001                      | Real valid/invalid configurations and matching encoded dimensions.                   |
| SPL02-021 | Standalone encode, handwritten demo, and simulation CLI coverage with complete overrides.                                     | SPL02-020                                                                   | FR02-021                                | CLI/TOML parity, parameter-only overrides, reversible flags, relevant-option errors. |
| SPL02-022 | New dataset record forms and independent sequential integration.                                                              | SPL02-020, SPL02-021                                                        | FR02-022                                | Whole-source validation, state reset, RNG progression, all input kinds.              |
| SPL02-023 | Reports, channel provenance, physical metadata, saved effective inputs, inspection compatibility.                             | SPL02-020, SPL02-021, SPL02-022                                             | FR02-023                                | Real artifact round trips and meaningful expanded-channel presentation.              |
| SPL02-024 | Complete handwritten inventory and single/sequential example coverage.                                                        | SPL02-021, SPL02-022, SPL02-023                                             | FR02-024                                | Execute all files and compare explicit numerical expectations.                       |
| SPL02-030 | Finish public documentation, limitations, migration notes, and changelog.                                                     | SPL02-024                                                                   | FR02-030                                | Commands and examples agree with implementation; no documentation-only features.     |
| SPL02-031 | Set consistent `0.2.0` package metadata and execute the release gate.                                                         | SPL02-030 and all implementation tasks                                      | FR02-030 and all mandatory requirements | Full verification, clean build/install, CLI smoke evidence, and supported CI.        |

Independent numerical encoders may be implemented concurrently after shared input/clock contracts are settled. Shared configuration and CLI edits need a single integration owner or coordinated ownership, not competing duplicate dispatch designs.

Version metadata changes belong to implementation/release work. Tagging, publishing, or pushing a release remains a separate explicitly authorized action.

## 23. Requirements Traceability Matrix

| Requirement | Primary tasks                   | Main evidence                                                      |
| ----------- | ------------------------------- | ------------------------------------------------------------------ |
| FR02-001    | SPL02-001, SPL02-002, SPL02-020 | Existing regressions, encoded-width integration, ownership.        |
| FR02-002    | SPL02-001, SPL02-002            | Optional timing, floor bins, endpoints, collisions, unchanged LIF. |
| FR02-010    | SPL02-010, SPL02-021, SPL02-022 | Both direct forms through actual encode/simulation paths.          |
| FR02-011    | SPL02-011, SPL02-024            | Six samples to five transitions and exact ON/OFF outputs.          |
| FR02-012    | SPL02-012, SPL02-024            | Continuous Poisson generation, seeded evidence, physical binning.  |
| FR02-013    | SPL02-013, SPL02-024            | Gaussian values, both width forms, all three stage outputs.        |
| FR02-014    | SPL02-014, SPL02-024            | Explicit ordering, ties, and window validation.                    |
| FR02-015    | SPL02-015, SPL02-024            | ISI schedules, zero magnitude, late events.                        |
| FR02-016    | SPL02-016, SPL02-024            | Phase example, both zero policies, cycle reset.                    |
| FR02-020    | SPL02-002, SPL02-020            | Typed input schemas and every applicable parameter.                |
| FR02-021    | SPL02-021                       | Explicit precedence and errors across command surfaces.            |
| FR02-022    | SPL02-022                       | Independent records, global prevalidation, advancing local RNG.    |
| FR02-023    | SPL02-023                       | Metadata/trace round trip, channel mapping, correct units.         |
| FR02-024    | SPL02-024                       | Every planned handwritten file and population choice executed.     |
| FR02-030    | SPL02-001, SPL02-030, SPL02-031 | Synchronized docs, version consistency, complete release gate.     |

All goals in Section 5 and stories in Section 8 must be satisfied by these requirements. The unchanged original functional requirements continue to serve as regression obligations, not a second implementation backlog.

## 24. Release Criteria

`v0.2.0` is releasable only when:

- Every mandatory `FR02` requirement and applicable non-functional requirement is satisfied.
- The original three encoders and corrected handwritten LIF reference still behave as documented.
- Every new mode works through Python, standalone CLI, TOML, single simulation, and sequential simulation.
- Both direct forms, all three population outputs, both sigma forms, and both phase-zero policies have evidence.
- All supported hyperparameters are available through CLI/TOML with correct effective precedence.
- Physical time remains optional for step-only use and explicit for physical encoders.
- Channel expansion is reflected consistently in weights, validation, reports, and saved metadata.
- Whole-dataset prevalidation, independent state, and advancing RNG semantics remain intact.
- Required example files execute without external data downloads or optional hardware.
- Ruff formatting/linting, Markdown formatting, strict mypy, non-reference tests with at least 90% coverage, and package build pass.
- Supported Linux/Windows CI and clean install/CLI smoke checks pass.
- Math, architecture, public API, examples, limitations, verification notes, and changelog agree.
- Package version surfaces consistently identify the implemented release as `0.2.0`.
- No unapproved dependency, unresolved mathematical conflict, misleading fidelity claim, or unrelated feature is introduced.

This document alone satisfies none of the runtime release gates. Optional reference comparisons do not redefine or block the selected algorithms merely because another library uses a different convention.

## 25. Success Metrics

- Nine requested methods are represented, with reciprocal latency retained separately.
- Three population output combinations work without arbitrary composition machinery.
- Every applicable hyperparameter has equivalent CLI/TOML access.
- Every planned handwritten configuration executes, with exact deterministic expectations or honest seeded stochastic evidence.
- No existing step-only use requires invented physical units.
- A reviewer can trace each expanded channel to its source feature and applicable polarity, center, width, and weight column; direct Boolean passthrough exposes its column-to-weight mapping without claiming unknown upstream provenance.
- Numerical coverage meets the repository threshold and the full gate passes.
- A learner can explain the differences in Section 11.11 without confusing categorical token IDs, Gaussian response strengths, event records, and spike matrices.

No popularity, speed ranking, energy saving, or biological realism metric is asserted.

## 26. Risks and Mitigations

| Risk                                                         | Impact                                                 | Mitigation                                                                         |
| ------------------------------------------------------------ | ------------------------------------------------------ | ---------------------------------------------------------------------------------- |
| Historical training allocation is mistaken for `0.2.0` scope | Implementer starts the wrong release                   | Explicit supersession in Section 2.2; training remains excluded.                   |
| Raw and encoded widths are conflated                         | Wrong weight application or shape rejection            | Separate `F` and `E`, fixed channel maps, non-symmetric integration evidence.      |
| Delta receives a leading silent row                          | Example and simulation alignment drift                 | Exact `N - 1` contract and literal five-row oracle.                                |
| Physical clock becomes mandatory everywhere                  | Existing configurations break or gain misleading units | No implicit default; require timing only for physical paths.                       |
| Clock changes reinterpret decay                              | Silent numerical/physical model change                 | Preserve per-step `beta`; explicitly defer time constants.                         |
| Poisson becomes a per-bin approximation                      | Wrong selected algorithm or high-rate behavior         | Specify exponential arrivals; verify occupancy as a property, not a replacement.   |
| Event collisions lose multiplicity                           | Users overinterpret Boolean traces                     | Document bin occupancy and temporal resolution in metadata/limitations.            |
| Sigma data is embedded in inputs or ambiguously broadcast    | Wrong Gaussian population                              | Separate exclusive arguments and exact `(F, K)` shape.                             |
| Phase zero wraps to maximum                                  | Unintended onset or code ambiguity                     | Explicit `none`/`period` policies and first-cycle tests.                           |
| CLI defaults overwrite TOML unintentionally                  | Unreproducible effective behavior                      | Unset sentinels, late defaults, reversible flags, serialized effective settings.   |
| Sequential processing carries hidden state                   | Samples depend on previous examples                    | Reset all per-example dynamics; retain only the intended RNG stream.               |
| Stochastic examples are cosmetically forced                  | Misleading evidence                                    | Real seeded generators; silence allowed; no retries or fabricated draws.           |
| Prevalidation and population expansion increase memory       | Large datasets consume more resources                  | Document existing offline dense behavior; do not promise streaming bounded memory. |
| Broad interface work becomes unrelated cleanup               | Release scope grows                                    | Task ownership, explicit non-goals, and requirement-to-task traceability.          |

## 27. Future Roadmap

The approved release sequence after this encoding expansion is:

- [0.3.0: training fundamentals](PRD-0.3.0.md), using minimal multilayer examples with gradients through layers and time.
- [0.4.0: local learning and neuron behavior](PRD-0.4.0.md), including Hebbian learning, pair-based STDP, reward-modulated STDP, adaptive thresholds, refractory periods, and delayed recurrent connections with feedback-weight gradients.

`0.4.0` is the intended project endpoint. The former `0.5.0` data/hardware ideas are deferred and are not completion requirements. These plans do not add capabilities or acceptance criteria to `0.2.0`; release dates remain unspecified.

Other potential later work, without a committed version or schedule, includes:

- Physically parameterized membrane time constants and explicit leak modes.
- Additional population output combinations, only with a justified use case and defined semantics.
- Automatic center generation or different tuning kernels.
- Continuous chunk processing with explicit state and replay contracts.
- Real sensor adapters, event-camera models, or event-time-preserving simulation.

These are not acceptance criteria for `0.2.0`. Internal organization should remain clear enough to extend later, but must not prebuild speculative public switches, registries, or unused abstractions.

## 28. Final Definition of Done

An implementation task is done when its observable acceptance criteria pass, affected numerical and user-facing contracts agree, caller inputs remain safe, focused evidence and the required gate pass, and the engineer reports actual commands and results.

The release is done only when Section 24 is satisfied end to end. New classes without CLI/TOML paths, examples without genuine package execution, or a version bump without implemented behavior are not completion.

For this PRD-authoring deliverable, done means a complete version-specific document with the worked examples, final decisions and revisions, scoped implementation tasks, release acceptance, valid references, and checked Markdown. Production code and package version remain untouched at this stage.

## 29. References

### Repository sources

- [Original 0.1.0 PRD](PRD.md).
- [Mathematical specification](../math-spec.md).
- [Architecture](../architecture.md).
- [Public API](../public-api.md).
- [Verification](../verification.md).
- [Limitations](../limitations.md).
- [Glossary](../glossary.md).
- [Definition of done](../definition-of-done.md).
- [Accepted core design ADR](../adr/0001-core-design.md).
- [Contributor workflow](../../CONTRIBUTING.md).

### External context discussed during the interview

- Hasselmo and Stern, [Theta rhythm and the encoding and retrieval of space and time](https://pmc.ncbi.nlm.nih.gov/articles/PMC3918488/): biological timing relative to oscillations and phase precession. It does not establish a universal numerical-zero policy for this software encoder.
- Kim et al., [Deep neural networks with weighted spikes](https://research.ibm.com/publications/deep-neural-networks-with-weighted-spikes): an engineered phase-dependent weighted-spike scheme, demonstrating that phase coding is broader than the selected one-spike-per-cycle formula. It is not the implementation requested here.

External research is explanatory. The selected formulas and explicit maintainer policies in this PRD define `0.2.0` behavior.

## Appendix A. Interview Decision and Clarification Record

This appendix records the final meaning of each numbered question, including revisions. It is a decision record, not a verbatim chat transcript. A superseded recommendation must not be treated as a second supported mode unless the final decision explicitly retains both.

| Question                               | Topic and clarification                                                           | Final decision and superseded alternatives                                                                                                                                                                                                                        |
| -------------------------------------- | --------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Q1                                     | Are teaching formulas authoritative, and what happens to existing differences?    | Preserve existing encoders, strict Bernoulli `<`, latency rounding/policies, and reciprocal latency. Use supplied formulas for new methods. Do not adopt the illustrative Bernoulli `<=`.                                                                         |
| Q2                                     | Does direct mean existing spikes, timestamped events, or a sensor model?          | Accept matrices and offline events. Keep sensor generation separate and outside this release; the brightness threshold is explanatory.                                                                                                                            |
| Q3 / Q6                                | Does every simulation need milliseconds?                                          | No. The initial universal `1 ms` default was rejected. Existing step timelines already determine output. Require explicit `timestep_ms` only for physical inputs/encoders.                                                                                        |
| Q3 timing details                      | How are physical units connected to Boolean steps?                                | Shared conversion, floor bins, half-open duration, merged collisions. Preserve per-step `beta`; a future exponential time-constant relation is not implemented.                                                                                                   |
| Q4                                     | Is population itself a spike encoder?                                             | Separate Gaussian response strengths from the temporal stage. Exactly TTFS, Bernoulli, and Poisson outputs; no arbitrary composition. Keep stage parameters separate.                                                                                             |
| Q4 dimensionality                      | What does one value become after population representation?                       | `K` channels per feature, with explicitly matching first-layer weight columns. Gaussian responses are not spikes and are not normalized to sum to one.                                                                                                            |
| Q5                                     | What counts as a handwritten example?                                             | Complete per-method simulations based on supplied toy values where meaningful, explicit matching weights, deterministic timelines or real seeded stochastic evidence, single/sequential coverage. Do not fabricate random draws.                                  |
| Q7                                     | Continuous Poisson arrivals or direct occupied-bin draws?                         | Exponential waiting-time arrivals followed by binning. Exact occupancy probability is explanatory/verification mathematics, not a second algorithm option.                                                                                                        |
| Q8                                     | Which method needs event records rather than ordinary vectors?                    | Direct/event-native only. Use time, channel, polarity, and explicit channel count alongside Boolean passthrough. Ordinary static encoders keep feature vectors.                                                                                                   |
| Q8 input clarification                 | Are all numerical lists equivalent, and do tokenizers produce encoder magnitudes? | No. Static features, successive samples, and event records have different meanings. Token IDs are categorical; feature extraction/embedding is upstream and outside scope.                                                                                        |
| Q9                                     | What happens to the first delta sample?                                           | It is only the initial reference. `N` samples yield `N - 1` output rows. The proposed leading silent row was explicitly replaced by the original five-transition example. No extra alignment switch is added.                                                     |
| Q10                                    | Why does expanded-channel order matter?                                           | Weights match columns by position. Group by original feature; ON before OFF, population neurons in supplied center order. This is fixed schema, not a hyperparameter. OFF does not automatically imply inhibition.                                                |
| Q11                                    | Explicit or generated population centers?                                         | Require the ordered list. Derive neuron count from its length; no redundant count or range-generation arguments.                                                                                                                                                  |
| Q11a                                   | Shared or individually configurable widths?                                       | Support both; a scalar is the shared form, with shared default `1.0`. Different widths are a modest explicit capability, not a change to the formula.                                                                                                             |
| Q11b                                   | Should widths be mixed into input data or share one scalar/list argument?         | No. Separate mutually exclusive `sigma` and `sigmas` arguments in CLI/TOML. Every expanded neuron must have a defined width in per-neuron mode. The earlier single scalar-or-list argument suggestion is superseded.                                              |
| Q11c                                   | What is the per-neuron width shape?                                               | A separate feature-by-center matrix, not part of the input matrix. Exact shape `(F, K)`, no automatic row repetition. The maintainer requested that routine details be resolved from prior guidance rather than prolong the interview.                            |
| Q12                                    | Add earliest/latest TTFS firing bounds and more rounding/clamping settings?       | No. Follow the provided full-window example and existing policies. Earlier optional firing-window suggestions were not accepted. Stage separation does not authorize additional transforms.                                                                       |
| Q13                                    | Rank-order ties and timing                                                        | Follow the supplied strict-greater rank formula, so ties share ranks with gaps. No need to re-ask behavior already defined by the example; reject an unrepresentable window.                                                                                      |
| Q14                                    | Burst variants and boundaries                                                     | Follow fixed configured count, magnitude-dependent ISI, and start at zero. Apply the agreed physical-window/collision rules. Do not add silence-at-zero, adaptive count, or other burst algorithms.                                                               |
| Q15                                    | What happens when phase input is zero?                                            | Support `none` and `period`, default `none`. This replaces earlier recommendations to choose only silence or only literal behavior. Positive inputs follow the same formula in both cases.                                                                        |
| Q15 scientific clarification           | Which zero policy is more true to real SNNs?                                      | Neither is universal. Silence is practical for absent magnitude; zero can be meaningful for other representations. Phase is circular, and biological phase precession is not this exact static encoder. Expose the policy rather than claim biological authority. |
| Q16                                    | Does sequential mean independent examples or continuous chunks?                   | Preserve independent records. Reset membrane, phase origin, burst schedule, and delta history; only the stochastic RNG stream advances.                                                                                                                           |
| Q17                                    | How do CLI and TOML interact?                                                     | Explicit CLI values win, omitted values retain TOML, Boolean options can be turned off, no repeated encoder selection is needed for matching overrides, irrelevant options error, network remains configured through TOML.                                        |
| Interview completion                   | Was implementation authorized at the end of questions?                            | No. The maintainer explicitly requested a pause after necessary clarification. No implementation was started.                                                                                                                                                     |
| Version-specific documentation request | What is authorized next?                                                          | Define the expansion as `0.2.0` in a new PRD similar to the original, including all examples and final clarifications. This authorizes this document, not feature implementation or a release.                                                                    |

## Appendix B. Fixed Conventions Derived from the Agreed Design

These requirements make the selected formulas executable without adding further user-facing choices:

- Use finite, strictly validated input domains and existing exception categories.
- A configured delta run with `T` output steps takes `T + 1` sample rows.
- A one-feature per-neuron sigma matrix retains its explicit row dimension.
- Signed input channels expand once; Boolean passthrough is already encoded.
- Source channel counts are explicit for event input, including an empty stream.
- Use milliseconds for physical configuration and seconds inside the Hz waiting-time calculation, with explicit conversion.
- Keep `T` and `timestep_ms` as the source of duration; do not accept conflicting independent duration controls.
- Reset every per-example clock and state in sequential mode, while retaining RNG advancement.
- Reject rank schedules outside the configured window; do not silently compress a rank code.
- Keep internally generated physical events only inside the configured window; reject invalid externally supplied timestamps rather than silently discarding data.
- Preserve complete effective configuration and channel identity in saved metadata; do not introduce an independent-sample RNG replay guarantee that the current sequential model does not provide.
- Use ordinary existing module patterns and document concrete new argument names consistently. Do not expand scope through aliases, extra algorithms, or speculative abstraction.

These conventions implement the final decisions. If implementation reveals a genuine mathematical conflict rather than a routine naming or organization detail, report it and obtain maintainer approval instead of inventing a silent exception.
