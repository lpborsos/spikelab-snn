# Glossary

Terms use the notation from [`math-spec.md`](math-spec.md). Array orientations are part of the public contract.

## Symbols

| Term                    | Meaning                                                                                                                 |
| ----------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| $T$                     | Number of simulation timesteps.                                                                                         |
| $N\_{in}$               | Number of input features or input spike channels.                                                                       |
| $N\_{out}$              | Number of output neurons.                                                                                               |
| $X[t]$                  | Boolean input-spike vector at timestep $t$, with shape `(N_in,)`. The complete input spike train has shape `(T, N_in)`. |
| $W$                     | Dense weight matrix with shape `(N_out, N_in)`. Rows select output neurons; columns select input features.              |
| $I[t]$                  | Synaptic-current vector computed as `W @ X[t]`, with shape `(N_out,)`.                                                  |
| $U\_{pre}[t]$           | Membrane potential after leak and current integration, before reset.                                                    |
| $U\_{post}[t]$          | Membrane potential after applying the configured reset. It becomes the previous state for timestep $t + 1$.             |
| $S[t]$                  | Boolean output-spike vector produced by `U_pre[t] >= theta`.                                                            |
| $\\beta$ (`beta`)       | Per-neuron decay factor applied to the previous post-reset membrane. Values lie in `[0, 1]`.                            |
| $\\theta$ (`threshold`) | Per-neuron firing threshold. The comparison is inclusive: equality emits a spike.                                       |

## Encoding

**Rate encoding**
: Represents magnitude through Bernoulli spike frequency. Each timestep and feature is sampled independently from an explicit probability using a local random-number generator.

**Latency encoding**
: Represents magnitude through spike timing. Each input feature emits at most one spike in the configured timeline.

**Linear latency encoding**
: Normalizes raw values using explicit expected bounds (default `[0, 1]`), then maps them linearly onto timestep indices. Larger values above the minimum never spike later. Values outside the inclusive range are errors; there is no observed-data auto-ranging or clipping.

**Reciprocal latency encoding**
: Computes a candidate timestep as `ceil(scale / value) - 1` for a strictly positive value. Policies define how non-positive values and candidates outside the timeline are handled.

**Zero policy**
: The explicit linear-latency behavior for normalized zero, the raw minimum expected value: no spike (the default) or a spike at the last timestep.

**Non-positive policy**
: The explicit reciprocal-latency behavior for zero or negative input: no spike or an error.

**Out-of-range policy**
: The explicit reciprocal-latency behavior when a candidate timestep lies after the timeline: error, no spike, or clip to the last timestep.

## Simulation

**Discrete leaky integrate-and-fire (LIF) neuron**
: The model that computes `U_pre[t] = beta * U_post[t-1] + I[t]`, compares the result with a threshold, then applies a reset.

**Dense projection**
: The matrix multiplication `I[t] = W @ X[t]` connecting every input feature to every output neuron through one weight.

**Hard reset**
: Sets a firing neuron's post-reset membrane to zero. Non-firing neurons retain their pre-reset membrane.

**Soft reset**
: Subtracts one threshold from a firing neuron's pre-reset membrane. It does not repeatedly subtract thresholds within the same timestep.

**Initial membrane**
: The post-reset membrane state used before timestep zero. The mathematical notation is `U_post[-1]`.

**Simulation trace**
: A time-major array recording one value at every timestep. `SimulationResult` contains input spikes, synaptic current, pre-reset membrane, output spikes, and post-reset membrane.

**Time-major**
: An array orientation in which timestep is the first axis. Spike trains use `(timesteps, features)` rather than `(features, timesteps)`.

**Single-spike-per-step assumption**
: A neuron emits a boolean value at each timestep, so it cannot report multiple spikes during one step.

## Decoding and model accounting

**Spike-count decoding**
: Counts output spikes per neuron. The lowest-index neuron is the deterministic winner when counts tie, and all tied indices remain available.

**First-spike decoding**
: Finds each output neuron's earliest spike. The earliest neuron wins; the lowest index resolves a tie. No winner is reported when no output neuron spikes.

**Parameter**
: A fixed weight. Parameters are conceptually learnable even though `v0.1.0` provides no training.

**Hyperparameter**
: A configured model value that controls behavior but is not counted as a weight. SpikeLab SNN reports threshold and decay values in this category.

**Runtime state**
: Mutable conceptual state produced or carried during simulation. The initial membrane count represents the membrane state size; immutable result traces record its evolution.

## Verification and artifacts

**Golden example**
: A small simulation whose expected arrays are written explicitly and checked at every timestep. The project golden case is the corrected two-input handwritten example.

**Reference comparison**
: An optional test against an external SNN implementation. It checks an intentionally aligned convention; it is not the source of truth for SpikeLab SNN behavior.

**Authoritative trace artifact**
: `traces.npz`, which stores lossless NumPy arrays. `summary.json` stores metadata and decoded summaries; CSV files are optional convenience exports.

**Reproducibility metadata**
: Configuration, seed, package version, array shapes, and related values recorded with a serialized result so the run can be interpreted and attempted again.
