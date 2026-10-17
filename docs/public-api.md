# Public API examples

This page gives one minimal use of each supported Python API. Imports from names beginning with an underscore are internal. The CLI module is documented through `spikelab-snn --help`; its parser helpers are not library APIs.

Examples cover preserved `0.2.0` behavior and the completed `0.3.0` two-layer numerical, configuration, CLI, and model-persistence paths. The [frozen 0.3.0 contract](plans/SPL03-003.md) defines these interfaces. Local learning and neuron extensions remain future, unapproved requirements in the [0.4.0 PRD](project-management/PRD-0.4.0.md). The maintainer approved `0.3.0` completion on 2026-10-17 after successful platform CI; it is not tagged or published.

The [executable teaching inventory](worked-examples-0.3.0.md#executable-inventory)
uses these public operations and the shipped TOML files. Run
`python examples/training_walkthrough.py` for checked intermediate arrays,
explicit application, and fresh-process frozen reload. [SPL03-032](plans/SPL03-032.md#release-completion)
records installed-wheel verification, platform CI, and maintainer completion approval; tagging and publication are not authorized.

## Package metadata

```python
import spikelab_snn

print(spikelab_snn.__version__)
```

## Two-layer frozen forward

The `0.3.0` EP03-02 numerical path composes two owned `DenseLIFNetwork`
layers. Both must use soft reset; output input width must equal hidden width.
`simulate_two_layer` uses current-timestep hidden spikes, with no inter-layer
delay, and returns named `.hidden` and `.output` `SimulationResult` traces.
Inference requires no target or learning settings.

```python
import numpy as np

from spikelab_snn.network import DenseLIFNetwork, TwoLayerNetwork
from spikelab_snn.simulation import simulate_two_layer
from spikelab_snn.types import ResetMode

layer = DenseLIFNetwork(
    weights=np.array([[0.8]]),
    threshold=np.array([1.0]),
    beta=np.array([0.5]),
    reset_mode=ResetMode.SOFT,
    initial_membrane=np.zeros(1),
)
network = TwoLayerNetwork(hidden=layer, output=layer)
spikes = np.ones((3, 1), dtype=np.bool_)
forward = simulate_two_layer(spikes, network)
print(forward.hidden.output_spikes[:, 0])  # [False, True, False]
print(forward.output.membrane_pre_reset[:, 0])  # [0.0, 0.8, 0.4]
print(forward.output.output_spikes[:, 0])  # [False, False, False]
```

Arrays are owned, C-contiguous, read-only snapshots. Each sequence starts from
the network's fixed initial membranes. Invalid shapes raise `ShapeError`;
invalid supplied values or unsupported reset modes raise `ConfigurationError`;
non-finite computed currents or membranes raise `SimulationError`.

### Trained-model persistence

`serialization.save_model(network, directory, force=False)` writes `model.json`
and lossless `parameters.npz`, returning `ModelPaths.metadata` and `.parameters`.
`serialization.load_model(directory)` returns an owned `TwoLayerNetwork` without
reading training evidence, targets, or learning settings. Run `simulate_two_layer`
with the loaded network and the same input to reproduce both layers' traces.
The [schema](plans/SPL03-003.md#trained-model-schema-version-1) strictly validates
eight float64 arrays and their metadata. Invalid or missing artifacts and
overwrite conflicts raise `SerializationError`; direct overwrite requires
`force=True`. I/O failure can leave incomplete files; no crash-atomic pair is
promised. Legacy `save_result`/`load_result` artifacts are unchanged.

### Loss, proposal, and explicit application

Continue from the network and input above:

```python
from spikelab_snn.training import apply_sgd, propose_sgd, rate_loss

current = network
for iteration in range(2):
    proposal = propose_sgd(spikes, current, target_rates=[1.0], learning_rate=0.5)
    print(iteration, proposal.objective.loss, proposal.applied)
    print(proposal.hidden.weight_gradient, proposal.output.weight_gradient)
    current = apply_sgd(proposal)

final_forward = simulate_two_layer(spikes, current)
final_objective = rate_loss(final_forward.output.output_spikes, [1.0])
print(final_objective.loss)  # 0.0
print(final_forward.output.output_spikes[:, 0])  # [True, True, True]
```

The pre-update losses are `1/2` and `2/9`; the extra final inference has loss
zero. Final weights are approximately `1.128264184457218` and
`1.0834365477652739`. The original network remains at `0.8` for both matrices.
Each iteration reinitializes membrane; only weights carry forward.

`rate_loss` accepts strict Boolean `(T,O)` spikes and finite real non-Boolean
targets of exact shape `(O,)`, bounded by `[0,1]`. Learning rate must be finite,
real, non-Boolean, and positive. Supplied object/string/complex target arrays,
implicit reshaping, batching, and hard reset are rejected.

`propose_sgd` snapshots the network and runs forward plus full BPTT together;
there is no external cached-trace argument. Its `.forward`, `.objective`,
`.network`, and `.proposed_network` distinguish observed, original, and candidate
values. `.hidden` and `.output` expose all nine `LayerGradient` arrays:
`surrogate`, `reset_derivative`, `spike_adjoint`, `temporal_adjoint`,
`local_contribution`, `temporal_contribution`, `membrane_adjoint`,
`weight_contributions`, and `weight_gradient`. See the
[field definitions](plans/SPL03-003.md#results-diagnostics-and-ownership) and
[full calculations](worked-examples-0.3.0.md).

`apply_sgd` accepts a package-produced proposal and recomputes both applied
matrices from its original snapshot and recorded gradients. Reapplying the same
proposal returns equal, separately owned networks, not another cumulative
update. The historical proposal always remains `.applied=False`. Computed
non-finite intermediates or weights raise `SimulationError` without a returned
partial update. No operation consumes randomness.

The internal fixed-count application loop validates a positive non-Boolean
update count and streams update records plus a final report; it is not a public
trainer API. EP03-03 exposes the separate configuration and CLI flows below.
Hard-rate loss need not decrease for arbitrary networks or learning rates.

## Training and frozen inference configuration

`config.parse_training_config(mapping)` and `load_training_config(path)` return
an owned `TrainingConfig`; `parse_inference_config(mapping)` and
`load_inference_config(path)` return an owned `InferenceConfig`.
Loaders read TOML. `TrainingConfig.as_dict()` returns the effective configuration
with normalized vectors and explicit zero initial states. Configuration errors,
including unknown/incompatible fields and bad numerical shapes, raise
`ConfigurationError`; no numerical calculation is performed during parsing.

Save this approved two-update fixture as `training.toml`:

```toml
[input]
spikes = [[true], [true], [true]]

[network.hidden]
weights = [[0.8]]
threshold = 1.0
beta = 0.5
reset_mode = "soft"

[network.output]
weights = [[0.8]]
threshold = 1.0
beta = 0.5
reset_mode = "soft"

[training]
mode = "apply"
target_rates = [1.0]
learning_rate = 0.5
updates = 2
```

Only `initial_membrane` may be omitted from each layer, selecting zeros.
When supplied it must be a vector. Threshold and beta accept scalars or vectors;
all numerical values must be finite real non-Booleans. Inputs must be Boolean,
not integer 0/1. No encoder, clock, dataset, batch, or CLI weight overrides are
accepted. Dimensions come from the arrays, not separate configuration fields.

```bash
python -m spikelab_snn train --config training.toml --output artifacts/model --json
```

This performs exactly two applied updates, reporting losses `1/2 -> 2/9 -> 0`
and output spike trains `000 -> 001 -> 111`. Each iteration starts from the fixed
initial membranes. Every update includes original/proposed/applied matrices and
all forward/backward diagnostics. `--output` is optional; it saves the last
iterate to a unique `<epoch_ns>-model` sibling only after successful calculation.
Use the terminal record's `model_directory`, not the requested path.
For a proposal without learning, change `mode` to `"walkthrough"` and remove
`updates`; omit `--output`. Walkthrough reports `applied=false` and zero completed
updates. It does not save or apply a proposal.

Save the inference-only configuration as `input.toml`:

```toml
[input]
spikes = [[true], [true], [true]]
```

```bash
python -m spikelab_snn infer --model artifacts/ACTUAL-RUN-DIRECTORY --config input.toml --json
```

Replace the model path with the emitted `model_directory`. Inference reads only
model parameters and Boolean input; it never reads targets, learning settings,
or training evidence. All initial settings come from the saved model.
The equivalent `spikelab-snn train` and `spikelab-snn infer` commands work.
Omit `--json` for layer/field and time/index tables.

JSON output uses the [versioned diagnostic schema](plans/SPL03-003.md#versioned-json-diagnostic-records):
one walkthrough or inference record, or exactly the requested ordered update
records followed by `complete`. Require both successful exit and the terminal
record; a late failure can leave earlier update records on stdout. No complete
record is emitted on failure. Model output includes `training-evidence.json`
with effective original configuration, environment, count, and initial/final
objective; this is provenance, not a resumable checkpoint. An I/O failure may
leave incomplete artifacts and returns status 4, without claiming rollback.
Configuration/usage errors return 2; numerical errors and a valid inference
input/model width mismatch return 3. Malformed models return 4.

## Encoding

### Rate encoding

```python
from spikelab_snn.encoding import RateEncoder

encoder = RateEncoder(seed=7)
spikes = encoder.encode([0.4, 0.6], timesteps=4)
print(encoder.max_expected_value, encoder.clip)
```

Pass `rng=numpy.random.default_rng(...)` instead of `seed` to inject a local generator. Exactly one is required.

### Linear latency, expected range, and zero policy

```python
from spikelab_snn.encoding import LinearLatencyEncoder, ZeroPolicy

encoder = LinearLatencyEncoder(
    min_expected_value=0.0,
    max_expected_value=5.0,
    zero_policy=ZeroPolicy.LAST,
)
spikes = encoder.encode([2.0, 3.0], timesteps=6)
print(encoder.min_expected_value, encoder.max_expected_value, encoder.zero_policy)
```

The bounds and policy are read-only properties. Bounds default to `0.0` and `1.0`; existing normalized inputs need no changes. Both bounds must be finite real non-boolean values with `min_expected_value < max_expected_value` and a finite representable width. Raw inputs must be finite and inside that inclusive range or `encode` raises `EncodingError`; no clipping or observed-data auto-ranging occurs.

Normalization is `(value - min_expected_value) / (max_expected_value - min_expected_value)`. The example spikes at zero-based indices `[3, 2]`, or one-based steps `[4, 3]`. `zero_policy` acts on normalized zero, the raw minimum: `"none"` (the default) emits no spike there, while `"last"` emits one at the final timestep.

### Reciprocal latency and its policies

```python
from spikelab_snn.encoding import (
    NonPositivePolicy,
    OutOfRangePolicy,
    ReciprocalLatencyEncoder,
)

encoder = ReciprocalLatencyEncoder(
    scale=6,
    non_positive_policy=NonPositivePolicy.NO_SPIKE,
    out_of_range_policy=OutOfRangePolicy.ERROR,
)
spikes = encoder.encode([2.0, 3.0], timesteps=6)
print(encoder.scale, encoder.non_positive_policy, encoder.out_of_range_policy)
```

All encoders return owned `numpy.bool_` arrays shaped `(timesteps, encoded_channels)`. Existing static methods preserve feature count; delta/events emit `2F`, population emits `F*K`, and direct matrices already have `E` columns.

### Direct events and Boolean passthrough

```python
from spikelab_snn.encoding import DirectEncoder, SpikeEvent

events = [SpikeEvent(time_ms=10, channel=0, polarity=1),
          SpikeEvent(time_ms=30, channel=0, polarity=-1)]
event_spikes = DirectEncoder(timestep_ms=10).encode_events(
    events, timesteps=5, channel_count=1
)
same_spikes = DirectEncoder().encode(event_spikes, timesteps=5)
```

Events use nonnegative finite milliseconds, zero-based channels, and integer polarity `1` for ON or `-1` for OFF. They may be unsorted or empty when width is explicit. Channels are feature-major ON/OFF pairs. Events outside `[0, T*dt)` are errors; same-bin arrivals merge. Boolean passthrough requires strict Boolean dtype and exact `T` rows and neither expands nor infers source polarity.

Window validation occurs before bin conversion. An in-window timestamp whose float64 quotient rounds up to `T` belongs to the final bin; an actual timestamp at or beyond `T*dt` is still rejected.

### Adjacent delta

```python
from spikelab_snn.encoding import DeltaEncoder

spikes = DeltaEncoder(delta_threshold=0.5).encode(
    [[2], [2.1], [2.7], [1.9], [2], [2.7]], timesteps=5
)
```

The finite sampled input has shape `(T+1, F)`. Differences `samples[t+1] - samples[t]` emit ON at `>= delta_threshold` and OFF at `<= -delta_threshold`. Output is `(T, 2F)`. Small changes do not accumulate and no silent row is prepended.

### Continuous-arrival Poisson

```python
from spikelab_snn.encoding import PoissonEncoder

encoder = PoissonEncoder(max_rate_hz=10, max_expected_value=5, timestep_ms=1, seed=7)
spikes = encoder.encode([3], timesteps=1000)
```

Exactly one of `seed` or local `rng` is required. Magnitudes are normalized by an optional positive `max_expected_value`, then must lie in `[0,1]`. Arrival rate is `s*max_rate_hz`; independent exponential waits are accumulated in continuous time and binned afterward. Zero rate is silent and no spike is forced. Every call restarts elapsed time at zero but advances the same RNG stream. Read-only properties expose `max_rate_hz`, `timestep_ms`, and `max_expected_value`.

### Gaussian population

```python
from spikelab_snn.encoding import PopulationEncoder, LinearLatencyEncoder

population = PopulationEncoder(
    centers=[1, 2, 3, 4, 5], sigma=1, output=LinearLatencyEncoder()
)
responses = population.responses([3])  # float64 (F, K), not spikes
spikes = population.encode([3], timesteps=6)

separate_widths = PopulationEncoder(
    centers=[0, 1], sigmas=[[0.5, 1], [2, 0.5]], output=LinearLatencyEncoder()
)
expanded = separate_widths.encode([0, 1], timesteps=9)
```

Centers retain their supplied order. Specify either scalar `sigma` or full `(F,K)` `sigmas`; neither supplied means scalar `1.0`. All widths must be positive and finite. Stored centers and widths are owned read-only arrays; `centers`, `sigma`, `sigmas`, and `output` are readable properties.

Output is exactly `LinearLatencyEncoder`, `RateEncoder`, or `PoissonEncoder`. Linear output must use `[0,1]`; stochastic outputs must not renormalize the Gaussian responses, and rate clipping is inapplicable. Population shares the output encoder's advancing RNG. Responses flatten feature-major, so weight column `f*K+k` always represents source feature `f`, supplied center `k`, and that neuron's selected width.

### Competition rank, bursts, and phase

```python
from spikelab_snn.encoding import BurstEncoder, PhaseEncoder, PhaseZeroPolicy, RankOrderEncoder

ranked = RankOrderEncoder().encode([0.2, 0.9, 0.6, 0.4], timesteps=4)
burst = BurstEncoder(
    burst_spikes=4, isi_min_ms=10, isi_max_ms=50, max_expected_value=5, timestep_ms=1
).encode([3], timesteps=100)
phase = PhaseEncoder(
    period_ms=100, max_expected_value=5, timestep_ms=1, zero_policy=PhaseZeroPolicy.PERIOD
).encode([0, 3, 5], timesteps=250)
```

Rank accepts finite signed values. A feature spikes at the count of strictly greater activations; ties share a time and leave rank gaps. A schedule beyond `T` is an error.

Burst and phase accept the same optional magnitude maximum as Poisson and reject values outside normalized `[0,1]`. Burst requires positive integer `burst_spikes`, positive ordered ISI bounds, and starts at zero; magnitude zero has the slowest interval. Phase requires positive `period_ms`: positive magnitude starts at `(1-s)*period_ms` and repeats. Zero policy `none` is silent by default; `period` starts zero magnitude after one full period, never at zero. Generated late events are omitted.

All physical modes require explicit positive `timestep_ms` when encoding. Physical units apply only to encoder scheduling; `beta` and the LIF equations stay per-step. First-spike decoder results remain step indices.

## Network, neuron step, and simulation

### Dense network and reset mode

```python
import numpy as np

from spikelab_snn.network import DenseLIFNetwork
from spikelab_snn.types import ResetMode

network = DenseLIFNetwork(
    weights=np.array([[0.5, 1.5], [-1.0, 2.0]]),
    threshold=[0.1, 0.5],
    beta=0.5,
    reset_mode=ResetMode.HARD,
    initial_membrane=0.0,
)
current = network.project(np.array([[False, True]], dtype=np.bool_))
```

`DenseLIFNetwork` normalizes scalar neuron values to `(output_neurons,)` read-only `float64` vectors. `ResetMode.SOFT` selects subtraction of one threshold instead of reset to zero.

### One LIF step and `LIFStep`

```python
from spikelab_snn.neurons import LIFStep, lif_step

step: LIFStep = lif_step(
    synaptic_current=np.array([1.5, 2.0]),
    previous_membrane=network.initial_membrane,
    beta=network.beta,
    threshold=network.threshold,
    reset_mode=network.reset_mode,
)
print(step.output_spikes)
```

### Complete simulation and `SimulationResult`

```python
from spikelab_snn.simulation import simulate
from spikelab_snn.types import SimulationResult

input_spikes = np.array([[False, True], [True, False]], dtype=np.bool_)
result: SimulationResult = simulate(input_spikes, network)
print(result.output_spikes)
```

`simulate` accepts an optional keyword-only `initial_membrane` override. The returned traces are owned, C-contiguous, and read-only.

A `SimulationResult` can also be constructed for an adapter or test when all five compatible traces are available:

```python
empty_result = SimulationResult(
    input_spikes=np.zeros((1, 2), dtype=np.bool_),
    synaptic_current=np.zeros((1, 2)),
    membrane_pre_reset=np.zeros((1, 2)),
    output_spikes=np.zeros((1, 2), dtype=np.bool_),
    membrane_post_reset=np.zeros((1, 2)),
    metadata={},
)
```

## Decoding

`SpikeCountResult`, `FirstSpikeResult`, and `ParameterSummary` are the immutable return types of the corresponding operations:

```python
from spikelab_snn.decoding import (
    FirstSpikeDecoder,
    FirstSpikeResult,
    ParameterSummary,
    SpikeCountDecoder,
    SpikeCountResult,
    summarize_parameters,
)

counts: SpikeCountResult = SpikeCountDecoder().decode(result.output_spikes)
first: FirstSpikeResult = FirstSpikeDecoder().decode(result.output_spikes)
summary: ParameterSummary = summarize_parameters(network)
print(counts.counts, first.first_spikes, summary.parameters)
```

A decoder reports the lowest-index winner deterministically and retains every tied index in `ties`.

## Configuration

### Load TOML

```python
from spikelab_snn.config import SimulationConfig, load_config

config: SimulationConfig = load_config("examples/handwritten-reciprocal-latency.toml")
print(config.as_dict())
```

### Construct configuration objects

The configuration dataclasses validate the same values accepted by TOML:

```python
from pathlib import Path

from spikelab_snn.config import (
    EncoderConfig,
    EncoderType,
    InputConfig,
    LinearLatencyEncoderConfig,
    OutputConfig,
    RateEncoderConfig,
    ReciprocalLatencyEncoderConfig,
    SimulationConfig,
    SimulationSettings,
)

rate = RateEncoderConfig(seed=7)
linear = LinearLatencyEncoderConfig(
    min_expected_value=0.0, max_expected_value=5.0, zero_policy="last"
)
reciprocal = ReciprocalLatencyEncoderConfig(scale=6)
selected: EncoderConfig = reciprocal
assert selected.type is EncoderType.RECIPROCAL_LATENCY

constructed = SimulationConfig(
    simulation=SimulationSettings(timesteps=6),
    input=InputConfig(values=np.array([2.0, 3.0])),
    encoder=selected,
    network=network,
    output=OutputConfig(
        directory=Path("artifacts/handwritten"),
        save_json=True,
        save_npz=True,
        save_plots=False,
    ),
)
```

`EncoderConfig` includes `RateEncoderConfig`, `LinearLatencyEncoderConfig`, `ReciprocalLatencyEncoderConfig`, `DirectEncoderConfig`, `DeltaEncoderConfig`, `PoissonEncoderConfig`, `PopulationEncoderConfig`, `RankOrderEncoderConfig`, `BurstEncoderConfig`, and `PhaseEncoderConfig`. `EncoderType` is set by the selected class, not by a constructor argument.

`LinearLatencyEncoderConfig` uses the same range defaults and normalized-zero policy as the encoder. Invalid bounds raise `ConfigurationError`. `SimulationConfig.as_dict()` includes both encoder bounds, including defaults; simulation artifacts retain the effective bounds for reproducibility.

New configuration classes use the numerical constructor's settings except that physical resolution belongs to `SimulationSettings(timesteps, timestep_ms=None)`. Stochastic configurations require a seed rather than an RNG object. Reciprocal configuration retains the names `out_of_range` and `non_positive`. Population `output` is a `RateEncoderConfig`, `LinearLatencyEncoderConfig`, or `PoissonEncoderConfig` (`PopulationOutputConfig`); its TOML table accepts only stage type, applicable seed, TTFS zero policy, or Poisson maximum rate.

`InputConfig(values=...)` remains valid; other keyword forms are `samples=...`, `spikes=...`, or `events=tuple[SpikeEvent,...], channel_count=...`. Exactly one payload is required. `kind`, `features`, and `as_dict()` expose its tag, source count (encoded count for spikes), and serialized payload.

```python
from spikelab_snn.config import (
    encoder_seed, encoder_to_dict, input_metadata, parse_config, parse_encoder,
    parse_input, parse_settings, read_config, validate_encoding_input,
)
from spikelab_snn.configured import build_encoder, encode_input, run_config

config = parse_config(read_config("examples/handwritten-delta.toml"))
delta_result = run_config(config)
settings = parse_settings({"timesteps": 2})
payload = parse_input({"samples": [[0], [0.5], [0.25]]})
selection = parse_encoder({"type": "delta", "delta_threshold": 0.5})
width = validate_encoding_input(selection, payload, settings)
encoder = build_encoder(selection, settings)
spikes = encode_input(encoder, payload, settings.timesteps)
print(input_metadata(selection, payload, settings), encoder_to_dict(selection), encoder_seed(selection))
```

`SimulationConfig.validate_input(record)` checks an independent record against its encoder, clock, and network width. `config.input_metadata(record)` describes the fixed channel map and units; omitting the record selects its configured input. Effective configuration includes this metadata, but `parse_config` recomputes it when loading a serialized dictionary. `encoder_seed` includes a population stage's seed. Reuse `build_encoder` with `encode_input` for an advancing stream rather than rebuilding it per record. `run_config` creates one encoder and runs the real network without writing artifacts.

For delta input, metadata also includes `row_alignment = "row k: samples[k] -> samples[k+1] (no leading silent row)"`. This description appears in standalone and simulation reports, saved single/sequential configurations, and human inspection. Other input kinds omit this field.

## Serialization

`save_result` returns `ArtifactPaths`; `load_result` reconstructs a validated `SimulationResult` from `summary.json` and `traces.npz`:

```python
from spikelab_snn.serialization import ArtifactPaths, load_result, save_result

paths: ArtifactPaths = save_result(
    result,
    "artifacts/example",
    configuration={"example": True},
    seed=None,
    force=True,
)
restored = load_result("artifacts/example")
print(paths.summary, restored.output_spikes.shape)
```

Use `save_csv=True` for convenience CSV traces. NPZ remains the lossless trace format.

## Visualization

Install the `viz` extra before importing this module:

```python
from spikelab_snn.visualization import (
    MembraneTrace,
    RasterTrace,
    plot_membrane_traces,
    plot_spike_raster,
)

raster_trace: RasterTrace = "output"
membrane_trace: MembraneTrace = "both"
raster = plot_spike_raster(result, trace=raster_trace)
membrane = plot_membrane_traces(
    result,
    network.threshold,
    trace=membrane_trace,
)
```

Both functions return a Matplotlib `Figure`. Pass `output_path` to save a headless-safe image.

## Shared types

The exported aliases and `Encoder` protocol support typed adapters without changing runtime behavior:

```python
from spikelab_snn.types import (
    ArrayLike,
    Encoder,
    NDArrayFloat,
    ShapeDimension,
    SpikeArray,
)

values: ArrayLike = [0.2, 0.8]
float_values: NDArrayFloat = np.asarray(values, dtype=np.float64)
encoded: SpikeArray = RateEncoder(seed=1).encode(float_values, timesteps=2)
expected_dimension: ShapeDimension = None
encoder: Encoder = RateEncoder(seed=2)
```

`ShapeDimension` uses `None` as a wildcard for a dimension length. `ArrayLike` is NumPy's accepted array-like input type.

## Validation helpers

These boundary helpers are public for callers implementing compatible encoders or adapters:

```python
from spikelab_snn.validation import (
    as_float_array,
    as_spike_array,
    normalize_float_vector,
    validate_finite,
    validate_shape,
    validate_timesteps,
)

steps = validate_timesteps(4)
float_array = as_float_array([0.25, 0.75], name="values", ndim=1)
spike_array = as_spike_array(np.zeros((steps, 2), dtype=np.bool_))
vector = normalize_float_vector(0.5, length=2, name="beta", minimum=0.0, maximum=1.0)
validate_finite(float_array, name="values")
validate_shape(spike_array, (steps, 2), name="spikes")
```

Normalization returns owned arrays. Spike normalization requires an existing boolean dtype and never silently converts integers to spikes.

## Exceptions

Catch `SpikeLabSNNError` when an application treats every expected library failure the same way. Catch a subclass when recovery depends on the failed boundary:

```python
from spikelab_snn.exceptions import (
    ConfigurationError,
    EncodingError,
    SerializationError,
    ShapeError,
    SimulationError,
    SpikeLabSNNError,
)

expected_errors = (
    ConfigurationError,
    ShapeError,
    EncodingError,
    SimulationError,
    SerializationError,
)

try:
    load_config("missing.toml")
except expected_errors as error:
    assert isinstance(error, SpikeLabSNNError)
```

Library calls raise typed exceptions. The CLI maps configuration and usage failures to exit status 2, simulation or validation failures to 3, and serialization failures to 4.
