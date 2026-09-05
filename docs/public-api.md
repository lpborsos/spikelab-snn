# Public API examples

This page gives one minimal use of each supported Python API. Imports from names beginning with an underscore are internal. The CLI module is documented through `spikelab-snn --help`; its parser helpers are not library APIs.

## Package metadata

```python
import spikelab_snn

print(spikelab_snn.__version__)
```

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

All encoders return an owned `numpy.bool_` array with shape `(timesteps, input_features)`.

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

`RateEncoderConfig`, `LinearLatencyEncoderConfig`, and `ReciprocalLatencyEncoderConfig` are the members of the `EncoderConfig` type alias. `EncoderType` is set from the selected configuration class rather than passed by the caller.

`LinearLatencyEncoderConfig` uses the same range defaults and normalized-zero policy as the encoder. Invalid bounds raise `ConfigurationError`. `SimulationConfig.as_dict()` includes both encoder bounds, including defaults; simulation artifacts retain the effective bounds for reproducibility.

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
