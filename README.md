# SpikeLab SNN

[![CI](https://github.com/lpborsos/spikelab-snn/actions/workflows/ci.yml/badge.svg)](https://github.com/lpborsos/spikelab-snn/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB.svg)](https://www.python.org/downloads/)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

SpikeLab SNN is a compact, from-scratch spiking neural network simulator designed to make every timestep inspectable.

> **Status:** Preparing the `v0.1.0` release candidate. The core simulator, CLI, executable examples, mathematical verification, and documentation are complete; the candidate tag follows a green cross-platform quality gate.

## Features

- Seeded Bernoulli rate encoding and deterministic linear or reciprocal latency encoding.
- Dense weighted projection with explicit `(output_neurons, input_features)` orientation.
- Vectorized discrete LIF updates with hard or soft reset.
- Immutable, time-major traces for current, membrane state, and output spikes.
- Spike-count and first-spike decoding with explicit tie metadata.
- Validated TOML configuration, CLI execution, JSON/NPZ serialization, optional CSV export, and headless Matplotlib visualization.

## Non-goals

The `v0.1.0` MVP does not include training, recurrent networks, multiple layers, batching, GPU execution, biological-unit modeling, hardware energy measurement, or a generic plugin system. It makes no claim of biological fidelity or general-purpose SNN framework completeness.

## Installation

SpikeLab SNN requires Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev,viz]"
```

On Windows, activate the environment with `.venv\Scripts\activate`.

The optional snnTorch comparison is not part of the core or visualization installation. Install it only when running the separately marked reference tests. The CPU wheel is sufficient; substitute the platform-appropriate PyTorch install when accelerator support is required:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev,reference]"
pytest -m reference tests/reference
```

## Quick start

Rate encoding uses an explicit seed or injected `numpy.random.Generator` and returns a time-major boolean array:

```python
from spikelab_snn.encoding import RateEncoder

spikes = RateEncoder(seed=7, max_expected_value=5.0).encode([2.0, 3.0], timesteps=10)
print(spikes.shape)  # (10, 2)
```

Raw rate values are not restricted to `[0, 1]`. Without `max_expected_value`, values are treated
directly as Bernoulli probabilities and must therefore lie in `[0, 1]`. Supplying
`max_expected_value` maps arbitrary non-negative magnitudes to probabilities by
`p = value / max_expected_value`. Probabilities outside `[0, 1]` raise `EncodingError` unless
clipping is explicitly enabled with `clip=True`.

Latency encoders deterministically emit at most one spike per input channel. The linear encoder normalizes raw values using an explicit expected range; the reciprocal encoder implements the explicit `ceil(scale / value) - 1` timing formula:

```python
from spikelab_snn.encoding import LinearLatencyEncoder, ReciprocalLatencyEncoder

linear_spikes = LinearLatencyEncoder(
    min_expected_value=0.0, max_expected_value=5.0, zero_policy="last"
).encode([2.0, 3.0], timesteps=6)
reciprocal_spikes = ReciprocalLatencyEncoder(
    scale=6,
    non_positive_policy="no_spike",
    out_of_range_policy="error",
).encode([2.0, 3.0], timesteps=6)
```

Linear latency defaults to expected bounds `[0.0, 1.0]`, so normalized inputs still work without
range arguments. Bounds must be finite real non-boolean values with a positive finite width.
Inputs must be finite and inside the inclusive range; violations raise `EncodingError`, with
no clipping or observed-data auto-ranging. Normalization is
`(value - min_expected_value) / (max_expected_value - min_expected_value)`, followed by
round-half-up timing. The example spikes at zero-based indices `[3, 2]`, or one-based steps
`[4, 3]`. `ZeroPolicy` applies to normalized zero, the raw minimum: `"none"` is the default,
while `"last"` spikes at the final timestep.

Reciprocal non-positive and late-spike behavior is explicit through `NonPositivePolicy` and
`OutOfRangePolicy`; no clipping occurs unless `out_of_range_policy="clip"` is selected.

Core validation and immutable dense LIF network configuration are also available:

```python
import numpy as np

from spikelab_snn.decoding import (
    FirstSpikeDecoder,
    SpikeCountDecoder,
    summarize_parameters,
)
from spikelab_snn.network import DenseLIFNetwork
from spikelab_snn.simulation import simulate
from spikelab_snn.types import ResetMode

network = DenseLIFNetwork(
    weights=np.array([[0.5, -0.25], [1.0, 0.75]]),
    threshold=np.array([1.0, 1.5]),
    beta=0.5,
    reset_mode=ResetMode.HARD,
    initial_membrane=0.0,
)

input_spikes = np.array([[True, False], [False, True]], dtype=np.bool_)
result = simulate(input_spikes, network)

print(result.synaptic_current.shape)  # (2 timesteps, 2 output neurons)
print(result.output_spikes)
count_result = SpikeCountDecoder().decode(result.output_spikes)
first_spike_result = FirstSpikeDecoder().decode(result.output_spikes)
parameter_summary = summarize_parameters(network)

print(count_result.counts, count_result.winner, count_result.ties)
print(first_spike_result.first_spikes, first_spike_result.winner, first_spike_result.ties)
print(parameter_summary.parameters)  # {"weights": 4}
print(parameter_summary.hyperparameters)  # {"threshold": 2, "beta": 2}
print(parameter_summary.runtime_state)  # {"membrane_potential": 2}
```

Scalar threshold, beta, and initial membrane values are broadcast across output neurons. Stored network arrays are defensive, C-contiguous `float64` copies exposed as read-only. `simulate(input_spikes, network)` accepts a non-empty, time-major boolean array with shape `(timesteps, input_features)`, runs the configured dense LIF layer in timestep order, and returns a frozen `SimulationResult`. Its owned, read-only traces contain the input spikes, `float64` synaptic current, pre-reset membrane, boolean output spikes, and post-reset membrane. Configuration and shape metadata are exposed through an immutable mapping. An optional per-run `initial_membrane` overrides the network's configured initial state without changing the network. Weights are oriented as `(output_neurons, input_features)` and applied as `W @ X[t]`; positive, zero, and negative weights are supported, with no implicit bias. Invalid shapes raise `ShapeError`; non-finite or out-of-range configuration values raise `ConfigurationError`.

Load the same validated model from TOML without editing source code:

```python
from spikelab_snn.config import load_config

config = load_config("examples/handwritten-reciprocal-latency.toml")
print(config.simulation.timesteps)
print(config.encoder.type)
print(config.network.weights)
```

`load_config` accepts the `simulation`, `input`, `encoder`, `network`, and `output` tables shown
in the three `examples/handwritten-*.toml` configurations. Encoder types are `rate`,
`linear_latency`, and `reciprocal_latency`; each accepts only its own settings. Missing fields,
unknown fields, invalid enum values, invalid arrays, malformed TOML, and file errors raise
`ConfigurationError` with the configuration path and relevant field context. Loaded input and
network arrays are owned, read-only `float64` values.

Serialize a completed result as human-readable metadata and lossless traces:

```python
from spikelab_snn.encoding import ReciprocalLatencyEncoder
from spikelab_snn.serialization import load_result, save_result

encoder = ReciprocalLatencyEncoder(
    scale=config.encoder.scale,
    non_positive_policy=config.encoder.non_positive,
    out_of_range_policy=config.encoder.out_of_range,
)
configured_result = simulate(
    encoder.encode(config.input.values, config.simulation.timesteps),
    config.network,
)
paths = save_result(
    configured_result,
    config.output.directory,
    configuration=config.as_dict(),
)
restored_result = load_result(config.output.directory)
```

`save_result` writes `summary.json` and authoritative `traces.npz`; `save_csv=True` additionally writes convenience CSV files for input spikes, output spikes, and pre/post-reset membrane traces. The JSON contains the reproducible configuration, seed, every trace shape, spike counts, first-spike times, and package version without duplicating trace arrays. Existing targets raise `SerializationError` unless `force=True`. `load_result` requires matching JSON and NPZ artifacts, validates their metadata, shapes, dtypes, and finite numerical values, and always loads NumPy data with `allow_pickle=False`.

Render headless-safe raster and membrane plots with the optional visualization extra:

```python
from spikelab_snn.visualization import plot_membrane_traces, plot_spike_raster

plot_spike_raster(
    configured_result,
    trace="input",
    output_path="artifacts/handwritten/raster_input.png",
)
plot_spike_raster(
    configured_result,
    trace="output",
    output_path="artifacts/handwritten/raster_output.png",
)
plot_membrane_traces(
    configured_result,
    config.network.threshold,
    trace="both",
    output_path="artifacts/handwritten/membrane.png",
)
```

Raster plots use timestep on the horizontal axis and input channel or output neuron on the vertical axis. `plot_membrane_traces` accepts a scalar or one threshold per output neuron and can plot `"pre_reset"`, `"post_reset"`, or `"both"` with explicit trace labels. Both functions return a Matplotlib `Figure`, optionally create parent directories and save PNG output, and leave simulation traces and thresholds unchanged. Importing `spikelab_snn` does not import Matplotlib; install `spikelab-snn[viz]` before importing `spikelab_snn.visualization`.

Advance one timestep by passing the network's normalized LIF parameters and the previous post-reset membrane:

```python
from spikelab_snn.neurons import lif_step

step = lif_step(
    synaptic_current=result.synaptic_current[0],
    previous_membrane=network.initial_membrane,
    beta=network.beta,
    threshold=network.threshold,
    reset_mode=network.reset_mode,
)

print(step.membrane_pre_reset)
print(step.output_spikes)
print(step.membrane_post_reset)
```

The update order is `U_pre = beta * U_previous_post + I`, followed by the inclusive threshold comparison `U_pre >= threshold`. Hard reset sets a firing neuron's membrane to zero. Soft reset subtracts exactly one threshold, so each neuron emits at most one boolean spike in a timestep even when its post-reset membrane remains above threshold. `lif_step` is vectorized across neurons and does not mutate its input arrays.

Package and CLI metadata remain available:

```bash
python -c "import spikelab_snn; print(spikelab_snn.__version__)"
spikelab-snn --help
```

## Command line

The installed `spikelab-snn` command and `python -m spikelab_snn` expose the same interface:

```bash
spikelab-snn demo handwritten
spikelab-snn demo handwritten --encode rate
spikelab-snn encode rate --values 0.1 0.8 --timesteps 6 --seed 7
spikelab-snn encode latency --method reciprocal --scale 6 --values 2 3 --timesteps 6
spikelab-snn encode latency --method linear --min-expected-value 0 --max-expected-value 5 --zero-policy last --values 2 3 --timesteps 6
spikelab-snn demo handwritten --encode linear-latency
spikelab-snn simulate --config examples/handwritten-rate.toml
spikelab-snn simulate --config examples/handwritten-linear-latency.toml
spikelab-snn simulate --config examples/handwritten-reciprocal-latency.toml
spikelab-snn inspect --result <artifact-directory-printed-by-simulate>
```

Successful commands use descriptive ASCII tables by default. Timeline tables transpose the
time-major arrays for presentation only: each `S<sample>-T<timeline>` row shows one input value,
its input spike timeline, the corresponding output timeline, spike count, and first-spike time.
Single simulations place settings and full artifact paths in separate tables. Sequential human
output streams every sample into one timeline table, lists artifact filenames only on the first
row for each sample, and prints the artifact root once in the run summary. Add `--json` to any
leaf command for undecorated machine-readable output.

Both encoding families are available. The standalone `encode rate` and `encode latency` commands
stop after producing input spike timelines. Simulation commands also accept
`--encode rate|linear-latency|reciprocal-latency`; `temporal` is an alias for reciprocal latency.
The override applies to the complete network simulation, including sequential datasets, reports,
and serialized configuration metadata.

Mode-specific options remain explicit: use `--seed`, `--max-expected-value`, and `--clip` for
rate encoding; `--min-expected-value`, `--max-expected-value`, and `--zero-policy` for linear
latency; and `--scale`, `--out-of-range`, and `--non-positive` for reciprocal latency.
On `simulate` and `demo handwritten`, options without `--encode`, or options belonging to a
different mode, are rejected. When a rate override has no command-line or configured seed, the
CLI generates a 128-bit seed from operating-system entropy, reports it, and stores it in artifact
metadata. Supplying that seed reproduces the same rate encoding. A reciprocal-latency override
still requires `--scale` when the underlying configuration does not provide one.

The standalone `encode latency --method linear` command defaults to bounds `0.0` and `1.0`.
For `simulate --encode linear-latency` and `demo handwritten --encode linear-latency`, omitted
bounds retain the underlying linear configuration or preset values; changing only one bound
does not reset the other. Switching a non-linear configuration to linear latency starts from
the `[0.0, 1.0]` defaults before applying supplied bounds. Both effective bounds are serialized.

Rate simulation settings tables show the effective `Max expected value`. Linear-latency settings
tables show both `Min expected value` and `Max expected value`, including values loaded from
configuration or supplied through CLI overrides.

The handwritten command provides complete simulation presets: reciprocal latency (also selected
by `temporal`) uses `[2,3]` with scale 6, while rate uses `[0.4,0.6]` with seed 7. Linear latency
uses raw `[2,3]` with range `[0,5]` and `zero_policy="last"`. Supplying only `--encode` is sufficient for
every handwritten encoder mode.

The handwritten demo runs without files or network access. `--output <directory>` saves its JSON
and NPZ artifacts; select formats explicitly with `--save-json`, `--save-npz`, or `--save-csv`.
Configured simulations use their `[output]` directory as a run-name template and accept `--csv`
for additional trace CSV files. Each artifact-producing CLI invocation atomically allocates a
sibling named `<epoch-nanoseconds>-<run-name>`, and the emitted artifact paths identify that
directory.

Process independent static vectors sequentially by replacing the configured `[input].values` for one invocation:

```bash
spikelab-snn simulate --config examples/sequential.toml \
  --inputs-json '[[2, 3], [4, 5], [6, 7]]' --json
spikelab-snn simulate --config examples/sequential.toml --inputs-file samples.json
produce-samples | spikelab-snn simulate \
  --config examples/sequential.toml --inputs-file - --json
```

The bundled [`examples/sequential.toml`](examples/sequential.toml) is ready to use and writes each invocation's JSON and NPZ sample artifacts to a unique directory such as `artifacts/1788100000000000000-sequential`. Consecutive runs never replace or block on an earlier run.

`--inputs-json` accepts a JSON array of vectors. `--inputs-file` selects `.json`,
case-insensitive `.jsonl`, or `-` for JSON Lines on standard input. Every source is consumed and
encoder-validated in full before the first sample is simulated, emitted, or persisted; a bad
later vector therefore produces no partial table, JSON Lines, manifest, or sample artifacts.
After validation, dataset `--json` output contains one flushed sample record followed by one
completion summary. Each sample starts from the configured initial membrane; a rate encoder
keeps one seeded local random stream across samples. Requested JSON, NPZ, or CSV artifacts are
written below the allocated run directory as `samples/NNNNNN/` with an append-only
`manifest.jsonl`. The manifest header and completion summary include `artifact_directory`.

Handled usage and configuration errors exit with status 2, simulation or validation errors with status 3, and serialization errors with status 4.

## Executable examples and benchmark

Run the checked-in examples from the repository root after installing the package:

```bash
python -m spikelab_snn simulate --config examples/handwritten-rate.toml
python -m spikelab_snn simulate --config examples/handwritten-linear-latency.toml
python -m spikelab_snn simulate --config examples/handwritten-reciprocal-latency.toml
python examples/rate_encoding.py
python examples/reset_comparison.py
python examples/inhibitory_weight.py
```

The examples cover complete network simulations for all three encoders, standalone seeded rate
encoding, hard versus soft reset, and a negative inhibitory weight. CI executes each command.

Run the non-gating representative benchmark separately:

```bash
python benchmarks/benchmark_dense_lif.py
```

Its default workload uses 100 inputs, 100 outputs, 1,000 timesteps, five repeats, and a local seed. The JSON output includes dimensions, timing measurements, an output checksum, and environment versions. [`benchmarks/results.md`](benchmarks/results.md) records an observed run; it is context rather than a performance threshold.

## Handwritten example

[`examples/handwritten-reciprocal-latency.toml`](examples/handwritten-reciprocal-latency.toml)
records the corrected two-input, two-neuron reference configuration. Reciprocal latency encoding
maps values `[2, 3]` with `scale = 6` onto the time-major input spikes

```text
[[0, 0],
 [0, 1],
 [1, 0],
 [0, 0],
 [0, 0],
 [0, 0]]
```

Weights use the standard `(output_neurons, input_features)` orientation:

```text
W = [[ 0.5, 1.5],
     [-1.0, 2.0]]
```

Therefore each timestep uses `I[t] = W @ X[t]`; rows select output neurons and columns select input features. This corrects the orientation ambiguity in the original handwritten notes rather than transposing spike trains or weights at runtime.

The simulator then applies leak to the previous **post-reset** membrane before integrating the current:

```text
U_pre[t]  = beta * U_post[t-1] + I[t]
S[t]      = U_pre[t] >= theta
U_post[t] = where(S[t], 0, U_pre[t])  # hard reset
```

The original notes described leak after the step. That convention shifts membrane-trace timing; for this input it still produces the same output spike trains:

```text
node_A = [0, 1, 1, 0, 0, 0]
node_B = [0, 1, 0, 0, 0, 0]
counts = [2, 1]
```

`pytest tests/golden/test_handwritten.py` verifies the encoded inputs, synaptic currents, pre-reset membranes, output spikes, and post-reset membranes against explicit expected arrays at every timestep.

## Architecture

```text
configuration / encoded spikes
              |
              v
  dense projection -> LIF layer -> immutable trace
                                      |
                                      +-> decoders
                                      +-> serializers
                                      +-> visualizations
```

See `docs/architecture.md` for boundaries and dependency direction, `docs/math-spec.md` for normative numerical behavior, and `docs/project-management/PRD.md` for product scope and acceptance criteria.

## Documentation

- [`docs/math-spec.md`](docs/math-spec.md): normative equations, indexing, shapes, dtypes, and edge policies.
- [`docs/architecture.md`](docs/architecture.md): component boundaries, data flow, serialization, extension points, and dependency direction.
- [`docs/public-api.md`](docs/public-api.md): minimal examples for every supported Python API.
- [`docs/verification.md`](docs/verification.md): golden-example calculation, equation-to-test mapping, reference-test scope, and reproducibility.
- [`docs/glossary.md`](docs/glossary.md): project terminology and mathematical symbols.
- [`docs/limitations.md`](docs/limitations.md): model, capability, numerical, and interpretation limits.

## Development

Format Python and Markdown sources before running the quality gate:

```bash
ruff format .
mdformat .
```

Run the complete quality gate:

```bash
ruff format --check .
mdformat --check .
ruff check .
mypy src/spikelab_snn
pytest -m "not reference" --cov=spikelab_snn --cov-fail-under=90
python -m build
```

The required gate excludes external reference libraries. CI runs `pytest -m reference tests/reference` in a separate job with the `reference` extra installed; [`docs/verification.md`](docs/verification.md) records the aligned conventions and known differences.

## Limitations

SpikeLab SNN is an unbatched, feedforward, fixed-weight educational simulator built around a simplified discrete LIF neuron. It has no training, biological unit system, hardware energy measurement, continuous-time solver, or multi-spike-per-step representation. See [`docs/limitations.md`](docs/limitations.md) for the complete scope and reproducibility constraints.

## License

Licensed under the Apache License 2.0. See `LICENSE`.

## References and acknowledgments

The production simulator is an original NumPy implementation. The following materials informed its numerical vocabulary, packaging, tests, and optional comparison strategy:

- [NumPy documentation](https://numpy.org/doc/stable/) for array semantics, random generators, matrix multiplication, and NPZ persistence.
- [Python Packaging User Guide](https://packaging.python.org/) for the `pyproject.toml` package layout and distribution workflow.
- [pytest documentation](https://docs.pytest.org/) for test organization, markers, and fixtures.
- [snnTorch documentation and tutorials](https://snntorch.readthedocs.io/) as conceptual background and an optional external comparison target. snnTorch does not define SpikeLab SNN's equations or runtime behavior.

The normative conventions, including time-major arrays, update order, inclusive threshold comparison, and reset semantics, are defined in [`docs/math-spec.md`](docs/math-spec.md).
