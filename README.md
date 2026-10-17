# SpikeLab SNN

[![CI](https://github.com/lpborsos/spikelab-snn/actions/workflows/ci.yml/badge.svg)](https://github.com/lpborsos/spikelab-snn/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB.svg)](https://www.python.org/downloads/)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

SpikeLab SNN is a compact, from-scratch spiking neural network simulator designed to make every timestep inspectable. Its guiding pillar is **to perform mathematical simulation or inference and training of spiking neural networks at its most simple basic form to demonstrate understanding of the mathematics**.

> **Status:** The `v0.2.0` encoding release is complete, as confirmed by the maintainer on 2026-10-12. The original LIF and three encoder conventions are preserved. Tagging and publication are separate release actions.

Unreleased EP03-02/03 now provide the [two-layer Python numerical path](docs/public-api.md#two-layer-frozen-forward) and [training/inference TOML and CLI flows](docs/public-api.md#training-and-frozen-inference-configuration): frozen forward traces, explicit surrogate BPTT, non-mutating proposals, applied SGD, and lossless trained-model save/load. The approved two-update fixture reaches zero hard-rate loss and reproduces both layers after fresh-process reload. This is not a `0.3.0` release.

## Features

- Bernoulli rate, linear/reciprocal latency, direct events or Boolean spikes, adjacent delta, continuous-arrival Poisson, Gaussian population, rank-order, burst, and phase encoding.
- Explicit raw features `F` versus encoded channels `E`; weights have shape `(output_neurons, E)`.
- Vectorized discrete LIF updates with hard or soft reset.
- Immutable, time-major traces for current, membrane state, and output spikes.
- Spike-count and first-spike decoding with explicit tie metadata.
- Validated TOML configuration, CLI execution, JSON/NPZ serialization, optional CSV export, and headless Matplotlib visualization.
- Independent sampled/event/spike dataset records, complete input prevalidation, and advancing local RNG streams.
- Optional physical encoder timing in milliseconds; no implicit physical timestep or change to per-step LIF decay.

## Non-goals

The `v0.2.0` release does not include training, recurrent networks, multiple layers, batching, GPU execution, biological-unit membrane modeling, hardware energy measurement, or a generic plugin system. It makes no claim of biological fidelity or general-purpose SNN framework completeness.

## Learning roadmap

Each extension must explain a mathematical principle with the smallest complete worked example: explicit equations, state transitions, intermediate values, and independently checkable results. A weight update may be real training without requiring a training framework, large dataset, or performance benchmark.

- **[0.3.0: training fundamentals](docs/project-management/PRD-0.3.0.md).** The smallest multilayer SNN and short sequence that demonstrate gradient propagation between layers and through time, a defined surrogate derivative, plain gradient descent, and inference with the resulting weights.
- **[0.4.0: local learning and neuron behavior](docs/project-management/PRD-0.4.0.md).** Separate demonstrations of Hebbian learning, pair-based STDP, reward-modulated STDP, adaptive thresholds, refractory periods, and delayed recurrent connections, including gradients for feedback weights.
- **0.5.0: deferred.** Data adapters, alternative backends, conversion, and hardware export are optional ideas, not planned completion requirements.

The `0.3.0` numerical core, application/persistence, executable teaching inventory, and focused regressions are implemented. The maintainer authorized `0.3.0` candidate metadata and format-only repair of the review notes; [the release ledger](docs/plans/SPL03-032.md) records verification. Current platform CI and the final maintainer completion decision remain required. The maintainer will handle commit/push and CI. `0.4.0` remains future scope and the intended completion point: an inspectable mathematical foundation for from-scratch SNN inference and learning. It may inform future nanoSpikeGPT (a spiking version of NanoGPT) and cyberspike (learning from real pcap data to detect malicious network activity), but neither application, its data pipeline, nor production suitability is a deliverable here.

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

## Executable training walkthroughs (unreleased)

After installing this checkout as above, run these commands from the repository
root. They import the installed public package without `PYTHONPATH` or `sys.path`
adjustments. The [Python example](examples/training_walkthrough.py) connects
explicit expected arithmetic to the public numerical operations:

```bash
python examples/training_walkthrough.py
python -m spikelab_snn train --config examples/training-one-step.toml
python -m spikelab_snn train --config examples/training-bptt.toml
python -m spikelab_snn train --config examples/training-one-update.toml
python -m spikelab_snn train --config examples/training-repeated.toml
```

See the [written derivations and inventory](docs/worked-examples-0.3.0.md#executable-inventory)
for intermediate values and the [configuration contract](docs/public-api.md#training-and-frozen-inference-configuration).

| Configuration                                                   | Mode and completed updates | Expected result                                                                                                                                                                                     |
| --------------------------------------------------------------- | -------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [`training-one-step.toml`](examples/training-one-step.toml)     | `walkthrough`, 0           | Hidden/output spikes `1`/`0`, loss `1/2`; gradients `(-2/9, -4/9)` propose `(4/3, 7/6)` without changing weights `(1, 1/2)`.                                                                        |
| [`training-bptt.toml`](examples/training-bptt.toml)             | `walkthrough`, 0           | Hidden/output spikes `010`/`000`, loss `1/2`; gradients approximately `(-0.360904114639, -0.251374421296)` propose `(0.980452057319, 0.925687210648)` without changing `(0.8, 0.8)`.                |
| [`training-one-update.toml`](examples/training-one-update.toml) | `apply`, 1                 | Apply the standalone one-step proposal: weights `(4/3, 7/6)`, final hidden/output spikes `1`/`1`, loss `1/2 -> 0`.                                                                                  |
| [`training-repeated.toml`](examples/training-repeated.toml)     | `apply`, exactly 2         | A separate three-step model: hidden spikes `010 -> 011 -> 111`, output spikes `000 -> 001 -> 111`, losses `1/2 -> 2/9 -> 0`; final weights approximately `(1.128264184457218, 1.0834365477652739)`. |
| [`trained-inference.toml`](examples/trained-inference.toml)     | Frozen inference, 0        | With the saved two-update model, both layers spike `111`; no target, loss calculation, surrogate, or update is requested.                                                                           |

Spikes here are time-ordered Boolean trains rendered as `0`/`1`, not integer TOML
inputs. Both layers use threshold `1`, beta `1/2`, soft reset, and zero initial
state before every run. Only weights carry between updates. Rounded displays are
not continuation weights; this fixture's loss decrease is not a convergence guarantee.

### Save and reload in a fresh process

These Bash commands save the two-update model, extract its actual directory from
the successful terminal JSON record, and launch a separate inference process:

```bash
mkdir -p artifacts
python -m spikelab_snn train --config examples/training-repeated.toml --output artifacts/trained-model --json > artifacts/training-report.jsonl &&
MODEL_DIRECTORY="$(python -c 'import json; from pathlib import Path; rows = [json.loads(line) for line in Path("artifacts/training-report.jsonl").read_text().splitlines()]; final = rows[-1]; assert final["kind"] == "complete" and final["updates_completed"] == 2; print(final["model_directory"])')" &&
python -m spikelab_snn infer --model "$MODEL_DIRECTORY" --config examples/trained-inference.toml --json
```

The CLI allocates a unique `<epoch_ns>-trained-model` sibling, not the literal
requested directory. `model.json` and `parameters.npz` preserve actual computed
weights and fixed settings; `training-evidence.json` is provenance, not an inference
dependency. Inference `forward` should reproduce training `complete.final_forward`
for **both** layers: input spikes, currents, pre-reset membranes, output spikes,
and post-reset membranes. Saved parameter bits and Boolean arrays are exact;
same-environment replay with identical operation order is exact. See the
[tolerance policy](docs/math-spec.md#approved-teaching-evidence-and-tolerances)
for cross-environment comparisons.

For a Python-created model, choose a new, nonexistent output directory:

```bash
python examples/training_walkthrough.py --output artifacts/python-trained-model
python -m spikelab_snn infer --model artifacts/python-trained-model --config examples/trained-inference.toml
```

Add `--json` to any training command for structured diagnostics. Walkthrough emits
one record with `proposal.applied=false` and `updates_completed=0`; it never saves
or applies its proposal. Apply emits one record per update followed by `complete`;
require successful exit and that terminal record. Inference emits one
`inference` record with zero updates and no objective.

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

`load_config` accepts the `simulation`, `input`, `encoder`, `network`, and `output` tables shown in `examples/handwritten-*.toml`. Each encoder accepts only its own settings. Input selects exactly one of `values`, `samples`, `events` with `channel_count`, or Boolean `spikes`. Missing or unknown fields, invalid enums/arrays, malformed TOML, and file errors raise `ConfigurationError` with source context. Stored arrays are owned and read-only; numeric inputs use `float64`, spikes use `bool`.

Serialize a completed result as human-readable metadata and lossless traces:

```python
from spikelab_snn.configured import run_config
from spikelab_snn.serialization import load_result, save_result

configured_result = run_config(config)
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

Append `--help` at any command level for grouped options, accepted choices and aliases, numeric bounds, units, input schemas, and examples:

```bash
spikelab-snn --help
spikelab-snn encode --help
spikelab-snn encode population --help
spikelab-snn demo handwritten --help
spikelab-snn simulate --help
spikelab-snn inspect --help
python benchmarks/benchmark_dense_lif.py --help
```

Encoder help labels which modes accept each option; irrelevant options remain errors. Defaults in parameter descriptions apply only when no configured value resolves. `--encode MODE` lists canonical names and maps every accepted alias rather than leaving `MODE` unexplained.

Successful commands use ASCII tables; `--json` produces undecorated machine-readable output. Timeline presentation transposes arrays only for display. Expanded inputs use explicit `feature[i].ON`, `feature[i].OFF`, or `feature[i].center[j]` labels in an input table separate from output-neuron timelines. Already-binned columns use identity `channel[i]` labels and do not invent source features. First-spike times remain zero-based step indices.

Every canonical encoder is available as `encode MODE --config FILE` or through explicit CLI input and parameters. `encode latency --method linear|reciprocal` remains supported. Simulation accepts `--encode MODE`; `linear`, `linear-latency`, `reciprocal`, `reciprocal-latency`, and `temporal` retain their aliases.

| Mode                 | Method-specific CLI settings                                                         |
| -------------------- | ------------------------------------------------------------------------------------ |
| `rate`               | `--seed`, optional `--max-expected-value`, `--clip` / `--no-clip`                    |
| `linear_latency`     | `--min-expected-value`, `--max-expected-value`, `--zero-policy` (`none` or `last`)   |
| `reciprocal_latency` | `--scale`, `--out-of-range`, `--non-positive`                                        |
| `direct`             | `--events-json` with `--channel-count`, or `--spikes-json`                           |
| `delta`              | `--samples-json`, `--delta-threshold`                                                |
| `poisson`            | `--seed`, `--max-rate-hz`, optional `--max-expected-value`                           |
| `population`         | `--centers`, either `--sigma` or `--sigmas-json`, `--output-encoder`                 |
| `rank_order`         | No method-specific settings                                                          |
| `burst`              | `--burst-spikes`, `--isi-min-ms`, `--isi-max-ms`, optional `--max-expected-value`    |
| `phase`              | `--period-ms`, `--zero-policy` (`none` or `period`), optional `--max-expected-value` |

Population output is exactly `linear_latency`, `rate`, or `poisson`. Its separate settings are `--output-zero-policy`, `--output-seed`, and `--output-max-rate-hz`, accepted only by their applicable stage. Gaussian width defaults to scalar `1.0`; `--sigmas-json` is an exact `(F, K)` matrix, not a broadcast vector.

Explicit CLI values override TOML values. Omitted fields retain their configured values within the same mode, without repeating `--encode`. Mode switches discard old encoder settings, then apply defaults and require missing mandatory fields. `--no-clip` reverses configured clipping. For optional-magnitude methods, `--normalized` clears `max_expected_value`; it is not applicable to fixed-range TTFS or population responses. Supplying a width form replaces the other configured form, but explicitly passing both is an error. Irrelevant flags are rejected rather than ignored.

Static methods use `--values`. Delta consumes `(T+1, F)` samples and emits `T` transitions with no leading silent row. ON/OFF expansion is feature-major, ON first. Population emits `E=F*K` columns in feature-major center order. Weights must explicitly match `E`; they are never replicated and polarity does not assign weight signs.

`--timesteps` controls output rows. `--timestep-ms` is required for events, Poisson, burst, phase, and population-Poisson. It has no default. An event at `time_ms` uses bin `floor(time_ms / timestep_ms)` in the half-open window `[0, T*dt)`. Boolean collisions merge. LIF `beta` is still per-step, not converted from a time constant.

```bash
spikelab-snn encode delta --samples-json '[[0],[0.5],[0.25]]' --delta-threshold 0.5 --timesteps 2 --json
spikelab-snn encode direct --events-json '[{"time_ms":10,"channel":0,"polarity":1}]' --channel-count 1 --timestep-ms 10 --timesteps 5 --json
spikelab-snn encode poisson --values 3 --max-expected-value 5 --max-rate-hz 10 --seed 7 --timestep-ms 1 --timesteps 1000 --json
spikelab-snn encode population --config examples/handwritten-population-linear-latency.toml --sigmas-json '[[0.5,1,2,1,0.5]]' --json
spikelab-snn simulate --config examples/handwritten-delta.toml --delta-threshold 0.75 --json
spikelab-snn simulate --config examples/handwritten-phase.toml --values 0 --zero-policy period --json
spikelab-snn demo handwritten --encode direct --direct-input spikes --json
spikelab-snn demo handwritten --encode population --output-encoder poisson --json
```

The demo contains complete installed presets for every mode and population output. Existing rate uses `[0.4,0.6]`, seed `7`; linear uses raw `[2,3]`, range `[0,5]`, zero policy `last`; reciprocal uses `[2,3]`, scale `6`. A stochastic simulation mode/stage switch without a supplied seed generates and reports a 128-bit local seed. Standalone encoding and TOML require the stochastic seed explicitly.

The handwritten demo runs without files or network access. `--output <directory>` saves its JSON
and NPZ artifacts; select formats explicitly with `--save-json`, `--save-npz`, or `--save-csv`.
Configured simulations use their `[output]` directory as a run-name template and accept `--csv`
for additional trace CSV files. Each artifact-producing CLI invocation atomically allocates a
sibling named `<epoch-nanoseconds>-<run-name>`, and the emitted artifact paths identify that
directory.

Process independent records sequentially by replacing the configured input payload for one invocation:

```bash
spikelab-snn simulate --config examples/sequential.toml \
  --inputs-json '[[2, 3], [4, 5], [6, 7]]' --json
spikelab-snn simulate --config examples/sequential.toml --inputs-file samples.json
produce-samples | spikelab-snn simulate \
  --config examples/sequential.toml --inputs-file - --json
```

The bundled [`examples/sequential.toml`](examples/sequential.toml) is ready to use and writes each invocation's JSON and NPZ sample artifacts to a unique directory such as `artifacts/1788100000000000000-sequential`. Consecutive runs never replace or block on an earlier run.

`--inputs-json` accepts an array of static vectors or explicitly tagged records. `--inputs-file` selects `.json`, case-insensitive `.jsonl`, or `-` for stdin JSONL. Each record is a complete example, not a row in a continuous stream. Non-static records carry `samples`, `events` plus `channel_count`, or Boolean `spikes`.

Every record is parsed and encoder-validated before any simulation, output, or artifact allocation. A bad later record produces no partial table, JSON Lines, manifest, or sample artifact. Membrane state, sampled differences, and physical origins reset per record; the one local stochastic generator advances across records. Dataset replay requires the complete ordered source plus its initial seed, not a later sample's seed alone.

```bash
spikelab-snn simulate --config examples/handwritten-delta.toml \
  --inputs-json '[{"samples":[[2],[2.1],[2.7],[1.9],[2],[2.7]]},{"samples":[[0],[0],[0],[0],[0],[0]]}]' --json
spikelab-snn simulate --config examples/handwritten-direct-events.toml \
  --inputs-json '[{"events":[],"channel_count":1},{"events":[{"time_ms":10,"channel":0,"polarity":1}],"channel_count":1}]' --json
spikelab-snn simulate --config examples/handwritten-direct-spikes.toml \
  --inputs-json '[{"spikes":[[false,false],[true,false],[false,false],[false,true],[false,false]]}]' --json
spikelab-snn simulate --config examples/handwritten-population-rate.toml --inputs-json '[[3],[3]]' --json
spikelab-snn simulate --config examples/handwritten-population-linear-latency.toml --inputs-json '[[3],[4]]' --json
spikelab-snn simulate --config examples/handwritten-population-poisson.toml --inputs-json '[[3],[3]]' --json
```

Dataset JSON Lines contain flushed sample reports and one completion summary. Requested files use `samples/NNNNNN/` below the allocated run directory, with an append-only `manifest.jsonl`. Metadata includes each complete effective input, encoder/stage settings, channel map, optional clock, dimensions, seed, and version. The five-array NPZ contract is unchanged.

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

The thirteen complete handwritten configurations cover the original three encoders, both direct payloads, delta, Poisson, all three population outputs, rank-order, burst, and phase. New files are named `handwritten-direct-events.toml`, `handwritten-direct-spikes.toml`, `handwritten-delta.toml`, `handwritten-poisson.toml`, `handwritten-population-linear-latency.toml`, `handwritten-population-rate.toml`, `handwritten-population-poisson.toml`, `handwritten-rank-order.toml`, `handwritten-burst.toml`, and `handwritten-phase.toml`. Run each with `simulate --config examples/FILE --json`; CI executes every file. The Python examples retain standalone seeded rate encoding, hard/soft reset, and inhibitory-weight evidence.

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

See `docs/architecture.md` for current boundaries, `docs/math-spec.md` for normative behavior, and [`PRD-0.3.0`](docs/project-management/PRD-0.3.0.md) for the current candidate's scope. [`PRD-0.2.0`](docs/project-management/PRD-0.2.0.md) preserves the fixed-weight encoding release scope. The original [`PRD.md`](docs/project-management/PRD.md) preserves the core plan and links later release requirements; it does not override their release-specific scope.

## Documentation

- [`docs/math-spec.md`](docs/math-spec.md): normative equations, indexing, shapes, dtypes, and edge policies.
- [`docs/architecture.md`](docs/architecture.md): component boundaries, data flow, serialization, extension points, and dependency direction.
- [`docs/public-api.md`](docs/public-api.md): minimal examples for every supported Python API.
- [`docs/verification.md`](docs/verification.md): golden-example calculation, equation-to-test mapping, reference-test scope, and reproducibility.
- [`docs/glossary.md`](docs/glossary.md): project terminology and mathematical symbols.
- [`docs/limitations.md`](docs/limitations.md): model, capability, numerical, and interpretation limits.
- [`docs/worked-examples-0.3.0.md`](docs/worked-examples-0.3.0.md): approved multilayer training, temporal gradients, SGD, and frozen-inference calculations; [EP03-02 evidence](docs/plans/SPL03-012.md) records numerical implementation and [EP03-03 evidence](docs/plans/SPL03-021.md) records CLI/model delivery.
- [`docs/worked-examples-0.4.0.md`](docs/worked-examples-0.4.0.md): complete proposed local-learning and neuron-state calculations.
- [`docs/worked-recurrence-0.4.0.md`](docs/worked-recurrence-0.4.0.md): complete proposed recurrent forward, gradient, weight-update, and inference calculations.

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

SpikeLab SNN is an unbatched, feedforward educational simulator. Its unreleased learning path is limited to two soft-reset dense layers, the approved surrogate, and plain SGD. It has no biologically calibrated membrane model, hardware energy measurement, continuous-time LIF solver, or multi-spike-per-step representation. Encoder-only milliseconds and Hz do not change these limits. See [`docs/limitations.md`](docs/limitations.md).

## License

Licensed under the Apache License 2.0. See `LICENSE`.

## References and acknowledgments

The production simulator is an original NumPy implementation. The following materials informed its numerical vocabulary, packaging, tests, and optional comparison strategy:

- [NumPy documentation](https://numpy.org/doc/stable/) for array semantics, random generators, matrix multiplication, and NPZ persistence.
- [Python Packaging User Guide](https://packaging.python.org/) for the `pyproject.toml` package layout and distribution workflow.
- [pytest documentation](https://docs.pytest.org/) for test organization, markers, and fixtures.
- [snnTorch documentation and tutorials](https://snntorch.readthedocs.io/) as conceptual background and an optional external comparison target. snnTorch does not define SpikeLab SNN's equations or runtime behavior.

The normative conventions, including time-major arrays, update order, inclusive threshold comparison, and reset semantics, are defined in [`docs/math-spec.md`](docs/math-spec.md).
