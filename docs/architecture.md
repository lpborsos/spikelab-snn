# SpikeLab SNN Architecture

**Status:** Authoritative for completed `0.3.0`, including preserved `v0.2.0` behavior and two-layer learning and teaching components; `0.3.0` is not tagged or published\
**Related:** `docs/math-spec.md`, `docs/verification.md`, `docs/limitations.md`, `docs/public-api.md`, `docs/project-management/PRD-0.2.0.md`, `docs/project-management/PRD-0.3.0.md`, `docs/adr/0001-core-design.md`, `docs/adr/0002-encoding-inputs-and-clock.md`, `docs/adr/0003-explicit-two-layer-training.md`

## Architectural goals

- Keep numerical mechanics visible and directly testable.
- Preserve the normative array shapes and update order.
- Keep NumPy as the only core runtime dependency.
- Separate pure numerical behavior from file, CLI, and plotting concerns.
- Avoid plugin systems, framework abstractions, batching, and training infrastructure in the MVP.

The project-wide guiding pillar is to perform mathematical simulation or inference and training of spiking neural networks at its most simple basic form to demonstrate understanding of the mathematics. This architecture covers preserved `0.2.0` behavior and completed `0.3.0` two-layer numerical, application, persistence, and teaching paths. The `0.4.0` extensions remain future, unapproved scope.

Future learning code must keep forward state evolution, backward calculations or local plasticity, and parameter updates separately inspectable. Training and inference share forward equations. A frozen walkthrough calculates a proposed update without changing caller-owned weights; applying an update returns new parameter values. Keep numerical work independent of CLI, persistence, and display. NumPy operations and explicit derivatives remain the core, not framework autograd or a general-purpose training engine.

Use the smallest multilayer network and temporal unrolling that demonstrate both gradient paths in `0.3.0`. Add one-step delayed feedback in `0.4.0` without a general graph scheduler. Teach adaptive thresholds and refractory periods separately from basic gradient examples; do not require every learning rule to combine with every neuron extension. New module boundaries and equations require the release's design gate before implementation.

Accepted [ADR-0003](adr/0003-explicit-two-layer-training.md) authorizes the bounded training design and concrete tolerances. EP03-01 completed readiness; [SPL03-010](plans/SPL03-010.md), [SPL03-011](plans/SPL03-011.md), and [SPL03-012](plans/SPL03-012.md) record numerical implementation. [SPL03-020](plans/SPL03-020.md) and [SPL03-021](plans/SPL03-021.md) record model and CLI delivery.

[SPL03-030](plans/SPL03-030.md) supplies executable teaching scripts and TOMLs;
[SPL03-031](plans/SPL03-031.md) links mathematical and consumer regressions.
The example script calls public numerical and persistence operations; its
expected fractions/display tables are checks, not an alternative trainer.
The independent forward-sensitivity oracle remains verification-only in tests.
[SPL03-032](plans/SPL03-032.md#release-completion) records local/wheel evidence,
successful platform CI, and maintainer approval of `0.3.0` completion on 2026-10-17. Tagging and publication are not authorized.

The intended endpoint is `0.4.0`. Reuse by future projects means understandable equations, explicit state/parameter contracts, and reproducible inference with learned weights, not adapters or speculative abstractions for nanoSpikeGPT, cyberspike, or deferred `0.5.0` work.

### Approved 0.3.0 implementation boundaries

The new path composes exactly two dense projections and reuses the approved LIF arithmetic. `network.py` owns validated two-layer parameters and fixed settings; `types.py` owns immutable forward/diagnostic result representations without importing CLI or persistence. `simulation.py` owns the shared hidden-before-output forward loop. The small `training.py` boundary owns the rate objective, explicit full BPTT, proposal diagnostics, and pure simultaneous SGD application.

`config.py` parses separate training/inference configuration into validated objects. `configured.py` owns the fixed-count application loop and final forward report; no general trainer class or optimizer framework is introduced. `cli.py` only translates arguments/configuration and presents results. `serialization.py` owns a separate learned-model schema and never performs training or reconstructs weights from rounded display values. All new flows preserve existing single-layer commands, configuration, result arrays, errors, and artifacts.

Forward, loss/gradient/proposal calculation, explicit update application, and learned-model persistence stay distinct. The [frozen SPL03-003 contract](plans/SPL03-003.md) selects a combined forward/backward proposal operation with no public cached-trace input, retaining an owned matching parameter snapshot in diagnostics. This prevents stale pairing without a mutable cache registry. Initial state resets between updates; only weights carry forward. The contract fixes exact signatures, result fields, failure ownership, and versioned schemas. No production files are introduced before their owning implementation tasks.

EP03-02 implements `TwoLayerNetwork`, `TwoLayerResult`, `simulate_two_layer`,
`RateLoss`, `LayerGradient`, `SGDProposal`, `rate_loss`, `propose_sgd`, and
`apply_sgd`. The private `configured._run_training` generator yields one
`_TrainingUpdate` per applied step followed by `_TrainingComplete`, holding no
unbounded history. Input/target snapshots survive caller mutation between
records; a late failure emits no completion. EP03-03 adds strict owned
`TrainingConfig`/`InferenceConfig` parsers, application report translation,
`train`/`infer` CLI commands, and inference-only `save_model`/`load_model`.
Application adapters reuse the numerical operations; they contain no learning
equations. Model output allocation follows successful final forward calculation.

## System context

```text
TOML file -> validated configuration -> configured encoder --+
                                                              |
Python API -> constructed encoder and network ----------------+-> encoded spikes
                                                              |
caller-supplied encoded spikes -------------------------------+
                                                              |
                                                              v
                                              dense projection -> LIF update
                                                                    |
                                                                    v
                                                     immutable SimulationResult
                                                                    |
                                         +--------------------------+-----------------------+
                                         |                          |                       |
                                      decoders                  serializers            visualizations
                                         |                          |                       |
                                     summaries                  JSON + NPZ          Matplotlib figures
```

The Python API and CLI call the same numerical and persistence functions. TOML configuration selects an encoder and network, Python callers may construct those objects directly, and callers with an existing time-major boolean spike train may pass it straight to `simulate`. The CLI contains argument handling and presentation only; it does not own numerical behavior.

## Package map

```text
src/spikelab_snn/
├── __init__.py          # version and deliberately small public package surface
├── __main__.py          # python -m entry point
├── cli.py               # CLI parsing, exit-code mapping, text/JSON presentation
├── config.py            # immutable configuration and TOML translation
├── configured.py        # shared encoder construction, typed application, single-run execution
├── presets.py           # installed handwritten configurations without repository-file access
├── sequential.py        # whole-dataset validation, independent runs, advancing RNG and artifacts
├── types.py             # array aliases, enums, protocols, result types
├── validation.py        # shared finite, shape, dtype, and range validation
├── exceptions.py        # project exception hierarchy
├── encoding/
│   ├── rate.py          # Bernoulli rate encoder
│   ├── latency.py       # linear and reciprocal latency encoders
│   ├── direct.py        # signed events or already-binned Boolean input
│   ├── delta.py         # adjacent sample transitions into ON/OFF channels
│   ├── poisson.py       # continuous arrivals with local RNG
│   ├── population.py    # Gaussian responses and the three supported temporal outputs
│   ├── rank.py          # competition-rank timing
│   ├── burst.py         # fixed-count physical ISI schedules
│   ├── phase.py         # periodic physical phase with explicit zero policy
│   └── _common.py       # internal physical/normalization validation and bounded scheduling
├── neurons/
│   └── lif.py           # vectorized discrete LIF state transition
├── network.py           # dense projection and network composition
├── simulation.py        # timestep orchestration and immutable trace creation
├── training.py          # rate loss, explicit BPTT diagnostics, proposal and pure SGD
├── decoding.py          # spike-count, first-spike, and parameter summaries
├── serialization.py     # separate JSON/NPZ result and trained-model persistence
└── visualization.py     # optional Matplotlib adapters
```

Modules are introduced by their owning implementation tasks; this map defines boundaries, not a requirement to create empty files early.

## Core data contracts

### Arrays

| Value             | Shape           | Dtype           |
| ----------------- | --------------- | --------------- |
| Encoded input `X` | `(T, N_in)`     | `numpy.bool_`   |
| Weights `W`       | `(N_out, N_in)` | `numpy.float64` |
| Threshold `theta` | `(N_out,)`      | `numpy.float64` |
| Decay `beta`      | `(N_out,)`      | `numpy.float64` |
| Current `I`       | `(T, N_out)`    | `numpy.float64` |
| Membrane traces   | `(T, N_out)`    | `numpy.float64` |
| Output spikes `S` | `(T, N_out)`    | `numpy.bool_`   |

Public functions accept array-like inputs only where their contract says so, validate once at the boundary, and normalize to owned contiguous arrays when storage or immutability requires ownership. Internal timestep functions consume already validated arrays and do not repeat full-array validation.

### Configuration

Configuration objects are frozen dataclasses or an equivalently immutable typed representation. Construction normalizes scalar thresholds and decay values into vectors. TOML parsing produces plain validated configuration; it never dynamically imports classes or executes code.

`InputConfig` selects exactly one tagged payload: `values`, `samples`, `events` with `channel_count`, or Boolean `spikes`. Raw feature count `F` and encoded width `E` are distinct; `N_in` in the core tables means `E`. ON/OFF uses `2F` channels; population uses `F*K`; existing static methods use `F`; direct spikes already contain `E`. Weight columns must match the encoded schema.

`SimulationSettings` stores `timesteps` and optional `timestep_ms`. Physical encoders require explicit resolution, but configuration never converts LIF decay to a physical time constant. `input_metadata` derives channel identity and known provenance; stored metadata is not trusted to redefine dimensions.

CLI processing reads plain TOML, merges only explicit overrides, then parses the effective configuration. The frozen configuration drives execution, reports, and saved artifacts. `configured.build_encoder` constructs a concrete encoder; `configured.encode_input` applies its typed payload. A single run uses `configured.run_config`. Sequential orchestration constructs once, validates and encodes every record before effects, then calls the unchanged simulator independently per record. RNG state alone advances between records.

### Simulation result

`SimulationResult` is immutable or effectively immutable and contains:

- input spikes;
- synaptic current;
- pre-reset membrane;
- output spikes;
- post-reset membrane;
- configuration and reproducibility metadata.

Stored arrays are owned by the result and exposed read-only. The simulation never mutates caller-owned inputs.

## Component responsibilities

### Encoding

Encoders convert explicitly typed input values into time-major Boolean spike arrays. Static values retain the original encoder protocol; sampled signals, signed events, and already-encoded matrices are separate validated input forms. Raw feature count and encoded channel count are distinct. Population first computes Gaussian strengths, then delegates to one of three supported spike encoders. Numerical encoders own policy validation and never depend on configuration or CLI modules. Stochastic encoders use a local generator and never NumPy global RNG state. A configured execution boundary shares construction, typed input application, and channel/clock metadata between single and sequential simulations. See [ADR-0002](adr/0002-encoding-inputs-and-clock.md).

### Network and neurons

`network.py` owns weight orientation and dense current calculation. `neurons/lif.py` owns one vectorized state transition across all output neurons. Neither module reads configuration files, writes artifacts, plots data, or formats CLI output.

### Simulation

`simulation.py` owns the loop over timesteps, initial-state handling, trace allocation, and result construction. A Python loop over timesteps is intentional. The main path never loops over individual neurons.

### Decoding

Decoders are pure consumers of output spikes and return typed summaries. They do not mutate traces or select application actions. Tie metadata is part of the decoder result rather than hidden presentation logic.

### Serialization

Serialization converts a result into:

- summary JSON for configuration, version, seed, shapes, counts, and first-spike values;
- NPZ for authoritative, lossless numerical traces;
- optional CSV convenience exports.

Loading uses JSON and NumPy's non-pickle array format. Pickle is prohibited. Direct serialization requires explicit overwrite permission for existing files. Artifact-producing CLI runs first atomically allocate an epoch-nanosecond-prefixed sibling of the configured output path, so separate runs never share a serialization target.

The on-disk contract is:

| Artifact       | Role                          | Required content                                                                                                                                                                       |
| -------------- | ----------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `summary.json` | Human-readable metadata       | Package version, configuration, seed, trace shapes, spike counts, and first-spike times. Legacy results do not require a schema-version field. It does not duplicate numerical traces. |
| `traces.npz`   | Authoritative lossless traces | `input_spikes`, `synaptic_current`, `membrane_pre_reset`, `output_spikes`, and `membrane_post_reset` arrays with the dtypes and orientations above.                                    |
| `*.csv`        | Optional convenience export   | Selected two-dimensional traces rendered as comma-separated values. CSV is not used by `load_result`.                                                                                  |

`load_result` requires matching `summary.json` and `traces.npz` files, rejects missing or unknown trace arrays, checks metadata against the arrays, and loads NPZ with `allow_pickle=False`.

Trained models instead use `model.json` and `parameters.npz` under the
[distinct versioned schema](plans/SPL03-003.md#trained-model-schema-version-1).
Eight float64 arrays preserve both matrices and fixed settings losslessly.
Metadata declares dimensions, conventions, schema, and actual package version.
Loading rejects unknown/duplicate keys and arrays, unsupported schemas,
nonfinite values, and dtype/shape/domain disagreement before returning owned
parameters. It never reads provenance or performs training. The CLI separately
writes normalized `training-evidence.json`; Python model saving requires no
training inputs. The two-file write has no crash-atomic guarantee.

### Visualization

Visualization accepts completed results and returns or saves Matplotlib figures. Importing the core package must not import Matplotlib. Headless rendering is supported for CI.

### CLI

The `spikelab-snn` entry point maps arguments and TOML files to application calls, prints human-readable or JSON output, and maps known exceptions to documented exit codes. It must not duplicate validation or numerical formulas.

## Dependency direction

```text
cli ---------------------------> config, simulation, decoding, serialization, visualization
serialization / visualization -> result and public types
decoding ----------------------> public types
simulation --------------------> network, neurons, public types, validation
network / neurons / encoding --> public types, validation
config ------------------------> public types, validation
public types / validation -----> NumPy and standard library only
```

Lower layers never import the CLI, serializers, or visualizations. Core modules never import optional reference frameworks. Cyclic imports are prohibited.

## Error boundaries

The project exception hierarchy begins with `SpikeLabSNNError` and distinguishes configuration, shape, encoding, simulation, and serialization failures. Low-level exceptions retain their original cause when translated. The CLI alone maps these exceptions to process exit codes; library callers receive typed exceptions.

## Extension points

MVP extension points are ordinary typed interfaces, not a runtime plugin registry:

- an encoder returns `(T, E)` Boolean spikes, where the explicit input schema determines encoded width `E`; expanded weights must match that width;
- a new decoder consumes immutable output spikes and returns a typed summary;
- a new serializer consumes a completed result without affecting simulation;
- a new visualization consumes a completed result and remains optional.

New neuron models, recurrent layers, batching, or backends change core contracts and require a future ADR.

## Verification architecture

- Unit tests defend formulas, validation boundaries, policies, and state transitions.
- Integration tests defend complete simulation, configuration, serialization, and CLI contracts.
- The handwritten example is a timestep-level golden test.
- Optional reference tests are separately marked and cannot alter normative behavior.
- CI runs formatting, linting, strict typing, non-reference tests with at least 90% line coverage, and package build verification on Linux and Windows.
