# Changelog

All notable changes to SpikeLab SNN are documented in this file. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and releases use [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## 0.3.0 - Complete 2026-10-17; not tagged or published

### Added

- Completed EP03-02 in order: validated owned two-layer soft-reset parameters and shared frozen forward traces; hard-rate loss and explicit full surrogate BPTT diagnostics; non-mutating SGD proposals, pure applied updates, and internal fixed-count orchestration.
- Independent rational forward-sensitivity regressions cover both matrix gradients and every diagnostic; approved two-update learning changes output `000 -> 001 -> 111` with losses `1/2 -> 2/9 -> 0`.
- Shape/domain/overflow diagnostics, immutable snapshots, fixed initial-state replay, and failure-without-completion checks for the new numerical path. Legacy artifact formats are unchanged.
- EP03-03 model save/load with strict separate JSON/NPZ schema, lossless float64 parameters, explicit overwrite permission, and fresh-process trace equivalence.
- Strict owned training/inference TOML configurations and `train`/`infer` commands. Explicit walkthrough versus fixed-count apply modes, full versioned JSONL diagnostics or layer/time tables, final model output, and separate normalized training evidence. Inference never needs targets or training state.
- EP03-04 executable scalar chain-rule, full-BPTT, explicit one-update, exactly-two-update, and frozen-reload teaching inventory. Python walkthrough checks intermediate values, preserved original arrays, and exact fresh-process replay; five TOMLs exercise the existing CLI modes.
- Shipped-fixture CLI regressions check independent one-step arithmetic and existing BPTT/learning/reload behavior; explicit-input training rejects accidental randomness. Platform and clean-wheel CI smoke commands now include the teaching inventory.

### Fixed

- Shared finite-array validation now rejects nonfinite zero-dimensional scalars before normalization; the new configuration tests exposed a zero-column `argwhere` result incorrectly classified as empty. No numerical equations changed.
- Invalid UTF-8 TOML is reported as a configuration error rather than an unhandled decode exception.

### Changed

- Recorded maintainer confirmation that `0.2.0` is complete and approval of the `0.3.0` mathematical directions and reviewed teaching fixtures on 2026-10-12.
- Completed EP03-01 readiness on 2026-10-13: baseline/evidence map, accepted ADR-0003, normative training mathematics and approved float64 tolerances, synchronized architecture, and frozen Python/CLI/TOML/diagnostic/model contracts. The conditional numerical implementation authorization became effective after that gate.
- Corrected architecture documentation to preserve legacy result JSON without a required schema-version field. The readiness work itself changed no production code, package version, or existing artifact format.
- Linked the `0.3.0` teaching/regression and release evidence ledger. The maintainer authorized `0.3.0` candidate metadata and format-only repairs to eight review notes; the ledger preserves the initial failures and subsequent successful local gate separately.
- Completed EP03-04, SPL03-032, EV03-07, and all `0.3.0` acceptance criteria with maintainer approval on 2026-10-17. [CI run 39010266228](https://github.com/lpborsos/spikelab-snn/actions/runs/39010266228) passed on SHA `65095da200aa4366217549858950a27ed8924cb0`, including Ubuntu Python 3.11/3.12, Windows Python 3.12, optional snnTorch, dependency audit, and candidate distributions. See the [release-completion record](docs/plans/SPL03-032.md#release-completion). `0.3.0` is complete; not tagged or published. Tagging and publication are not authorized.

## [0.2.0] - Unreleased

### Added

- Direct signed event rasterization and strict Boolean spike passthrough, adjacent delta ON/OFF encoding, continuous-arrival Poisson, Gaussian populations, competition rank-order, fixed-count ISI bursts, and repeating phase.
- Population supports exactly linear TTFS, Bernoulli, and Poisson outputs, with scalar Gaussian width or a complete per-neuron `(F,K)` width matrix.
- Optional explicit physical encoder resolution, half-open ms-to-bin conversion, Boolean collision merging, and both phase zero policies. The LIF update and per-step decay are unchanged.
- Complete Python, standalone CLI, TOML, handwritten-demo, single-run, and independent sequential-record paths for every new mode.
- Ten new handwritten TOML files, numerical boundary evidence, expanded non-symmetric readout verification, ordered stochastic replay evidence, and complete artifact round trips.
- Effective input/stage settings, channel maps, raw/encoded dimensions, optional clock/duration, seed, and version in reports and persisted configuration. Expanded input and output-neuron human tables are separate.

### Changed

- Parameter-only CLI overrides no longer require repeating `--encode`. Omitted settings retain configured values within a mode; switching modes discards old encoder fields before validation.
- `--no-clip` can disable configured Bernoulli clipping. `--normalized` clears optional magnitude scaling. Explicit width-form overrides replace the other configured form, while conflicting explicit forms remain errors.
- Sequential input accepts explicitly tagged samples, events, and Boolean matrices alongside existing static vectors. The complete dataset is validated and encoded before effects; only the local RNG stream advances between independent records.
- Standalone JSON adds effective configuration and input metadata while retaining prior trace fields. Irrelevant CLI options are rejected instead of ignored.
- All CLI help screens now group and explain options, list encoder choices and aliases, document input schemas, units, bounds, defaults, and override rules, and include usage examples. Long option names remain intact when help wraps. Benchmark help also explains every argument and its default.

### Fixed

- In-window physical events remain in the final bin when floating-point division rounds their index up to the step count. Direct input still rejects the actual duration endpoint; generated late events remain excluded.
- Burst ISIs now evaluate the specified interpolation expression, avoiding a rounding-induced merge at bin boundaries. Maximum magnitude retains the exact configured minimum ISI.
- Delta reports and saved metadata now identify each output row as an adjacent sample transition, including during sequential runs and inspection.

### Preserved

- Existing Bernoulli strict comparison, linear half-up and zero policies, reciprocal timing, dense weight orientation, LIF update/reset semantics, and the five-array NPZ format.
- NumPy-only core, optional Matplotlib, local injected RNGs, caller-owned input safety, and the corrected original handwritten trace. Training remains out of scope.

## [0.1.0] - Unreleased

### Added

- Time-major rate, linear-latency, and reciprocal-latency spike encoders with deterministic local random-number generation.
- Linear-latency encoding accepts explicit minimum and maximum expected values through Python, TOML, and CLI arguments, normalizes raw inputs against that fixed range, and records both bounds in simulation metadata. The handwritten linear example now uses raw `[2, 3]` with range `[0, 5]`.
- Dense weighted projection and vectorized discrete leaky integrate-and-fire simulation with hard and soft reset modes.
- Immutable simulation traces, spike-count and first-spike decoders, TOML configuration, JSON/NPZ/CSV serialization, and a command-line interface.
- Headless spike-train and membrane-potential visualization through the optional `viz` dependency group.
- Four executable examples, including the timestep-verified handwritten two-input/two-neuron demonstration, plus a non-gating benchmark.
- Normative mathematics, architecture, public API, verification, glossary, limitations, contributor, and agent workflow documentation.
- Linux and Windows CI for formatting, linting, type checking, non-reference tests with at least 90% line coverage, examples, dependency auditing, clean-wheel installation, and distribution builds.

### Changed

- Artifact-producing CLI runs now write to unique `<epoch-nanoseconds>-<run-name>` directories, preserving every prior run and allowing consecutive dataset runs without `--force`.
- Successful human-readable CLI commands now share descriptive ASCII timeline tables with
  per-sample and per-channel identifiers; sequential runs stream all samples through one table,
  and `--json` output remains undecorated.
- Handwritten and configured single or sequential simulations now accept runtime encoder
  overrides, including a `temporal` alias for reciprocal latency, while retaining explicit
  mode-specific validation and effective-configuration artifact metadata.
- Rate simulation reports and human settings tables now include the effective maximum expected
  value used to normalize inputs.
- Sequential datasets now validate and encode the complete input source before simulation,
  reporting, or artifact allocation, preventing partial results when a later vector is invalid.
- Rate simulation overrides now generate and report a reproducible seed when one is omitted, and
  the handwritten network now has separate rate, linear-latency, and reciprocal-latency TOML
  configurations. The rate configuration demonstrates scaled raw inputs outside `[0, 1]`.

### Security

- Core configuration uses `tomllib`; saved arrays use non-pickle NPZ loading; configuration cannot import arbitrary classes.
- NumPy remains the only core runtime dependency. Matplotlib is isolated in the optional `viz` extra.

[0.1.0]: https://github.com/lpborsos/spikelab-snn/releases/tag/v0.1.0
[0.2.0]: https://github.com/lpborsos/spikelab-snn/compare/v0.1.0...v0.2.0
