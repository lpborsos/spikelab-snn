# Changelog

All notable changes to SpikeLab SNN are documented in this file. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and releases use [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
