# Changelog

All notable changes to SpikeLab SNN are documented in this file. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and releases use [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - Unreleased

### Added

- Time-major rate, linear-latency, and reciprocal-latency spike encoders with deterministic local random-number generation.
- Dense weighted projection and vectorized discrete leaky integrate-and-fire simulation with hard and soft reset modes.
- Immutable simulation traces, spike-count and first-spike decoders, TOML configuration, JSON/NPZ/CSV serialization, and a command-line interface.
- Headless spike-train and membrane-potential visualization through the optional `viz` dependency group.
- Four executable examples, including the timestep-verified handwritten two-input/two-neuron demonstration, plus a non-gating benchmark.
- Normative mathematics, architecture, public API, verification, glossary, limitations, contributor, and agent workflow documentation.
- Linux and Windows CI for formatting, linting, type checking, non-reference tests with at least 90% line coverage, examples, dependency auditing, clean-wheel installation, and distribution builds.

### Changed

- Artifact-producing CLI runs now write to unique `<epoch-nanoseconds>-<run-name>` directories, preserving every prior run and allowing consecutive dataset runs without `--force`.

### Security

- Core configuration uses `tomllib`; saved arrays use non-pickle NPZ loading; configuration cannot import arbitrary classes.
- NumPy remains the only core runtime dependency. Matplotlib is isolated in the optional `viz` extra.

[0.1.0]: https://github.com/lpborsos/spikelab-snn/releases/tag/v0.1.0
