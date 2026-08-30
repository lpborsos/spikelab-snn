# SpikeLab SNN

SpikeLab SNN is a compact, from-scratch spiking neural network simulator designed to make every timestep inspectable.

> **Status:** Pre-alpha. The repository scaffold and normative specifications are being established for `v0.1.0`.

## Scope

The MVP uses NumPy on CPU to demonstrate spike encoding, dense weighted integration, discrete leaky integrate-and-fire neurons, hard and soft reset, simulation traces, and output decoding. It intentionally excludes training, recurrent networks, batching, GPU support, and claims of biological fidelity or energy efficiency.

## Installation

SpikeLab SNN requires Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev,viz]"
```

On Windows, activate the environment with `.venv\Scripts\activate`.

## Quick start

The scaffold exposes package and CLI metadata:

```bash
python -c "import spikelab_snn; print(spikelab_snn.__version__)"
spikelab-snn --help
```

The handwritten simulation demo will be added by task SPL-023.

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

## Limitations

The planned `v0.1.0` model is an unbatched, feedforward, fixed-weight educational simulator with a simplified discrete LIF neuron and no biological unit system.

## License

Licensed under the Apache License 2.0. See `LICENSE`.

## References

The design is informed by official NumPy, Python packaging, pytest, and snnTorch educational documentation. Reference implementations may be used only for optional development validation; the production simulator remains an original NumPy implementation.
