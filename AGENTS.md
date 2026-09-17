# SpikeLab SNN Engineering Guide

## Guiding pillar

The project exists **to perform mathematical simulation or inference and training of spiking neural networks at its most simple basic form to demonstrate understanding of the mathematics**. Prefer the smallest complete network, sequence, and explicit calculation that demonstrates the required principle. Simplicity must not remove required inter-layer or temporal gradient paths.

Every numerical feature needs a hand-checkable example and observable intermediate values. Do not hide the learning rule behind framework autograd, replace an explanation with an accuracy score, or prebuild infrastructure for speculative applications. Proposed and applied updates must be distinguished; applying updates is real training even for one example.

`0.2.0` remains the fixed-weight encoding release. `0.3.0` plans minimal multilayer supervised learning; `0.4.0` plans local plasticity and neuron extensions and is the intended completion point. `0.5.0` is deferred. Future nanoSpikeGPT and cyberspike motivate reusable mathematical understanding, not language-model, pcap, or deployment work in this repository. Future scope approval is not approval of new equations or authorization to implement them.

## Repository map

- `src/spikelab_snn/`: production package.
- `tests/`: unit and integration tests.
- `docs/math-spec.md`: normative numerical behavior.
- `docs/architecture.md`: component boundaries and dependency direction.
- `docs/project-management/PRD-0.2.0.md`: current encoding release scope, requirements, and task order.
- `docs/project-management/PRD-0.3.0.md`: future minimal multilayer training scope, mathematical readiness gates, and tasks.
- `docs/project-management/PRD-0.4.0.md`: future local learning, neuron extensions, recurrence, and project completion criteria.
- `docs/project-management/PRD.md`: original core requirements and historical implementation plan.
- `docs/adr/`: accepted and proposed architecture decisions.
- `docs/plans/`: short task plans for changes spanning more than one file.
- `CONTRIBUTING.md`: contributor setup and pull-request workflow.
- `docs/definition-of-done.md`: reusable completion checklist.

## Source precedence

1. Current task requirements.
1. `docs/math-spec.md` for numerical behavior.
1. The applicable release PRD for scope and acceptance criteria: `PRD-0.2.0.md` for encoding, `PRD-0.3.0.md` for supervised training, and `PRD-0.4.0.md` for local learning and neuron extensions. Future proposals do not override accepted mathematics.
1. `docs/architecture.md` for organization.
1. This file for workflow.
1. Existing implementation where it does not conflict with the above.

Report conflicts. Never silently select a different mathematical convention.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev,viz]"
```

On Windows, activate with `.venv\Scripts\activate`.

## Core invariants

- Arrays are time-major: encoded spike trains have shape `(timesteps, E)`.
- Weights have shape `(output_neurons, E)`; raw feature count `F` is distinct from encoded width `E`.
- ON/OFF and population channels are feature-major; direct Boolean input has encoded identity without inferred source provenance.
- Physical encoders require explicit positive `timestep_ms`; half-open floor binning does not change per-step LIF decay.
- Spike arrays use `numpy.bool_`.
- Floating-point model arrays use `numpy.float64` by default.
- Simulation uses `I[t] = W @ X[t]` and the update order in `docs/math-spec.md`.
- Random behavior uses an injected local `numpy.random.Generator`, never global RNG state.
- Caller-owned arrays are not mutated.

## Task workflow

A task is ready only when its ID exists in the PRD implementation plan, its dependencies are complete, its acceptance criteria and affected modules are explicit, its required test type is known, and no mathematical decision is unresolved. For work spanning more than one file, create or update `docs/plans/<task-id>.md`.

For each task:

1. Read this guide, the task's PRD section, and relevant math and architecture sections.
1. Inspect the affected implementation and tests.
1. Implement the smallest complete change.
1. Add or update focused behavioral tests.
1. Update documentation when public behavior changes.
1. Run focused tests, then the complete verification gate.
1. Check for unrelated scope.
1. Report changed files, commands, results, assumptions, and remaining risks.

## Required verification

```bash
ruff format --check .
mdformat --check .
ruff check .
mypy src/spikelab_snn
pytest -m "not reference" --cov=spikelab_snn --cov-fail-under=90
python -m build
```

Run focused tests first, then the full gate above.

## Dependency policy

NumPy is the only core runtime dependency. Matplotlib belongs in the `viz` extra. Formatting, test, lint, typing, and build tools belong in `dev`. A new runtime dependency requires an ADR.

## Do not

- Change equations, indexing, comparison operators, array orientation, or update order without maintainer approval and an ADR.
- Add training, batching, recurrence, GPU support, global RNG state, silent clipping, or generic plugin systems to the MVP.
- Replace the core implementation with a framework dependency.
- Weaken tests to accommodate incorrect behavior.
- Commit generated artifacts or large binaries without approval.
- Mix unrelated refactors into a task.
- Claim biological fidelity or energy savings the project has not measured.

## Definition of done

A change satisfies its requirement and acceptance criteria, includes focused behavioral tests, passes relevant focused checks and the full verification gate, updates public documentation, preserves caller-owned inputs, introduces no unrelated scope or unapproved dependency, and reports commands and results.

Use [`docs/definition-of-done.md`](docs/definition-of-done.md) before requesting review. Tests and documentation must change alongside observable behavior.
