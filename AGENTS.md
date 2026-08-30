# SpikeLab SNN Engineering Guide

## Repository map

- `src/spikelab_snn/`: production package.
- `tests/`: unit and integration tests.
- `docs/math-spec.md`: normative numerical behavior.
- `docs/architecture.md`: component boundaries and dependency direction.
- `docs/project-management/PRD.md`: product scope, requirements, and task order.
- `docs/adr/`: accepted and proposed architecture decisions.
- `docs/plans/`: short task plans for changes spanning more than one file.
- `CONTRIBUTING.md`: contributor setup and pull-request workflow.
- `docs/definition-of-done.md`: reusable completion checklist.

## Source precedence

1. Current task requirements.
1. `docs/math-spec.md` for numerical behavior.
1. `docs/project-management/PRD.md` for scope and acceptance criteria.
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

- Arrays are time-major: spike trains have shape `(timesteps, features)`.
- Weights have shape `(output_neurons, input_features)`.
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
