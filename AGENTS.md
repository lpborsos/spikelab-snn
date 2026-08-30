# SpikeLab SNN Engineering Guide

## Repository map

- `src/spikelab_snn/`: production package.
- `tests/`: unit and integration tests.
- `docs/math-spec.md`: normative numerical behavior.
- `docs/architecture.md`: component boundaries and dependency direction.
- `docs/project-management/PRD.md`: product scope, requirements, and task order.
- `docs/adr/`: accepted and proposed architecture decisions.

## Source precedence

1. Current task requirements.
1. `docs/math-spec.md` for numerical behavior.
1. `docs/project-management/PRD.md` for scope and acceptance criteria.
1. `docs/architecture.md` for organization.
1. This file for workflow.
1. Existing implementation where it does not conflict with the above.

Report conflicts. Never silently select a different mathematical convention.

## Core invariants

- Arrays are time-major: spike trains have shape `(timesteps, features)`.
- Weights have shape `(output_neurons, input_features)`.
- Spike arrays use `numpy.bool_`.
- Floating-point model arrays use `numpy.float64` by default.
- Simulation uses `I[t] = W @ X[t]` and the update order in `docs/math-spec.md`.
- Random behavior uses an injected local `numpy.random.Generator`, never global RNG state.
- Caller-owned arrays are not mutated.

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
- Weaken tests to accommodate incorrect behavior.
- Commit generated artifacts or large binaries without approval.

## Definition of done

A change satisfies its requirement and task acceptance criteria, includes focused behavioral tests, passes the full verification gate, updates public documentation, introduces no unrelated scope or dependency, and reports commands and results.
