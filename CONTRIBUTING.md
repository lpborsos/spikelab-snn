# Contributing to SpikeLab SNN

SpikeLab SNN favors small, reviewable changes that preserve its explicit mathematical contract. Start with an existing implementation-plan task or an accepted issue. Do not introduce a new numerical convention as an incidental code change.

## Authoritative documents

Resolve conflicting instructions in this order:

1. Current task requirements.
1. [`docs/math-spec.md`](docs/math-spec.md) for numerical behavior.
1. The applicable release PRD for scope and acceptance: [`PRD-0.2.0.md`](docs/project-management/PRD-0.2.0.md) for encoding expansion, or the original [`PRD.md`](docs/project-management/PRD.md) for historical core work.
1. [`docs/architecture.md`](docs/architecture.md) for organization and dependency direction.
1. [`AGENTS.md`](AGENTS.md) for repository workflow.
1. Existing implementation where it does not conflict with the sources above.

Stop and report a conflict instead of choosing a different equation, orientation, comparison, indexing rule, reset convention, or update order. A mathematical change requires maintainer approval and an architecture decision record (ADR).

## Development setup

SpikeLab SNN requires Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev,viz]"
```

On Windows, activate the environment with `.venv\Scripts\activate`.

NumPy is the only core runtime dependency. Matplotlib belongs in the `viz` extra; development tools belong in `dev`. Propose any new runtime dependency in an ADR before adding it.

## Before implementation

A task is ready when:

- its task ID exists in the implementation plan;
- its dependencies are complete;
- its acceptance criteria are explicit;
- the affected modules can be identified;
- the required test type is known;
- no unresolved mathematical decision blocks the work.

Read the task's PRD section, relevant mathematical and architectural sections, and the affected code and tests. For work spanning more than one file, create or update `docs/plans/<task-id>.md` with scope, verification, and explicit non-goals.

## Implementation rules

- Make the smallest complete change that satisfies the task.
- Keep spike arrays time-major `(timesteps, E)` and weights `(output_neurons, E)`.
- Distinguish raw features `F` from encoded channels `E`; preserve feature-major ON/OFF and population mappings.
- Use `numpy.bool_` for spikes and `numpy.float64` for floating-point model arrays by default.
- Use an injected local `numpy.random.Generator`; never use global RNG state.
- Do not mutate caller-owned arrays.
- Reject invalid inputs unless a documented public policy explicitly requests clipping.
- Require explicit positive `timestep_ms` for physical encoders, with half-open floor bins; do not change per-step LIF decay.
- Do not replace the numerical core with an SNN framework.
- Do not add training, batching, recurrence, GPU support, or a plugin system during MVP work.
- Do not combine unrelated refactoring with a feature or fix.

## Tests and documentation

Add or update focused tests for observable behavior, boundary conditions, numerical invariants, state transitions, deterministic randomness, shape and dtype contracts, and caller-owned input safety as applicable. Do not weaken an assertion to make an incorrect implementation pass.

Run focused tests first. Public behavior changes require matching updates to the README or relevant document under `docs/`. Equation changes require the math specification, tests, and an approved ADR to change together.

Run the complete gate before requesting review:

```bash
ruff format --check .
mdformat --check .
ruff check .
mypy src/spikelab_snn
pytest -m "not reference" --cov=spikelab_snn --cov-fail-under=90
python -m build
```

CI runs the same quality checks on Linux and Windows. Generated build artifacts and large binaries must not be committed without approval.

## Pull requests

Keep a pull request to one task or a tightly coupled group. Complete the repository pull-request template and include:

- task and requirement IDs;
- the observable behavior change;
- tests added or updated;
- focused and full-gate commands with results;
- documentation changes;
- any deviation from the PRD;
- assumptions and remaining risks.

Include screenshots only when visualization output changed. CI must be green before merge. Review the [`definition-of-done checklist`](docs/definition-of-done.md) before requesting review.

## Issues

Use the bug template for incorrect existing behavior and the change-proposal template for new or changed behavior. Provide requirement references, reproduction or acceptance evidence, mathematical-contract impact, scope boundaries, and dependencies. Remove secrets and private data from every public report.

## Reporting completion

A completion report must name changed files, commands run, results, assumptions, and remaining risks. Update the task plan or tracker. A demonstration that appears to work is not complete until acceptance criteria and the definition of done are satisfied.
