---
name: codebase-simplify
description: Systematically simplify SpikeLab SNN production Python code while preserving exact public and numerical behavior. Use when the user asks to simplify, clean up, de-duplicate, reduce complexity, or perform a maintainability pass across a module or the codebase. Govern changes by the math specification, architecture, NumPy shape and dtype invariants, local RNG injection, non-mutation guarantees, and the full repository verification gate.
---

# Codebase Simplify

Simplify for clarity and maintainability, not minimum line count. Preserve all public behavior and every numerical convention.

This skill edits code only. It does not stage, commit, push, or alter history unless the user separately requests that action.

## Scope

If the user names files or modules, stay within that scope plus the minimum callers and tests required for a clean change. For a full-codebase request, include hand-written Python under `src/spikelab_snn/` and relevant tests. Exclude:

- `__pycache__/`, `.pytest_cache/`, coverage output, build output, and virtual environments;
- `src/*.egg-info/` and generated package metadata;
- vendored, generated, or binary files;
- normative documentation unless code changes make it stale.

Do not ask for a concurrency limit. The project is compact. For genuinely broad independent modules, use a small parallel review grouped by domain, with one integration owner for shared public exports and final verification. Never assign one agent per tiny file.

## Authorities and invariants

Before editing, read the relevant sections of:

1. `docs/math-spec.md`;
1. `docs/architecture.md`;
1. `docs/project-management/PRD.md` for current scope;
1. `AGENTS.md`.

Preserve:

- time-major spike arrays with shape `(timesteps, features)`;
- weights shaped `(output_neurons, input_features)`;
- `numpy.bool_` spike arrays;
- default `numpy.float64` floating-point model arrays;
- `I[t] = W @ X[t]` and the exact update order;
- injected local `numpy.random.Generator` behavior;
- caller-owned array non-mutation;
- public APIs, errors, CLI behavior, trace fields, and serialization;
- unbatched, feedforward, CPU-only MVP scope.

Do not change equations, indexing, comparisons, reset behavior, tolerances, dtype conversion, copy/view behavior, random draw ordering, or loop/vectorization order when it can affect results. Such changes are not simplification.

## Workflow

### 1. Establish behavior and callsites

- Read each target file as a complete section and inspect the nearest analogous code.
- Identify exported symbols and use language-server references before renaming, moving, deleting, or changing a signature.
- Identify tests and documentation that protect or describe the target behavior.
- Record deliberate complexity: explicit update stages, validation ordering, copies that enforce ownership, and dtype normalization may look redundant but preserve contracts.

### 2. Simplify in priority order

#### Remove noise

- Delete stale, narrating, decorative, placeholder, and signature-restating comments.
- Keep concise comments explaining non-obvious mathematical or ownership decisions.
- Remove dead imports, unreachable code, and unused private helpers only after proving they have no callers.

#### Consolidate real duplication

- Reuse an existing project helper when it represents the same contract.
- Consolidate repeated validation or transformation only when error behavior, dtype, copying, and call order remain identical.
- Prefer small domain-specific helpers over generic frameworks or plugin systems.
- Do not merge hard-reset and soft-reset paths if the result obscures their specified order or semantics.

#### Clarify data flow

- Use domain names from the mathematical specification: spikes, current, membrane, threshold, reset, timestep, feature, neuron, trace.
- Flatten unnecessary nesting and remove redundant intermediate values when ownership and dtype remain clear.
- Prefer explicit NumPy operations with visible shapes over clever broadcasting or compact expressions whose orientation is difficult to inspect.
- Avoid avoidable allocations and copies, but retain copies required to protect caller-owned arrays or stable trace snapshots.

#### Reduce accidental abstraction

- Remove one-use wrappers, generic factories, premature protocols, and configuration layers that add no behavioral boundary.
- Preserve abstractions required by `docs/architecture.md`, public APIs, testability, or dependency direction.
- Do not introduce training, batching, recurrence, GPU paths, global RNG state, silent clipping, or plugin systems.

### 3. Review the change as a behavior-preserving refactor

For each change, ask:

- Could shape interpretation or broadcasting differ?
- Could dtype inference or coercion differ?
- Could a view replace a copy or mutate caller data?
- Could random draw count or order differ?
- Could threshold or reset timing differ?
- Could error type, validation order, or message contract differ?
- Could an exported symbol, package import, CLI path, or documented example break?

If any answer is uncertain, retain the clearer original or prove equivalence with focused behavioral evidence.

### 4. Update affected tests and documentation

Do not rewrite tests merely to mirror the refactor. Existing behavioral tests should continue to pass unchanged unless names or public contracts were explicitly approved to change. Add a test only for an uncovered observable invariant or regression risk exposed by the simplification.

Update public documentation only when terminology, examples, or supported usage changed. A pure internal simplification should not churn normative documents.

## Verification

Run focused tests for each changed domain first. Then run the full gate once after all edits settle:

```bash
ruff format --check .
mdformat --check .
ruff check .
mypy src/spikelab_snn
pytest -m "not reference" --cov=spikelab_snn --cov-fail-under=90
python -m build
```

Run the actual CLI or example when its path changed. Do not claim behavior preservation from linting or coverage alone.

## Report

Report:

- modules reviewed and files changed;
- meaningful simplifications and deliberate complexity retained;
- exact focused and full verification results;
- any file already clean;
- any residual equivalence risk.
