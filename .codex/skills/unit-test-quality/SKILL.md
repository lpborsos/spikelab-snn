---
name: unit-test-quality
description: Enforce SpikeLab SNN's unit-test quality standard for observable numerical behavior, shape and dtype invariants, deterministic injected randomness, boundary validation, caller-owned array safety, and diagnostic failures. Use whenever writing, reviewing, repairing, refactoring, or expanding pytest unit tests under tests/, increasing coverage, or deciding whether behavior belongs in a unit or integration test.
---

# Unit Test Quality

Apply this skill to every new or changed unit test.

## Authorities

Resolve expected behavior in this order:

1. Current task requirements.
1. `docs/math-spec.md` for numerical behavior.
1. `docs/project-management/PRD.md` for scope and acceptance criteria.
1. `docs/architecture.md` for boundaries.
1. `AGENTS.md` for repository invariants and verification.
1. Existing implementation and tests only where they do not conflict.

Report conflicts. Never silently choose a different equation, indexing convention, comparison operator, orientation, dtype, or update order.

## Workflow

1. State the observable contract and choose the smallest truthful unit boundary.
1. Identify applicable success, rejection, empty, boundary, dtype, shape, and state-transition cases.
1. Derive numerical expectations independently from the governing specification; do not duplicate the implementation in the test.
1. Control randomness through an injected local `numpy.random.Generator` with an explicit seed or a narrow deterministic fake.
1. Assert complete outputs, including values, shapes, dtypes, and relevant non-mutation guarantees.
1. Make the test sensitive to a plausible regression: removed behavior, transposed orientation, wrong threshold comparison, wrong update order, state leakage, or global RNG use.
1. Run the focused final test set. The repository's complete verification gate remains required at final integration or commit time.

Coverage is evidence, not the objective. A test that executes a branch without proving its contract is not useful coverage.

## Quality rules

### Test public behavior

- Prefer returned arrays, traces, decoded values, typed errors, and CLI-independent domain outcomes over private helpers or control flow.
- Test one coherent contract per test. Table-driven cases are appropriate when the same invariant is exercised across meaningful inputs.
- Do not preserve current behavior when a higher-authority specification says it is wrong.

### Protect SpikeLab invariants

When applicable, prove:

- spike trains are time-major with shape `(timesteps, features)`;
- weights have shape `(output_neurons, input_features)`;
- spike arrays use `numpy.bool_`;
- floating-point model arrays use `numpy.float64` by default;
- simulation current is `I[t] = W @ X[t]`;
- thresholding and reset follow the exact update order in `docs/math-spec.md`;
- caller-owned arrays are unchanged;
- stochastic behavior uses the supplied local generator and does not consume global RNG state.

Do not assert every invariant in every test. Assert the invariants the unit owns or can plausibly violate.

### Choose the correct boundary

- Pure encoder, decoder, validation, layer-step, and trace-construction decisions normally belong in unit tests.
- CLI argument parsing combined with configuration loading, package entry points, full simulation pipelines, and executable examples normally belong in integration tests.
- Optional external SNN-library comparisons use the `reference` marker and must not define production behavior.

### Keep tests deterministic and isolated

- Never depend on wall-clock timing, live services, network access, global RNG state, execution order, or residue from another test.
- Use `tmp_path` for filesystem behavior and restore environment or process state after the test.
- Avoid sleeps and probabilistic assertions. For stochastic encoders, either verify exact seeded output or a deterministic invariant; do not use loose statistical tolerances to hide nondeterminism.
- Do not add test-only branches or weaken production validation to make a test pass.

### Use precise numerical assertions

- Use exact equality for booleans, indices, shapes, dtypes, and mathematically exact discrete results.
- Use NumPy testing helpers and explicit tolerances only when floating-point arithmetic makes approximation part of the contract.
- Choose tolerances from the numerical operation and specification, not from the current output.
- Include expected and actual values in failures. Name parameterized cases so the failed convention is obvious.

### Prove rejection and non-mutation

- Invalid shape, dtype, range, or configuration tests must reject the exact condition they name.
- Where rejection should be side-effect free, assert relevant inputs or state remain unchanged.
- Copy caller-owned arrays before invocation when needed to prove non-mutation.

### Keep doubles narrow

- Prefer real NumPy arrays and real project value objects over mocks.
- Mock only a genuine external boundary. Never mock the numerical logic the test claims to prove.
- A fake RNG must model only the generator method and inputs used by the contract and should reject unexpected calls.

## Review checklist

Before accepting a test, verify:

1. The intended behavior is traceable to the task or an authoritative repository document.
1. The test fails if that behavior is removed, inverted, transposed, reordered, or materially corrupted.
1. Expectations are independently derived rather than copied from production code.
1. Relevant shape, dtype, update-order, RNG, and non-mutation invariants are covered.
1. Invalid inputs are rejected for the named reason.
1. Randomness and shared state are controlled.
1. Floating-point tolerances are justified and no broader than necessary.
1. The test can pass alone, in reordered execution, and in the full suite.
1. Failure output identifies one coherent broken contract.
1. Fixtures contain no credentials, personal data, or machine-specific paths.

Fix every failed applicable item before handoff. For a read-only audit, report **Yes**, **No**, **Not verified**, or **Not applicable** with evidence; do not convert missing evidence into a pass.

## Verification and report

Run focused tests first, for example:

```bash
pytest tests/test_target.py -q
```

At the repository completion gate, follow `AGENTS.md` exactly. Report only commands actually run, their results, any specification conflict, and any residual behavior not exercised.
