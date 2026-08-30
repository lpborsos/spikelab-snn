---
name: integration-test-quality
description: Enforce SpikeLab SNN's integration-test quality standard for assembled simulation pipelines, CLI entry points, configuration loading, executable examples, package exports, deterministic traces, and mathematical regressions. Use whenever writing, reviewing, repairing, or expanding pytest integration, CLI, configuration, packaging, or optional reference-comparison tests, or when deciding whether a behavior requires assembled-component evidence.
---

# Integration Test Quality

An integration test proves that assembled production components deliver an intended SpikeLab SNN behavior across a real boundary. It does not merely execute several modules together.

## Authorities

Determine expected behavior from:

1. Current task requirements.
1. `docs/math-spec.md`.
1. `docs/project-management/PRD.md`.
1. `docs/architecture.md`.
1. `AGENTS.md`.
1. Public API and CLI contracts.
1. Current implementation, then existing tests, only as lower-authority evidence.

Stop and report a conflict when higher authorities disagree. Never derive a mathematical oracle solely from current code or snapshots.

## Appropriate integration boundaries

Use the smallest assembled boundary that can fail in a way isolated unit tests cannot prove:

- encoder → weighted layer → LIF simulation → trace → decoder;
- configuration file or CLI arguments → validated model construction → output;
- `python -m spikelab_snn` and the installed `spikelab-snn` entry point;
- executable demonstrations and the corrected two-input/two-neuron example;
- public package imports and distribution metadata;
- optional comparisons with an external SNN implementation under the `reference` marker.

A pure numerical function, validation branch, decoder rule, or layer step belongs at unit level. Do not label a test integration merely because it imports two modules.

## Workflow

1. Name the user-observable or system contract and cite its authority.
1. Name the integration risk and components whose composition could fail.
1. Select the smallest real boundary that proves the contract.
1. Inventory applicable success, rejection, empty, shape, dtype, ordering, reset-mode, reproducibility, and failure scenarios.
1. Design deterministic inputs, fixture ownership, temporary paths, process environment, and cleanup.
1. Exercise production entry points and real internal components. Simulate only genuinely external optional boundaries.
1. Assert complete results: exit status, output streams or files, arrays, trace fields, shapes, dtypes, and prohibited side effects.
1. Run the focused integration tests, then the repository gate at final integration or commit time.

## Quality rules

### Test intended behavior, not current assembly

- Derive expected traces and decoded results independently from `docs/math-spec.md` or an explicitly worked example.
- Do not generate expected data by calling the same helpers or pipeline under test.
- Existing snapshots and golden files are evidence only. Review their provenance before trusting them.

### Use production-faithful composition

- Instantiate real encoders, layers, simulators, decoders, configuration loaders, and CLI handlers when they are inside the boundary.
- Do not mock internal numerical components and then claim the assembled pipeline works.
- Invoke CLI behavior through a subprocess when process exit status, module entry points, stdout/stderr separation, environment handling, or packaging is the risk. Directly calling `main()` is sufficient only when those process boundaries are irrelevant.
- Use `tmp_path` and explicit UTF-8 data for files. Never depend on the developer's working directory except where the CLI contract explicitly defines it.

### Preserve numerical and data invariants

When applicable, assert:

- time-major spike orientation;
- `(output_neurons, input_features)` weight orientation;
- `numpy.bool_` spike dtype and default `numpy.float64` model dtype;
- `I[t] = W @ X[t]` and the specified update order;
- hard-reset and soft-reset semantics;
- complete timestep traces, not only final state;
- caller-owned inputs remain unchanged across the assembled pipeline.

### Make randomness reproducible

- Inject a locally seeded `numpy.random.Generator` through the public production path.
- Prove repeated construction with equivalent seeds yields the declared result where reproducibility is part of the contract.
- Do not seed or inspect NumPy's global RNG to make a test pass.
- Avoid statistical assertions whose occasional failure is accepted as normal.

### Test CLI contracts completely

For CLI scenarios, assert the applicable combination of:

- zero or nonzero exit status;
- stdout content intended for users;
- stderr diagnostics for invalid input;
- created or unchanged files;
- stable, documented serialization or table structure;
- absence of tracebacks for handled user errors.

Do not pin incidental whitespace or prose unless it is a documented interface. Do pin machine-readable output exactly when the format is public.

### Treat examples as executable contracts

- The handwritten two-input/two-neuron example must use its declared inputs and independently calculated expected trace.
- Examples must exercise production APIs rather than duplicate the equations in separate demonstration code.
- A documentation snippet is covered only if the executed source is the source shown to users or a test explicitly exercises the snippet.

### Keep optional reference tests subordinate

- Mark external-library comparisons with `pytest.mark.reference`.
- Production code must not import or call the reference implementation.
- A reference mismatch is evidence to investigate, not permission to override SpikeLab's specified convention.
- The ordinary non-reference suite must remain complete and deterministic without the optional library installed.

### Isolate and clean up

- Control environment variables, locale-sensitive output, current directory, temporary files, and subprocess timeouts when they affect the result.
- Never use live network services, credentials, sleeps, or residual artifacts.
- Clean up even after assertions fail. Leaked processes or files outside pytest-owned temporary paths are defects.

## Review checklist

Before accepting an integration test, verify:

1. It names an actual composition or process-boundary risk.
1. Expected behavior comes from an authoritative contract.
1. Internal components relevant to the claim are real.
1. The test would fail for a plausible wiring, orientation, update-order, reset, serialization, or entry-point defect.
1. Inputs, randomness, filesystem state, and environment are deterministic and isolated.
1. Assertions cover the complete observable outcome and relevant prohibited effects.
1. Numerical expectations are independently calculated with justified tolerances.
1. Caller-owned data and global RNG state remain protected where applicable.
1. CLI failures are diagnostic without leaking tracebacks or machine-specific details.
1. Optional reference behavior cannot redefine production behavior.
1. The test passes alone and in the full non-reference suite.
1. Cleanup leaves no process, file, environment, or global-state residue.

For read-only audits, report **Yes**, **No**, **Not verified**, or **Not applicable** with direct evidence. A **No** blocks acceptance.

## Verification and report

Run the narrow final set first, for example:

```bash
pytest tests/test_cli.py tests/test_simulation_pipeline.py -q
```

At completion, run the full gate in `AGENTS.md`. Report the boundary exercised, exact commands and results, authoritative oracle, any deferred optional-reference evidence, and residual risk.
