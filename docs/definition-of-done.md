# Definition of done

Use this checklist before requesting review. Mark an item not applicable only when the pull request explains why.

## Requirement and scope

- [ ] The task ID and requirement IDs are recorded.
- [ ] Every acceptance criterion is satisfied with observable evidence.
- [ ] Dependencies are complete and no unresolved mathematical decision remains.
- [ ] The implementation is the smallest complete change for the task.
- [ ] The feature demonstrates a named mathematical principle with the smallest complete worked example; required inter-layer or temporal dependencies are not simplified away.
- [ ] Current capabilities, future requirements, and proposed mathematical choices are clearly distinguished.
- [ ] Deferred `0.5.0` ideas and downstream applications are not treated as prerequisites for the `0.4.0` project endpoint.
- [ ] The diff contains no unrelated refactor or scope expansion.
- [ ] No training, batching, recurrence, GPU support, plugin system, generated artifact, or large binary was added without explicit approval.

## Implementation contracts

- [ ] Production code is typed and documented according to repository conventions.
- [ ] Spike arrays remain time-major `numpy.bool_` arrays with shape `(timesteps, E)`.
- [ ] Weights remain `numpy.float64` arrays with shape `(output_neurons, E)` by default.
- [ ] Raw features `F` and encoded channels `E` are distinguished, including expansion order and direct-input provenance.
- [ ] Physical encoders require an explicit clock and obey half-open floor binning without changing LIF decay semantics.
- [ ] Numerical behavior uses `I[t] = W @ X[t]` and the update order in `docs/math-spec.md`.
- [ ] Caller-owned arrays are not mutated unexpectedly.
- [ ] Random behavior uses an injected local `numpy.random.Generator`, never global RNG state.
- [ ] Invalid inputs are not silently clipped unless a documented public policy requests clipping.
- [ ] Any change to equations, indexing, comparisons, orientation, reset semantics, or update order has maintainer approval and an accepted ADR.
- [ ] No unapproved runtime dependency or framework replacement was introduced.

## Tests and documentation

- [ ] Focused behavioral tests cover the changed contract, boundaries, and plausible regressions.
- [ ] Focused tests pass.
- [ ] Public behavior is reflected in the README or relevant document under `docs/`.
- [ ] Tests and documentation changed alongside behavior where applicable.
- [ ] Screenshots are included only when visualization output changed.
- [ ] Every new mathematical method has a complete plain-language example: all variables and chosen values with rationale, reasons for the formulas, each substituted calculation, intermediate results, and the final outcome. Formula lists or promises to derive an example later are insufficient.
- [ ] For learning changes, the walkthrough includes every forward/backward or plasticity step, proposed/applied updates, and final inference using resulting weights. Repeated learning enumerates every required iteration; verification checks caller-owned weight safety and independently recomputes the arithmetic.
- [ ] For surrogate learning, checks verify the defined backward rule without misrepresenting hard-threshold finite differences as its reference derivative.
- [ ] Two-layer numerical completion is distinguished from training CLI/model persistence and release completion; a bounded run reports every declared update and a separate last-iterate forward/loss result.
- [ ] Training CLI walkthrough and apply modes remain explicit; inference reloads both layers in a fresh process without training settings, malformed artifacts fail, and saved evidence is separate from inference parameters.
- [ ] Shipped teaching scripts and TOMLs reproduce the approved examples using an installed wheel; evidence records revision, environment, expected/actual values, and fresh-process replay.
- [ ] Release completion distinguishes local evidence from current platform CI, explicit metadata authorization, and the maintainer's completion decision; tagging/publication require separate permission.
- [ ] Optional neuron features are tested in their required demonstrations; unsupported combinations are explicit rather than implied.

## Full verification

- [ ] `ruff format --check .`
- [ ] `mdformat --check .`
- [ ] `ruff check .`
- [ ] `mypy src/spikelab_snn`
- [ ] `pytest -m "not reference" --cov=spikelab_snn --cov-fail-under=90`
- [ ] `python -m build`
- [ ] CI is green.

## Task closure

- [ ] The task plan or tracker is updated.
- [ ] The completion report lists changed files, exact verification commands, results, assumptions, and remaining risks.
- [ ] Any PRD deviation is identified and approved rather than left implicit.
