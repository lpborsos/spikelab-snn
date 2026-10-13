# Complete worked learning examples

## Scope

Write complete proposed mathematical walkthroughs for all planned `0.3.0` training methods and all six `0.4.0` methods. Each walkthrough identifies inputs, parameters, hyperparameters, state, why the values and equations were selected, every substituted calculation, and the final outcome. Learning examples include proposed updates, explicit application, and frozen inference using the resulting weights. No production code or accepted numerical conventions change.

## Deliverables and ownership

- `docs/worked-examples-0.3.0.md`: single-step multilayer surrogate learning, short full BPTT, plain SGD, a fully enumerated repeated run, learned-weight inference, and asymmetric gradient oracles.
- `docs/worked-examples-0.4.0.md`: Hebbian learning, pair-based STDP, reward-modulated STDP, adaptive thresholds, and refractory periods.
- `docs/worked-recurrence-0.4.0.md`: delayed recurrent forward simulation, complete feedback gradients and update, and resulting inference.
- Main editor: integrate links and example requirements into both PRDs and existing teaching/verification documentation; independently recompute the arithmetic.

Each new document has one independent writer. Calculations use explicit deterministic values and the currently proposed PRD equations. Mathematical approval remains a prerequisite to implementation; checking arithmetic does not approve a convention or claim implementation exists.

The requested scope correction removes the non-spiking comparison from the release PRD, roadmap, worked examples, README, and review prompts. Keep every SNN calculation and all six `0.4.0` topics. Renumber the remaining worked-example sections and prompts, preserve stable surviving requirement IDs, and verify that no links or acceptance references require the removed comparison.

## Verification

Completed documentation verification used in-memory Python 3.12.3 calculations, with no production package imports or source/test changes:

- Exact rational forward sensitivities, with a separate weight variable at each timestep, independently reproduced the hand-derived reverse-pass gradient sums and per-timestep contributions for the scalar, asymmetric multilayer, and recurrent examples. This checks the declared surrogate graph, not a finite difference of hard spikes.
- Both full scalar learning iterations were recomputed: hard-forward loss `1/2 -> 2/9 -> 0`. Written final fractions and binary64 weight representations were checked against the calculations.
- The one-step asymmetric oracle gave `25/64 -> 1/64`; the three-step asymmetric oracle gave `169/576 -> 17/576`, including all updated-weight forward states.
- The separate surrogate primitive calculation was checked without treating it as the hard SNN's derivative.
- Recurrent gradients were `G_R=[[26/729,4/81],[-10/243,-4/81]]` and diagnostic `G_W=[[235/6561],[-101/2916]]`. Applying the declared feedback-only update changed membranes but preserved the spike train and loss `2/9`; the plateau is documented. Zero-feedback, transpose, and detached-feedback comparisons were also checked.
- Independent pair enumeration checked all STDP pairs, closure contributions, immediate reward signs, and the no-retroactive-effect delayed-reward example. Local-rule updates and their final inference traces were recomputed.
- Every adaptive and refractory example was recomputed, including soft reset, zero-extension reductions, retention/duration boundaries, blocked-current disposal, and fresh records. A last-spike-time formulation independently checked the refractory counter.
- Binary64 recurrent inference preserved the rational oracle's spikes and matched currents/membranes within `atol=rtol=1e-12`; maximum observed absolute discrepancy was `1.1102230246251565e-16`. The text distinguishes this approximation from lossless persistence of the actual float64 arrays.
- All three documents received a fresh-reader completeness review. The recurrence review identified a rational-versus-float64 round-trip ambiguity; the wording was corrected and the numerical tolerance checked.

Both PRDs now link the complete walkthroughs and require review of supplied calculations rather than deferring their authorship to implementation. README, math-spec, verification, and definition-of-done guidance are synchronized. Local file/heading links, all 11 `SPL03` and 18 `SPL04` task definitions/references, and dependency order were checked. Final Markdown formatting is checked with `.venv/bin/python -m mdformat --check .`.

After the scope correction, all 38 local links in the six affected documents resolve, every surviving release story/evidence/task/epic reference has a definition, and the walkthrough has seven numbered SNN sections. The review file contains eight complete prompts: two `0.3.0` topics and six `0.4.0` topics. Removed comparison requirements and equations have no remaining references in the current release PRD, walkthrough, or prompts. The repository gate below was rerun successfully after the removal.

The existing package's required verification gate also passed, using `.venv/bin/python -m` for each command:

- `ruff format --check .`: 60 files already formatted.
- `mdformat --check .`: passed.
- `ruff check .`: passed.
- `mypy src/spikelab_snn`: passed for 28 source files.
- `pytest -m "not reference" --cov=spikelab_snn --cov-fail-under=90`: 450 passed, two reference tests deselected, 93.92% coverage.
- `build --outdir <temporary-directory>`: built the current `0.2.0` sdist and wheel; temporary outputs were removed afterward.

The new learning evidence is mathematical, not executable package behavior. Existing regression tests and the `0.2.0` build do not establish that future training, model saving/loading, or CLI features exist. All future mathematical approvals and implementation/release evidence remain required.
