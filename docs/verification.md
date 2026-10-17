# Verification

SpikeLab SNN verifies its own mathematical contract. [`math-spec.md`](math-spec.md) is normative; external libraries and handwritten notes are supporting comparisons, not authorities.

## Evidence for the guiding pillar

The project demonstrates mathematics through the simplest complete simulations of inference and learning. Verification must explain why a result is correct: use independent short calculations of state transitions, derivatives or plasticity terms, and weight updates. Coverage percentages and successful execution cannot replace those calculations.

The accepted [0.3.0](project-management/PRD-0.3.0.md) evidence and proposed [0.4.0](project-management/PRD-0.4.0.md) work follow these requirements:

- A smallest teaching example plus a slightly larger asymmetric oracle where needed to detect orientation or missing gradient paths.
- Separate evidence for forward inference, frozen proposed updates, applied updates, and inference with the resulting parameters.
- Explicit gradients through both layers and time, and later through delayed feedback weights. Local plasticity examples instead verify their own update rules; they are not presented as loss gradients.
- Independent evaluation of the chosen surrogate backward equations. Finite differences may check smooth subexpressions, but not validate a substituted spike derivative against the hard-spiking forward model.
- Boundary and initial-state cases, caller-owned input/weight safety, deterministic replay, and unchanged legacy traces.
- Actual runnable examples and the full release gate before claiming implementation complete. A proposed example or future acceptance table is not passed evidence.

Keep adaptive thresholds, refractory periods, and local learning demonstrations separately testable. Do not infer support for every combination from passing isolated examples. The records below concern existing releases only.

### Complete learning calculations and approval status

The [0.3.0 walkthroughs](worked-examples-0.3.0.md), [0.4.0 local/state walkthroughs](worked-examples-0.4.0.md), and [0.4.0 recurrent walkthrough](worked-recurrence-0.4.0.md) provide the actual step-by-step mathematics, not only an inventory of examples to write. Each method identifies inputs, parameters, hyperparameters, and states; explains formula/value choices; substitutes numbers throughout the calculation; and finishes with the resulting weights or state and inference outcome.

Check every displayed sequence and update using full-precision arithmetic, with exact fractions where practical. For temporal and multilayer gradients, an independent forward-sensitivity calculation through the declared surrogate graph can check a hand-derived reverse pass without finite-differencing hard spikes. Numerical agreement checks arithmetic under a convention; it neither approves that convention nor proves any future package implementation.

The `0.3.0` directions, fixtures, and concrete [numerical tolerance policy](math-spec.md#approved-teaching-evidence-and-tolerances) are accepted under ADR-0003. [EP03-01](plans/SPL03-003.md) freezes interfaces and records schema/readiness smoke evidence; it does not establish production training or release completion. Use full-precision independent references for numerical tests, exact spikes and saved parameter bits, and separate allowances only for rounded documentation displays. The `0.4.0` extensions still require their own approval.

### EP03-02 numerical implementation evidence

The accepted `0.3.0` numerical core is implemented, independently tested, and directly
exercised; [SPL03-010](plans/SPL03-010.md), [SPL03-011](plans/SPL03-011.md),
and [SPL03-012](plans/SPL03-012.md) record ordered evidence and the local gate.
`tests/test_two_layer.py` checks full forward traces and boundaries.
`tests/test_training.py` uses exact rational scalar forward sensitivities
independent of production's reverse recurrence to check all nine gradient fields,
both matrices, reset/time paths, ownership, and failure behavior.
`tests/test_training_run.py` exercises actual fixed-count application and final
inference, including caller mutation during streaming and failure without a
completion report.

The direct two-update smoke observes losses `1/2, 2/9, 0` and output trains
`000, 001, 111`. These are numerical EP03-02 results, not installed teaching
inventory, CLI, saved-model reload, remote CI, or `0.3.0` release evidence.
Use `.venv/bin/pytest tests/test_two_layer.py tests/test_training.py tests/test_training_run.py -q`
for the focused numerical gate.

### EP03-03 application and model evidence

[SPL03-020](plans/SPL03-020.md) and [SPL03-021](plans/SPL03-021.md) record the
ordered persistence and CLI implementation, focused checks, direct CLI smoke,
and repository gate. `tests/test_model_serialization.py` verifies lossless
settings, malformed artifacts, overwrite policy, and fresh-process forward
equivalence. `tests/test_training_config.py` covers strict schemas and ownership;
`tests/test_training_cli.py` exercises real subprocess modes, complete diagnostic
records, approved arithmetic, evidence output, reload, and failure statuses.

The direct CLI smoke observes losses `1/2, 2/9, 0`, trained matrices
`[[1.128264184457218]]` and `[[1.0834365477652739]]`, and final output `111`.
Separate-process inference matches all ten forward arrays exactly. Walkthrough
reports zero applied updates. These contribute EP03-03 evidence to EV03-04/06;
they do not complete EP03-04's teaching inventory, release ledger, or remote CI.

```bash
.venv/bin/pytest tests/test_core.py tests/test_model_serialization.py tests/test_training_config.py tests/test_training_cli.py -q
```

### EP03-04 teaching and release evidence

[SPL03-030](plans/SPL03-030.md) records actual execution of the Python walkthrough
and all five shipped TOMLs; [SPL03-031](plans/SPL03-031.md) maps Section 7
regressions to their independent numerical or consumer-visible assertions.
Initial focused tests passed (278); the initial non-reference suite passed
(731 tests, 2 optional-reference deselections, 93.48% coverage). After authorized
candidate preparation, 76 focused metadata/CLI/persistence tests and the full
730-test suite passed, again with 2 deselections and 93.48% coverage. The count
difference is removal of a literal-version scaffold assertion, not numerical
or consumer-contract coverage. Both whole-tree format checks, lint, typing,
build, and the `0.3.0` clean-wheel teaching/reload smoke also passed.

The [release ledger](plans/SPL03-032.md#executed-release-evidence-ledger) records
the exact environment, fixture commands, expected/actual values, clean-wheel
execution outside the checkout, and fresh-process replay of all ten forward
arrays and eight parameter arrays. It preserves initial failures and authorization
boundaries separately from subsequent successful gates. Local numerical success
alone is not platform CI or maintainer release completion.

On 2026-10-17, the maintainer approved `0.3.0` completion and closure of EP03-04.
[CI run 39010266228](https://github.com/lpborsos/spikelab-snn/actions/runs/39010266228)
passed on SHA `65095da200aa4366217549858950a27ed8924cb0`: Ubuntu Python 3.11/3.12,
Windows Python 3.12, optional snnTorch, dependency audit, and candidate
distributions all passed. [SPL03-032, EV03-07, and all `0.3.0` acceptance
criteria are complete](plans/SPL03-032.md#release-completion).
`0.3.0` is complete; not tagged or published. Tagging and publication are not authorized.

```bash
python examples/training_walkthrough.py
python -m spikelab_snn train --config examples/training-one-step.toml --json
python -m spikelab_snn train --config examples/training-bptt.toml --json
python -m spikelab_snn train --config examples/training-one-update.toml --json
python -m spikelab_snn train --config examples/training-repeated.toml --json
```

See the [executable inventory](worked-examples-0.3.0.md#executable-inventory)
for saved-model and target-free inference commands. The maintainer authorized
format-only repair of the eight review notes and `0.3.0` candidate metadata;
the candidate gate results are recorded separately from the initial failures.

## Golden handwritten example

The reciprocal-latency golden case uses two input values, two output neurons, and six timesteps.
It is executable through `examples/handwritten-reciprocal-latency.toml`. The companion rate
configuration uses raw values `[2, 3]` with `max_expected_value = 5`. The linear-latency
configuration uses the same raw values with expected range `[0, 5]` and `zero_policy="last"`;
neither requires callers to pre-normalize inputs. The reciprocal golden case is:

```text
values = [2, 3]
scale = 6
W = [[ 0.5, 1.5],
     [-1.0, 2.0]]
theta = [0.1, 0.5]
beta = [0.5, 0.5]
reset = hard
U_post[-1] = [0.0, 0.0]
```

### Encoding calculation

Reciprocal latency uses

```text
t_candidate = ceil(scale / value) - 1
```

The first input spikes at `ceil(6 / 2) - 1 = 2`. The second spikes at `ceil(6 / 3) - 1 = 1`. This gives the time-major input array

```text
X = [[0, 0],
     [0, 1],
     [1, 0],
     [0, 0],
     [0, 0],
     [0, 0]]
```

### Timestep calculation

Each row applies the same order:

```text
I[t]      = W @ X[t]
U_pre[t]  = beta * U_post[t-1] + I[t]
S[t]      = U_pre[t] >= theta
U_post[t] = where(S[t], 0, U_pre[t])
```

| `t` | `X[t]`   | `I[t]`        | `U_pre[t]`      | `S[t]`   | `U_post[t]`     |
| --: | -------- | ------------- | --------------- | -------- | --------------- |
|   0 | `[0, 0]` | `[0.0, 0.0]`  | `[0.0, 0.0]`    | `[0, 0]` | `[0.0, 0.0]`    |
|   1 | `[0, 1]` | `[1.5, 2.0]`  | `[1.5, 2.0]`    | `[1, 1]` | `[0.0, 0.0]`    |
|   2 | `[1, 0]` | `[0.5, -1.0]` | `[0.5, -1.0]`   | `[1, 0]` | `[0.0, -1.0]`   |
|   3 | `[0, 0]` | `[0.0, 0.0]`  | `[0.0, -0.5]`   | `[0, 0]` | `[0.0, -0.5]`   |
|   4 | `[0, 0]` | `[0.0, 0.0]`  | `[0.0, -0.25]`  | `[0, 0]` | `[0.0, -0.25]`  |
|   5 | `[0, 0]` | `[0.0, 0.0]`  | `[0.0, -0.125]` | `[0, 0]` | `[0.0, -0.125]` |

The output spike counts are `[2, 1]`. [`tests/golden/test_handwritten.py`](../tests/golden/test_handwritten.py) stores every expected array independently and compares all five traces, not only the final count.

The source notes used a different leak placement and contained a weight-orientation ambiguity. The implemented example follows the PRD correction: weights are `(output_neurons, input_features)`, current is `W @ X[t]`, and leak acts on the previous post-reset membrane before current integration.

### Linear-latency companion

For `examples/handwritten-linear-latency.toml`, the configured bounds normalize `[2, 3]` to
`[0.4, 0.6]`. At `T = 6`, round-half-up gives zero-based spike indices `[3, 2]`, or one-based
steps `[4, 3]`. These are the same input spikes as the previous normalized configuration, so
the network traces are unchanged. `zero_policy="last"` acts on the raw minimum `0`, which is
absent from this input. Non-finite values and values outside `[0, 5]` are errors, not candidates
for clipping or observed-data auto-ranging.

## Tests mapped to equations and contracts

| Mathematical rule or public contract                                                          | Primary evidence                                                                      |
| --------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------- |
| Time-major boolean spike arrays and boundary normalization                                    | `tests/test_core.py`, `tests/test_rate_encoding.py`, `tests/test_latency_encoding.py` |
| Rate probability scaling, explicit clipping, and local seeded randomness                      | `tests/test_rate_encoding.py`                                                         |
| Linear latency range normalization, strict bounds, half-up timing, and normalized-zero policy | `tests/test_latency_encoding.py`, `tests/test_config.py`                              |
| Reciprocal `ceil(scale / value) - 1` timing and range policies                                | `tests/test_latency_encoding.py`                                                      |
| Weight shape `(N_out, N_in)` and `I[t] = W @ X[t]`                                            | `tests/test_dense_projection.py`, `tests/golden/test_handwritten.py`                  |
| `U_pre[t] = beta * U_post[t-1] + I[t]`                                                        | `tests/test_lif.py`, `tests/test_simulation.py`, `tests/golden/test_handwritten.py`   |
| Inclusive threshold comparison `U_pre[t] >= theta`                                            | `tests/test_lif.py`                                                                   |
| Hard reset to zero                                                                            | `tests/test_lif.py`, `tests/test_simulation.py`                                       |
| Soft reset subtracting one threshold                                                          | `tests/test_lif.py`, `tests/test_simulation.py`                                       |
| Caller-owned arrays remain unchanged; stored arrays are owned and read-only                   | `tests/test_core.py`, `tests/test_dense_projection.py`, `tests/test_simulation.py`    |
| Spike-count and first-spike tie semantics                                                     | `tests/test_decoding.py`                                                              |
| TOML schema and field-level validation                                                        | `tests/test_config.py`                                                                |
| Lossless NPZ round trip, JSON metadata, CSV convenience export, and overwrite policy          | `tests/test_serialization.py`                                                         |
| CLI commands, JSON output, and exit-code mapping                                              | `tests/test_cli.py`                                                                   |
| Headless plotting and optional dependency boundary                                            | `tests/test_visualization.py`                                                         |
| Executable repository examples                                                                | `tests/test_examples.py`                                                              |
| Convention-aligned dense LIF traces against optional snnTorch                                 | `tests/reference/test_snntorch_lif.py`                                                |

The focused golden test is useful for diagnosing numerical drift. The complete non-reference suite also defends validation, immutability, serialization, CLI, and packaging-facing behavior that a single numerical example cannot cover.

## Version 0.2.0 encoding evidence

The [release PRD](project-management/PRD-0.2.0.md) and [ADR-0002](adr/0002-encoding-inputs-and-clock.md) define the extension while preserving the original golden trace. `tests/test_encoding_v02.py` exercises the numerical contracts; `tests/test_config_v02.py` adds typed schema, clock, ownership, and non-symmetric readout evidence; `tests/test_encoding_integration_v02.py` executes complete commands and artifact round trips.

| Example                | Independent expected result                                                                                     |
| ---------------------- | --------------------------------------------------------------------------------------------------------------- |
| Direct events / spikes | ON at step `1`, OFF at `3`; current `[0,1,0,-1,0]`, output `[0,1,0,0,0]`                                        |
| Delta                  | Adjacent changes from six samples yield five rows; current `[0,1,-1,0,1]`, output `[0,1,0,0,1]`                 |
| Population TTFS        | Strengths `[exp(-2),exp(-0.5),1,exp(-0.5),exp(-2)]`; indices `[4,2,0,2,4]` at `T=6`; current `[1,0,2,0,2,0]`    |
| Rank                   | Values `[0.2,0.9,0.6,0.4]` yield feature spike indices `[3,0,1,2]`; ties preserve competition gaps              |
| Burst                  | `3/5` gives `50-0.6*(50-10)=26 ms`; four events at `[0,26,52,78] ms`                                            |
| Phase                  | `3/5` gives `(1-0.6)*100=40 ms`; events `[40,140,240] ms` in `250 ms`                                           |
| Poisson                | Seed `7`, rate `6 Hz`, `dt=1 ms`, `T=1000`: occupied indices `[117,288,383,532,567]`; no expected-count forcing |

Poisson unit evidence supplies narrow unit-exponential draws at the RNG boundary to distinguish actual continuous arrivals from occupied-bin sampling. Integration seed oracles were derived independently from PCG64 exponential draws and cumulative waiting-time sums. The second identical Poisson record in an advancing seed-7 stream occupies `[1,469,565,615,705,758,907]`, not the first record's indices. Population-Poisson has analogous separate per-channel and per-record oracles. Population-Bernoulli expected trains use independent seeded uniform draws against the stated Gaussian strengths, not the production encoder.

The per-neuron-width integration uses two features, two centers, `sigmas=[[0.5,1],[2,0.5]]`, and non-symmetric weights `[[1,10,100,1000],[-2,-3,-5,-7]]`. At `T=9`, channel indices are `[0,3,1,0]`, producing nonzero current rows `[1001,-9]`, `[100,-5]`, and `[10,-3]` at steps `0`, `1`, and `3`. An all-ones network alone would not detect channel swaps.

| Requirement group | Evidence                                                                                                                                     |
| ----------------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| FR02-001/002      | Exact shapes, Boolean/float64 ownership, raw/encoded width validation, optional clock and excluded endpoint                                  |
| FR02-010/011      | Both direct input kinds, empty/unsorted/colliding events, adjacent threshold equality, no accumulation or leading row                        |
| FR02-012/013      | Continuous Poisson draws, local RNG progression, Gaussian strengths, complete width matrices, all three output stages                        |
| FR02-014/015/016  | Signed tied ranks, bounded/fractional bursts, phase origin and both zero policies                                                            |
| FR02-020/021      | Real TOML and equivalent standalone flags, effective parameter-only overrides, reversible clipping, sigma replacement, invalid-option errors |
| FR02-022/023      | All typed sequential records, no effects from bad late input, advancing seeds, full per-record configuration, five-array NPZ and inspection  |
| FR02-024/030      | Thirteen runnable handwritten files, installed presets, updated public docs and cross-platform CI commands                                   |

Run all focused extension evidence with:

```bash
pytest tests/test_encoding_v02.py tests/test_config_v02.py tests/test_encoding_integration_v02.py
```

Each new file is exercised through standalone encoding, a real configured simulation, its installed demo, and a two-record sequential simulation. Deterministic expectations and seeded oracles cover all five saved trace arrays and meaningful decoded outputs. Additional cases exercise both sigma forms, both phase zero policies, parameter-only changes, empty event records, invalid later records, and explicit channel labels separate from output neurons.

## Optional reference comparisons

[`tests/reference/test_snntorch_lif.py`](../tests/reference/test_snntorch_lif.py) compares two deterministic dense LIF simulations with snnTorch `Leaky`: hard reset against `reset_mechanism="zero"` and soft reset against `reset_mechanism="subtract"`. Both cases compare the full dense-current, output-spike, and post-reset membrane traces.

Install and run the optional comparison independently:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev,reference]"
pytest -m reference tests/reference
```

The comparison aligns these conventions deliberately:

- PyTorch tensors use `float64` to match SpikeLab SNN rather than PyTorch's usual `float32` default.
- `reset_delay=False` makes snnTorch apply the selected reset in the firing timestep.
- The input is advanced one unbatched timestep at a time, and the dense weight matrix uses `(output_neurons, input_features)` orientation.
- Selected membrane values cross thresholds strictly; none equal a threshold.
- Soft-reset inputs keep each post-reset membrane below threshold, avoiding repeated-reset behavior outside the selected comparison.

Known differences remain explicit:

- SpikeLab SNN fires on `U_pre >= theta`; snnTorch's disabled-surrogate path fires on `U > theta`. Threshold-equality behavior is therefore excluded from the comparison and remains covered by SpikeLab SNN's own unit tests.
- SpikeLab SNN validates `beta` in `[0, 1]`; snnTorch clips `beta` during its forward pass. The comparison supplies already-valid values and does not compare invalid-input policy.
- snnTorch defaults to subtractive reset with delayed reset, while SpikeLab SNN requires an explicit hard or soft reset applied in the firing timestep. The tests override both snnTorch defaults.
- snnTorch's training APIs, batching, autograd, and accelerator execution are outside this forward-only comparison's scope. SpikeLab SNN's explicit two-layer training is verified independently above.

The `reference` extra and separate CI job are development-only. Production code never imports PyTorch or snnTorch, and the required suite excludes marked tests with `-m "not reference"`.

A passing comparison shows agreement only for the selected aligned traces. It does not prove that snnTorch defines SpikeLab SNN's equations, equivalence for untested inputs or future versions, biological fidelity, numerical identity across platforms, or correctness of non-numerical contracts. A disagreement must be investigated as a convention or implementation difference; the normative equations must not be changed merely to match the reference package.

## Reproducibility limits

Bernoulli and Poisson, including population outputs, use explicit seeds or injected local generators. When a CLI simulation switches to a stochastic mode or output stage without a supplied seed, it generates a 128-bit seed from operating-system entropy and records it. Standalone/TOML stochastic configurations require a seed. Deterministic encoders and LIF do not use randomness. Sequential records reset physical origins and membrane state while advancing the generator; the replay unit is the complete ordered dataset, not a later record's initial seed alone.

The same SpikeLab SNN version, configuration, seed, Python version, NumPy version, and platform
should reproduce the same output. Bit-for-bit reproducibility is not guaranteed across every
future NumPy random implementation, CPU architecture, BLAS implementation, or operating system.
Serialized metadata records the package version, effective configuration, seed, trace shapes,
counts, and first-spike values needed to interpret and replay a run.

See [`limitations.md`](limitations.md) for the broader numerical and model-scope limits.

## Required verification commands

Run focused tests while changing a component, then execute the repository gate from the project root:

```bash
ruff format --check .
mdformat --check .
ruff check .
mypy src/spikelab_snn
pytest -m "not reference" --cov=spikelab_snn --cov-fail-under=90
python -m build
```

## Release gate

CI runs the required gate on Python 3.11 and 3.12 on Linux and Python 3.12 on Windows. Its commands execute all thirteen handwritten files, existing Python examples, and the new checked training walkthrough/TOMLs; audit dependencies; build source and wheel distributions; and exercise a clean installed wheel including expanded encoders, training, and frozen reload. Candidate tags must match `pyproject.toml`. The workflow retains artifacts but has no publication step. [CI run 39010266228](https://github.com/lpborsos/spikelab-snn/actions/runs/39010266228) passed the platform, optional-reference, audit, and distribution gates on SHA `65095da200aa4366217549858950a27ed8924cb0`; this is remote evidence, separate from the local Linux results. Historical encoding evidence is in [SPL02-001](plans/SPL02-001.md). The [0.3.0 completion record](plans/SPL03-032.md#release-completion) records all acceptance criteria complete and maintainer approval on 2026-10-17. `0.3.0` is complete; not tagged or published. Tagging and publication remain unauthorized.

### Name collision check

Checked on 2026-08-30:

- the configured Git remote reserves the intended `lpborsos/spikelab-snn` repository namespace;
- the PyPI JSON endpoint for the normalized distribution name `spikelab-snn` returned HTTP 404, indicating that no distribution currently occupies the name;
- a public web search found historical projects named SPIKELAB, including the known UCSC neuroscience project, but no indexed project using the exact “SpikeLab SNN” product name or `spikelab-snn` repository/distribution name.

The distinct product name “SpikeLab SNN” remains necessary because “SpikeLab” alone is already in use. The PyPI check satisfies the PRD's final distribution-name collision criterion; it does not indicate publication intent. No PyPI upload is planned. If that policy changes in a later release, name availability must be checked again before publication.
