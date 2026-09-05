# Verification

SpikeLab SNN verifies its own mathematical contract. [`math-spec.md`](math-spec.md) is normative; external libraries and handwritten notes are supporting comparisons, not authorities.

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
- snnTorch supports training, batching, autograd, and accelerator execution that are outside SpikeLab SNN's model and comparison scope.

The `reference` extra and separate CI job are development-only. Production code never imports PyTorch or snnTorch, and the required suite excludes marked tests with `-m "not reference"`.

A passing comparison shows agreement only for the selected aligned traces. It does not prove that snnTorch defines SpikeLab SNN's equations, equivalence for untested inputs or future versions, biological fidelity, numerical identity across platforms, or correctness of non-numerical contracts. A disagreement must be investigated as a convention or implementation difference; the normative equations must not be changed merely to match the reference package.

## Reproducibility limits

Rate encoding uses an explicit seed or an injected local `numpy.random.Generator`; it never
consumes NumPy's global random state. When a CLI rate override has neither a command-line seed nor
an existing rate configuration seed, the CLI draws a 128-bit seed from operating-system entropy
and constructs the local generator from it. The generated seed is printed and serialized before
it is needed for replay. Deterministic encoders and the LIF simulation do not use randomness.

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

CI runs the required gate on Python 3.11 and 3.12 on Linux and Python 3.12 on Windows. It also executes every checked-in example, audits installed dependencies, builds both source and wheel distributions, installs the wheel into a clean environment, and exercises the installed quick start and handwritten demo. A `v*` candidate tag must match the version in `pyproject.toml`; successful candidate distributions are retained as CI verification artifacts. The workflow has no publication step, and `v0.1.0` will not be uploaded to PyPI.

### Name collision check

Checked on 2026-08-30:

- the configured Git remote reserves the intended `lpborsos/spikelab-snn` repository namespace;
- the PyPI JSON endpoint for the normalized distribution name `spikelab-snn` returned HTTP 404, indicating that no distribution currently occupies the name;
- a public web search found historical projects named SPIKELAB, including the known UCSC neuroscience project, but no indexed project using the exact “SpikeLab SNN” product name or `spikelab-snn` repository/distribution name.

The distinct product name “SpikeLab SNN” remains necessary because “SpikeLab” alone is already in use. The PyPI check satisfies the PRD's final distribution-name collision criterion; it does not indicate publication intent. No PyPI upload is planned. If that policy changes in a later release, name availability must be checked again before publication.
