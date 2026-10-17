# Complete worked training examples for 0.3.0

## Status and how to read the arithmetic

These examples instantiate the approved training mathematics in [PRD-0.3.0 sections 5–7](project-management/PRD-0.3.0.md#5-approved-mathematical-design) and the [normative specification](math-spec.md#version-030-two-layer-supervised-training). Directions and fixtures were approved on 2026-10-12; [ADR-0003](adr/0003-explicit-two-layer-training.md) records the 2026-10-13 tolerance approval and numerical implementation authorization conditional on EP03-01 completion. The underlying single-layer LIF update is preserved.

EP03-02 implemented the numerical operations against these unchanged calculations;
EP03-03 added CLI/configuration and model persistence. See the [public API](public-api.md#two-layer-frozen-forward),
[numerical evidence](plans/SPL03-012.md), and [application evidence](plans/SPL03-021.md).
The executable inventory below connects the derivations to installed package operations;
it does not introduce another backward implementation or imply a `0.3.0` release.

The intended reader is learning how input spikes become a weight change. Each example therefore follows the same order: identify what is fixed and what can learn, run the hard forward model, calculate the loss, propagate the chosen backward rule, propose new weights, explicitly apply them, and run frozen inference again. The three-step example also spells out both iterations of a fixed two-update run. No random initialization, encoder, stopping rule, clipping, momentum, or hidden objective is used.

Fractions are exact. Decimal results are rounded to **12 places** for display; `≈` marks rounded arithmetic. Calculations used exact rational arithmetic for the SNN fixtures, including between learning iterations, rather than feeding displayed decimals into the next calculation. Float64 implementation checks use the [approved tolerance policy](math-spec.md#approved-teaching-evidence-and-tolerances): `rtol=1e-12`, `atol=1e-14` against full-precision references. Exact decimal transcription permits `5e-13` absolute rounding error; a direct float64-to-display check, if unavoidable, permits `5.1e-13` with zero relative tolerance. These display allowances never replace the implementation oracle. Agreement is not a promise of identical training bits across environments; spikes and persisted array bits remain exact.

## Executable inventory

Install this checkout using the [README installation instructions](../README.md#installation),
then run from the repository root. The [Python teaching entry point](../examples/training_walkthrough.py)
requires no arguments or import-path hacks:

```bash
python examples/training_walkthrough.py
```

It uses public package forward, proposal, explicit application, and persistence
operations with expected arithmetic from sections 1–4. The following TOMLs expose
the same fixtures through the existing CLI; they contain Boolean input spikes,
explicit zero initial membranes, threshold `1`, beta `1/2`, and soft reset.

| Fixture                                                            | Written derivation                                                               | Mode and expected result                                                                                                                                       |
| ------------------------------------------------------------------ | -------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [`training-one-step.toml`](../examples/training-one-step.toml)     | [Section 1](#1-a-standalone-one-step-chain-rule-and-applied-sgd)                 | `walkthrough`: weights `(1, 1/2)`, `eta=3/2`, hidden/output spikes `1`/`0`, loss `1/2`, gradients `(-2/9, -4/9)`, proposed weights `(4/3, 7/6)`, zero updates. |
| [`training-bptt.toml`](../examples/training-bptt.toml)             | [Section 2](#2-three-step-full-bptt-iteration-0-of-a-separate-two-update-run)    | `walkthrough`: weights `(4/5, 4/5)`, `eta=1/2`, hidden/output spikes `010`/`000`, loss `1/2`, gradients `(-195594185/541956096, -3475/13824)`, zero updates.   |
| [`training-one-update.toml`](../examples/training-one-update.toml) | [Section 1, application](#step-3-propose-then-explicitly-apply)                  | `apply`, exactly one update of the standalone one-step model: weights `(4/3, 7/6)`, final hidden/output spikes `1`/`1`, loss `0`.                              |
| [`training-repeated.toml`](../examples/training-repeated.toml)     | [Sections 2–4](#2-three-step-full-bptt-iteration-0-of-a-separate-two-update-run) | `apply`, exactly two updates of a separate three-step model: losses `1/2 -> 2/9 -> 0`, output spikes `000 -> 001 -> 111`, hidden spikes `010 -> 011 -> 111`.   |
| [`trained-inference.toml`](../examples/trained-inference.toml)     | [Section 4](#4-final-learned-weight-frozen-inference-and-persistence-boundary)   | Target-free input only; with the saved two-update model both layers spike `111`, with no objective or backward calculation.                                    |

The BPTT proposal and first applied pair are exactly
`(5313619693/5419560960, 127967/138240)`, approximately
`(0.980452057319, 0.925687210648)`. The final two-update pair is approximately
`(1.128264184457218, 1.0834365477652739)`. Keep actual computed arrays between
iterations and in saved models, never rounded display values.

```bash
python -m spikelab_snn train --config examples/training-one-step.toml
python -m spikelab_snn train --config examples/training-bptt.toml
python -m spikelab_snn train --config examples/training-one-update.toml
python -m spikelab_snn train --config examples/training-repeated.toml
```

Walkthrough only reports a proposal: original weights remain unchanged,
`proposal.applied=false`, and `updates_completed=0`. `updates` and model output
are forbidden in that mode. Apply explicitly selects the proposed parameters
and resets membrane to the fixed initial state before each next forward run.
The final forward report is not another update or best-iterate selection.
Append `--json` for the [versioned diagnostic records](plans/SPL03-003.md#versioned-json-diagnostic-records):
one walkthrough record, or one applied record per update followed by `complete`.
Both successful exit and that terminal record are required.

### Executable fresh-process save and reload

The [README save/reload commands](../README.md#save-and-reload-in-a-fresh-process)
show CLI allocation and automatic extraction of the terminal `model_directory`.
The Python entry point can also retain its final two-update model at an explicit,
new directory for a separate CLI process:

```bash
python examples/training_walkthrough.py --output artifacts/python-trained-model
python -m spikelab_snn infer --model artifacts/python-trained-model --config examples/trained-inference.toml --json
```

Inference loads `model.json` and lossless `parameters.npz`, not training targets
or provenance. Its single `inference` record has `updates_completed=0` and no
objective. Compare every `forward.hidden` and `forward.output` array with the
saved model's final pre-save forward: `input_spikes`, `synaptic_current`,
`membrane_pre_reset`, `output_spikes`, and `membrane_post_reset`.
Saved parameter bits and Boolean spikes are exact; replay in the same environment
with identical operation order is exact. Cross-environment numerical comparison
uses the approved fixture tolerance above, not a promise of universal bitwise
training identity. The equations and derivations below remain unchanged.

### Symbols, state, and ownership

Time is indexed `t = 0, 1, 2`; it is a step index, not milliseconds. Except in the explicitly labeled matrix oracle, there is one input, one hidden neuron, and one output neuron: `E = H = O = 1`. Thus `W1 = [[w1]]` and `W2 = [[w2]]` are `(1, 1)` output-by-input matrices. Input `X` has Boolean shape `(T, 1)`; writing `x[t] = 1` means `True`. Each target is the one-element float64 vector `[y]`. Spikes remain Boolean even though multiplication treats them as zero or one.

| Symbol             | Meaning and role                                                                                                                        |
| ------------------ | --------------------------------------------------------------------------------------------------------------------------------------- |
| `w1`, `w2`         | The only trainable parameters: input-to-hidden and hidden-to-output weights.                                                            |
| `theta1`, `theta2` | Fixed positive thresholds. All scalar examples use `1`, establishing a simple membrane scale.                                           |
| `beta1`, `beta2`   | Fixed per-step retained fractions. Both are `1/2`: previous state matters, but decays.                                                  |
| `u_l[t]`, `p_l[t]` | Mutable pre-reset and post-reset membrane states for layer `l`. Both initial post-reset states `p_l[-1]` are fixed at `0`.              |
| `i_l[t]`, `s_l[t]` | Current and Boolean spike for a layer. These are computed values, not learned parameters.                                               |
| `r`, `y`, `L`      | Output spike rate, supplied target rate, and scalar half-squared rate error.                                                            |
| `eta`              | Fixed positive learning rate. It controls the size of a proposed SGD displacement, not the forward dynamics.                            |
| `g_l[t]`           | Surrogate slope evaluated at the hard forward membrane distance `u_l[t] - theta_l`.                                                     |
| `B_l[t]`           | Adjoint entering through the current timestep's spike: output-loss contribution for layer 2, downstream-layer contribution for layer 1. |
| `Q_l[t]`           | Adjoint entering through the future post-reset state.                                                                                   |
| `D_l[t]`           | Combined adjoint of the current pre-reset membrane under the proposed surrogate convention.                                             |
| `C_l[t]`, `G_l`    | This timestep's weight-gradient contribution and the sum over all timesteps.                                                            |

An adjoint is the backward sensitivity assigned to a value: it measures how the objective responds to changing that value under the chosen backward rule. It is not another forward membrane. Initial states, targets, thresholds, leak, surrogate scale, and learning rate are not trained. Each new run begins from the same zero state. Every backward pass uses the old weights that generated its forward trace. Both new weights are calculated before either is selected for the next run.

### Forward, objective, backward, and update rules

At each timestep, hidden precedes output, with no inter-layer delay:

```text
i1[t] = w1*x[t]
u1[t] = beta1*p1[t-1] + i1[t]
s1[t] = 1 if u1[t] >= theta1, otherwise 0
p1[t] = u1[t] - theta1*s1[t]
i2[t] = w2*s1[t]
u2[t] = beta2*p2[t-1] + i2[t]
s2[t] = 1 if u2[t] >= theta2, otherwise 0
p2[t] = u2[t] - theta2*s2[t]
```

Threshold equality produces a spike. Soft reset subtracts one threshold; it does not force the state to zero, and does not emit multiple spikes in one step.

The proposed rate objective is

```text
r[j] = sum_t s2[t,j]/T
L = sum_j (r[j]-y[j])^2/(2*O)
B2[t,j] = (r[j]-y[j])/(O*T).
```

A rate says how often an output fired in the finite window. Averaging squared errors across outputs gives each output equal weight; the factor `1/2` cancels the `2` when differentiating a square. Averaging spikes over time contributes the second divisor `T`. For one output, `L = (r-y)^2/2` and `B2 = (r-y)/T`. This objective discards output spike timing within the window. It is chosen by the proposal, not derived as the only suitable loss.

The proposed fast-sigmoid surrogate rule is

```text
g(z) = 1/(1+abs(z))^2, with z = u_pre-theta
backward substitute: d(s)/d(u_pre) := g(z).
```

It supplies a finite nonzero teaching signal away from the threshold, is largest at threshold (`g(0)=1`), and decreases with distance. Its slope scale is fixed at one. **It is not the derivative of the hard threshold used above.** The forward spikes stay hard during learning as well as inference.

Because `p = u - theta*s`, differentiating the soft reset under that same substitution gives `dp/du := 1-theta*g`. Therefore the reverse recurrence is

```text
D1[T] = D2[T] = 0
Q_l[t] = beta_l*D_l[t+1]
B2[t] = (r-y)/(O*T)
D2[t] = g2[t]*B2[t] + (1-theta2*g2[t])*Q2[t]
B1[t] = w2*D2[t]
D1[t] = g1[t]*B1[t] + (1-theta1*g1[t])*Q1[t]
C1[t] = D1[t]*x[t];   G1 = sum_t C1[t]
C2[t] = D2[t]*s1[t];  G2 = sum_t C2[t]
w1_new = w1-eta*G1;   w2_new = w2-eta*G2.
```

The recurrence runs backward in time, output before hidden at each time. We will call `g*B` the **local contribution** and `(1-theta*g)*Q` the **temporal contribution**. The latter includes the reset derivative. Keeping only `Q` would detach reset and change the proposed mathematics. For general allowed thresholds the reset factor can be negative; the proposal does not clamp it. Here `theta=1` makes the displayed factors nonnegative.

SGD subtracts a gradient: a positive gradient proposes a smaller weight; a negative gradient proposes a larger weight. For a smooth objective this is the usual first-order descent direction. Here it is a surrogate proposal, so hard-forward loss improvement must be measured after a new forward run, not inferred from that sign.

## 1. A standalone one-step chain rule and applied SGD

This fixture is separate from the later three-step learning run. Its initial values are

```text
T=1; X=[[True]]; y=[1]
w1=1; w2=1/2; eta=3/2
beta1=beta2=1/2; theta1=theta2=1
p1[-1]=p2[-1]=0.
```

The input is active so both projections can participate. `w1=1` deliberately demonstrates threshold equality. `w2=1/2` makes the output initially silent while leaving a nonzero downstream weight for the hidden chain rule. `eta=3/2` gives simple exact updated fractions and crosses the output threshold in one applied step. It is a declared fixture value, not a recommended learning rate for other models. With only one timestep, leak is present in the definition but its initial-state product is zero and there is no temporal gradient.

### Step 1: hard forward and loss

| Quantity                    | Complete calculation       |
| --------------------------- | -------------------------- |
| Hidden current              | `i1[0]=1*1=1`              |
| Hidden pre-reset state      | `u1[0]=(1/2)*0+1=1`        |
| Hidden spike                | `s1[0]=1`, because `1>=1`  |
| Hidden post-reset state     | `p1[0]=1-1*1=0`            |
| Output current              | `i2[0]=(1/2)*1=1/2`        |
| Output pre-reset state      | `u2[0]=(1/2)*0+1/2=1/2`    |
| Output spike                | `s2[0]=0`, because `1/2<1` |
| Output post-reset state     | `p2[0]=1/2-1*0=1/2`        |
| Rate                        | `r=0/1=0`                  |
| Loss                        | `L=(0-1)^2/(2*1)=1/2`      |
| Direct output-spike adjoint | `B2[0]=(0-1)/(1*1)=-1`     |

### Step 2: surrogate slopes and complete chain rule

The terminal adjoints are `D1[1]=D2[1]=0`, so `Q1[0]=(1/2)*0=0` and `Q2[0]=(1/2)*0=0`.

```text
z2[0] = 1/2-1 = -1/2
 g2[0] = 1/(1+abs(-1/2))^2 = 1/(3/2)^2 = 4/9
 output local contribution = (4/9)*(-1) = -4/9
 output temporal contribution = (1-1*(4/9))*0 = (5/9)*0 = 0
 D2[0] = -4/9+0 = -4/9
 C2[0] = D2[0]*s1[0] = (-4/9)*1 = -4/9
 G2 = -4/9.

B1[0] = w2*D2[0] = (1/2)*(-4/9) = -2/9
z1[0] = 1-1 = 0
 g1[0] = 1/(1+abs(0))^2 = 1
 hidden local contribution = 1*(-2/9) = -2/9
 hidden temporal contribution = (1-1*1)*0 = 0
 D1[0] = -2/9+0 = -2/9
 C1[0] = D1[0]*x[0] = (-2/9)*1 = -2/9
 G1 = -2/9.
```

The hidden gradient traverses both projections: `G1 = B2*g2*w2*g1*x = (-1)*(4/9)*(1/2)*1*1 = -2/9`. Thus a silent output has not blocked the chosen surrogate signal. Neither weight has changed yet.

### Step 3: propose, then explicitly apply

```text
proposed w1_new = 1-(3/2)*(-2/9) = 1+1/3 = 4/3
proposed w2_new = 1/2-(3/2)*(-4/9) = 1/2+2/3 = 7/6.
```

Inspecting this proposal leaves the old pair `(1, 1/2)` untouched. Explicit application selects a new parameter pair `(4/3, 7/6)` for subsequent runs. It does not mutate the previous pair, target, input, or recorded trace. Both new values were calculated from the same old forward/backward pass; using `7/6` in the hidden backward calculation would be wrong.

### Step 4: new frozen inference

Reset both states to zero and use only the applied weights and forward settings:

```text
i1[0]=(4/3)*1=4/3
u1[0]=(1/2)*0+4/3=4/3
s1[0]=1 because 4/3>=1
p1[0]=4/3-1*1=1/3

i2[0]=(7/6)*1=7/6
u2[0]=(1/2)*0+7/6=7/6
s2[0]=1 because 7/6>=1
p2[0]=7/6-1*1=1/6
r=1/1=1.
```

Inference itself uses no target or backward rule. For the optional learning comparison, the unchanged target gives `L_new=(1-1)^2/2=0`, down from `1/2`. The old pair still produces the original silent output if selected again.

## 2. Three-step full BPTT: iteration 0 of a separate two-update run

Initialize a **new** model, not the one-step model's result:

```text
T=3; X=[[True],[True],[True]]; y=[1]
w1=w2=4/5; eta=1/2; declared update count=2
beta1=beta2=1/2; theta1=theta2=1
p1[-1]=p2[-1]=0 before every forward run.
```

Three active inputs keep the products readable while exposing accumulation and soft reset. Weights `4/5` place the hidden neuron below threshold at the first step and above it at the second. Leak `1/2` ensures both temporal paths matter; it is not a `beta=0` example disguised as BPTT. The output weight starts below threshold too. A fixed `eta=1/2` and exactly two updates produce the declared rate progression `0`, `1/3`, `1`; every pass appears below. The final parameters are the last iterate, never a selected earlier result.

### Step 1: every forward state

The hidden spike in a row is the output layer input **in that same row**.

#### Hidden layer

| `t` | Current                             | Pre-reset membrane                                   | Hard spike                    | Post-reset membrane                   |
| --- | ----------------------------------- | ---------------------------------------------------- | ----------------------------- | ------------------------------------- |
| 0   | `0.800000000000*1 ≈ 0.800000000000` | `0.5*0+0.800000000000 ≈ 0.800000000000`              | `0.800000000000 < 1`, so `0`  | `0.800000000000-1*0 ≈ 0.800000000000` |
| 1   | `0.800000000000*1 ≈ 0.800000000000` | `0.5*0.800000000000+0.800000000000 ≈ 1.200000000000` | `1.200000000000 >= 1`, so `1` | `1.200000000000-1*1 ≈ 0.200000000000` |
| 2   | `0.800000000000*1 ≈ 0.800000000000` | `0.5*0.200000000000+0.800000000000 ≈ 0.900000000000` | `0.900000000000 < 1`, so `0`  | `0.900000000000-1*0 ≈ 0.900000000000` |

#### Output layer

| `t` | Current                             | Pre-reset membrane                      | Hard spike                   | Post-reset membrane                   |
| --- | ----------------------------------- | --------------------------------------- | ---------------------------- | ------------------------------------- |
| 0   | `0.800000000000*0 ≈ 0`              | `0.5*0+0 ≈ 0`                           | `0 < 1`, so `0`              | `0-1*0 ≈ 0`                           |
| 1   | `0.800000000000*1 ≈ 0.800000000000` | `0.5*0+0.800000000000 ≈ 0.800000000000` | `0.800000000000 < 1`, so `0` | `0.800000000000-1*0 ≈ 0.800000000000` |
| 2   | `0.800000000000*0 ≈ 0`              | `0.5*0.800000000000+0 ≈ 0.400000000000` | `0.400000000000 < 1`, so `0` | `0.400000000000-1*0 ≈ 0.400000000000` |

The initial output train is `[0,0,0]`, whereas the hidden train is `[0,1,0]`:

```text
r=(0+0+0)/3=0
L=(0-1)^2/(2*1)=1/2
B2[t]=(0-1)/(1*3)=-1/3 at t=0,1,2.
```

The loss is assigned to all three output-spike variables, including currently silent steps. For reference the exact hidden surrogate slopes are `[25/36,25/36,100/121]`; the exact output slopes are `[1/4,25/36,25/64]`.

### Step 2: the complete reverse sweep

The boundary is `D1[3]=D2[3]=0`. Each row below substitutes the forward values already calculated; `theta=1` and `beta=0.5` throughout. The local and temporal columns are calculated separately before adding them.

#### Reverse step `t=2`

| Quantity                | Output layer first                                   | Hidden layer second                                  |
| ----------------------- | ---------------------------------------------------- | ---------------------------------------------------- |
| Distance `z=u-1`        | `0.400000000000-1 ≈ -0.600000000000`                 | `0.900000000000-1 ≈ -0.100000000000`                 |
| Surrogate `g`           | `1/(1+abs(-0.600000000000))^2 ≈ 0.390625000000`      | `1/(1+abs(-0.100000000000))^2 ≈ 0.826446280992`      |
| Future adjoint `Q`      | `0.5*0 ≈ 0`                                          | `0.5*0 ≈ 0`                                          |
| Spike adjoint `B`       | `(0-1)/(1*3) ≈ -0.333333333333`                      | `0.800000000000*(-0.130208333333) ≈ -0.104166666667` |
| Local term `g*B`        | `0.390625000000*(-0.333333333333) ≈ -0.130208333333` | `0.826446280992*(-0.104166666667) ≈ -0.086088154270` |
| Reset factor `1-g`      | `1-0.390625000000 ≈ 0.609375000000`                  | `1-0.826446280992 ≈ 0.173553719008`                  |
| Temporal term `(1-g)*Q` | `(1-0.390625000000)*(0) ≈ 0`                         | `(1-0.826446280992)*(0) ≈ 0`                         |
| Total `D`               | `-0.130208333333+(0) ≈ -0.130208333333`              | `-0.086088154270+(0) ≈ -0.086088154270`              |
| Weight contribution `C` | `-0.130208333333*0 ≈ 0`                              | `-0.086088154270*1 ≈ -0.086088154270`                |

#### Reverse step `t=1`

| Quantity                | Output layer first                                       | Hidden layer second                                      |
| ----------------------- | -------------------------------------------------------- | -------------------------------------------------------- |
| Distance `z=u-1`        | `0.800000000000-1 ≈ -0.200000000000`                     | `1.200000000000-1 ≈ 0.200000000000`                      |
| Surrogate `g`           | `1/(1+abs(-0.200000000000))^2 ≈ 0.694444444444`          | `1/(1+abs(0.200000000000))^2 ≈ 0.694444444444`           |
| Future adjoint `Q`      | `0.5*-0.130208333333 ≈ -0.065104166667`                  | `0.5*-0.086088154270 ≈ -0.043044077135`                  |
| Spike adjoint `B`       | `(0-1)/(1*3) ≈ -0.333333333333`                          | `0.800000000000*(-0.251374421296) ≈ -0.201099537037`     |
| Local term `g*B`        | `0.694444444444*(-0.333333333333) ≈ -0.231481481481`     | `0.694444444444*(-0.201099537037) ≈ -0.139652456276`     |
| Reset factor `1-g`      | `1-0.694444444444 ≈ 0.305555555556`                      | `1-0.694444444444 ≈ 0.305555555556`                      |
| Temporal term `(1-g)*Q` | `(1-0.694444444444)*(-0.065104166667) ≈ -0.019892939815` | `(1-0.694444444444)*(-0.043044077135) ≈ -0.013152356902` |
| Total `D`               | `-0.231481481481+(-0.019892939815) ≈ -0.251374421296`    | `-0.139652456276+(-0.013152356902) ≈ -0.152804813178`    |
| Weight contribution `C` | `-0.251374421296*1 ≈ -0.251374421296`                    | `-0.152804813178*1 ≈ -0.152804813178`                    |

#### Reverse step `t=0`

| Quantity                | Output layer first                                       | Hidden layer second                                      |
| ----------------------- | -------------------------------------------------------- | -------------------------------------------------------- |
| Distance `z=u-1`        | `0-1 ≈ -1`                                               | `0.800000000000-1 ≈ -0.200000000000`                     |
| Surrogate `g`           | `1/(1+abs(-1))^2 ≈ 0.250000000000`                       | `1/(1+abs(-0.200000000000))^2 ≈ 0.694444444444`          |
| Future adjoint `Q`      | `0.5*-0.251374421296 ≈ -0.125687210648`                  | `0.5*-0.152804813178 ≈ -0.076402406589`                  |
| Spike adjoint `B`       | `(0-1)/(1*3) ≈ -0.333333333333`                          | `0.800000000000*(-0.177598741319) ≈ -0.142078993056`     |
| Local term `g*B`        | `0.250000000000*(-0.333333333333) ≈ -0.083333333333`     | `0.694444444444*(-0.142078993056) ≈ -0.098665967400`     |
| Reset factor `1-g`      | `1-0.250000000000 ≈ 0.750000000000`                      | `1-0.694444444444 ≈ 0.305555555556`                      |
| Temporal term `(1-g)*Q` | `(1-0.250000000000)*(-0.125687210648) ≈ -0.094265407986` | `(1-0.694444444444)*(-0.076402406589) ≈ -0.023345179791` |
| Total `D`               | `-0.083333333333+(-0.094265407986) ≈ -0.177598741319`    | `-0.098665967400+(-0.023345179791) ≈ -0.122011147191`    |
| Weight contribution `C` | `-0.177598741319*0 ≈ 0`                                  | `-0.122011147191*1 ≈ -0.122011147191`                    |

Each shared weight appears at every timestep, so its contributions are summed, not averaged again:

```text
G1 = (-0.122011147191) + (-0.152804813178) + (-0.086088154270)
   ≈ -0.360904114639.
G2 = (0) + (-0.251374421296) + (0)
   ≈ -0.251374421296.
```

The exact summed gradients are `G1=-195594185/541956096` and `G2=-3475/13824`. In particular, output time 0 has a nonzero adjoint but zero direct `W2` contribution because `s1[0]=0`. Its influence on `W1` is not zero: a hidden spike change would feed the output through the old `w2=4/5`. Time 2 similarly contributes to `W1` even though the hard hidden spike is zero there. A silent hard spike and a zero surrogate sensitivity are different statements.

Both earlier temporal contributions are nonzero in both layers. To see what they mean, the full reset path at output time 1 contributes `(1-25/36)*(-25/384)=-275/13824`, in addition to its local `-25/108`. If the same forward trace were incorrectly differentiated with all future paths removed, the summed gradients would instead be `(-0.260985273612,-0.231481481481)`. If reset were incorrectly detached while retaining future paths, they would be `(-0.526490175322,-0.296585648148)`. These comparisons are diagnostics of different backward rules, not extra supported training modes. Neither equals the proposed full-BPTT pair.

### Step 3: first proposed and applied update

```text
w1^(1) = 4/5-(1/2)*(-195594185/541956096)
       = 5313619693/5419560960
       ≈ 0.980452057319
w2^(1) = 4/5-(1/2)*(-3475/13824)
       = 127967/138240
       ≈ 0.925687210648.
```

The superscript counts completed updates, not timesteps. The proposal exists alongside the unchanged initial pair `(4/5,4/5)`. Explicitly applying it selects the new pair above and completes update **1 of 2**. There is no carry-over of the old terminal membrane. The next section is both its new frozen-forward check and iteration 1's input to backward calculation. It is not an undisclosed additional initialization.

## 3. Iteration 1: forward, full BPTT, and the second applied update

The input, target, thresholds, leak, learning rate, and initial zero states are unchanged. Only the applied weights have changed:

```text
w1=5313619693/5419560960 ≈ 0.980452057319
w2=127967/138240 ≈ 0.925687210648.
```

### Step 1: rerun every forward state from zero

The hidden spike in a row is the output layer input **in that same row**.

#### Hidden layer

| `t` | Current                             | Pre-reset membrane                                   | Hard spike                    | Post-reset membrane                   |
| --- | ----------------------------------- | ---------------------------------------------------- | ----------------------------- | ------------------------------------- |
| 0   | `0.980452057319*1 ≈ 0.980452057319` | `0.5*0+0.980452057319 ≈ 0.980452057319`              | `0.980452057319 < 1`, so `0`  | `0.980452057319-1*0 ≈ 0.980452057319` |
| 1   | `0.980452057319*1 ≈ 0.980452057319` | `0.5*0.980452057319+0.980452057319 ≈ 1.470678085979` | `1.470678085979 >= 1`, so `1` | `1.470678085979-1*1 ≈ 0.470678085979` |
| 2   | `0.980452057319*1 ≈ 0.980452057319` | `0.5*0.470678085979+0.980452057319 ≈ 1.215791100309` | `1.215791100309 >= 1`, so `1` | `1.215791100309-1*1 ≈ 0.215791100309` |

#### Output layer

| `t` | Current                             | Pre-reset membrane                                   | Hard spike                    | Post-reset membrane                   |
| --- | ----------------------------------- | ---------------------------------------------------- | ----------------------------- | ------------------------------------- |
| 0   | `0.925687210648*0 ≈ 0`              | `0.5*0+0 ≈ 0`                                        | `0 < 1`, so `0`               | `0-1*0 ≈ 0`                           |
| 1   | `0.925687210648*1 ≈ 0.925687210648` | `0.5*0+0.925687210648 ≈ 0.925687210648`              | `0.925687210648 < 1`, so `0`  | `0.925687210648-1*0 ≈ 0.925687210648` |
| 2   | `0.925687210648*1 ≈ 0.925687210648` | `0.5*0.925687210648+0.925687210648 ≈ 1.388530815972` | `1.388530815972 >= 1`, so `1` | `1.388530815972-1*1 ≈ 0.388530815972` |

Now `s1=[0,1,1]` and `s2=[0,0,1]`. In particular, input accumulation has changed the final hidden spike, which raises the final output membrane above threshold even though the output weight remains below one.

```text
r=(0+0+1)/3=1/3
L=(1/3-1)^2/(2*1)=(-2/3)^2/2=2/9 ≈ 0.222222222222
B2[t]=(1/3-1)/(1*3)=(-2/3)/3=-2/9 ≈ -0.222222222222.
```

This forward-only run demonstrates the effect of the first applied update: loss fell from `1/2` to `2/9`. Continuing with the already declared second update requires a new backward pass matched to these weights and these forward states, not the old tape.

### Step 2: every second-iteration backward quantity

The boundary is `D1[3]=D2[3]=0`. Each row below substitutes the forward values already calculated; `theta=1` and `beta=0.5` throughout. The local and temporal columns are calculated separately before adding them.

#### Reverse step `t=2`

| Quantity                | Output layer first                                   | Hidden layer second                                  |
| ----------------------- | ---------------------------------------------------- | ---------------------------------------------------- |
| Distance `z=u-1`        | `1.388530815972-1 ≈ 0.388530815972`                  | `1.215791100309-1 ≈ 0.215791100309`                  |
| Surrogate `g`           | `1/(1+abs(0.388530815972))^2 ≈ 0.518667403405`       | `1/(1+abs(0.215791100309))^2 ≈ 0.676522242886`       |
| Future adjoint `Q`      | `0.5*0 ≈ 0`                                          | `0.5*0 ≈ 0`                                          |
| Spike adjoint `B`       | `(0.333333333333-1)/(1*3) ≈ -0.222222222222`         | `0.925687210648*(-0.115259422979) ≈ -0.106694173758` |
| Local term `g*B`        | `0.518667403405*(-0.222222222222) ≈ -0.115259422979` | `0.676522242886*(-0.106694173758) ≈ -0.072180981734` |
| Reset factor `1-g`      | `1-0.518667403405 ≈ 0.481332596595`                  | `1-0.676522242886 ≈ 0.323477757114`                  |
| Temporal term `(1-g)*Q` | `(1-0.518667403405)*(0) ≈ 0`                         | `(1-0.676522242886)*(0) ≈ 0`                         |
| Total `D`               | `-0.115259422979+(0) ≈ -0.115259422979`              | `-0.072180981734+(0) ≈ -0.072180981734`              |
| Weight contribution `C` | `-0.115259422979*1 ≈ -0.115259422979`                | `-0.072180981734*1 ≈ -0.072180981734`                |

#### Reverse step `t=1`

| Quantity                | Output layer first                                       | Hidden layer second                                      |
| ----------------------- | -------------------------------------------------------- | -------------------------------------------------------- |
| Distance `z=u-1`        | `0.925687210648-1 ≈ -0.074312789352`                     | `1.470678085979-1 ≈ 0.470678085979`                      |
| Surrogate `g`           | `1/(1+abs(-0.074312789352))^2 ≈ 0.866440028959`          | `1/(1+abs(0.470678085979))^2 ≈ 0.462343501317`           |
| Future adjoint `Q`      | `0.5*-0.115259422979 ≈ -0.057629711489`                  | `0.5*-0.072180981734 ≈ -0.036090490867`                  |
| Spike adjoint `B`       | `(0.333333333333-1)/(1*3) ≈ -0.222222222222`             | `0.925687210648*(-0.200239251255) ≈ -0.185358913957`     |
| Local term `g*B`        | `0.866440028959*(-0.222222222222) ≈ -0.192542228658`     | `0.462343501317*(-0.185358913957) ≈ -0.085699489279`     |
| Reset factor `1-g`      | `1-0.866440028959 ≈ 0.133559971041`                      | `1-0.462343501317 ≈ 0.537656498683`                      |
| Temporal term `(1-g)*Q` | `(1-0.866440028959)*(-0.057629711489) ≈ -0.007697022598` | `(1-0.462343501317)*(-0.036090490867) ≈ -0.019404286955` |
| Total `D`               | `-0.192542228658+(-0.007697022598) ≈ -0.200239251255`    | `-0.085699489279+(-0.019404286955) ≈ -0.105103776234`    |
| Weight contribution `C` | `-0.200239251255*1 ≈ -0.200239251255`                    | `-0.105103776234*1 ≈ -0.105103776234`                    |

#### Reverse step `t=0`

| Quantity                | Output layer first                                       | Hidden layer second                                      |
| ----------------------- | -------------------------------------------------------- | -------------------------------------------------------- |
| Distance `z=u-1`        | `0-1 ≈ -1`                                               | `0.980452057319-1 ≈ -0.019547942681`                     |
| Surrogate `g`           | `1/(1+abs(-1))^2 ≈ 0.250000000000`                       | `1/(1+abs(-0.019547942681))^2 ≈ 0.962021315370`          |
| Future adjoint `Q`      | `0.5*-0.200239251255 ≈ -0.100119625628`                  | `0.5*-0.105103776234 ≈ -0.052551888117`                  |
| Spike adjoint `B`       | `(0.333333333333-1)/(1*3) ≈ -0.222222222222`             | `0.925687210648*(-0.130645274776) ≈ -0.120936659992`     |
| Local term `g*B`        | `0.250000000000*(-0.222222222222) ≈ -0.055555555556`     | `0.962021315370*(-0.120936659992) ≈ -0.116343644722`     |
| Reset factor `1-g`      | `1-0.250000000000 ≈ 0.750000000000`                      | `1-0.962021315370 ≈ 0.037978684630`                      |
| Temporal term `(1-g)*Q` | `(1-0.250000000000)*(-0.100119625628) ≈ -0.075089719221` | `(1-0.962021315370)*(-0.052551888117) ≈ -0.001995851586` |
| Total `D`               | `-0.055555555556+(-0.075089719221) ≈ -0.130645274776`    | `-0.116343644722+(-0.001995851586) ≈ -0.118339496307`    |
| Weight contribution `C` | `-0.130645274776*0 ≈ 0`                                  | `-0.118339496307*1 ≈ -0.118339496307`                    |

Each shared weight appears at every timestep, so its contributions are summed, not averaged again:

```text
G1 = (-0.118339496307) + (-0.105103776234) + (-0.072180981734)
   ≈ -0.295624254276.
G2 = (0) + (-0.200239251255) + (-0.115259422979)
   ≈ -0.315498674234.
```

### Step 3: second proposed and applied update

```text
w1^(2) = w1^(1)-(1/2)*G1^(1)
       ≈ 0.980452057319-0.5*(-0.295624254276)
       ≈ 1.128264184457
w2^(2) = w2^(1)-(1/2)*G2^(1)
       ≈ 0.925687210648-0.5*(-0.315498674234)
       ≈ 1.083436547765.
```

Before application these are just proposed values and the active pair remains `w^(1)`. Explicit application creates/selects `w^(2)` and completes update **2 of 2**. Both gradients used `w2^(1)` for the hidden projection; neither used `w2^(2)` prematurely. The fixed update count has been reached, so the next run is an additional final forward report, not a third learning iteration.

## 4. Final learned-weight frozen inference and persistence boundary

Reset both membranes to zero again. Inference receives `X=[[True],[True],[True]]`, the final two weights, thresholds `1`, leak `1/2`, and the soft-reset/same-timestep convention. It does not receive `y`, `eta`, surrogate settings, adjoints, or training history.

The hidden spike in a row is the output layer input **in that same row**.

#### Hidden layer

| `t` | Current                             | Pre-reset membrane                                   | Hard spike                    | Post-reset membrane                   |
| --- | ----------------------------------- | ---------------------------------------------------- | ----------------------------- | ------------------------------------- |
| 0   | `1.128264184457*1 ≈ 1.128264184457` | `0.5*0+1.128264184457 ≈ 1.128264184457`              | `1.128264184457 >= 1`, so `1` | `1.128264184457-1*1 ≈ 0.128264184457` |
| 1   | `1.128264184457*1 ≈ 1.128264184457` | `0.5*0.128264184457+1.128264184457 ≈ 1.192396276686` | `1.192396276686 >= 1`, so `1` | `1.192396276686-1*1 ≈ 0.192396276686` |
| 2   | `1.128264184457*1 ≈ 1.128264184457` | `0.5*0.192396276686+1.128264184457 ≈ 1.224462322800` | `1.224462322800 >= 1`, so `1` | `1.224462322800-1*1 ≈ 0.224462322800` |

#### Output layer

| `t` | Current                             | Pre-reset membrane                                   | Hard spike                    | Post-reset membrane                   |
| --- | ----------------------------------- | ---------------------------------------------------- | ----------------------------- | ------------------------------------- |
| 0   | `1.083436547765*1 ≈ 1.083436547765` | `0.5*0+1.083436547765 ≈ 1.083436547765`              | `1.083436547765 >= 1`, so `1` | `1.083436547765-1*1 ≈ 0.083436547765` |
| 1   | `1.083436547765*1 ≈ 1.083436547765` | `0.5*0.083436547765+1.083436547765 ≈ 1.125154821648` | `1.125154821648 >= 1`, so `1` | `1.125154821648-1*1 ≈ 0.125154821648` |
| 2   | `1.083436547765*1 ≈ 1.083436547765` | `0.5*0.125154821648+1.083436547765 ≈ 1.146013958589` | `1.146013958589 >= 1`, so `1` | `1.146013958589-1*1 ≈ 0.146013958589` |

The final hidden and output trains are both `[1,1,1]`, so `r=(1+1+1)/3=1`. If a separate reporting calculation is supplied the old target `[1]`, it computes `L_final=(1-1)^2/2=0`. That reporting target is not an inference dependency.

| Completed updates | Weights used in the fresh run     | Output spikes | Rate  | Reported hard-forward loss |
| ----------------- | --------------------------------- | ------------- | ----- | -------------------------- |
| `0`               | `(0.8,0.8)`                       | `[0,0,0]`     | `0`   | `1/2`                      |
| `1`               | `(0.980452057319,0.925687210648)` | `[0,0,1]`     | `1/3` | `2/9`                      |
| `2`               | `(1.128264184457,1.083436547765)` | `[1,1,1]`     | `1`   | `0`                        |

This is the entire loss history for this fixed-count run. It happens to decrease at both updates; it proves nothing about every possible input or learning rate. There is no best-iterate selection. The learned result is exactly the last pair produced by the two declared updates.

### What a saved model must preserve

The exact rational final weights in the teaching calculation are:

```text
w1_final = 10334569843775451981268567097638989375421462107628967587182878828918569275853255129259/9159707439217505393511306242027037168042022256449874782311287545203724401861437460480
w2_final = 54095622924993544693623647/49929664119761021327907840
```

For a concrete binary64 frozen-model example, round these exact results once to the following fully specified values. Hexadecimal floating-point notation identifies the exact binary64 bits; it is not a proposed JSON serialization format:

```text
W1 shape (1,1): [[1.128264184457218]]
    exact binary64: 0x1.20d5ebed7deacp+0
W2 shape (1,1): [[1.0834365477652739]]
    exact binary64: 0x1.155c18fbf1680p+0
E=1; H=1; O=1
threshold1=[1.0]; threshold2=[1.0]
beta1=[0.5]; beta2=[0.5]
initial_post1=[0.0]; initial_post2=[0.0]
reset=soft subtraction of exactly one threshold per Boolean spike
threshold comparison=>=
layer order=hidden then output, current-timestep hidden spikes
orientation=output rows, input columns
weights/settings/state dtype=float64; input/output spike dtype=bool.
```

The decimal forward table above is unchanged to its displayed precision with this binary64 pair. In an actual float64 training implementation, persist the actual computed arrays losslessly rather than replacing their least significant bits with these rational-oracle rounded values. Do not reconstruct weights from the 12-place teaching display.

Under the approved persistence boundary, both weight matrices and fixed arrays belong in an NPZ artifact loaded with `allow_pickle=False`; architecture, conventions, and model-schema/package version identifiers belong in JSON metadata. SPL03-003 owns the exact schema contract. The source training evidence additionally records the initial `(4/5,4/5)`, input `[1,1,1]`, target `[1]`, `eta=1/2`, exactly two updates, and arithmetic/environment information. Those records explain where the model came from but are not required for its next inference.

A fresh-process round trip must load these same parameter arrays, reset the states to the supplied zero values, and reproduce both layers' currents, pre-reset membranes, spikes, and post-reset membranes from this section. No target, training tape, optimizer state, RNG state, or extra update is necessary. This paragraph specifies the persistence calculation; it does **not** claim that a saved artifact, fresh process, or unimplemented CLI was executed. Frozen inference with the same weights follows precisely the forward equations used during learning, without executing the backward work.

## 5. Asymmetric one-step matrix oracle

The scalar examples teach the two projection and temporal paths, but scalar multiplication cannot expose a mistaken matrix transpose. This independent companion calculation uses `E=H=O=2`, `T=1`, input row `[1,1]`, and unequal targets `[1,1/4]`. Rows of each matrix denote receiving neurons. All thresholds are `[1,1]`, leaks are `[1/2,1/2]`, and both layers' initial state vectors are `[0,0]`.

```text
W1 = [[1,   1/2],
      [-1/2,5/4]]
W2 = [[1/2,-1/4],
      [5/4, 3/4]]
y=[1,1/4]; eta=5/2.
```

The unequal entries, including negative weights, deliberately break matrix symmetry. The target difference makes the output-normalization factor `O=2` observable. The declared `eta=5/2` makes the opposing output-weight updates change both output decisions in one step. It is another arithmetic fixture, not a training recommendation. The trainable parameters are the eight matrix cells; thresholds, leak, zero initial state, targets, and learning rate are fixed.

### Step 1: all forward cells and the normalized loss

Neuron indices are zero-based within each layer.

```text
i1[0]=1*1+(1/2)*1=3/2
u1[0]=(1/2)*0+3/2=3/2; s1[0]=1 since 3/2>=1
p1[0]=3/2-1*1=1/2

i1[1]=(-1/2)*1+(5/4)*1=3/4
u1[1]=(1/2)*0+3/4=3/4; s1[1]=0 since 3/4<1
p1[1]=3/4-1*0=3/4

i2[0]=(1/2)*1+(-1/4)*0=1/2
u2[0]=(1/2)*0+1/2=1/2; s2[0]=0 since 1/2<1
p2[0]=1/2-1*0=1/2

i2[1]=(5/4)*1+(3/4)*0=5/4
u2[1]=(1/2)*0+5/4=5/4; s2[1]=1 since 5/4>=1
p2[1]=5/4-1*1=1/4

r=[0/1,1/1]=[0,1]
L=((0-1)^2+(1-1/4)^2)/(2*2)
 =(1+9/16)/4=25/64=0.390625
B2=[(0-1)/(2*1),(1-1/4)/(2*1)]=[-1/2,3/8].
```

### Step 2: all backward cells and outer products

There is no future step: all terminal `D` and all `Q` entries are zero. The temporal terms are nevertheless shown to keep their role separate from the layer terms.

```text
g2[0]=1/(1+abs(1/2-1))^2=4/9
g2[1]=1/(1+abs(5/4-1))^2=16/25
D2[0]=(4/9)*(-1/2)+(1-4/9)*0=-2/9+0=-2/9
D2[1]=(16/25)*(3/8)+(1-16/25)*0=6/25+0=6/25

B1[0]=W2[0,0]*D2[0]+W2[1,0]*D2[1]
     =(1/2)*(-2/9)+(5/4)*(6/25)
     =-1/9+3/10=17/90
B1[1]=W2[0,1]*D2[0]+W2[1,1]*D2[1]
     =(-1/4)*(-2/9)+(3/4)*(6/25)
     =1/18+9/50=53/225

g1[0]=1/(1+abs(3/2-1))^2=4/9
g1[1]=1/(1+abs(3/4-1))^2=16/25
D1[0]=(4/9)*(17/90)+(1-4/9)*0=34/405+0=34/405
D1[1]=(16/25)*(53/225)+(1-16/25)*0=848/5625+0=848/5625

G1=outer(D1,[1,1])
  =[[(34/405)*1,   (34/405)*1],
    [(848/5625)*1, (848/5625)*1]]
  =[[34/405,34/405],[848/5625,848/5625]]
G2=outer(D2,[1,0])
  =[[(-2/9)*1,(-2/9)*0],[(6/25)*1,(6/25)*0]]
  =[[-2/9,0],[6/25,0]].
```

`W2.T @ D2` uses a **column** of `W2` for each hidden neuron; taking a row would not produce `17/90` and `53/225`. Both matrices have nonzero gradients. The second `W2` column has zero gradient because the second hidden neuron did not spike; its `W1` row still has a nonzero surrogate gradient.

### Step 3: proposed matrices, followed by explicit simultaneous application

```text
W1_new[0,0]=1-(5/2)*(34/405)=64/81
W1_new[0,1]=1/2-(5/2)*(34/405)=47/162
W1_new[1,0]=-1/2-(5/2)*(848/5625)=-1973/2250
W1_new[1,1]=5/4-(5/2)*(848/5625)=3929/4500

W2_new[0,0]=1/2-(5/2)*(-2/9)=19/18
W2_new[0,1]=-1/4-(5/2)*0=-1/4
W2_new[1,0]=5/4-(5/2)*(6/25)=13/20
W2_new[1,1]=3/4-(5/2)*0=3/4.
```

At proposal time all eight old matrix cells remain unchanged. Explicit application selects the two complete new matrices together, with no partial weight replacement during backward calculation.

### Step 4: new frozen inference, every cell

Reset both state vectors to `[0,0]` and replay input `[1,1]`:

```text
i1_new[0]=(64/81)*1+(47/162)*1=175/162
u1_new[0]=(1/2)*0+175/162=175/162
s1_new[0]=1 since 175/162>=1
p1_new[0]=175/162-1*1=13/162

i1_new[1]=(-1973/2250)*1+(3929/4500)*1=-17/4500
u1_new[1]=(1/2)*0-17/4500=-17/4500
s1_new[1]=0 since -17/4500<1
p1_new[1]=-17/4500-1*0=-17/4500

i2_new[0]=(19/18)*1+(-1/4)*0=19/18
u2_new[0]=(1/2)*0+19/18=19/18
s2_new[0]=1 since 19/18>=1
p2_new[0]=19/18-1*1=1/18

i2_new[1]=(13/20)*1+(3/4)*0=13/20
u2_new[1]=(1/2)*0+13/20=13/20
s2_new[1]=0 since 13/20<1
p2_new[1]=13/20-1*0=13/20
r_new=[1/1,0/1]=[1,0].
```

The negative hidden membrane is preserved; there is no unstated lower clamp. A separate target-based report gives `L_new=((1-1)^2+(0-1/4)^2)/4=(0+1/16)/4=1/64`, down from `25/64`. Frozen inference itself needed no target.

## 6. Three-step asymmetric matrix and time oracle

This example combines matrix orientation with time accumulation, so transposing a projection or omitting a timestep cannot hide behind the scalar calculation. It starts again from the **original** matrices in section 5, not their updated values:

```text
E=H=O=2; T=3
X=[[1,1],[1,0],[0,1]]
W1=[[1,1/2],[-1/2,5/4]]
W2=[[1/2,-1/4],[5/4,3/4]]
y=[1,1/4]; eta=5/2; exactly one applied update
threshold1=threshold2=[1,1]; beta1=beta2=[1/2,1/2]
initial_post1=initial_post2=[0,0].
```

The unequal input rows make the two input columns contribute at different times. All other fixture values retain their section 5 roles. Each layer's `(t,j)` row below specifies one receiving neuron `j` at one timestep `t`. Every matrix product is expanded into its two scalar products.

### Step 1: all forward states

#### Hidden layer

| `(t,j)` | Current, with both source terms                          | Pre-reset state                                            | Spike                         | Post-reset state                        |
| ------- | -------------------------------------------------------- | ---------------------------------------------------------- | ----------------------------- | --------------------------------------- |
| `(0,0)` | `1*1+(0.500000000000)*1 ≈ 1.500000000000`                | `0.5*(0)+(1.500000000000) ≈ 1.500000000000`                | `1.500000000000 >= 1`, so `1` | `1.500000000000-1*1 ≈ 0.500000000000`   |
| `(0,1)` | `-0.500000000000*1+(1.250000000000)*1 ≈ 0.750000000000`  | `0.5*(0)+(0.750000000000) ≈ 0.750000000000`                | `0.750000000000 < 1`, so `0`  | `0.750000000000-1*0 ≈ 0.750000000000`   |
| `(1,0)` | `1*1+(0.500000000000)*0 ≈ 1`                             | `0.5*(0.500000000000)+(1) ≈ 1.250000000000`                | `1.250000000000 >= 1`, so `1` | `1.250000000000-1*1 ≈ 0.250000000000`   |
| `(1,1)` | `-0.500000000000*1+(1.250000000000)*0 ≈ -0.500000000000` | `0.5*(0.750000000000)+(-0.500000000000) ≈ -0.125000000000` | `-0.125000000000 < 1`, so `0` | `-0.125000000000-1*0 ≈ -0.125000000000` |
| `(2,0)` | `1*0+(0.500000000000)*1 ≈ 0.500000000000`                | `0.5*(0.250000000000)+(0.500000000000) ≈ 0.625000000000`   | `0.625000000000 < 1`, so `0`  | `0.625000000000-1*0 ≈ 0.625000000000`   |
| `(2,1)` | `-0.500000000000*0+(1.250000000000)*1 ≈ 1.250000000000`  | `0.5*(-0.125000000000)+(1.250000000000) ≈ 1.187500000000`  | `1.187500000000 >= 1`, so `1` | `1.187500000000-1*1 ≈ 0.187500000000`   |

#### Output layer

| `(t,j)` | Current, with both source terms                          | Pre-reset state                                           | Spike                         | Post-reset state                      |
| ------- | -------------------------------------------------------- | --------------------------------------------------------- | ----------------------------- | ------------------------------------- |
| `(0,0)` | `0.500000000000*1+(-0.250000000000)*0 ≈ 0.500000000000`  | `0.5*(0)+(0.500000000000) ≈ 0.500000000000`               | `0.500000000000 < 1`, so `0`  | `0.500000000000-1*0 ≈ 0.500000000000` |
| `(0,1)` | `1.250000000000*1+(0.750000000000)*0 ≈ 1.250000000000`   | `0.5*(0)+(1.250000000000) ≈ 1.250000000000`               | `1.250000000000 >= 1`, so `1` | `1.250000000000-1*1 ≈ 0.250000000000` |
| `(1,0)` | `0.500000000000*1+(-0.250000000000)*0 ≈ 0.500000000000`  | `0.5*(0.500000000000)+(0.500000000000) ≈ 0.750000000000`  | `0.750000000000 < 1`, so `0`  | `0.750000000000-1*0 ≈ 0.750000000000` |
| `(1,1)` | `1.250000000000*1+(0.750000000000)*0 ≈ 1.250000000000`   | `0.5*(0.250000000000)+(1.250000000000) ≈ 1.375000000000`  | `1.375000000000 >= 1`, so `1` | `1.375000000000-1*1 ≈ 0.375000000000` |
| `(2,0)` | `0.500000000000*0+(-0.250000000000)*1 ≈ -0.250000000000` | `0.5*(0.750000000000)+(-0.250000000000) ≈ 0.125000000000` | `0.125000000000 < 1`, so `0`  | `0.125000000000-1*0 ≈ 0.125000000000` |
| `(2,1)` | `1.250000000000*0+(0.750000000000)*1 ≈ 0.750000000000`   | `0.5*(0.375000000000)+(0.750000000000) ≈ 0.937500000000`  | `0.937500000000 < 1`, so `0`  | `0.937500000000-1*0 ≈ 0.937500000000` |

The output rows are `[0,1]`, `[0,1]`, `[0,0]`, giving

```text
r[0]=(0+0+0)/3=0
r[1]=(1+1+0)/3=2/3
L=((0-1)^2+(2/3-1/4)^2)/(2*2)
 =(1+(5/12)^2)/4=(1+25/144)/4=169/576
 ≈ 0.293402777778
B2[t,0]=(0-1)/(2*3)=-1/6 ≈ -0.166666666667
B2[t,1]=(2/3-1/4)/(2*3)=(5/12)/6=5/72 ≈ 0.069444444444.
```

The second output is too active relative to its target, so its direct loss adjoint is positive, whereas the silent first output's is negative. The factors `O=2` and `T=3` are both required.

### Step 2: all reverse values and all per-timestep matrix contributions

All terminal entries `D1[3,j]=D2[3,j]=0`. At each reverse time, finish both output neurons before either hidden neuron. Within a row, add the displayed local and reset-dependent temporal terms.

#### Reverse time `t=2`

| Output quantity    | Neuron `0`                                           | Neuron `1`                                               |
| ------------------ | ---------------------------------------------------- | -------------------------------------------------------- |
| Distance `z`       | `0.125000000000-1 ≈ -0.875000000000`                 | `0.937500000000-1 ≈ -0.062500000000`                     |
| Surrogate `g`      | `1/(1+abs(-0.875000000000))^2 ≈ 0.284444444444`      | `1/(1+abs(-0.062500000000))^2 ≈ 0.885813148789`          |
| Future `Q`         | `0.5*(0) ≈ 0`                                        | `0.5*(0) ≈ 0`                                            |
| Direct `B2`        | `(0-1)/(2*3) ≈ -0.166666666667`                      | `(0.666666666667-0.250000000000)/(2*3) ≈ 0.069444444444` |
| Local `g*B`        | `0.284444444444*(-0.166666666667) ≈ -0.047407407407` | `0.885813148789*(0.069444444444) ≈ 0.061514801999`       |
| Reset factor `1-g` | `1-0.284444444444 ≈ 0.715555555556`                  | `1-0.885813148789 ≈ 0.114186851211`                      |
| Temporal `(1-g)*Q` | `(1-0.284444444444)*(0) ≈ 0`                         | `(1-0.885813148789)*(0) ≈ 0`                             |
| Total `D`          | `-0.047407407407+(0) ≈ -0.047407407407`              | `0.061514801999+(0) ≈ 0.061514801999`                    |

| Hidden quantity         | Neuron `0`                                                                          | Neuron `1`                                                                           |
| ----------------------- | ----------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------ |
| Distance `z`            | `0.625000000000-1 ≈ -0.375000000000`                                                | `1.187500000000-1 ≈ 0.187500000000`                                                  |
| Surrogate `g`           | `1/(1+abs(-0.375000000000))^2 ≈ 0.528925619835`                                     | `1/(1+abs(0.187500000000))^2 ≈ 0.709141274238`                                       |
| Future `Q`              | `0.5*(0) ≈ 0`                                                                       | `0.5*(0) ≈ 0`                                                                        |
| Downstream `B1=W2.T@D2` | `0.500000000000*(-0.047407407407)+1.250000000000*(0.061514801999) ≈ 0.053189798795` | `-0.250000000000*(-0.047407407407)+0.750000000000*(0.061514801999) ≈ 0.057987953351` |
| Local `g*B`             | `0.528925619835*(0.053189798795) ≈ 0.028133447297`                                  | `0.709141274238*(0.057987953351) ≈ 0.041121651130`                                   |
| Reset factor `1-g`      | `1-0.528925619835 ≈ 0.471074380165`                                                 | `1-0.709141274238 ≈ 0.290858725762`                                                  |
| Temporal `(1-g)*Q`      | `(1-0.528925619835)*(0) ≈ 0`                                                        | `(1-0.709141274238)*(0) ≈ 0`                                                         |
| Total `D`               | `0.028133447297+(0) ≈ 0.028133447297`                                               | `0.041121651130+(0) ≈ 0.041121651130`                                                |

Every entry of this timestep's outer products is:

| Contribution matrix | `[0,0]`                   | `[0,1]`                                 | `[1,0]`                  | `[1,1]`                               |
| ------------------- | ------------------------- | --------------------------------------- | ------------------------ | ------------------------------------- |
| `C1[2]`             | `(0.028133447297)*0 ≈ 0`  | `(0.028133447297)*1 ≈ 0.028133447297`   | `(0.041121651130)*0 ≈ 0` | `(0.041121651130)*1 ≈ 0.041121651130` |
| `C2[2]`             | `(-0.047407407407)*0 ≈ 0` | `(-0.047407407407)*1 ≈ -0.047407407407` | `(0.061514801999)*0 ≈ 0` | `(0.061514801999)*1 ≈ 0.061514801999` |

#### Reverse time `t=1`

| Output quantity    | Neuron `0`                                               | Neuron `1`                                               |
| ------------------ | -------------------------------------------------------- | -------------------------------------------------------- |
| Distance `z`       | `0.750000000000-1 ≈ -0.250000000000`                     | `1.375000000000-1 ≈ 0.375000000000`                      |
| Surrogate `g`      | `1/(1+abs(-0.250000000000))^2 ≈ 0.640000000000`          | `1/(1+abs(0.375000000000))^2 ≈ 0.528925619835`           |
| Future `Q`         | `0.5*(-0.047407407407) ≈ -0.023703703704`                | `0.5*(0.061514801999) ≈ 0.030757401000`                  |
| Direct `B2`        | `(0-1)/(2*3) ≈ -0.166666666667`                          | `(0.666666666667-0.250000000000)/(2*3) ≈ 0.069444444444` |
| Local `g*B`        | `0.640000000000*(-0.166666666667) ≈ -0.106666666667`     | `0.528925619835*(0.069444444444) ≈ 0.036730945822`       |
| Reset factor `1-g` | `1-0.640000000000 ≈ 0.360000000000`                      | `1-0.528925619835 ≈ 0.471074380165`                      |
| Temporal `(1-g)*Q` | `(1-0.640000000000)*(-0.023703703704) ≈ -0.008533333333` | `(1-0.528925619835)*(0.030757401000) ≈ 0.014489023611`   |
| Total `D`          | `-0.106666666667+(-0.008533333333) ≈ -0.115200000000`    | `0.036730945822+(0.014489023611) ≈ 0.051219969433`       |

| Hidden quantity         | Neuron `0`                                                                          | Neuron `1`                                                                           |
| ----------------------- | ----------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------ |
| Distance `z`            | `1.250000000000-1 ≈ 0.250000000000`                                                 | `-0.125000000000-1 ≈ -1.125000000000`                                                |
| Surrogate `g`           | `1/(1+abs(0.250000000000))^2 ≈ 0.640000000000`                                      | `1/(1+abs(-1.125000000000))^2 ≈ 0.221453287197`                                      |
| Future `Q`              | `0.5*(0.028133447297) ≈ 0.014066723648`                                             | `0.5*(0.041121651130) ≈ 0.020560825565`                                              |
| Downstream `B1=W2.T@D2` | `0.500000000000*(-0.115200000000)+1.250000000000*(0.051219969433) ≈ 0.006424961792` | `-0.250000000000*(-0.115200000000)+0.750000000000*(0.051219969433) ≈ 0.067214977075` |
| Local `g*B`             | `0.640000000000*(0.006424961792) ≈ 0.004111975547`                                  | `0.221453287197*(0.067214977075) ≈ 0.014884977622`                                   |
| Reset factor `1-g`      | `1-0.640000000000 ≈ 0.360000000000`                                                 | `1-0.221453287197 ≈ 0.778546712803`                                                  |
| Temporal `(1-g)*Q`      | `(1-0.640000000000)*(0.014066723648) ≈ 0.005064020513`                              | `(1-0.221453287197)*(0.020560825565) ≈ 0.016007563156`                               |
| Total `D`               | `0.004111975547+(0.005064020513) ≈ 0.009175996060`                                  | `0.014884977622+(0.016007563156) ≈ 0.030892540778`                                   |

Every entry of this timestep's outer products is:

| Contribution matrix | `[0,0]`                                 | `[0,1]`                   | `[1,0]`                               | `[1,1]`                  |
| ------------------- | --------------------------------------- | ------------------------- | ------------------------------------- | ------------------------ |
| `C1[1]`             | `(0.009175996060)*1 ≈ 0.009175996060`   | `(0.009175996060)*0 ≈ 0`  | `(0.030892540778)*1 ≈ 0.030892540778` | `(0.030892540778)*0 ≈ 0` |
| `C2[1]`             | `(-0.115200000000)*1 ≈ -0.115200000000` | `(-0.115200000000)*0 ≈ 0` | `(0.051219969433)*1 ≈ 0.051219969433` | `(0.051219969433)*0 ≈ 0` |

#### Reverse time `t=0`

| Output quantity    | Neuron `0`                                               | Neuron `1`                                               |
| ------------------ | -------------------------------------------------------- | -------------------------------------------------------- |
| Distance `z`       | `0.500000000000-1 ≈ -0.500000000000`                     | `1.250000000000-1 ≈ 0.250000000000`                      |
| Surrogate `g`      | `1/(1+abs(-0.500000000000))^2 ≈ 0.444444444444`          | `1/(1+abs(0.250000000000))^2 ≈ 0.640000000000`           |
| Future `Q`         | `0.5*(-0.115200000000) ≈ -0.057600000000`                | `0.5*(0.051219969433) ≈ 0.025609984717`                  |
| Direct `B2`        | `(0-1)/(2*3) ≈ -0.166666666667`                          | `(0.666666666667-0.250000000000)/(2*3) ≈ 0.069444444444` |
| Local `g*B`        | `0.444444444444*(-0.166666666667) ≈ -0.074074074074`     | `0.640000000000*(0.069444444444) ≈ 0.044444444444`       |
| Reset factor `1-g` | `1-0.444444444444 ≈ 0.555555555556`                      | `1-0.640000000000 ≈ 0.360000000000`                      |
| Temporal `(1-g)*Q` | `(1-0.444444444444)*(-0.057600000000) ≈ -0.032000000000` | `(1-0.640000000000)*(0.025609984717) ≈ 0.009219594498`   |
| Total `D`          | `-0.074074074074+(-0.032000000000) ≈ -0.106074074074`    | `0.044444444444+(0.009219594498) ≈ 0.053664038942`       |

| Hidden quantity         | Neuron `0`                                                                          | Neuron `1`                                                                           |
| ----------------------- | ----------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------ |
| Distance `z`            | `1.500000000000-1 ≈ 0.500000000000`                                                 | `0.750000000000-1 ≈ -0.250000000000`                                                 |
| Surrogate `g`           | `1/(1+abs(0.500000000000))^2 ≈ 0.444444444444`                                      | `1/(1+abs(-0.250000000000))^2 ≈ 0.640000000000`                                      |
| Future `Q`              | `0.5*(0.009175996060) ≈ 0.004587998030`                                             | `0.5*(0.030892540778) ≈ 0.015446270389`                                              |
| Downstream `B1=W2.T@D2` | `0.500000000000*(-0.106074074074)+1.250000000000*(0.053664038942) ≈ 0.014043011641` | `-0.250000000000*(-0.106074074074)+0.750000000000*(0.053664038942) ≈ 0.066766547725` |
| Local `g*B`             | `0.444444444444*(0.014043011641) ≈ 0.006241338507`                                  | `0.640000000000*(0.066766547725) ≈ 0.042730590544`                                   |
| Reset factor `1-g`      | `1-0.444444444444 ≈ 0.555555555556`                                                 | `1-0.640000000000 ≈ 0.360000000000`                                                  |
| Temporal `(1-g)*Q`      | `(1-0.444444444444)*(0.004587998030) ≈ 0.002548887794`                              | `(1-0.640000000000)*(0.015446270389) ≈ 0.005560657340`                               |
| Total `D`               | `0.006241338507+(0.002548887794) ≈ 0.008790226302`                                  | `0.042730590544+(0.005560657340) ≈ 0.048291247884`                                   |

Every entry of this timestep's outer products is:

| Contribution matrix | `[0,0]`                                 | `[0,1]`                               | `[1,0]`                               | `[1,1]`                               |
| ------------------- | --------------------------------------- | ------------------------------------- | ------------------------------------- | ------------------------------------- |
| `C1[0]`             | `(0.008790226302)*1 ≈ 0.008790226302`   | `(0.008790226302)*1 ≈ 0.008790226302` | `(0.048291247884)*1 ≈ 0.048291247884` | `(0.048291247884)*1 ≈ 0.048291247884` |
| `C2[0]`             | `(-0.106074074074)*1 ≈ -0.106074074074` | `(-0.106074074074)*0 ≈ 0`             | `(0.053664038942)*1 ≈ 0.053664038942` | `(0.053664038942)*0 ≈ 0`              |

#### Sum each matrix cell across all three times

```text
G1[0,0] = (0.008790226302) + (0.009175996060) + (0)
           ≈ 0.017966222362
G1[0,1] = (0.008790226302) + (0) + (0.028133447297)
           ≈ 0.036923673598
G1[1,0] = (0.048291247884) + (0.030892540778) + (0)
           ≈ 0.079183788663
G1[1,1] = (0.048291247884) + (0) + (0.041121651130)
           ≈ 0.089412899014
G2[0,0] = (-0.106074074074) + (-0.115200000000) + (0)
           ≈ -0.221274074074
G2[0,1] = (0) + (0) + (-0.047407407407)
           ≈ -0.047407407407
G2[1,0] = (0.053664038942) + (0.051219969433) + (0)
           ≈ 0.104884008376
G2[1,1] = (0) + (0) + (0.061514801999)
           ≈ 0.061514801999
```

### Step 3: all proposed cells, then one simultaneous application

```text
W1_new[0,0] ≈ 1-2.5*(0.017966222362)
               ≈ 0.955084444096
W1_new[0,1] ≈ 0.500000000000-2.5*(0.036923673598)
               ≈ 0.407690816004
W1_new[1,0] ≈ -0.500000000000-2.5*(0.079183788663)
               ≈ -0.697959471656
W1_new[1,1] ≈ 1.250000000000-2.5*(0.089412899014)
               ≈ 1.026467752464
W2_new[0,0] ≈ 0.500000000000-2.5*(-0.221274074074)
               ≈ 1.053185185185
W2_new[0,1] ≈ -0.250000000000-2.5*(-0.047407407407)
               ≈ -0.131481481481
W2_new[1,0] ≈ 1.250000000000-2.5*(0.104884008376)
               ≈ 0.987789979061
W2_new[1,1] ≈ 0.750000000000-2.5*(0.061514801999)
               ≈ 0.596212995002
```

These eight proposed values leave the original matrices unchanged until explicitly applied. Application selects both new matrices together. No old terminal membrane is reused.

### Step 4: all new frozen forward states

#### Hidden layer

| `(t,j)` | Current, with both source terms                          | Pre-reset state                                            | Spike                         | Post-reset state                        |
| ------- | -------------------------------------------------------- | ---------------------------------------------------------- | ----------------------------- | --------------------------------------- |
| `(0,0)` | `0.955084444096*1+(0.407690816004)*1 ≈ 1.362775260100`   | `0.5*(0)+(1.362775260100) ≈ 1.362775260100`                | `1.362775260100 >= 1`, so `1` | `1.362775260100-1*1 ≈ 0.362775260100`   |
| `(0,1)` | `-0.697959471656*1+(1.026467752464)*1 ≈ 0.328508280808`  | `0.5*(0)+(0.328508280808) ≈ 0.328508280808`                | `0.328508280808 < 1`, so `0`  | `0.328508280808-1*0 ≈ 0.328508280808`   |
| `(1,0)` | `0.955084444096*1+(0.407690816004)*0 ≈ 0.955084444096`   | `0.5*(0.362775260100)+(0.955084444096) ≈ 1.136472074146`   | `1.136472074146 >= 1`, so `1` | `1.136472074146-1*1 ≈ 0.136472074146`   |
| `(1,1)` | `-0.697959471656*1+(1.026467752464)*0 ≈ -0.697959471656` | `0.5*(0.328508280808)+(-0.697959471656) ≈ -0.533705331253` | `-0.533705331253 < 1`, so `0` | `-0.533705331253-1*0 ≈ -0.533705331253` |
| `(2,0)` | `0.955084444096*0+(0.407690816004)*1 ≈ 0.407690816004`   | `0.5*(0.136472074146)+(0.407690816004) ≈ 0.475926853078`   | `0.475926853078 < 1`, so `0`  | `0.475926853078-1*0 ≈ 0.475926853078`   |
| `(2,1)` | `-0.697959471656*0+(1.026467752464)*1 ≈ 1.026467752464`  | `0.5*(-0.533705331253)+(1.026467752464) ≈ 0.759615086838`  | `0.759615086838 < 1`, so `0`  | `0.759615086838-1*0 ≈ 0.759615086838`   |

#### Output layer

| `(t,j)` | Current, with both source terms                         | Pre-reset state                                          | Spike                         | Post-reset state                      |
| ------- | ------------------------------------------------------- | -------------------------------------------------------- | ----------------------------- | ------------------------------------- |
| `(0,0)` | `1.053185185185*1+(-0.131481481481)*0 ≈ 1.053185185185` | `0.5*(0)+(1.053185185185) ≈ 1.053185185185`              | `1.053185185185 >= 1`, so `1` | `1.053185185185-1*1 ≈ 0.053185185185` |
| `(0,1)` | `0.987789979061*1+(0.596212995002)*0 ≈ 0.987789979061`  | `0.5*(0)+(0.987789979061) ≈ 0.987789979061`              | `0.987789979061 < 1`, so `0`  | `0.987789979061-1*0 ≈ 0.987789979061` |
| `(1,0)` | `1.053185185185*1+(-0.131481481481)*0 ≈ 1.053185185185` | `0.5*(0.053185185185)+(1.053185185185) ≈ 1.079777777778` | `1.079777777778 >= 1`, so `1` | `1.079777777778-1*1 ≈ 0.079777777778` |
| `(1,1)` | `0.987789979061*1+(0.596212995002)*0 ≈ 0.987789979061`  | `0.5*(0.987789979061)+(0.987789979061) ≈ 1.481684968591` | `1.481684968591 >= 1`, so `1` | `1.481684968591-1*1 ≈ 0.481684968591` |
| `(2,0)` | `1.053185185185*0+(-0.131481481481)*0 ≈ 0`              | `0.5*(0.079777777778)+(0) ≈ 0.039888888889`              | `0.039888888889 < 1`, so `0`  | `0.039888888889-1*0 ≈ 0.039888888889` |
| `(2,1)` | `0.987789979061*0+(0.596212995002)*0 ≈ 0`               | `0.5*(0.481684968591)+(0) ≈ 0.240842484296`              | `0.240842484296 < 1`, so `0`  | `0.240842484296-1*0 ≈ 0.240842484296` |

The new output rows are `[1,0]`, `[1,1]`, `[0,0]`. Inference therefore returns rate `[2/3,1/3]` without targets or backward computation. The optional loss comparison with the original target is

```text
L_new=((2/3-1)^2+(1/3-1/4)^2)/4
     =((-1/3)^2+(1/12)^2)/4
     =(1/9+1/144)/4=17/576
     ≈ 0.029513888889.
```

The first output has become more active and the second less active, both toward their respective targets. This is one declared update, with loss `169/576 -> 17/576`. Its matrix cells have unequal sums over different input/spike histories, and its backward tables include reset-dependent temporal terms, so it checks matrix orientation and time accumulation together.

## 7. What an exact surrogate primitive check does and does not show

Define a separate continuously differentiable primitive

```text
P(z)=z/(1+abs(z)).
```

This is a mathematical helper, not a replacement spike, firing probability, or forward model. It is continuously differentiable everywhere, but not twice differentiable at zero; the finite-difference example below stays away from zero. Its first derivative is precisely the proposed surrogate:

```text
For z>0: P(z)=z/(1+z), so
P'(z)=((1+z)*1-z*1)/(1+z)^2=1/(1+z)^2.

For z<0: P(z)=z/(1-z), so
P'(z)=((1-z)*1-z*(-1))/(1-z)^2=1/(1-z)^2.

At z=0: P(0)=0, and
(P(h)-P(0))/h = (h/(1+abs(h)))/h = 1/(1+abs(h)) -> 1.

Thus P'(z)=1/(1+abs(z))^2=g(z), including z=0.
```

A complete central-difference example uses `z=1/2` and `epsilon=1/1000`:

```text
P(1/2)=(1/2)/(3/2)=1/3
P'(1/2)=1/(3/2)^2=4/9 ≈ 0.444444444444

z+epsilon=1/2+1/1000=501/1000
P(z+epsilon)=(501/1000)/(1501/1000)=501/1501
z-epsilon=1/2-1/1000=499/1000
P(z-epsilon)=(499/1000)/(1499/1000)=499/1499

[P(z+epsilon)-P(z-epsilon)]/(2*epsilon)
 = [501/1501-499/1499]/(2/1000)
 = [(501*1499-499*1501)/(1501*1499)]/(1/500)
 = [(750999-748999)/2249999]*500
 = 1000000/2249999
 ≈ 0.444444641975.

central difference minus exact derivative
 = 1000000/2249999-4/9
 = (9000000-8999996)/20249991
 = 4/20249991.
```

The small nonzero difference is finite-step approximation error. This checks a known differentiable function whose derivative is `g`; it cannot establish that the hard SNN has derivative `g`.

For contrast, keep the standalone one-step hidden weight `1` and perturb its old output weight `1/2` by the same `epsilon`:

```text
w2_minus=1/2-1/1000=499/1000
w2_plus =1/2+1/1000=501/1000
s1=1 in both runs
u2_minus=(1/2)*0+(499/1000)*1=499/1000<1, so s2_minus=0
u2_plus =(1/2)*0+(501/1000)*1=501/1000<1, so s2_plus=0
L_minus=(0-1)^2/2=1/2
L_plus =(0-1)^2/2=1/2
(L_plus-L_minus)/(2*epsilon)=(1/2-1/2)/(2/1000)=0.
```

That zero is the local finite difference of the actual hard loss; the specified surrogate gradient is still `G2=-4/9`. There is no contradiction because these are different derivatives. At a hard threshold crossing the forward loss may instead jump. Neither case licenses changing the specified surrogate to force agreement. Replacing every spike in the SNN with `P` would create a different forward network, not validate this one.

## Calculation evidence and implementation boundary

The values in this document were calculated in memory using Python 3.12.3: exact `Fraction` scalar arithmetic for SNN forward paths, reverse terms, gradient sums, and updates. The reported scalar loss history was checked as the exact sequence `1/2, 2/9, 0`; the two asymmetric before/after losses were checked as `25/64 -> 1/64` and `169/576 -> 17/576`. The displayed final scalar forward states were also checked using the specified binary64 frozen weights. The primitive difference and the zero finite difference of the hard one-step loss were calculated separately.

This historical arithmetic record is numerical documentation evidence, not by itself evidence of package execution. The maintainer approved directions/fixtures on 2026-10-12 and concrete tolerances plus conditional numerical implementation authorization on 2026-10-13. [SPL03-002](plans/SPL03-002.md) records independent arithmetic checks and normative synchronization; [SPL03-003](plans/SPL03-003.md) freezes the interfaces. Subsequent [numerical](plans/SPL03-012.md) and [CLI/model evidence](plans/SPL03-021.md) record implementation separately. The executable inventory above calls those public operations without changing the approved calculations; approval and teaching examples do not themselves constitute a release.
