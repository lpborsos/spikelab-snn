# Worked examples for the five non-recurrent 0.4.0 methods

**Status: arithmetic walkthroughs of proposed mathematics, not implementation approval.** These examples instantiate Sections 4–7 of [PRD-0.4.0](project-management/PRD-0.4.0.md). The existing [math specification](math-spec.md) governs baseline LIF behavior; the PRD's mathematical gate still blocks implementing the extensions. Checking the arithmetic below does not approve a learning rule, state convention, or API. No example claims that a production training operation, persistence format, or extension has shipped.

The sixth method is covered separately in [complete recurrent forward and learning examples](worked-recurrence-0.4.0.md). That companion follows one-step delayed feedback through forward computation, explicit surrogate backward computation, parameter application, and fresh inference. It is not replaced by a forward-only recurrence summary here.

## 1. Common notation and execution order

The reader needs only multiplication, addition, comparison, and the exponential function. Each calculation uses deterministic supplied inputs, with no random generator. Finite decimal values such as `0.6` and `1.5` denote exact rational choices, `3/5` and `3/2`, in the derivations. Exponential results are displayed to 12 decimal places. An `≈` marks a rounded display; subsequent calculations use the exact expression, not that rounded number. Scalar numerical experiments checked the examples using unrounded intermediates. Small differences in the last floating-point bit from summation order do not change any displayed spike comparison.

### 1.1 Symbols and their roles

| Symbol                  | Meaning and role                                                                                                                                        |
| ----------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `t`, `T`                | Zero-based timestep and number of steps in one record. A run uses `t=0,...,T-1`.                                                                        |
| `i`, `j`                | Input and output neuron indices. Most examples have one of each, so `i=j=0` is suppressed.                                                              |
| `X[t,i]`, `S[t,j]`      | Input and output Boolean spikes. Tables write `0` and `1`; multiplication converts them to numbers.                                                     |
| `W[j,i]`, `w`           | Weight matrix oriented `(output,input)`, or its single scalar entry. These are the only learnable parameters in the three local-rule examples.          |
| `I[t]`                  | Synaptic current, `W @ X[t]`; for one synapse this is `w*X[t]`.                                                                                         |
| `theta`, `beta`         | Fixed firing threshold and membrane retention factor, not trained here. `beta=1` retains all post-reset membrane; `beta=0` forgets it at the next step. |
| `U_pre[t]`, `U_post[t]` | Membrane state before and after the step's reset. `U_post[-1]=0` is the initial state in every run.                                                     |
| `Delta_W`, `Delta_w`    | A local-rule proposed weight change, not a gradient.                                                                                                    |
| `W_old`, `W_new`        | Immutable old snapshot and separately constructed applied parameters.                                                                                   |

All scalar one-input examples stand for `W.shape=(1,1)`, `X.shape=(T,1)`, and `S.shape=(T,1)`. Each vector-like list below is its time column. Threshold and leak are one-element vectors in that representation. The two-input refractory example explicitly gives its `(1,2)` weights and `(T,2)` inputs. Numerical weights, currents, membrane states, and offsets are finite floating-point quantities; spikes are Boolean and refractory counters are integers.

These examples use common arbitrary model units for weights, per-step current contributions `I`, membrane values, thresholds, and adaptive offsets, not physical amperes or volts. Spikes are dimensionless zero/one events; `beta` and `rho` are dimensionless per-step retention factors. Time differences and STDP decay scales are measured in steps, so their ratios are dimensionless. Learning increments, STDP amplitudes, and proposed weight contributions and totals have weight units. No physical-time conversion is used.

For the ordinary neuron, calculate in this order:

1. `I[t]=w*X[t]`: an input spike delivers its synaptic weight as current.
1. `U_pre[t]=beta*U_post[t-1]+I[t]`: retain a fraction of the previous membrane, then add current.
1. `S[t]=1` if `U_pre[t]>=theta`, otherwise `0`: equality fires, with at most one spike per step.
1. Hard reset: `U_post[t]=0` if a spike occurred, otherwise `U_pre[t]`. Soft reset: `U_post[t]=U_pre[t]-S[t]*theta`.

These are forward equations with hard Boolean spike decisions. None of the five methods below uses a loss or a backward derivative. Hebbian learning, STDP, and reward modulation are local update rules, not loss gradients, and no loss minimization or improvement guarantee is asserted. The recurrent companion explicitly distinguishes its substituted surrogate backward rule from the derivative of the discontinuous hard-spike forward map.

Every learning example follows one complete-record order: start at zero state, run with `W_old` frozen, calculate a proposal from that completed record, then explicitly construct `W_new=W_old+Delta_W`. Proposal calculation does not change `W_old`; application does not rewrite the old spikes. New inference resets membrane and any selected extension state, freezes the supplied weights for the entire run, and needs neither targets nor a backward pass. Pair history never crosses a record boundary. No automatic clipping, normalization, weight decay, or stabilization is applied.

### 1.2 Shared forward calculation F: the actual learning record

Choose `T=2`, `w_old=0.6`, `X=[1,1]`, `theta=1`, `beta=1`, hard reset, and `U_post[-1]=0`. The first input is deliberately too small to fire; retained membrane makes the second input sufficient. This creates both a strictly earlier pre-event and a same-time pre/post event without prescribing the output spikes.

**F1, step 0.** Current is `I[0]=0.6*1=0.6`. Integration gives `U_pre[0]=1*0+0.6=0.6`. Since `0.6<1`, `S[0]=0`. No reset fires, so `U_post[0]=0.6`.

**F2, step 1.** The weight is still `0.6`, so `I[1]=0.6*1=0.6`. Integration gives `U_pre[1]=1*0.6+0.6=1.2`. Since `1.2>=1`, `S[1]=1`. Hard reset gives `U_post[1]=0`.

**F outcome:** `I=[0.6,0.6]`, `U_pre=[0.6,1.2]`, actual `S=[0,1]`, and `U_post=[0.6,0]`. Sections 2–4 refer to F1 and F2 as already calculated input data, rather than silently recomputing the spikes with learned weights.

**F3, common old-weight inference comparison.** Start a separate `T=1` record with `X=[1]`, `w=0.6`, and membrane zero. `I[0]=0.6*1=0.6`; `U_pre[0]=1*0+0.6=0.6`; `0.6<1` gives `S=[0]`; `U_post=[0.6]`. This is the before-learning inference outcome for every local example below.

## 2. Hebbian coincidence learning

### 2.1 Rule and chosen learning value

`eta` is a fixed, finite, nonnegative weight increment per coincidence, in weight units, not a rate per second. Choose `eta=0.5` so one coincidence raises `0.6` past threshold `1`; this is a teaching choice, not a fitted optimum. `H[t]` is that step's proposed increment:

```text
H[t] = eta * S[t] * X[t]
Delta_w = sum_t H[t]
w_new = w_old + Delta_w
```

Multiplying the two binary events gives one only when both occur in the same bin. Multiplying by `eta` assigns that coincidence its increment. Summing counts every coincidence in the record. This proposed rule is unnormalized Hebbian coincidence learning, not covariance learning or Oja's rule. It has no depression term and does not prevent indefinite growth over many records.

### 2.2 Forward, proposal, application, inference

1. Run F1 and F2 with `w_old=0.6`. They produce `X=[1,1]`, `S=[0,1]` without changing the weight.
1. At step 0, `H[0]=0.5*0*1=0`: a pre-spike without a post-spike makes no coincidence.
1. At step 1, `H[1]=0.5*1*1=0.5`: both neurons spike in this bin.
1. Add contributions: `Delta_w=0+0.5=0.5`. The proposal is `[[0.5]]`; `W_old` remains `[[0.6]]`.
1. Apply in a new value: `w_new=0.6+0.5=1.1`, so `W_new=[[1.1]]`. There is no clipping back to one.
1. Reset membrane to zero for fresh one-step inference on `X=[1]`, with `w_new=1.1` fixed. `I[0]=1.1*1=1.1`; `U_pre[0]=1*0+1.1=1.1`; `1.1>=1` gives `S[0]=1`; hard reset gives `U_post[0]=0`.

**Outcome:** old one-step inference F3 is silent; applied-weight inference spikes. To rerun the original two-step input instead, keep `w=1.1` fixed and append a second step: `I[1]=1.1*1=1.1`, `U_pre[1]=1*0+1.1=1.1`, `S[1]=1` because `1.1>=1`, and `U_post[1]=0`. Thus the fresh two-step trace is `I=[1.1,1.1]`, `U_pre=[1.1,1.1]`, `S=[1,1]`, `U_post=[0,0]`. Neither inference run performs another Hebbian update.

The zero-learning boundary is also explicit. With all F settings unchanged but `eta=0`, `H[0]=0*0*1=0`, `H[1]=0*1*1=0`, `Delta_w=0+0=0`, and `w_new=0.6+0=0.6`. Fresh inference then is exactly F3: current `0.6`, pre-reset membrane `0.6`, spike `0`, post-reset membrane `0.6`.

## 3. Pair-based all-to-all STDP

### 3.1 Time, signs, constants, and closure

A pre-event occurs at `t_pre`; a post-event occurs at `t_post`. Define signed lag `d=t_post-t_pre`. `A_plus` and `A_minus` are nonnegative weight increments, not extra learning rates. `tau_plus` and `tau_minus` are positive decay scales measured in **steps**, not milliseconds. Choose `A_plus=A_minus=1.2=6/5` and `tau_plus=tau_minus=1`. Equal amplitudes and decay scales expose cancellation between opposite lags; the amplitude also makes the forward-generated positive update cross threshold in one-step inference. No `timestep_ms` conversion is used.

```text
K(d) =  A_plus * exp(-d/tau_plus)   when d > 0
K(d) = -A_minus * exp(d/tau_minus)  when d < 0
K(0) = 0
Delta_w = sum over every pre/post event pair of K(d)
```

Here `exp(z)=e^z`, with `e` the natural exponential base. For a positive lag, pre precedes post and the proposal potentiates the synapse. For a negative lag, post precedes pre and the proposal depresses it. The negative exponent shrinks the magnitude as separation grows. A zero lag contributes zero by an explicit candidate convention, not by taking either one-sided formula at zero.

Each pair is counted exactly once, at closure time `max(t_pre,t_post)`, when both events have occurred. `C[t]` denotes the sum of contributions closing at step `t`. An empty sum is zero. With `u` and `v` denoting earlier pre- and post-event times:

```text
C[t] = S[t] * sum_{u<t} X[u] * A_plus * exp(-(t-u)/tau_plus)
       - X[t] * sum_{v<t} S[v] * A_minus * exp(-(t-v)/tau_minus)
Delta_w = sum_t C[t]
```

The first term closes positive-lag pairs when a post-event arrives; the second closes negative-lag pairs when a pre-event arrives. Strict `<t` excludes the new events from pairing with each other, while retaining their pairs with older events. There is no nearest-neighbor exclusion or cutoff.

For readable exact arithmetic below, define two constants:

```text
q = (6/5)*exp(-1) ≈ 0.441455329406
p = (6/5)*exp(-2) ≈ 0.162402339884
p-q = (6/5)*(exp(-2)-exp(-1)) ≈ -0.279052989522
```

Every use of `q` or `p` means this exact expression. For example, `0.6+q` is evaluated before rounding, not by adding a rounded table entry.

### 3.2 Actual forward-generated update

Use F1 and F2 unchanged: `X=[1,1]`, actual `S=[0,1]`, `w_old=0.6`. The complete event-pair ledger has two rows:

| Pre time | Post time | Lag substitution | Closure | Contribution with every operand       |
| -------- | --------- | ---------------- | ------- | ------------------------------------- |
| 0        | 1         | `d=1-0=1`        | 1       | `+1.2*exp(-(1-0)/1)=q≈0.441455329406` |
| 1        | 1         | `d=1-1=0`        | 1       | `K(0)=0` by the equality rule         |

At step 0 both histories are empty, so `C[0]=0*0-1*0=0`. At step 1 the only earlier pre-event is time 0, and there is no earlier post-event:

```text
C[1] = 1*[1*1.2*exp(-(1-0)/1)]
       - 1*[0*1.2*exp(-(1-0)/1)]
     = q-0 = q.
Delta_w = C[0]+C[1] = 0+q = q ≈ 0.441455329406.
```

Proposal calculation leaves `w_old=0.6`. Application constructs `w_new=0.6+q≈1.041455329406`. Reset for inference on `X=[1]`: `I[0]=(0.6+q)*1=0.6+q`; `U_pre[0]=1*0+(0.6+q)=0.6+q≈1.041455329406`; this is greater than `1`, so `S[0]=1`; hard reset gives `U_post[0]=0`.

**Outcome:** the old weight's F3 inference is silent, while the applied STDP weight spikes. The same-time pair did not cause this change; the strictly ordered pair did.

### 3.3 Supplied all-to-all ledger with both signs and a tie

This is an isolated rule calculation, not a claim that the following post-events were generated by `w=0.6`. Supply `T=3`, `X=[1,0,1]` (pre times `{0,2}`) and `S=[0,1,1]` (post times `{1,2}`). Keep the constants above. Two pre-events times two post-events give all four pairs:

| Pre time | Post time | Lag substitution | Closure | Full contribution                      |
| -------- | --------- | ---------------- | ------- | -------------------------------------- |
| 0        | 1         | `1-0=1`          | 1       | `+1.2*exp(-(1-0)/1)=q≈0.441455329406`  |
| 0        | 2         | `2-0=2`          | 2       | `+1.2*exp(-(2-0)/1)=p≈0.162402339884`  |
| 2        | 1         | `1-2=-1`         | 2       | `-1.2*exp((1-2)/1)=-q≈-0.441455329406` |
| 2        | 2         | `2-2=0`          | 2       | `K(0)=0`                               |

The equivalent closure calculation exposes every bin, including absent events:

```text
C[0] = 0*0 - 1*0 = 0.
C[1] = 1*[1*1.2*exp(-(1-0)/1)]
       - 0*[0*1.2*exp(-(1-0)/1)]
     = q-0 = q.
C[2] = 1*[1*1.2*exp(-(2-0)/1) + 0*1.2*exp(-(2-1)/1)]
       - 1*[0*1.2*exp(-(2-0)/1) + 1*1.2*exp(-(2-1)/1)]
     = (p+0)-(0+q) = p-q ≈ -0.279052989522.
Delta_w = 0+q+(p-q) = p ≈ 0.162402339884.
```

At time 2, a new post-event pairs with the older pre-event at 0, and the new pre-event pairs with the older post-event at 1. The two new events do not contribute to each other. Keeping only a nearest neighbor would lose the time-0/time-2 pair and change the total.

For a concrete application, choose the same starting weight `w_old=0.6`; it stays unchanged while calculating the proposal. Apply `w_new=0.6+p≈0.762402339884`. A separate ordinary neuron with `beta=1`, `theta=1`, hard reset, zero initial membrane, and `X=[1]` now has `I[0]=(0.6+p)*1=0.6+p`, `U_pre[0]=1*0+(0.6+p)=0.6+p≈0.762402339884<1`, `S=[0]`, and `U_post=[0.6+p]`.

**Outcome:** the supplied pair ledger proposes a positive change but does not make this one-step inference spike. Local weight growth does not imply a changed output for every input, or an improved objective.

### 3.4 Post-before-pre, silence, and record boundaries

**Negative pair.** Supply `T=2`, `X=[0,1]`, `S=[1,0]`. The only pair is `(t_pre=1,t_post=0)`, so `d=0-1=-1`, closure is 1, and `K(-1)=-1.2*exp((0-1)/1)=-q`. Step 0 has no earlier events: `C[0]=1*0-0*0=0`. Step 1 gives

```text
C[1] = 0*[0*1.2*exp(-(1-0)/1)]
       - 1*[1*1.2*exp(-(1-0)/1)] = 0-q = -q.
Delta_w = 0-q = -q ≈ -0.441455329406.
w_new = 0.6-q ≈ 0.158544670594.
```

The proposal does not mutate `w_old=0.6`. Apply the new value, reset membrane, and infer on `[1]`: `I[0]=(0.6-q)*1=0.6-q`; `U_pre[0]=1*0+(0.6-q)=0.6-q≈0.158544670594<1`; `S=[0]`; `U_post=[0.6-q]`. **Outcome:** depression reduces the weight, and inference remains silent. Negative initial or applied weights are not prohibited or clipped by this rule.

**All-silent record.** Supply `T=2`, `X=[0,0]`, `S=[0,0]`. It is also an actual forward trace: step 0 gives `I=0.6*0=0`, `U_pre=1*0+0=0<1`, `S=0`, `U_post=0`; step 1 gives the same four calculations from the zero previous state. There are no event pairs. `C[0]=0*0-0*0=0`; `C[1]=0*[0*1.2*exp(-1)]-0*[0*1.2*exp(-1)]=0`; `Delta_w=0+0=0`; `w_new=0.6+0=0.6`. Fresh inference on `[1]` is F3. **Outcome:** unchanged weight and silent inference.

**History reset.** Supply record A of length 1 with `X=[1]`, `S=[0]`, followed by independent record B of length 1 with `X=[0]`, `S=[1]`. Each has its own time 0 and empty pair history. A gives `C_A[0]=0*0-1*0=0`, `Delta_w_A=0`, and `w_A=0.6+0=0.6`. B gives `C_B[0]=1*0-0*0=0`, `Delta_w_B=0`, and `w_B=0.6+0=0.6`. No pair joins A's pre-event to B's post-event. Fresh inference using either applied weight is F3. **Outcome:** two zero proposals, not a cross-record positive update. These supplied post-events demonstrate history semantics only; they do not claim a forward neuron emitted B's spike with zero input.

## 4. Reward-modulated STDP at pair closure

### 4.1 What reward changes

`r[t]` is an explicitly supplied finite, dimensionless scalar reward multiplier for step `t`; the reward sequence has shape `(T,)`. It is not a trainable parameter or a state inferred from the spikes. `C_reward[t]` is a local contribution in weight units, not a loss derivative:

```text
C_reward[t] = r[t]*C[t]
Delta_w = sum_t C_reward[t]
w_new = w_old+Delta_w
```

Multiplication at closure makes `+1` preserve, `0` suppress, and `-1` reverse that step's STDP contribution. These values are chosen to expose all three behaviors without a scaling ambiguity. Reward does not change the completed forward trace. There is no RL environment, objective, eligibility trace, reward baseline, or delayed-credit mechanism. Ordinary event history used to find pairs is not reward-eligibility state.

All three immediate cases independently start with `w_old=0.6`, `theta=1`, `beta=1`, hard reset, zero membrane, `X=[1,1]`, `A_plus=A_minus=1.2`, and `tau_plus=tau_minus=1`. F1 and F2 give actual `S=[0,1]`. Section 3.2 gives the complete pair ledger: `(0,1)` closes at 1 with `q=(6/5)*exp(-1)`, and `(1,1)` closes at 1 with zero. Thus every case uses the already substituted per-step arithmetic `C[0]=0*0-1*0=0` and `C[1]=q-0=q`. Cases are alternatives from the same old weight, not successive updates to one another.

### 4.2 Positive reward: `r=[1,1]`

At time 0, `C_reward[0]=1*0=0`. At time 1, `C_reward[1]=1*[(6/5)*exp(-1)]=q≈0.441455329406`. Thus `Delta_w=0+q=q`; proposal calculation leaves `w_old=0.6`; application constructs `w_new=0.6+q≈1.041455329406`.

Reset membrane and infer with `[1]`: `I[0]=(0.6+q)*1=0.6+q`; `U_pre[0]=1*0+(0.6+q)=0.6+q≈1.041455329406>=1`; `S[0]=1`; `U_post[0]=0` by hard reset. **Outcome:** F3 was silent, and applied-weight inference spikes. Multiplication by one leaves each contribution unchanged, so with the same arithmetic order this is the ordinary pair-based STDP result.

### 4.3 Zero reward: `r=[0,0]`

At time 0, `C_reward[0]=0*0=0`. At time 1, the positive pair still exists but `C_reward[1]=0*[(6/5)*exp(-1)]=0`. Thus `Delta_w=0+0=0`; the old snapshot remains `0.6`; application constructs `w_new=0.6+0=0.6`.

Reset membrane and infer with `[1]`: `I[0]=0.6*1=0.6`; `U_pre[0]=1*0+0.6=0.6<1`; `S[0]=0`; `U_post[0]=0.6`. **Outcome:** both old and new inference are silent. The pair's contribution is suppressed, not stored for later reward.

### 4.4 Negative reward: `r=[-1,-1]`

At time 0, `C_reward[0]=(-1)*0=0`. At time 1, `C_reward[1]=(-1)*[(6/5)*exp(-1)]=-q≈-0.441455329406`. Thus `Delta_w=0-q=-q`; proposal calculation leaves `w_old=0.6`; application constructs `w_new=0.6-q≈0.158544670594`.

Reset membrane and infer with `[1]`: `I[0]=(0.6-q)*1=0.6-q`; `U_pre[0]=1*0+(0.6-q)=0.6-q≈0.158544670594<1`; `S[0]=0`; `U_post[0]=0.6-q`. **Outcome:** a causal pair that potentiated ordinary STDP instead depresses this weight under negative reward. Inference remains silent; no loss-based conclusion follows.

### 4.5 Late reward: `X=[1,1,0]`, `S=[0,1,0]`, `r=[0,0,1]`

Use `T=3`, all the same constants, and a fresh old weight `0.6`. This supplied spike fixture also agrees with the actual forward model: F1 and F2 produce its first two rows, then step 2 gives `I[2]=0.6*0=0`, `U_pre[2]=1*0+0=0<1`, `S[2]=0`, and `U_post[2]=0`. Therefore the full forward outcome is `I=[0.6,0.6,0]`, `U_pre=[0.6,1.2,0]`, `S=[0,1,0]`, and `U_post=[0.6,0,0]`.

The entire pair ledger is still `(0,1)`, lag `1-0=1`, closure 1, contribution `1.2*exp(-(1-0)/1)=q`, and `(1,1)`, lag `1-1=0`, closure 1, contribution `0`. No event arrives at 2, so no pair closes there. The complete closure and reward arithmetic is:

```text
C[0] = 0*0-1*0 = 0.
C_reward[0] = r[0]*C[0] = 0*0 = 0.
C[1] = 1*[1*1.2*exp(-(1-0)/1)]
       - 1*[0*1.2*exp(-(1-0)/1)] = q.
C_reward[1] = r[1]*C[1] = 0*q = 0.
C[2] = 0*[1*1.2*exp(-(2-0)/1)+1*1.2*exp(-(2-1)/1)]
       - 0*[0*1.2*exp(-(2-0)/1)+1*1.2*exp(-(2-1)/1)]
     = 0*(p+q)-0*(0+q) = 0.
C_reward[2] = r[2]*C[2] = 1*0 = 0.
Delta_w = 0+0+0 = 0.
w_new = 0.6+0 = 0.6.
```

The old snapshot stays `0.6` until the separate application, which constructs the same numeric value. Fresh one-step inference is `I[0]=0.6*1=0.6`, `U_pre[0]=1*0+0.6=0.6<1`, `S=[0]`, `U_post=[0.6]`. **Outcome:** the late reward causes no update and no changed inference. It cannot revisit the pair that closed at time 1.

## 5. Adaptive threshold: changing state, not training weights

### 5.1 Variables, formula choice, and update order

`theta_0` is the fixed base threshold. `a[t]` is the nonnegative adaptive offset after step `t`, in the same model units as the threshold, initialized by `a[-1]=0`. `theta_eff[t]` is the threshold used for the current comparison. `rho` is a fixed dimensionless per-step retention factor in `[0,1]`; `kappa` is a fixed nonnegative offset increment per emitted spike, in threshold-offset units. Neither is trainable here. There are no weight proposals or applied learning updates in this section; all weights stay frozen throughout.

```text
theta_eff[t] = theta_0+a[t-1]
U_pre[t] = beta*U_post[t-1]+I[t]
S[t] = (U_pre[t] >= theta_eff[t])
U_post[t] = reset(U_pre[t], S[t], theta_eff[t])
a[t] = rho*a[t-1]+kappa*S[t]
```

The old offset raises the current threshold. Only after the spike decision and membrane reset does the offset decay and receive the new spike increment. This proposed ordering makes a spike affect the next step, not its own decision. With soft reset, subtract the same effective threshold just used for comparison; subtracting the base threshold would be a different model.

### 5.2 Required hard-reset example

Choose `T=3`, `W=[[1]]`, `X=[1,1,1]`, hence `I[t]=1*1=1` at each step; `theta_0=1`, `beta=0`, hard reset, `rho=0.5`, and `kappa=1`. Initialize `U_post[-1]=0`, `a[-1]=0`. Unit current exactly reaches the base threshold; zero retention isolates adaptation from membrane history. Halving the offset makes decay visible, and a unit increment makes the first post-spike threshold exactly two.

| Step | Offset and effective threshold before comparison | Current and integrated membrane | Comparison and hard reset     | Offset after the step   |
| ---- | ------------------------------------------------ | ------------------------------- | ----------------------------- | ----------------------- |
| 0    | `a[-1]=0`; `theta_eff=1+0=1`                     | `I=1*1=1`; `U_pre=0*0+1=1`      | `1>=1`, so `S=1`, `U_post=0`  | `a[0]=0.5*0+1*1=1`      |
| 1    | `a[0]=1`; `theta_eff=1+1=2`                      | `I=1*1=1`; `U_pre=0*0+1=1`      | `1<2`, so `S=0`, `U_post=1`   | `a[1]=0.5*1+1*0=0.5`    |
| 2    | `a[1]=0.5`; `theta_eff=1+0.5=1.5`                | `I=1*1=1`; `U_pre=0*1+1=1`      | `1<1.5`, so `S=0`, `U_post=1` | `a[2]=0.5*0.5+1*0=0.25` |

**Outcome:** thresholds `[1,2,1.5]`, `U_pre=[1,1,1]`, `S=[1,0,0]`, `U_post=[0,1,1]`, and post-step offsets `[1,0.5,0.25]`. The weight remains `[[1]]`. Starting an independent run resets membrane and offset to zero and reproduces the table; retaining the final `a=0.25` would not be this fresh-run experiment.

### 5.3 Zero extension and the fixed-threshold hard baseline

Keep every Section 5.2 setting but choose `kappa=0`. This boundary removes spike-driven adaptation. Starting with `a[-1]=0`, the calculation at every step gives zero offset:

| Step | Threshold and offset update           | Current, membrane, decision, reset               |
| ---- | ------------------------------------- | ------------------------------------------------ |
| 0    | `theta_eff=1+0=1`; `a[0]=0.5*0+0*1=0` | `I=1*1=1`; `U_pre=0*0+1=1>=1`; `S=1`; `U_post=0` |
| 1    | `theta_eff=1+0=1`; `a[1]=0.5*0+0*1=0` | `I=1*1=1`; `U_pre=0*0+1=1>=1`; `S=1`; `U_post=0` |
| 2    | `theta_eff=1+0=1`; `a[2]=0.5*0+0*1=0` | `I=1*1=1`; `U_pre=0*0+1=1>=1`; `S=1`; `U_post=0` |

The ordinary fixed-threshold baseline uses `theta=1` directly and has exactly the current, membrane, comparison, and reset calculations in the right-hand column; it has no offset state. **Outcome:** both produce `I=[1,1,1]`, `U_pre=[1,1,1]`, `S=[1,1,1]`, and `U_post=[0,0,0]`. This is full forward-trace reduction, not only agreement in spike count. More generally, with `a[-1]=0` and `kappa=0`, induction gives `a[t]=rho*0+0*S[t]=0`, so the effective threshold equals the base threshold for either reset mode.

### 5.4 Retention endpoints `rho=0` and `rho=1`

Use Section 5.2's `W=[[1]]`, `X=[1,1,1]`, `beta=0`, `theta_0=1`, hard reset, `kappa=1`, and zero initial states. Change only `rho`. Zero retention deletes an old offset in the **after-comparison** update; unit retention never decays it.

| `rho`, step | Threshold from entry offset | Current and membrane       | Comparison and reset      | After-step offset |
| ----------- | --------------------------- | -------------------------- | ------------------------- | ----------------- |
| `0`, 0      | `1+0=1`                     | `I=1*1=1`; `U_pre=0*0+1=1` | `1>=1`: `S=1`, `U_post=0` | `a[0]=0*0+1*1=1`  |
| `0`, 1      | `1+1=2`                     | `I=1*1=1`; `U_pre=0*0+1=1` | `1<2`: `S=0`, `U_post=1`  | `a[1]=0*1+1*0=0`  |
| `0`, 2      | `1+0=1`                     | `I=1*1=1`; `U_pre=0*1+1=1` | `1>=1`: `S=1`, `U_post=0` | `a[2]=0*0+1*1=1`  |
| `1`, 0      | `1+0=1`                     | `I=1*1=1`; `U_pre=0*0+1=1` | `1>=1`: `S=1`, `U_post=0` | `a[0]=1*0+1*1=1`  |
| `1`, 1      | `1+1=2`                     | `I=1*1=1`; `U_pre=0*0+1=1` | `1<2`: `S=0`, `U_post=1`  | `a[1]=1*1+1*0=1`  |
| `1`, 2      | `1+1=2`                     | `I=1*1=1`; `U_pre=0*1+1=1` | `1<2`: `S=0`, `U_post=1`  | `a[2]=1*1+1*0=1`  |

**Outcomes:** `rho=0` gives thresholds `[1,2,1]`, spikes `[1,0,1]`, membranes after reset `[0,1,0]`, and offsets `[1,0,1]`. `rho=1` gives thresholds `[1,2,2]`, spikes `[1,0,0]`, membranes after reset `[0,1,1]`, and offsets `[1,1,1]`. Both have currents and pre-reset membranes `[1,1,1]`. In particular, `rho=0` does not erase the old offset before step 1's comparison.

### 5.5 Soft reset must subtract the effective threshold

Choose `T=3`, `W=[[1.5]]`, `X=[1,1,1]`, `theta_0=1`, `beta=1`, soft reset, `rho=0.5`, `kappa=1`, and zero initial membrane/offset. Weight `1.5` creates a visible half-unit residual. Full retention carries it into the next step, where the effective threshold is two and equality fires.

| Step | Effective threshold | Current and pre-reset membrane     | Decision and full soft-reset subtraction | Offset update           |
| ---- | ------------------- | ---------------------------------- | ---------------------------------------- | ----------------------- |
| 0    | `1+0=1`             | `I=1.5*1=1.5`; `U_pre=1*0+1.5=1.5` | `1.5>=1`, `S=1`; `U_post=1.5-1*1=0.5`    | `a[0]=0.5*0+1*1=1`      |
| 1    | `1+1=2`             | `I=1.5*1=1.5`; `U_pre=1*0.5+1.5=2` | `2>=2`, `S=1`; `U_post=2-1*2=0`          | `a[1]=0.5*1+1*1=1.5`    |
| 2    | `1+1.5=2.5`         | `I=1.5*1=1.5`; `U_pre=1*0+1.5=1.5` | `1.5<2.5`, `S=0`; `U_post=1.5-0*2.5=1.5` | `a[2]=0.5*1.5+1*0=0.75` |

**Outcome:** `I=[1.5,1.5,1.5]`, thresholds `[1,2,2.5]`, `U_pre=[1.5,2,1.5]`, `S=[1,1,0]`, `U_post=[0.5,0,1.5]`, and offsets `[1,1.5,0.75]`. Step 1 subtracts two, not one. This is inference with adaptive runtime state, not a learned threshold or changed weight.

For the soft-reset zero-extension reduction, change only `kappa` to zero and restart both states. The whole trace is:

| Step | Threshold and offset update           | Current, integration, decision, soft reset                         |
| ---- | ------------------------------------- | ------------------------------------------------------------------ |
| 0    | `theta_eff=1+0=1`; `a[0]=0.5*0+0*1=0` | `I=1.5*1=1.5`; `U_pre=1*0+1.5=1.5>=1`; `S=1`; `U_post=1.5-1*1=0.5` |
| 1    | `theta_eff=1+0=1`; `a[1]=0.5*0+0*1=0` | `I=1.5*1=1.5`; `U_pre=1*0.5+1.5=2>=1`; `S=1`; `U_post=2-1*1=1`     |
| 2    | `theta_eff=1+0=1`; `a[2]=0.5*0+0*1=0` | `I=1.5*1=1.5`; `U_pre=1*1+1.5=2.5>=1`; `S=1`; `U_post=2.5-1*1=1.5` |

The ordinary soft-reset baseline uses precisely the right-hand calculations with fixed `theta=1`. **Outcome:** both have `I=[1.5,1.5,1.5]`, `U_pre=[1.5,2,2.5]`, `S=[1,1,1]`, and `U_post=[0.5,1,1.5]`; offset stays `[0,0,0]` only in the extension. A residual above threshold still does not permit a second spike in the same timestep.

## 6. Refractory counter: discarding blocked input

### 6.1 Counter meaning and branch order

`K` is the configured nonnegative integer number of blocked steps after a spike; it is fixed, not learned. Boolean and fractional durations are not valid integer durations for this proposal. `c[t]` is the integer number of blocked steps remaining **on entry** to step `t`, with `c[0]=0`. `c[t+1]` is the exit counter. There is no adaptive offset in this section. Threshold and leak are fixed; weights are frozen and no learning proposal exists.

When `c[t]>0`, still calculate and record `I[t]=W @ X[t]`, but set `U_pre[t]=0`, `S[t]=0`, `U_post[t]=0`, and `c[t+1]=c[t]-1`. This branch discards both input current and any old membrane residual; it does not integrate, leak, or save a backlog. When `c[t]=0`, use the ordinary LIF calculations from Section 1, then set `c[t+1]=K` if a spike occurred, otherwise zero. This branch ordering implements exactly `K` following blocked bins, not an extra blocked firing step.

### 6.2 Required hard-reset trace, `K=2`

Choose `T=5`, `W=[[1]]`, `X=[1,1,1,1,1]`, `theta=1`, `beta=0`, hard reset, `K=2`, and zero membrane/counter. Unit current would fire every step without refractoriness, so any silence is caused by the counter. Two blocked steps make both countdown and release visible.

| Step | Entry counter and current | Branch, membrane, spike, reset                         | Exit counter |
| ---- | ------------------------- | ------------------------------------------------------ | ------------ |
| 0    | `c[0]=0`; `I=1*1=1`       | Free: `U_pre=0*0+1=1>=1`, `S=1`, `U_post=0`            | `c[1]=K=2`   |
| 1    | `c[1]=2`; `I=1*1=1`       | Blocked: discard current; `U_pre=0`, `S=0`, `U_post=0` | `c[2]=2-1=1` |
| 2    | `c[2]=1`; `I=1*1=1`       | Blocked: discard current; `U_pre=0`, `S=0`, `U_post=0` | `c[3]=1-1=0` |
| 3    | `c[3]=0`; `I=1*1=1`       | Free: `U_pre=0*0+1=1>=1`, `S=1`, `U_post=0`            | `c[4]=K=2`   |
| 4    | `c[4]=2`; `I=1*1=1`       | Blocked: discard current; `U_pre=0`, `S=0`, `U_post=0` | `c[5]=2-1=1` |

**Outcome:** currents `[1,1,1,1,1]`, entry counters `[0,2,1,0,2]`, exit counters `[2,1,0,2,1]`, `U_pre=[1,0,0,1,0]`, `S=[1,0,0,1,0]`, and `U_post=[0,0,0,0,0]`. The spike at 0 blocks exactly 1 and 2; step 3 can fire. The final counter is one, even though the record has ended.

### 6.3 Boundary `K=0`: ordinary hard-reset trace

Keep the preceding settings and change only `K=0`. Every spike writes a zero exit counter, so no later step is blocked.

| Step | Entry counter, current, and integration | Decision and reset        | Exit counter |
| ---- | --------------------------------------- | ------------------------- | ------------ |
| 0    | `c[0]=0`; `I=1*1=1`; `U_pre=0*0+1=1`    | `1>=1`: `S=1`, `U_post=0` | `c[1]=K=0`   |
| 1    | `c[1]=0`; `I=1*1=1`; `U_pre=0*0+1=1`    | `1>=1`: `S=1`, `U_post=0` | `c[2]=K=0`   |
| 2    | `c[2]=0`; `I=1*1=1`; `U_pre=0*0+1=1`    | `1>=1`: `S=1`, `U_post=0` | `c[3]=K=0`   |
| 3    | `c[3]=0`; `I=1*1=1`; `U_pre=0*0+1=1`    | `1>=1`: `S=1`, `U_post=0` | `c[4]=K=0`   |
| 4    | `c[4]=0`; `I=1*1=1`; `U_pre=0*0+1=1`    | `1>=1`: `S=1`, `U_post=0` | `c[5]=K=0`   |

The ordinary hard-reset neuron executes these same current, membrane, and reset operations without a counter. **Outcome:** full trace agreement: `I=U_pre=S=[1,1,1,1,1]`, `U_post=[0,0,0,0,0]`. All entry and exit counters are zero in the extension. In general, `c[0]=0` and `K=0` keep the free branch active forever, so this reduction also holds for other inputs and soft reset.

### 6.4 Boundary `K=1`: one blocked bin after each spike

Keep Section 6.2's settings but choose `K=1` and restart state.

| Step | Counter and current | Full state transition                                    | Exit counter |
| ---- | ------------------- | -------------------------------------------------------- | ------------ |
| 0    | `c[0]=0`; `I=1*1=1` | `U_pre=0*0+1=1>=1`, `S=1`, hard `U_post=0`               | `c[1]=1`     |
| 1    | `c[1]=1`; `I=1*1=1` | Blocked: discard `1`; clamp `U_pre=0`, `S=0`, `U_post=0` | `c[2]=1-1=0` |
| 2    | `c[2]=0`; `I=1*1=1` | `U_pre=0*0+1=1>=1`, `S=1`, hard `U_post=0`               | `c[3]=1`     |
| 3    | `c[3]=1`; `I=1*1=1` | Blocked: discard `1`; clamp `U_pre=0`, `S=0`, `U_post=0` | `c[4]=1-1=0` |
| 4    | `c[4]=0`; `I=1*1=1` | `U_pre=0*0+1=1>=1`, `S=1`, hard `U_post=0`               | `c[5]=1`     |

**Outcome:** entry counters `[0,1,0,1,0]`, exit counters `[1,0,1,0,1]`, `U_pre=S=[1,0,1,0,1]`, `U_post=[0,0,0,0,0]`, and five recorded unit currents. Each free spike is followed by exactly one silent bin.

### 6.5 Interval extending past record end and fresh-record reset

Choose `K=3`, `T=2`, `W=[[1]]`, `X=[1,1]`, `theta=1`, `beta=0`, hard reset, `U_post[-1]=0`, `c[0]=0`. Three blocked steps exceed the remaining one step after the first spike.

1. Step 0: `I[0]=1*1=1`; `c[0]=0` allows integration; `U_pre[0]=0*0+1=1>=1`; `S[0]=1`; `U_post[0]=0`; `c[1]=3`.
1. Step 1: `I[1]=1*1=1` is recorded, but `c[1]=3>0` forces `U_pre[1]=0`, `S[1]=0`, `U_post[1]=0`; `c[2]=3-1=2`.

**Outcome:** `I=[1,1]`, `U_pre=[1,0]`, `S=[1,0]`, `U_post=[0,0]`, entry counters `[0,3]`, and exit counters `[3,2]`. Ending the record does not fabricate two extra steps or claim the counter reached zero.

Now start a new one-step record with the same fixed parameters and `X=[1]`. Initialization explicitly sets `U_post[-1]=0`, `c[0]=0`, not the previous record's final two. `I[0]=1*1=1`, `U_pre[0]=0*0+1=1>=1`, `S[0]=1`, `U_post[0]=0`, and `c[1]=3`. **New-run outcome:** a spike is allowed immediately; state is not carried between independent records.

### 6.6 Soft reset: visible residual, blocked disposal, and large current

Use two presynaptic inputs and one output: `W=[[1.5,100]]`, `X=[[1,0],[0,1],[0,0],[1,0]]`, `T=4`, `theta=1`, `beta=1`, soft reset, `K=1`, zero membrane and counter. These fixed weights produce current `[1.5,100,0,1.5]`. The first input creates a `0.5` residual; the second supplies a deliberately large blocked current; the empty third bin reveals whether either was incorrectly retained. No weight is updated.

The projection is explicit at every step:

```text
I[0] = 1.5*1+100*0 = 1.5+0 = 1.5.
I[1] = 1.5*0+100*1 = 0+100 = 100.
I[2] = 1.5*0+100*0 = 0+0 = 0.
I[3] = 1.5*1+100*0 = 1.5+0 = 1.5.
```

1. Step 0 enters with `c[0]=0`: `U_pre[0]=1*0+1.5=1.5>=1`, so `S[0]=1`. The firing step uses ordinary soft reset: `U_post[0]=1.5-1*1=0.5`. The counter becomes `c[1]=K=1`. The residual is visible; it is not erased early.
1. Step 1 enters with `c[1]=1>0`: the computed `I[1]=100` is discarded, not integrated. The old `0.5` residual is also discarded by the blocked clamp. Thus `U_pre[1]=0`, `S[1]=0`, `U_post[1]=0`, and `c[2]=1-1=0`. No threshold comparison on `100.5` occurs in this branch.
1. Step 2 enters with `c[2]=0`: `U_pre[2]=1*0+0=0<1`, so `S[2]=0`; soft reset gives `U_post[2]=0-0*1=0`; because there was no spike, `c[3]=0`. Neither the residual nor the large input returns later.
1. Step 3 enters with `c[3]=0`: `U_pre[3]=1*0+1.5=1.5>=1`, so `S[3]=1`; `U_post[3]=1.5-1*1=0.5`; `c[4]=K=1`.

**Outcome:** recorded currents `[1.5,100,0,1.5]`, entry counters `[0,1,0,0]`, exit counters `[1,0,0,1]`, `U_pre=[1.5,0,0,1.5]`, `S=[1,0,0,1]`, and `U_post=[0.5,0,0,0.5]`. The large current does not bypass refractoriness, and zero input at release exposes that no backlog exists.

### 6.7 Soft-reset zero-duration reduction on the identical input

Restart the states, retain Section 6.6's weights, inputs, `beta=1`, `theta=1`, and soft reset, but set `K=0`. The four current projections are exactly the four numbered-time calculations above; only the counter branch changes. Every entry and exit counter is zero, so all steps integrate:

| Step | Integration from the previous residual | Decision and soft reset                    | Counter              |
| ---- | -------------------------------------- | ------------------------------------------ | -------------------- |
| 0    | `U_pre=1*0+1.5=1.5`                    | `1.5>=1`, `S=1`; `U_post=1.5-1*1=0.5`      | `c[0]=0`, `c[1]=K=0` |
| 1    | `U_pre=1*0.5+100=100.5`                | `100.5>=1`, `S=1`; `U_post=100.5-1*1=99.5` | `c[1]=0`, `c[2]=K=0` |
| 2    | `U_pre=1*99.5+0=99.5`                  | `99.5>=1`, `S=1`; `U_post=99.5-1*1=98.5`   | `c[2]=0`, `c[3]=K=0` |
| 3    | `U_pre=1*98.5+1.5=100`                 | `100>=1`, `S=1`; `U_post=100-1*1=99`       | `c[3]=0`, `c[4]=K=0` |

The ordinary soft-reset model has no counter and executes the same projection, integration, comparison, and reset calculations. **Outcome:** both models have `I=[1.5,100,0,1.5]`, `U_pre=[1.5,100.5,99.5,100]`, `S=[1,1,1,1]`, and `U_post=[0.5,99.5,98.5,99]`. The high residuals are a consequence of one spike per step and one threshold subtraction, not a numerical error to clip away. With `K=0`, there is no blocked step to discard that residual.

All adaptive and refractory examples are already frozen-weight forward inference examples. They alter declared runtime state, not learned parameters. Their recorded final states explain the current record; a fresh inference record reinitializes them. Local learning and these state extensions are demonstrated independently, without implying gradients through adaptation, counter dynamics, or a combination of every feature.
