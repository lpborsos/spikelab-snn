# Worked recurrent forward and training calculations for 0.4.0

**Status: arithmetic of the current proposals, not approved mathematics or implemented training.**

This document expands [PRD 0.4.0, Section 8](project-management/PRD-0.4.0.md#8-proposed-one-step-recurrent-model), extending the approved loss, surrogate, and differentiated soft reset in [PRD 0.3.0, Section 5](project-management/PRD-0.3.0.md#5-approved-mathematical-design). The [math specification](math-spec.md) governs implemented 0.2.0 behavior and approved 0.3.0 training mathematics. The recurrent extensions here remain proposals: checking these calculations does not approve them, authorize their implementation, or establish that a package API exists.

The first example isolates delayed feedback with hard reset. The second follows a different, non-symmetric network through a complete soft-reset forward pass, surrogate backward pass, one applied SGD update, and fresh frozen inference. Every input and parameter is explicit. No randomness, automatic differentiation framework, or finite difference of a hard-spike objective is involved.

All arithmetic below uses exact fractions. Decimal displays are rounded to 12 decimal places for reading only; no displayed rounded value is used as the input to another calculation. Boolean spikes are written as `0` and `1` in products. Membrane, threshold, and current use the same normalized teaching scale, and time is measured in discrete steps rather than an unstated physical unit.

## 1. What the symbols mean and why the order matters

Indices start at zero. `t` is time, `j` is the receiving neuron, and `k` is the sending recurrent neuron. Both examples have one external channel and two neurons, so `N_in=1` and `N_out=2`.

| Symbol             | Shape                      | Meaning and role                                                                                                          |
| ------------------ | -------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| `T`                | scalar integer             | Number of steps in this record.                                                                                           |
| `X[t,0]`           | one Boolean value per step | Supplied external input spike, not trainable.                                                                             |
| `W[j,0]`           | `(2,1)`                    | External-channel weight into receiver `j`. Fixed in the selected training update; its full gradient is still calculated.  |
| `R[j,k]`           | `(2,2)`                    | Weight from sender `k` at the previous step into receiver `j` now. All four entries are selected for the training update. |
| `theta[j]`         | `(2,)`                     | Fixed positive firing threshold. Both neurons use `1`.                                                                    |
| `beta[j]`          | `(2,)`                     | Fixed leak multiplier applied to the previous post-reset membrane.                                                        |
| `S[t,j]`           | `(T,2)`                    | Hard Boolean output spike. `S[-1]=[0,0]` is fixed initial feedback state.                                                 |
| `I_external[t,j]`  | `(T,2)`                    | Current from the external channel.                                                                                        |
| `I_feedback[t,j]`  | `(T,2)`                    | Current from the complete previous-step spike vector.                                                                     |
| `I[t,j]`           | `(T,2)`                    | Sum of external and feedback currents.                                                                                    |
| `U_pre[t,j]`       | `(T,2)`                    | Membrane after leak and current integration, before reset.                                                                |
| `U_post[t,j]`      | `(T,2)`                    | Membrane after the selected reset. This is runtime state, not a learned parameter.                                        |
| `r[j]`, `y[j]`     | `(2,)`                     | Observed mean spike rate and supplied target rate.                                                                        |
| `L`                | scalar                     | Mean half-squared rate error.                                                                                             |
| `b[j]`             | `(2,)`                     | Local loss adjoint of each spike, before future dependencies are added.                                                   |
| `g[t,j]`           | `(T,2)`                    | Chosen surrogate slope evaluated at the saved pre-reset membrane.                                                         |
| `delta_I[t,j]`     | `(T,2)`                    | Total surrogate loss adjoint of current, including both future paths.                                                     |
| `F[t,j]`, `q[t,j]` | `(T,2)`                    | Future-feedback spike adjoint and local-plus-feedback spike adjoint.                                                      |
| `Q[t,j]`, `M[t,j]` | `(T,2)`                    | Future post-reset-state adjoint and its contribution after differentiating reset.                                         |
| `G_R`, `G_W`       | `(2,2)`, `(2,1)`           | Summed gradients, not signed parameter changes.                                                                           |
| `eta`              | scalar                     | Positive, fixed SGD learning rate. No optimizer state is needed.                                                          |
| `Delta_R`, `R_new` | `(2,2)`                    | Proposed signed change and separately applied new parameter values.                                                       |

The proposed recurrent forward equations are:

```text
I_external[t,j] = W[j,0] * X[t,0]
I_feedback[t,j] = R[j,0] * S[t-1,0] + R[j,1] * S[t-1,1]
I[t,j] = I_external[t,j] + I_feedback[t,j]
U_pre[t,j] = beta[j] * U_post[t-1,j] + I[t,j]
S[t,j] = 1 if U_pre[t,j] >= theta[j], otherwise 0
```

Hard reset sets `U_post=0` when a neuron fires and otherwise retains `U_pre`. Soft reset uses `U_post=U_pre-theta*S`. In either case, all neurons read the old complete spike vector `S[t-1]`. A spike calculated for neuron zero now must not become neuron one's input in this same step.

Rows of `R` are receivers; columns are senders. For example, `R[1,0]` carries neuron zero's spike to neuron one one step later. This orientation determines both the forward matrix product and the transpose in the backward pass.

A fixed one-step delay is the smallest feedback rule that gives an unambiguous order: calculate the whole previous spike vector, then use it at the next step. Same-step feedback would require resolving a loop of simultaneous spike decisions. Keeping one dense feedback matrix avoids a separate graph or delay-selection mechanism while still demonstrating recurrent computation.

Each new record starts with `U_post[-1]=[0,0]` and `S[-1]=[0,0]`. Neither state is carried from training into inference.

## 2. Hard-reset example: one pulse alternates between two neurons

Choose:

```text
T = 4
X[:,0] = [1,0,0,0]
W = [[1],
     [0]]
R = [[0,1],
     [1,0]]
theta = [1,1]
beta = [0,0]
reset = hard
U_post[-1] = [0,0]
S[-1] = [0,0]
```

These are fixed inference parameters. There is no target, loss, surrogate, gradient, or learning rate in this example. Unit reciprocal weights make a received spike land exactly at threshold. Zero leak removes membrane persistence, so every later spike must come from delayed feedback. Hard reset discards each firing membrane, making the source of the alternation visible.

The following ledger includes both scalar neurons at every step. `U_pre` includes the explicit leak term, and the final column applies hard reset.

| `t,j` | External current | Feedback current | Total current | Pre-reset membrane | Threshold comparison and spike | Post-reset membrane |
| ----- | ---------------- | ---------------- | ------------- | ------------------ | ------------------------------ | ------------------- |
| `0,0` | `1*1=1`          | `0*0+1*0=0`      | `1+0=1`       | `0*0+1=1`          | `1>=1`, so `S=1`               | fires, so `0`       |
| `0,1` | `0*1=0`          | `1*0+0*0=0`      | `0+0=0`       | `0*0+0=0`          | `0<1`, so `S=0`                | retains `0`         |
| `1,0` | `1*0=0`          | `0*1+1*0=0`      | `0+0=0`       | `0*0+0=0`          | `0<1`, so `S=0`                | retains `0`         |
| `1,1` | `0*0=0`          | `1*1+0*0=1`      | `0+1=1`       | `0*0+1=1`          | `1>=1`, so `S=1`               | fires, so `0`       |
| `2,0` | `1*0=0`          | `0*0+1*1=1`      | `0+1=1`       | `0*0+1=1`          | `1>=1`, so `S=1`               | fires, so `0`       |
| `2,1` | `0*0=0`          | `1*0+0*1=0`      | `0+0=0`       | `0*0+0=0`          | `0<1`, so `S=0`                | retains `0`         |
| `3,0` | `1*0=0`          | `0*1+1*0=0`      | `0+0=0`       | `0*0+0=0`          | `0<1`, so `S=0`                | retains `0`         |
| `3,1` | `0*0=0`          | `1*1+0*0=1`      | `0+1=1`       | `0*0+1=1`          | `1>=1`, so `S=1`               | fires, so `0`       |

Thus:

```text
I_external = [[1,0], [0,0], [0,0], [0,0]]
I_feedback = [[0,0], [0,1], [1,0], [0,1]]
I = U_pre  = [[1,0], [0,1], [1,0], [0,1]]
S          = [[1,0], [0,1], [1,0], [0,1]]
U_post     = [[0,0], [0,0], [0,0], [0,0]]
```

At step zero, neuron one does not fire even though neuron zero fires. That fact distinguishes a one-step delay from an accidental same-step cascade. Because this particular `R` equals its transpose, it cannot distinguish the two matrix orientations numerically. The next fixture can.

## 3. Training fixture: non-symmetric feedback and surviving membrane

Use a fresh record with these exact values:

```text
T = 3
X[:,0] = [1,0,0]
W = [[3/2],
     [0]]
R = [[1/4, 5/4],
     [3/2, 1/4]]
theta = [1,1]
beta = [1/2,1/2]
reset = soft, differentiated through the spike with the proposed surrogate
U_post[-1] = [0,0]
S[-1] = [0,0]
y = [0,1]
eta = 1
number of applied updates = 1
selected trainable parameter = all four entries of R
W, theta, beta, initial states, X, and y stay fixed
```

The three steps are long enough for an early spike to influence two later steps. The external pulse `3/2` creates a first spike with residual membrane `1/2`. Nonzero leak `1/2` makes the future membrane path observable. Unequal off-diagonal weights `5/4` and `3/2` expose a transpose error. The diagonal weights `1/4` are allowed one-step self-connections, not same-step feedback; they keep the subsequent membranes at simple half-integer values. There is no connectivity mask. Even zero entries, such as `W[1,0]`, would have a gradient if that parameter were selected for training.

Target `y=[0,1]` asks for silence from neuron zero and a spike every step from neuron one. These are valid target rates, not class labels. This deliberately produces nonzero loss signals of opposite sign. Learning rate `1` gives readable rational updates without a line search or an improvement guarantee. Only `R` is applied, so the example isolates recurrent learning. The calculation of `G_W` below is diagnostic, not permission to modify `W`.

### 3.1 Every original forward operation

For soft reset, each final column is `U_post=U_pre-1*S`.

| `t,j` | External current | Feedback current      | Total current | Leak plus current     | Spike         | Soft-reset state |
| ----- | ---------------- | --------------------- | ------------- | --------------------- | ------------- | ---------------- |
| `0,0` | `(3/2)*1=3/2`    | `(1/4)*0+(5/4)*0=0`   | `3/2+0=3/2`   | `(1/2)*0+3/2=3/2`     | `3/2>=1`: `1` | `3/2-1*1=1/2`    |
| `0,1` | `0*1=0`          | `(3/2)*0+(1/4)*0=0`   | `0+0=0`       | `(1/2)*0+0=0`         | `0<1`: `0`    | `0-1*0=0`        |
| `1,0` | `(3/2)*0=0`      | `(1/4)*1+(5/4)*0=1/4` | `0+1/4=1/4`   | `(1/2)*(1/2)+1/4=1/2` | `1/2<1`: `0`  | `1/2-1*0=1/2`    |
| `1,1` | `0*0=0`          | `(3/2)*1+(1/4)*0=3/2` | `0+3/2=3/2`   | `(1/2)*0+3/2=3/2`     | `3/2>=1`: `1` | `3/2-1*1=1/2`    |
| `2,0` | `(3/2)*0=0`      | `(1/4)*0+(5/4)*1=5/4` | `0+5/4=5/4`   | `(1/2)*(1/2)+5/4=3/2` | `3/2>=1`: `1` | `3/2-1*1=1/2`    |
| `2,1` | `0*0=0`          | `(3/2)*0+(1/4)*1=1/4` | `0+1/4=1/4`   | `(1/2)*(1/2)+1/4=1/2` | `1/2<1`: `0`  | `1/2-1*0=1/2`    |

The old weights stay frozen throughout this forward pass and its matching backward pass. The smallest original distance from threshold is `1/2`, so none of these decisions depends on rounding near a threshold.

### 3.2 Rates, loss, and local spike adjoints

The proposed mean-rate objective averages over both time and neurons:

This objective is chosen to make the learning calculation inspectable: count spikes, divide by the window length, and square the difference from an explicit target. Averaging across the two neurons prevents their number from silently scaling the loss; the factor `1/2` cancels when differentiating the square. It measures firing rates, not precise spike timing or classification quality, and is retained from the 0.3.0 example so recurrence is the new idea being isolated.

```text
r[j] = (S[0,j]+S[1,j]+S[2,j])/3
L = ((r[0]-y[0])^2 + (r[1]-y[1])^2)/(2*2)
```

Substituting all six spikes:

```text
r[0] = (1+0+1)/3 = 2/3
r[1] = (0+1+0)/3 = 1/3
r[0]-y[0] = 2/3-0 = 2/3
r[1]-y[1] = 1/3-1 = -2/3

neuron-zero loss contribution = (2/3)^2/4 = (4/9)/4 = 1/9
neuron-one loss contribution = (-2/3)^2/4 = (4/9)/4 = 1/9
L = 1/9+1/9 = 2/9 = 0.222222222222 approximately
```

For either neuron, `dL/dr[j]=(r[j]-y[j])/2` and `dr[j]/dS[t,j]=1/3`. Their product supplies the same direct loss adjoint at each time:

```text
b[0] = ((2/3-0)/2)*(1/3) = (1/3)*(1/3) = 1/9
b[1] = ((1/3-1)/2)*(1/3) = (-1/3)*(1/3) = -1/9

local spike adjoints at t=0: [1/9,-1/9]
local spike adjoints at t=1: [1/9,-1/9]
local spike adjoints at t=2: [1/9,-1/9]
```

These are local contributions, not the total spike adjoints. A spike can also change later currents, and therefore later contributions to the loss.

## 4. Why the proposed backward recurrence has two future paths

The forward threshold remains hard. The chosen backward substitution is:

```text
z[t,j] = U_pre[t,j]-theta[j]
g[t,j] = 1/(1+abs(z[t,j]))^2
dS[t,j]/dU_pre[t,j] := g[t,j]
```

The `:=` marks a declared surrogate rule. It is not the derivative of the discontinuous Boolean comparison. The fixed slope scale is one because that is the current 0.3.0 proposal, not because it was fitted to this example.

The surrogate is largest at threshold and decreases smoothly with distance on each side, supplying a bounded teaching signal even for a currently silent neuron. Its rational form makes these half-unit distances produce simple fractions such as `4/9`. This is why it is convenient for the proposed walkthrough; neither convenience nor a nonzero signal makes it the true derivative of a hard spike.

Differentiating the soft-reset expression under that rule gives:

```text
U_post[t,j] = U_pre[t,j]-theta[j]*S[t,j]
dU_post[t,j]/dU_pre[t,j] := 1-theta[j]*g[t,j]
```

There are two ways an earlier pre-reset membrane can affect the next step:

1. Its spike changes the next feedback current. For sender `j`, the two receiver contributions are `R[0,j]*delta_I[t+1,0]` and `R[1,j]*delta_I[t+1,1]`.
1. Its post-reset membrane persists through leak. That contribution is `(1-theta[j]*g[t,j])*beta[j]*delta_I[t+1,j]`.

Writing both separately prevents accidentally dropping either path:

```text
F[t,0] = R[0,0]*delta_I[t+1,0] + R[1,0]*delta_I[t+1,1]
F[t,1] = R[0,1]*delta_I[t+1,0] + R[1,1]*delta_I[t+1,1]
q[t,j] = b[j]+F[t,j]
Q[t,j] = beta[j]*delta_I[t+1,j]
M[t,j] = (1-theta[j]*g[t,j])*Q[t,j]
delta_I[t,j] = g[t,j]*q[t,j]+M[t,j]
```

Thus `F[t]=R.T@delta_I[t+1]`, not `R@delta_I[t+1]`. Since current enters `U_pre` additively with coefficient one, the current adjoint equals the pre-reset-membrane adjoint.

There is no step three in this three-step record, so `delta_I[3]=[0,0]`. This terminal condition removes future terms at `t=2`; it does not remove the final step's local loss. At the other end, `U_post[-1]` and `S[-1]` are fixed zero states. No gradient continues into a previous record or an initial-state parameter.

### 4.1 Every surrogate and reset factor

| `t,j` | Distance `z=U_pre-1` | Surrogate substitution            | Soft-reset factor `1-1*g` |
| ----- | -------------------- | --------------------------------- | ------------------------- |
| `0,0` | `3/2-1=1/2`          | `1/(1+abs(1/2))^2=1/(3/2)^2=4/9`  | `1-4/9=5/9`               |
| `0,1` | `0-1=-1`             | `1/(1+abs(-1))^2=1/2^2=1/4`       | `1-1/4=3/4`               |
| `1,0` | `1/2-1=-1/2`         | `1/(1+abs(-1/2))^2=1/(3/2)^2=4/9` | `1-4/9=5/9`               |
| `1,1` | `3/2-1=1/2`          | `1/(1+abs(1/2))^2=1/(3/2)^2=4/9`  | `1-4/9=5/9`               |
| `2,0` | `3/2-1=1/2`          | `1/(1+abs(1/2))^2=1/(3/2)^2=4/9`  | `1-4/9=5/9`               |
| `2,1` | `1/2-1=-1/2`         | `1/(1+abs(-1/2))^2=1/(3/2)^2=4/9` | `1-4/9=5/9`               |

### 4.2 Reverse step `t=2`: no future, but both local losses remain

For neuron zero:

```text
F[2,0] = (1/4)*0+(3/2)*0 = 0
q[2,0] = 1/9+0 = 1/9
Q[2,0] = (1/2)*0 = 0
M[2,0] = (1-1*(4/9))*0 = (5/9)*0 = 0
g[2,0]*q[2,0] = (4/9)*(1/9) = 4/81
delta_I[2,0] = 4/81+0 = 4/81
```

For neuron one:

```text
F[2,1] = (5/4)*0+(1/4)*0 = 0
q[2,1] = -1/9+0 = -1/9
Q[2,1] = (1/2)*0 = 0
M[2,1] = (1-1*(4/9))*0 = (5/9)*0 = 0
g[2,1]*q[2,1] = (4/9)*(-1/9) = -4/81
delta_I[2,1] = -4/81+0 = -4/81
```

### 4.3 Reverse step `t=1`: feedback and membrane both contribute

Use the just-computed `delta_I[2]=[4/81,-4/81]`.

For neuron zero:

```text
F[1,0] = (1/4)*(4/81)+(3/2)*(-4/81)
       = 1/81-6/81 = -5/81
q[1,0] = 1/9-5/81 = 9/81-5/81 = 4/81
Q[1,0] = (1/2)*(4/81) = 2/81
M[1,0] = (1-1*(4/9))*(2/81) = (5/9)*(2/81) = 10/729
g[1,0]*q[1,0] = (4/9)*(4/81) = 16/729
delta_I[1,0] = 16/729+10/729 = 26/729
```

For neuron one:

```text
F[1,1] = (5/4)*(4/81)+(1/4)*(-4/81)
       = 5/81-1/81 = 4/81
q[1,1] = -1/9+4/81 = -9/81+4/81 = -5/81
Q[1,1] = (1/2)*(-4/81) = -2/81
M[1,1] = (1-1*(4/9))*(-2/81) = (5/9)*(-2/81) = -10/729
g[1,1]*q[1,1] = (4/9)*(-5/81) = -20/729
delta_I[1,1] = -20/729-10/729 = -30/729 = -10/243
```

For example, the feedback part alone changes the neuron-zero current adjoint by `g[1,0]*F[1,0]=(4/9)*(-5/81)=-20/729`. The membrane path contributes a different, nonzero `10/729`. They must not be combined by dropping one and relabeling the other.

### 4.4 Reverse step `t=0`: dependencies span the entire record

Use `delta_I[1]=[26/729,-10/243]`.

For neuron zero:

```text
F[0,0] = (1/4)*(26/729)+(3/2)*(-10/243)
       = 13/1458-5/81
       = 13/1458-90/1458 = -77/1458
q[0,0] = 1/9-77/1458 = 162/1458-77/1458 = 85/1458
Q[0,0] = (1/2)*(26/729) = 13/729
M[0,0] = (1-1*(4/9))*(13/729) = (5/9)*(13/729) = 65/6561
g[0,0]*q[0,0] = (4/9)*(85/1458) = 340/13122 = 170/6561
delta_I[0,0] = 170/6561+65/6561 = 235/6561
```

For neuron one:

```text
F[0,1] = (5/4)*(26/729)+(1/4)*(-10/243)
       = 65/1458-5/486
       = 65/1458-15/1458 = 50/1458 = 25/729
q[0,1] = -1/9+25/729 = -81/729+25/729 = -56/729
Q[0,1] = (1/2)*(-10/243) = -5/243
M[0,1] = (1-1*(1/4))*(-5/243) = (3/4)*(-5/243) = -5/324
g[0,1]*q[0,1] = (1/4)*(-56/729) = -14/729
delta_I[0,1] = -14/729-5/324
             = -56/2916-45/2916 = -101/2916
```

The complete current adjoints, written in forward time order, are:

```text
delta_I[0] = [235/6561, -101/2916]
delta_I[1] = [ 26/729,   -10/243]
delta_I[2] = [  4/81,     -4/81]
```

## 5. Every matrix contribution and the exact shared-weight sums

A feedback weight contributes directly to a current as `R[j,k]*S[t-1,k]`. Its per-step gradient is therefore `delta_I[t,j]*S[t-1,k]`. The external-weight factor is `X[t,0]` instead. Future effects are already inside `delta_I`; adding them again to these outer products would double-count them.

### 5.1 Step zero

The sender vector is `S[-1]=[0,0]` and the external input is `X[0,0]=1`:

```text
G_R_at_0 = [[(235/6561)*0, (235/6561)*0],
            [(-101/2916)*0, (-101/2916)*0]]
         = [[0,0],
            [0,0]]

G_W_at_0 = [[(235/6561)*1],
            [(-101/2916)*1]]
         = [[235/6561],
            [-101/2916]]
```

Zero direct feedback contribution here does not mean step zero is absent from temporal credit assignment. Its spike and membrane determine later behavior, which is why `G_W_at_0` contains both future paths.

### 5.2 Step one

The sender vector is `S[0]=[1,0]` and `X[1,0]=0`:

```text
G_R_at_1 = [[(26/729)*1, (26/729)*0],
            [(-10/243)*1, (-10/243)*0]]
         = [[26/729,0],
            [-10/243,0]]

G_W_at_1 = [[(26/729)*0],
            [(-10/243)*0]]
         = [[0],
            [0]]
```

### 5.3 Step two

The sender vector is `S[1]=[0,1]` and `X[2,0]=0`:

```text
G_R_at_2 = [[(4/81)*0, (4/81)*1],
            [(-4/81)*0, (-4/81)*1]]
         = [[0,4/81],
            [0,-4/81]]

G_W_at_2 = [[(4/81)*0],
            [(-4/81)*0]]
         = [[0],
            [0]]
```

### 5.4 Sum each entry once over the record

```text
G_R[0,0] = 0+26/729+0 = 26/729
G_R[0,1] = 0+0+4/81 = 4/81
G_R[1,0] = 0-10/243+0 = -10/243
G_R[1,1] = 0+0-4/81 = -4/81

G_W[0,0] = 235/6561+0+0 = 235/6561
G_W[1,0] = -101/2916+0+0 = -101/2916

G_R = [[26/729, 4/81],
       [-10/243, -4/81]]
G_W = [[235/6561],
       [-101/2916]]
```

The nonzero gradient of initially zero `W[1,0]` is consistent with the chosen surrogate. A neuron need not fire for its surrogate slope to be nonzero. This does not assert that the hard forward map has the same ordinary derivative.

## 6. Propose, then explicitly apply, one SGD update to `R` only

Plain SGD subtracts the gradient. A gradient and a signed update therefore have opposite signs when `eta>0`:

```text
Delta_R = -eta*G_R
Delta_R[0,0] = -1*(26/729) = -26/729
Delta_R[0,1] = -1*(4/81) = -4/81
Delta_R[1,0] = -1*(-10/243) = +10/243
Delta_R[1,1] = -1*(-4/81) = +4/81
```

The complete proposed values are:

```text
R_proposed[0,0] = 1/4-26/729 = 729/2916-104/2916 = 625/2916
R_proposed[0,1] = 5/4-4/81 = 405/324-16/324 = 389/324
R_proposed[1,0] = 3/2+10/243 = 729/486+20/486 = 749/486
R_proposed[1,1] = 1/4+4/81 = 81/324+16/324 = 97/324

R_proposed = [[625/2916, 389/324],
              [749/486,  97/324]]
```

At the proposal boundary, the supplied `R` is still `[[1/4,5/4],[3/2,1/4]]`; its trace still describes those old weights. No caller-owned values have changed. Explicit application now constructs a new parameter set with all four proposed entries together:

```text
R_new = R_proposed
      = [[0.214334705075, 1.200617283951],
         [1.541152263374, 0.299382716049]] approximately
W_new = W = [[3/2], [0]] exactly
```

There is no `W` update, clipping, normalization, momentum, hidden repeat, or within-record learning. The old and new parameter sets coexist. All gradients were computed with the same old matrices before this single application.

## 7. Fresh frozen inference using the applied weights

Reset both state vectors to zero. Supply only `X`, `W_new`, `R_new`, fixed thresholds/leaks, soft reset, and the initial-state convention. The forward calculation does not require a target, surrogate, backward trace, or learning rate. For comparison, the old target is used afterward to score its output; that scoring is not an input to inference.

### 7.1 Step zero

Both previous spikes are zero, so the changed feedback weights have no immediate effect.

For neuron zero:

```text
I_external = (3/2)*1 = 3/2
I_feedback = (625/2916)*0+(389/324)*0 = 0
I = 3/2+0 = 3/2
U_pre = (1/2)*0+3/2 = 3/2
3/2>=1, so S[0,0]=1
U_post = 3/2-1*1 = 1/2
```

For neuron one:

```text
I_external = 0*1 = 0
I_feedback = (749/486)*0+(97/324)*0 = 0
I = 0+0 = 0
U_pre = (1/2)*0+0 = 0
0<1, so S[0,1]=0
U_post = 0-1*0 = 0
```

### 7.2 Step one

Read `S[0]=[1,0]` and `U_post[0]=[1/2,0]`.

For neuron zero:

```text
I_external = (3/2)*0 = 0
I_feedback = (625/2916)*1+(389/324)*0 = 625/2916
I = 0+625/2916 = 625/2916
leak = (1/2)*(1/2) = 1/4
U_pre = 1/4+625/2916 = 729/2916+625/2916
      = 1354/2916 = 677/1458
677/1458<1, so S[1,0]=0
U_post = 677/1458-1*0 = 677/1458
```

For neuron one:

```text
I_external = 0*0 = 0
I_feedback = (749/486)*1+(97/324)*0 = 749/486
I = 0+749/486 = 749/486
leak = (1/2)*0 = 0
U_pre = 0+749/486 = 749/486
749/486>=1, so S[1,1]=1
U_post = 749/486-1*1 = (749-486)/486 = 263/486
```

### 7.3 Step two

Read `S[1]=[0,1]` and `U_post[1]=[677/1458,263/486]`.

For neuron zero:

```text
I_external = (3/2)*0 = 0
I_feedback = (625/2916)*0+(389/324)*1 = 389/324
I = 0+389/324 = 389/324
leak = (1/2)*(677/1458) = 677/2916
U_pre = 677/2916+389/324
      = 677/2916+3501/2916 = 4178/2916 = 2089/1458
2089/1458>=1, so S[2,0]=1
U_post = 2089/1458-1*1 = (2089-1458)/1458 = 631/1458
```

For neuron one:

```text
I_external = 0*0 = 0
I_feedback = (749/486)*0+(97/324)*1 = 97/324
I = 0+97/324 = 97/324
leak = (1/2)*(263/486) = 263/972
U_pre = 263/972+97/324 = 263/972+291/972
      = 554/972 = 277/486
277/486<1, so S[2,1]=0
U_post = 277/486-1*0 = 277/486
```

The new pre-reset values are approximately `[[1.500000000000,0], [0.464334705075,1.541152263374], [1.432784636488,0.569958847737]]`. Their threshold comparisons have comfortable margins. The exact final outcome is:

```text
S_new = [[1,0], [0,1], [1,0]]
r_new[0] = (1+0+1)/3 = 2/3
r_new[1] = (0+1+0)/3 = 1/3

L_new = ((2/3-0)^2+(1/3-1)^2)/(2*2)
      = (4/9+4/9)/4 = (8/9)/4 = 2/9
```

The applied weights and membranes changed; the spike decisions, rates, and hard-forward loss did not. This one update lands on a loss plateau. That is the actual outcome, not a failed derivation to conceal or fix by changing the objective. A surrogate gradient is not a guarantee that a finite update improves a discontinuous spike-rate loss.

For a later saved-model inference run, the complete mathematical payload is `W=[[3/2],[0]]`, `R_new=[[625/2916,389/324],[749/486,97/324]]`, thresholds `[1,1]`, leaks `[1/2,1/2]`, soft reset, receiver-row orientation, a one-step feedback delay, and zero initial membrane/spikes. Persist the actual float64 arrays losslessly under the future approved schema, not rounded display strings or training adjoints. Loading those same stored values and replaying `[1,0,0]` must reproduce the pre-save float64 forward trace in the same environment; it must not train again.

The exact rational oracle and that float64 trace are different precision representations. Fractions such as `625/2916` are not exactly representable in binary64. Rounding the four exact updated weights once to binary64 and evaluating this three-step inference with scalar floating-point arithmetic preserves all six spike decisions; current and membrane values agree with the rational oracle using `atol=1e-12`, `rtol=1e-12` (maximum observed absolute discrepancy `1.1102230246251565e-16`). Rates and the reported loss also agree numerically, not as exact rational representations. This is a checked tolerance for this teaching fixture, not a universal tolerance or an approved implementation policy. The mathematical gate must settle tolerances for the eventual implementation. No unimplemented saving or loading code was run.

## 8. Quantitative checks that distinguish nearby but wrong calculations

### 8.1 A non-symmetric orientation check

The old training matrix has `R[0,1]=5/4`, but `R[1,0]=3/2`. Using `R.T` in the forward calculation would therefore be a different model.

At step zero the mistake is hidden because `S[-1]=[0,0]`. At step one, using the wrong transposed matrix gives:

```text
wrong I_feedback[1,0] = (1/4)*1+(3/2)*0 = 1/4
wrong I_feedback[1,1] = (5/4)*1+(1/4)*0 = 5/4
wrong U_pre[1,0] = (1/2)*(1/2)+1/4 = 1/2
wrong U_pre[1,1] = (1/2)*0+5/4 = 5/4
wrong S[1] = [0,1]
wrong U_post[1] = [1/2-1*0, 5/4-1*1] = [1/2,1/4]
```

At step two, with zero external current in both neurons:

```text
wrong I_feedback[2,0] = (1/4)*0+(3/2)*1 = 3/2
wrong I_feedback[2,1] = (5/4)*0+(1/4)*1 = 1/4
wrong U_pre[2,0] = (1/2)*(1/2)+3/2 = 1/4+3/2 = 7/4
wrong U_pre[2,1] = (1/2)*(1/4)+1/4 = 1/8+1/4 = 3/8
wrong S[2] = [1,0]
wrong U_post[2] = [7/4-1*1, 3/8-1*0] = [3/4,3/8]
```

The wrong spike train happens to match, but the correct pre-reset rows are `[1/2,3/2]` and `[3/2,1/2]`, not `[1/2,5/4]` and `[7/4,3/8]`. Checking only final spike counts would miss the error. Current and membrane traces are part of this numerical oracle.

For a separate backward-only orientation mistake, retain the correct original forward trace but multiply by `R` instead of `R.T` at `t=1`:

```text
wrong F[1,0] = (1/4)*(4/81)+(5/4)*(-4/81) = 1/81-5/81 = -4/81
wrong F[1,1] = (3/2)*(4/81)+(1/4)*(-4/81) = 6/81-1/81 = 5/81
wrong q[1,0] = 1/9-4/81 = 5/81
wrong q[1,1] = -1/9+5/81 = -4/81
wrong delta_I[1,0] = (4/9)*(5/81)+10/729 = 20/729+10/729 = 30/729
wrong delta_I[1,1] = (4/9)*(-4/81)-10/729 = -16/729-10/729 = -26/729
```

The correct pair is `[26/729,-30/729]`. Unequal cross-neuron weights make this distinction exact and visible.

### 8.2 Detaching feedback is not full temporal differentiation

For this comparison only, keep the original hard forward trace and the differentiated soft-reset membrane path, but omit `F=R.T@delta_I[t+1]` everywhere in the reverse pass. Denote those incomplete adjoints by `d_det[t,j]`. This is an error comparison, not an additional proposed training mode.

At `t=2`, there is no future in either calculation:

```text
d_det[2,0] = (4/9)*(1/9)+(5/9)*(1/2)*0 = 4/81
d_det[2,1] = (4/9)*(-1/9)+(5/9)*(1/2)*0 = -4/81
```

At `t=1`, `q_det=b`, while the old terminal membrane contributions remain:

```text
d_det[1,0] = (4/9)*(1/9)+(5/9)*(1/2)*(4/81)
           = 4/81+10/729 = 36/729+10/729 = 46/729
d_det[1,1] = (4/9)*(-1/9)+(5/9)*(1/2)*(-4/81)
           = -4/81-10/729 = -36/729-10/729 = -46/729
```

At `t=0`, the membrane path now propagates those already incorrect adjoints:

```text
d_det[0,0] = (4/9)*(1/9)+(5/9)*(1/2)*(46/729)
           = 4/81+115/6561 = 324/6561+115/6561 = 439/6561
d_det[0,1] = (1/4)*(-1/9)+(3/4)*(1/2)*(-46/729)
           = -1/36-23/972 = -27/972-23/972 = -25/486
```

The resulting incomplete matrix sums are:

```text
G_R_det[0,0] = (439/6561)*0+(46/729)*1+(4/81)*0 = 46/729
G_R_det[0,1] = (439/6561)*0+(46/729)*0+(4/81)*1 = 4/81
G_R_det[1,0] = (-25/486)*0+(-46/729)*1+(-4/81)*0 = -46/729
G_R_det[1,1] = (-25/486)*0+(-46/729)*0+(-4/81)*1 = -4/81
G_W_det[0,0] = (439/6561)*1+(46/729)*0+(4/81)*0 = 439/6561
G_W_det[1,0] = (-25/486)*1+(-46/729)*0+(-4/81)*0 = -25/486
```

Full minus detached therefore gives:

```text
G_R[0,0]-G_R_det[0,0] = 26/729-46/729 = -20/729
G_R[0,1]-G_R_det[0,1] = 4/81-4/81 = 0
G_R[1,0]-G_R_det[1,0] = -10/243+46/729 = -30/729+46/729 = 16/729
G_R[1,1]-G_R_det[1,1] = -4/81+4/81 = 0
G_W[0,0]-G_W_det[0,0] = 235/6561-439/6561 = -204/6561 = -68/2187
G_W[1,0]-G_W_det[1,0] = -101/2916+25/486 = (-101+150)/2916 = 49/2916
```

The second feedback column agrees only because its direct contribution occurs at the last step, where there is no future to detach. The first column and both external-weight diagnostics expose the missing path.

## 9. Concrete zero-feedback reduction

Keep the training fixture's `X`, `W`, `beta`, `theta`, soft reset, and fresh initial states, but fix `R` to the all-zero matrix. Each feedback current is exactly zero, whether or not an earlier neuron spiked. The recurrent forward equations then become the ordinary feedforward LIF equations.

| `t,j` | External current | Feedback current | Total current | Pre-reset membrane  | Spike         | Post-reset membrane |
| ----- | ---------------- | ---------------- | ------------- | ------------------- | ------------- | ------------------- |
| `0,0` | `(3/2)*1=3/2`    | `0*0+0*0=0`      | `3/2+0=3/2`   | `(1/2)*0+3/2=3/2`   | `3/2>=1`: `1` | `3/2-1*1=1/2`       |
| `0,1` | `0*1=0`          | `0*0+0*0=0`      | `0+0=0`       | `(1/2)*0+0=0`       | `0<1`: `0`    | `0-1*0=0`           |
| `1,0` | `(3/2)*0=0`      | `0*1+0*0=0`      | `0+0=0`       | `(1/2)*(1/2)+0=1/4` | `1/4<1`: `0`  | `1/4-1*0=1/4`       |
| `1,1` | `0*0=0`          | `0*1+0*0=0`      | `0+0=0`       | `(1/2)*0+0=0`       | `0<1`: `0`    | `0-1*0=0`           |
| `2,0` | `(3/2)*0=0`      | `0*0+0*0=0`      | `0+0=0`       | `(1/2)*(1/4)+0=1/8` | `1/8<1`: `0`  | `1/8-1*0=1/8`       |
| `2,1` | `0*0=0`          | `0*0+0*0=0`      | `0+0=0`       | `(1/2)*0+0=0`       | `0<1`: `0`    | `0-1*0=0`           |

Its complete outcome against the same target is:

```text
S_zero = [[1,0], [0,0], [0,0]]
r_zero[0] = (1+0+0)/3 = 1/3
r_zero[1] = (0+0+0)/3 = 0
L_zero = ((1/3-0)^2+(0-1)^2)/4
       = (1/9+1)/4 = (10/9)/4 = 5/18
```

The backward feedback term also reduces exactly to zero: for each neuron, `F[t,j]=0*delta_I[t+1,0]+0*delta_I[t+1,1]=0`. What remains is `delta_I[t,j]=g[t,j]*b[j]+(1-theta[j]*g[t,j])*beta[j]*delta_I[t+1,j]`, the single-layer membrane-only temporal rule. This statement fixes `R=0`; it does not say the gradient with respect to a trainable zero feedback weight would be zero. A zero coefficient can still have a nonzero derivative.

For the earlier hard-reset fixture, fixing `R=0` likewise leaves only its step-zero external pulse: the step-zero calculations stay `[1,0]`, and at each of `t=1,2,3` each neuron has `I_external=0`, `I_feedback=0*S_previous[0]+0*S_previous[1]=0`, `U_pre=0*U_post_previous+0=0`, `S=0`, and `U_post=0`. The resulting spike rows are `[[1,0],[0,0],[0,0],[0,0]]`.

## 10. Independent scalar chain reasoning, without the reverse recurrence

A separate way to check the surrogate arithmetic is to pick one parameter `p` and propagate its scalar sensitivities forward through the saved original trace. This does not perturb the hard forward function or claim that its ordinary derivative exists. It applies the same declared surrogate to individual paths rather than reusing the reverse recurrence.

Define, for this section only:

```text
a[t,j] = surrogate sensitivity of U_pre[t,j] to p
s[t,j] = surrogate sensitivity of S[t,j] to p
v[t,j] = surrogate sensitivity of U_post[t,j] to p
s[-1,j] = v[-1,j] = 0

a[t,j] = beta[j]*v[t-1,j]
         + R[j,0]*s[t-1,0] + R[j,1]*s[t-1,1]
         + direct current sensitivity at this use of p
s[t,j] = g[t,j]*a[t,j]
v[t,j] = a[t,j]-theta[j]*s[t,j]
```

For `p=R[j,k]`, the direct term is `S[t-1,k]` in receiver `j`, zero in the other receiver. For `p=W[j,0]`, it is `X[t,0]` in receiver `j`, zero in the other receiver. All old parameter values remain frozen. At the end, `dL/dp=b[0]*sum_t s[t,0]+b[1]*sum_t s[t,1]`.

### 10.1 Feedback parameter `R[0,0]`

At `t=0`, both initial sensitivities and both initial spikes are zero, so each `a` is `(1/2)*0+R[j,0]*0+R[j,1]*0+0=0`; consequently `s=[(4/9)*0,(1/4)*0]=[0,0]` and `v=[0-0,0-0]=[0,0]`.

At `t=1`:

```text
a[1,0] = (1/2)*0+(1/4)*0+(5/4)*0+1 = 1
a[1,1] = (1/2)*0+(3/2)*0+(1/4)*0+0 = 0
s[1,0] = (4/9)*1 = 4/9;  v[1,0] = 1-4/9 = 5/9
s[1,1] = (4/9)*0 = 0;    v[1,1] = 0-0 = 0
```

At `t=2`, the direct term is zero because `S[1,0]=0`:

```text
a[2,0] = (1/2)*(5/9)+(1/4)*(4/9)+(5/4)*0+0
       = 5/18+1/9 = 7/18
a[2,1] = (1/2)*0+(3/2)*(4/9)+(1/4)*0+0 = 2/3
s[2,0] = (4/9)*(7/18) = 14/81; v[2,0] = 7/18-14/81 = 35/162
s[2,1] = (4/9)*(2/3) = 8/27;   v[2,1] = 2/3-8/27 = 10/27

dL/dR[0,0] = (1/9)*(0+4/9+14/81)+(-1/9)*(0+0+8/27)
            = (1/9)*(50/81)-(1/9)*(24/81)
            = 50/729-24/729 = 26/729
```

### 10.2 Feedback parameter `R[0,1]`

At `t=0` and `t=1`, sender one has not yet supplied a previous-step spike. Initial sensitivities are zero, and each direct term is zero. At each of those steps, both `a` values are `(1/2)*0+R[j,0]*0+R[j,1]*0+0=0`, both `s` values are `g*0=0`, and both `v` values are `0-0=0`.

At `t=2`, the sender-one spike `S[1,1]=1` supplies the direct term:

```text
a[2,0] = (1/2)*0+(1/4)*0+(5/4)*0+1 = 1
a[2,1] = (1/2)*0+(3/2)*0+(1/4)*0+0 = 0
s[2,0] = (4/9)*1 = 4/9; v[2,0] = 1-4/9 = 5/9
s[2,1] = (4/9)*0 = 0;   v[2,1] = 0-0 = 0

dL/dR[0,1] = (1/9)*(0+0+4/9)+(-1/9)*(0+0+0) = 4/81
```

### 10.3 Feedback parameter `R[1,0]`

At `t=0`, all sensitivities are zero by the same fully zero initial-state calculation. At `t=1`:

```text
a[1,0] = (1/2)*0+(1/4)*0+(5/4)*0+0 = 0
a[1,1] = (1/2)*0+(3/2)*0+(1/4)*0+1 = 1
s[1,0] = (4/9)*0 = 0;   v[1,0] = 0-0 = 0
s[1,1] = (4/9)*1 = 4/9; v[1,1] = 1-4/9 = 5/9
```

At `t=2`:

```text
a[2,0] = (1/2)*0+(1/4)*0+(5/4)*(4/9)+0 = 5/9
a[2,1] = (1/2)*(5/9)+(3/2)*0+(1/4)*(4/9)+0
       = 5/18+1/9 = 7/18
s[2,0] = (4/9)*(5/9) = 20/81; v[2,0] = 5/9-20/81 = 25/81
s[2,1] = (4/9)*(7/18) = 14/81; v[2,1] = 7/18-14/81 = 35/162

dL/dR[1,0] = (1/9)*(0+0+20/81)+(-1/9)*(0+4/9+14/81)
            = 20/729-50/729 = -30/729 = -10/243
```

This chain shows the two future paths separately. At neuron one in step two, `5/18` comes from its leaked post-reset sensitivity and `1/9` comes from its delayed self-feedback. At neuron zero, `5/9` comes from the unequal cross-neuron weight `5/4`. Omitting feedback would remove both the `1/9` and `5/9` terms.

### 10.4 Feedback parameter `R[1,1]`

At `t=0` and `t=1`, the direct terms and prior sensitivities are zero, so both neurons have `a=(1/2)*0+R[j,0]*0+R[j,1]*0+0=0`, `s=g*0=0`, and `v=0-0=0` at both steps. At `t=2`:

```text
a[2,0] = (1/2)*0+(1/4)*0+(5/4)*0+0 = 0
a[2,1] = (1/2)*0+(3/2)*0+(1/4)*0+1 = 1
s[2,0] = (4/9)*0 = 0;   v[2,0] = 0-0 = 0
s[2,1] = (4/9)*1 = 4/9; v[2,1] = 1-4/9 = 5/9

dL/dR[1,1] = (1/9)*(0+0+0)+(-1/9)*(0+0+4/9) = -4/81
```

### 10.5 External parameter `W[0,0]`

At `t=0`, the only nonzero direct term is the external spike into receiver zero:

```text
a[0,0] = (1/2)*0+(1/4)*0+(5/4)*0+1 = 1
a[0,1] = (1/2)*0+(3/2)*0+(1/4)*0+0 = 0
s[0,0] = (4/9)*1 = 4/9; v[0,0] = 1-4/9 = 5/9
s[0,1] = (1/4)*0 = 0;   v[0,1] = 0-0 = 0
```

At `t=1`, the external spike is zero:

```text
a[1,0] = (1/2)*(5/9)+(1/4)*(4/9)+(5/4)*0+0 = 5/18+1/9 = 7/18
a[1,1] = (1/2)*0+(3/2)*(4/9)+(1/4)*0+0 = 2/3
s[1,0] = (4/9)*(7/18) = 14/81; v[1,0] = 7/18-14/81 = 35/162
s[1,1] = (4/9)*(2/3) = 8/27;   v[1,1] = 2/3-8/27 = 10/27
```

At `t=2`, it is still zero:

```text
a[2,0] = (1/2)*(35/162)+(1/4)*(14/81)+(5/4)*(8/27)+0
       = 35/324+14/324+120/324 = 169/324
a[2,1] = (1/2)*(10/27)+(3/2)*(14/81)+(1/4)*(8/27)+0
       = 5/27+7/27+2/27 = 14/27
s[2,0] = (4/9)*(169/324) = 169/729
v[2,0] = 169/324-169/729 = (1521-676)/2916 = 845/2916
s[2,1] = (4/9)*(14/27) = 56/243
v[2,1] = 14/27-56/243 = (126-56)/243 = 70/243

dL/dW[0,0] = (1/9)*(4/9+14/81+169/729)+(-1/9)*(0+8/27+56/243)
            = (1/9)*((324+126+169)/729)-(1/9)*((216+168)/729)
            = 619/6561-384/6561 = 235/6561
```

### 10.6 External parameter `W[1,0]`

At `t=0`:

```text
a[0,0] = (1/2)*0+(1/4)*0+(5/4)*0+0 = 0
a[0,1] = (1/2)*0+(3/2)*0+(1/4)*0+1 = 1
s[0,0] = (4/9)*0 = 0;   v[0,0] = 0-0 = 0
s[0,1] = (1/4)*1 = 1/4; v[0,1] = 1-1/4 = 3/4
```

At `t=1`:

```text
a[1,0] = (1/2)*0+(1/4)*0+(5/4)*(1/4)+0 = 5/16
a[1,1] = (1/2)*(3/4)+(3/2)*0+(1/4)*(1/4)+0 = 3/8+1/16 = 7/16
s[1,0] = (4/9)*(5/16) = 5/36; v[1,0] = 5/16-5/36 = (45-20)/144 = 25/144
s[1,1] = (4/9)*(7/16) = 7/36; v[1,1] = 7/16-7/36 = (63-28)/144 = 35/144
```

At `t=2`:

```text
a[2,0] = (1/2)*(25/144)+(1/4)*(5/36)+(5/4)*(7/36)+0
       = 25/288+10/288+70/288 = 105/288 = 35/96
a[2,1] = (1/2)*(35/144)+(3/2)*(5/36)+(1/4)*(7/36)+0
       = 35/288+60/288+14/288 = 109/288
s[2,0] = (4/9)*(35/96) = 35/216
v[2,0] = 35/96-35/216 = (315-140)/864 = 175/864
s[2,1] = (4/9)*(109/288) = 109/648
v[2,1] = 109/288-109/648 = (981-436)/2592 = 545/2592

dL/dW[1,0] = (1/9)*(0+5/36+35/216)+(-1/9)*(1/4+7/36+109/648)
            = (1/9)*((90+105)/648)-(1/9)*((162+126+109)/648)
            = 195/5832-397/5832 = -202/5832 = -101/2916
```

All six scalar chains reproduce the reverse-pass gradients exactly. The calculations were also evaluated in memory with rational arithmetic, including the applied-weight inference and the detached-feedback comparison. This is arithmetic evidence for the named proposal, not an implementation test or approval of the proposed mathematics.

The examples establish a delayed recurrent forward calculation and one completely specified surrogate training step. They do not establish convergence, useful model quality, biological realism, or support for combining recurrent training with adaptive or refractory neurons. Those claims would require separate requirements and evidence.
