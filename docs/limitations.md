# Limitations

SpikeLab SNN `v0.1.0` is an educational, inspectable simulator. Its outputs demonstrate the behavior defined in [`math-spec.md`](math-spec.md); they do not establish biological fidelity, hardware efficiency, or suitability for production machine-learning workloads.

## Model scope

- **Simplified discrete neuron model.** The only neuron model is a discrete leaky integrate-and-fire (LIF) update. It omits conductance dynamics, refractory periods, adaptive thresholds, stochastic membrane behavior, and other biological mechanisms.
- **Fixed timestep.** Every run advances in integer timesteps. The simulator has no continuous-time solver, variable step size, or event-driven scheduler.
- **At most one spike per neuron per timestep.** Spikes use a boolean array. A neuron can emit only `True` or `False` in one step, even when a soft reset leaves its membrane above threshold.
- **Feedforward dense projection only.** The MVP has one dense input-to-output projection. It does not support recurrent connections, multiple layers, sparse connectivity, or delayed synapses.
- **Unbatched execution.** Spike trains have shape `(timesteps, features)`. There is no batch dimension.
- **Fixed weights.** Weights are supplied before simulation and remain unchanged during a run.

## Excluded capabilities

- **No training.** There is no gradient descent, surrogate-gradient learning, spike-timing-dependent plasticity, optimizer, loss function, or autograd integration.
- **No biological unit system.** Threshold, membrane, current, decay, and timestep values are dimensionless. The API does not interpret volts, amperes, seconds, or physical neuron parameters.
- **No hardware energy measurement.** Runtime benchmarks measure wall-clock execution on a host CPU. They do not measure joules, power draw, neuromorphic-hardware efficiency, or energy savings relative to another model.
- **No general-purpose framework claim.** SpikeLab SNN is not a complete SNN framework. It does not provide GPU execution, distributed execution, dataset pipelines, model training, deployment adapters, or a plugin ecosystem.
- **No GPU backend.** Numerical execution uses NumPy on CPU.

## Numerical and reproducibility limits

Floating-point traces use `numpy.float64` by default. The same package version, configuration, seed, Python version, NumPy version, and platform should reproduce the same output. Bit-for-bit identity is not guaranteed across every future dependency version, CPU architecture, BLAS implementation, or operating system.

Seeded rate encoding creates a local `numpy.random.Generator`; it does not use NumPy's global random state. A seed makes the run repeatable within the environment described above, not across every future NumPy random-number implementation.

The simulator rejects non-finite model inputs and does not silently clip values except where an encoder's public policy explicitly requests clipping.

## Interpretation

Decoded winners summarize the supplied output spike train. They are not calibrated probabilities, confidence estimates, or evidence that a network learned a task. Optional comparisons with an external SNN implementation can expose convention differences, but agreement does not prove the model is biologically correct or generally equivalent to that implementation.
