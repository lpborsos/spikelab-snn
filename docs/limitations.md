# Limitations

SpikeLab SNN `0.3.0` is an educational, inspectable simulator, complete but not tagged or published. Its outputs demonstrate the behavior defined in [`math-spec.md`](math-spec.md); they do not establish biological fidelity, hardware efficiency, or suitability for production machine-learning workloads.

The project-wide goal is the simplest explicit mathematical demonstration of SNN inference and learning, not a production training platform. EP03-02/03 implement the bounded two-layer numerical core, strict training/inference TOML/CLI, and lossless model persistence. EP03-04 supplies executable teaching examples and regression evidence; [release closure](plans/SPL03-032.md#release-completion) records successful platform CI and maintainer approval of `0.3.0` completion on 2026-10-17. Tagging and publication are not authorized. The [0.4.0](project-management/PRD-0.4.0.md) extensions remain future, unapproved scope.

Even after the intended `0.4.0` endpoint, toy learning results will not establish generalization to real data, biological fidelity, or readiness for language modeling or network intrusion detection. Future nanoSpikeGPT and cyberspike would need their own architectures, datasets, validation, scale, and security work. The deferred `0.5.0` ideas are not necessary for this simulator's completion.

## Model scope

- **Simplified discrete neuron model.** The only neuron model is a discrete leaky integrate-and-fire (LIF) update. It omits conductance dynamics, refractory periods, adaptive thresholds, stochastic membrane behavior, and other biological mechanisms.
- **Fixed-step LIF.** Every simulation advances in integer timesteps. Physical encoders can generate continuous-time arrivals before binning, but the LIF simulator has no continuous-time solver, variable step size, or event-driven scheduler.
- **At most one spike per neuron per timestep.** Spikes use a boolean array. A neuron can emit only `True` or `False` in one step, even when a soft reset leaves its membrane above threshold.
- **Bounded feedforward topology.** Legacy simulation has one projection; `0.3.0` training has exactly two dense projections with same-timestep hidden propagation. There are no recurrent connections, arbitrary-depth graphs, sparse connectivity, or delayed synapses.
- **Unbatched execution.** Spike trains have shape `(timesteps, features)`. There is no batch dimension.
- **Fixed weights within each forward pass.** Explicit SGD returns new owned weights between runs; it never changes parameters during forward or backward execution.

## Excluded capabilities

- **Only the approved teaching learning rule.** Two-layer soft-reset LIF, one backward-only surrogate, hard-rate half-squared loss, full BPTT, and plain SGD are implemented. No hard-reset training, learnable neuron settings, optimizer family, local plasticity, or autograd integration. Training TOML accepts only direct Boolean input; saved models support inference, not optimizer resumption. Model/evidence writes are not a crash-atomic transaction. Consumers must require successful exit and a terminal report, not merely earlier update records or existing files.
- **No calibrated biological membrane units.** Encoder timestamps, periods, intervals, and rates use explicit ms/Hz where required. Threshold, membrane, current, and `beta` remain the original dimensionless per-step model; supplying `timestep_ms` does not interpret volts, amperes, or a physical neuron time constant.
- **No hardware energy measurement.** Runtime benchmarks measure wall-clock execution on a host CPU. They do not measure joules, power draw, neuromorphic-hardware efficiency, or energy savings relative to another model.
- **No general-purpose framework claim.** SpikeLab SNN provides offline independent dataset execution, not live sensor processing, continuous streaming state, training pipelines, deployment adapters, or a plugin ecosystem.
- **No GPU backend.** Numerical execution uses NumPy on CPU.

## Numerical and reproducibility limits

Floating-point traces use `numpy.float64` by default. The same package version, configuration, seed, Python version, NumPy version, and platform should reproduce the same output. Bit-for-bit identity is not guaranteed across every future dependency version, CPU architecture, BLAS implementation, or operating system.

Seeded Bernoulli and Poisson encoding, including population outputs, use local `numpy.random.Generator` instances. They do not use NumPy's global random state. A seed makes a run repeatable within the environment described above, not across every future NumPy implementation.

The simulator rejects non-finite model inputs and does not silently clip values except where an encoder's public policy explicitly requests clipping.

The surrogate is not the derivative of the discontinuous hard forward loss;
an update can plateau or increase that loss. The approved two-update example
does not establish general convergence. Differentiated soft reset may have a
negative derivative and is not clamped. Full diagnostic proposals store all
timestep traces and weight contributions, so memory grows with sequence length
and both matrix sizes; this API is intended for tiny inspectable calculations.

Boolean bins lose arrival multiplicity and within-bin timing. Generated burst counts may be truncated by the window, and high Poisson rates can saturate occupied bins. Continuous Poisson generation still performs work per arrival, so extreme rates and long windows can be expensive even when the final matrix is small. No occupied-bin approximation is substituted.

Phase is periodic and therefore ambiguous across cycles unless the observation origin is known. Its `period` zero policy preserves an initial one-period delay; after that onset, zero and maximum magnitude share periodic positions. Default zero is silent.

Direct matrices do not preserve upstream event/sensor provenance. ON/OFF weights are explicit user choices, not automatically inhibitory or excitatory. Population expansion increases encoded width and requires explicit matching weights and a full per-neuron matrix when `sigmas` is selected.

Dataset records are independent examples. Delta never bridges records, and physical schedules and membrane state restart. All records and encoded matrices are retained through prevalidation before effects, so dataset memory scales with the complete source. An advancing stochastic stream means a later record's initial seed alone is insufficient for independent replay; use the ordered dataset or saved spikes. Live input, RNG checkpoints, and resume are not implemented.

## Interpretation

Decoded winners summarize the supplied output spike train. They are not calibrated probabilities, confidence estimates, or evidence that a network learned a task. Optional comparisons with an external SNN implementation can expose convention differences, but agreement does not prove the model is biologically correct or generally equivalent to that implementation.
