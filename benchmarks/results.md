# Dense LIF benchmark results

The benchmark is observational and non-gating. CI does not enforce a wall-clock threshold.

## 2026-08-30

Command:

```bash
python benchmarks/benchmark_dense_lif.py
```

Workload: 100 input features, 100 output neurons, 1,000 timesteps, five repeats, seed 7.

Environment:

- Linux 6.8.0-138-generic x86_64, glibc 2.39
- Python 3.12.3
- NumPy 1.26.4
- SpikeLab SNN 0.1.0

Results:

- median: 0.013042105 seconds
- minimum: 0.009712118 seconds
- output spike count: 7,150

Timing varies with hardware, operating-system load, Python, NumPy, and BLAS implementation. Use these measurements as reproducibility context, not a cross-machine performance target.
