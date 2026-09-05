"""Non-gating benchmark for a representative dense LIF simulation."""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from collections.abc import Sequence

import numpy as np

from spikelab_snn import __version__
from spikelab_snn.network import DenseLIFNetwork
from spikelab_snn.simulation import simulate
from spikelab_snn.types import ResetMode


def benchmark(
    *,
    input_features: int,
    output_neurons: int,
    timesteps: int,
    repeats: int,
    seed: int,
) -> dict[str, object]:
    """Measure repeated simulations after deterministic input construction."""
    rng = np.random.default_rng(seed)
    input_spikes = rng.random((timesteps, input_features)) < 0.1
    network = DenseLIFNetwork(
        weights=rng.normal(0.0, 0.2, size=(output_neurons, input_features)),
        threshold=np.ones(output_neurons, dtype=np.float64),
        beta=np.full(output_neurons, 0.9, dtype=np.float64),
        reset_mode=ResetMode.HARD,
        initial_membrane=np.zeros(output_neurons, dtype=np.float64),
    )

    durations = []
    output_spike_count = 0
    for _ in range(repeats):
        started = time.perf_counter()
        result = simulate(input_spikes, network)
        durations.append(time.perf_counter() - started)
        output_spike_count = int(result.output_spikes.sum())

    return {
        "benchmark": "dense_lif",
        "dimensions": {
            "input_features": input_features,
            "output_neurons": output_neurons,
            "timesteps": timesteps,
        },
        "repeats": repeats,
        "seed": seed,
        "median_seconds": statistics.median(durations),
        "minimum_seconds": min(durations),
        "output_spike_count": output_spike_count,
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "spikelab_snn": __version__,
        },
    }


def _positive_integer(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def main(argv: Sequence[str] | None = None) -> int:
    """Run the benchmark and emit its environment and measurements as JSON."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=(
            "Writes JSON with dimensions, total output spikes, median/minimum simulation "
            "time in seconds, and environment versions. Input/network construction is "
            "outside the timed region. Results are informational, not a performance gate."
        ),
    )
    parser.add_argument(
        "--input-features",
        type=_positive_integer,
        default=100,
        metavar="N",
        help="Positive integer encoded input-channel count (weight-matrix columns).",
    )
    parser.add_argument(
        "--output-neurons",
        type=_positive_integer,
        default=100,
        metavar="N",
        help="Positive integer output-neuron count (weight-matrix rows).",
    )
    parser.add_argument(
        "--timesteps",
        type=_positive_integer,
        default=1_000,
        metavar="T",
        help="Positive integer simulation step count per repetition; no physical time units.",
    )
    parser.add_argument(
        "--repeats",
        type=_positive_integer,
        default=5,
        metavar="N",
        help="Positive integer number of timed runs using the same input and fresh membrane state.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=7,
        metavar="N",
        help="Non-negative integer local RNG seed for input spikes and network weights.",
    )
    arguments = parser.parse_args(argv)
    print(
        json.dumps(
            benchmark(
                input_features=arguments.input_features,
                output_neurons=arguments.output_neurons,
                timesteps=arguments.timesteps,
                repeats=arguments.repeats,
                seed=arguments.seed,
            ),
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
