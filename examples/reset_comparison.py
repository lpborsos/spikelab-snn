"""Compare hard and soft reset traces for the same input."""

import json

import numpy as np

from spikelab_snn.network import DenseLIFNetwork
from spikelab_snn.simulation import simulate
from spikelab_snn.types import ResetMode


def run(reset_mode: ResetMode) -> dict[str, object]:
    """Return the observable trace for one reset convention."""
    input_spikes = np.ones((3, 1), dtype=np.bool_)
    network = DenseLIFNetwork(
        weights=np.array([[0.75]], dtype=np.float64),
        threshold=np.array([1.0], dtype=np.float64),
        beta=np.array([1.0], dtype=np.float64),
        reset_mode=reset_mode,
        initial_membrane=np.array([0.0], dtype=np.float64),
    )
    result = simulate(input_spikes, network)
    return {
        "membrane_pre_reset": result.membrane_pre_reset[:, 0].tolist(),
        "output_spikes": result.output_spikes[:, 0].astype(np.uint8).tolist(),
        "membrane_post_reset": result.membrane_post_reset[:, 0].tolist(),
    }


def main() -> None:
    """Print hard- and soft-reset traces as JSON."""
    traces = {mode.value: run(mode) for mode in (ResetMode.HARD, ResetMode.SOFT)}
    print(json.dumps(traces, indent=2))


if __name__ == "__main__":
    main()
