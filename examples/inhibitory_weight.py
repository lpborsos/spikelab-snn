"""Show a negative weight reducing a neuron's synaptic current."""

import json

import numpy as np

from spikelab_snn.network import DenseLIFNetwork
from spikelab_snn.simulation import simulate
from spikelab_snn.types import ResetMode


def main() -> None:
    """Print the trace produced by excitatory and inhibitory inputs."""
    input_spikes = np.array(
        [[True, False], [True, True], [False, True]],
        dtype=np.bool_,
    )
    network = DenseLIFNetwork(
        weights=np.array([[1.0, -0.75]], dtype=np.float64),
        threshold=np.array([1.0], dtype=np.float64),
        beta=np.array([0.5], dtype=np.float64),
        reset_mode=ResetMode.HARD,
        initial_membrane=np.array([0.0], dtype=np.float64),
    )
    result = simulate(input_spikes, network)
    trace = {
        "input_spikes": result.input_spikes.astype(np.uint8).tolist(),
        "synaptic_current": result.synaptic_current[:, 0].tolist(),
        "output_spikes": result.output_spikes[:, 0].astype(np.uint8).tolist(),
        "membrane_post_reset": result.membrane_post_reset[:, 0].tolist(),
    }
    print(json.dumps(trace, indent=2))


if __name__ == "__main__":
    main()
