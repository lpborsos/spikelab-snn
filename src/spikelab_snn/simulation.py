"""Complete feedforward simulation and immutable trace construction."""

from __future__ import annotations

from typing import cast

import numpy as np

from spikelab_snn.network import DenseLIFNetwork
from spikelab_snn.neurons import lif_step
from spikelab_snn.types import ArrayLike, NDArrayFloat, SimulationResult
from spikelab_snn.validation import as_float_array, validate_shape


def simulate(
    input_spikes: ArrayLike,
    network: DenseLIFNetwork,
    *,
    initial_membrane: ArrayLike | None = None,
) -> SimulationResult:
    """Run a dense LIF network across a non-empty time-major spike train.

    The network's configured initial membrane is used by default. Passing
    ``initial_membrane`` replaces that state for this run without changing the network.
    Every returned trace is owned by the immutable result and exposed read-only.
    """
    output_neurons = network.weights.shape[0]
    initial_state = _initial_state(initial_membrane, network)
    previous_membrane = initial_state
    synaptic_current = network.project(input_spikes)
    timesteps = synaptic_current.shape[0]

    membrane_pre_reset = np.empty((timesteps, output_neurons), dtype=np.float64)
    output_spikes = np.empty((timesteps, output_neurons), dtype=np.bool_)
    membrane_post_reset = np.empty((timesteps, output_neurons), dtype=np.float64)

    for timestep in range(timesteps):
        step = lif_step(
            synaptic_current[timestep],
            previous_membrane,
            network.beta,
            network.threshold,
            network.reset_mode,
        )
        membrane_pre_reset[timestep] = step.membrane_pre_reset
        output_spikes[timestep] = step.output_spikes
        membrane_post_reset[timestep] = step.membrane_post_reset
        previous_membrane = step.membrane_post_reset

    initial_state.flags.writeable = False
    metadata: dict[str, object] = {
        "timesteps": timesteps,
        "input_features": network.weights.shape[1],
        "output_neurons": output_neurons,
        "network": network,
        "initial_membrane": initial_state,
    }

    return SimulationResult(
        input_spikes=cast(np.ndarray[tuple[int, int], np.dtype[np.bool_]], input_spikes),
        synaptic_current=synaptic_current,
        membrane_pre_reset=membrane_pre_reset,
        output_spikes=output_spikes,
        membrane_post_reset=membrane_post_reset,
        metadata=metadata,
    )


def _initial_state(
    supplied: ArrayLike | None,
    network: DenseLIFNetwork,
) -> NDArrayFloat:
    """Return an owned initial state validated for this network."""
    if supplied is None:
        return network.initial_membrane.copy()

    initial = as_float_array(supplied, name="initial_membrane", ndim=1)
    validate_shape(initial, (network.weights.shape[0],), name="initial_membrane")
    return initial


__all__ = ["simulate"]
