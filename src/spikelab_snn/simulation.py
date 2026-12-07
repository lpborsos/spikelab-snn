"""Complete feedforward simulation and immutable trace construction."""

from __future__ import annotations

from typing import cast

import numpy as np

from spikelab_snn.exceptions import SimulationError
from spikelab_snn.network import DenseLIFNetwork, TwoLayerNetwork
from spikelab_snn.neurons import lif_step
from spikelab_snn.types import ArrayLike, NDArrayFloat, SimulationResult, TwoLayerResult
from spikelab_snn.validation import (
    as_float_array,
    as_spike_array,
    validate_shape,
    validate_timesteps,
)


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


def simulate_two_layer(input_spikes: ArrayLike, network: TwoLayerNetwork) -> TwoLayerResult:
    """Run both soft-reset layers, hidden first at each timestep, without training."""
    spikes = as_spike_array(input_spikes, name="input_spikes")
    timesteps = validate_timesteps(spikes.shape[0], name="input_spikes timesteps")
    validate_shape(spikes, (timesteps, network.hidden.weights.shape[1]), name="input_spikes")
    layers = (network.hidden, network.output)
    names = ("hidden", "output")
    traces = [
        (
            np.empty((timesteps, layer.weights.shape[0]), dtype=np.float64),
            np.empty((timesteps, layer.weights.shape[0]), dtype=np.float64),
            np.empty((timesteps, layer.weights.shape[0]), dtype=np.bool_),
            np.empty((timesteps, layer.weights.shape[0]), dtype=np.float64),
        )
        for layer in layers
    ]
    for timestep in range(timesteps):
        activation = spikes[timestep]
        for name, layer, (current, pre, emitted, post) in zip(names, layers, traces, strict=True):
            previous = layer.initial_membrane if timestep == 0 else post[timestep - 1]
            try:
                with np.errstate(over="raise", invalid="raise"):
                    current[timestep] = layer.weights @ activation
                    step = lif_step(
                        current[timestep], previous, layer.beta, layer.threshold, layer.reset_mode
                    )
            except FloatingPointError as error:
                raise SimulationError(
                    f"{name} timestep {timestep}: non-finite current or membrane"
                ) from error
            for quantity, values in (
                ("current", current[timestep]),
                ("pre-reset membrane", step.membrane_pre_reset),
                ("post-reset membrane", step.membrane_post_reset),
            ):
                if not np.all(np.isfinite(values)):
                    raise SimulationError(f"{name} timestep {timestep}: non-finite {quantity}")
            pre[timestep] = step.membrane_pre_reset
            emitted[timestep] = step.output_spikes
            post[timestep] = step.membrane_post_reset
            activation = emitted[timestep]
    results = [
        SimulationResult(
            input_spikes=spikes if index == 0 else traces[0][2],
            synaptic_current=current,
            membrane_pre_reset=pre,
            output_spikes=emitted,
            membrane_post_reset=post,
            metadata={"layer": name},
        )
        for index, (name, (current, pre, emitted, post)) in enumerate(
            zip(names, traces, strict=True)
        )
    ]
    return TwoLayerResult(hidden=results[0], output=results[1])


__all__ = ["simulate", "simulate_two_layer"]
