"""Inspectable two-layer surrogate gradients and non-mutating SGD proposals."""

from __future__ import annotations

from dataclasses import dataclass, field
from numbers import Real
from typing import Literal, cast

import numpy as np

from spikelab_snn.exceptions import ConfigurationError, ShapeError, SimulationError
from spikelab_snn.network import DenseLIFNetwork, TwoLayerNetwork
from spikelab_snn.simulation import simulate_two_layer
from spikelab_snn.types import (
    ArrayLike,
    LayerGradient,
    NDArrayFloat,
    RateLoss,
    SimulationResult,
    TwoLayerResult,
)
from spikelab_snn.validation import (
    as_float_array,
    as_spike_array,
    validate_shape,
    validate_timesteps,
)


@dataclass(frozen=True, slots=True)
class SGDProposal:
    """Matching forward/backward snapshots and candidate weights; never applied."""

    network: TwoLayerNetwork
    forward: TwoLayerResult
    objective: RateLoss
    learning_rate: float
    hidden: LayerGradient
    output: LayerGradient
    proposed_network: TwoLayerNetwork
    applied: Literal[False] = field(default=False, init=False)


def _targets(values: ArrayLike, outputs: int) -> NDArrayFloat:
    try:
        if np.asarray(values).dtype.kind not in "iuf":
            raise ConfigurationError("target_rates must contain real non-Boolean numeric data")
        candidate = np.asarray(values, dtype=object)
    except (TypeError, ValueError) as error:
        raise ConfigurationError("target_rates must be a real non-Boolean vector") from error
    validate_shape(candidate, (outputs,), name="target_rates")
    if any(
        isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
        for value in candidate.flat
    ):
        raise ConfigurationError("target_rates must contain real non-Boolean values")
    targets = as_float_array(values, name="target_rates", ndim=1)
    if np.any((targets < 0) | (targets > 1)):
        raise ConfigurationError("target_rates must lie in [0, 1]")
    return targets


def _learning_rate(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ConfigurationError("learning_rate must be a finite positive non-Boolean real")
    try:
        rate = float(value)
    except OverflowError as error:
        raise ConfigurationError("learning_rate must be finite") from error
    if not np.isfinite(rate) or rate <= 0:
        raise ConfigurationError("learning_rate must be finite and greater than zero")
    return rate


def rate_loss(output_spikes: ArrayLike, target_rates: ArrayLike) -> RateLoss:
    """Mean half-squared error between hard output rates and exact-shape targets."""
    spikes = as_spike_array(output_spikes, name="output_spikes")
    validate_timesteps(spikes.shape[0], name="output_spikes timesteps")
    outputs = spikes.shape[1]
    if outputs == 0:
        raise ShapeError("output_spikes must have a non-zero output dimension")
    targets = _targets(target_rates, outputs)
    rates = cast(NDArrayFloat, np.mean(spikes, axis=0, dtype=np.float64))
    loss = float(np.sum((rates - targets) ** 2) / (2 * outputs))
    return RateLoss(output_rate=rates, target_rates=targets, loss=loss)


def _gradient_arrays(trace: SimulationResult, layer: DenseLIFNetwork) -> dict[str, NDArrayFloat]:
    shape = trace.membrane_pre_reset.shape
    surrogate = 1 / (1 + np.abs(trace.membrane_pre_reset - layer.threshold)) ** 2
    return {
        "surrogate": surrogate,
        "reset_derivative": 1 - layer.threshold * surrogate,
        **{
            name: np.empty(shape, dtype=np.float64)
            for name in (
                "spike_adjoint",
                "temporal_adjoint",
                "local_contribution",
                "temporal_contribution",
                "membrane_adjoint",
            )
        },
        "weight_contributions": np.empty((shape[0], *layer.weights.shape), dtype=np.float64),
    }


def _backward_step(
    arrays: dict[str, NDArrayFloat],
    layer: DenseLIFNetwork,
    trace: SimulationResult,
    timestep: int,
    spike_adjoint: NDArrayFloat,
) -> None:
    future = arrays["temporal_adjoint"][timestep]
    if timestep == trace.output_spikes.shape[0] - 1:
        future.fill(0)
    else:
        future[:] = layer.beta * arrays["membrane_adjoint"][timestep + 1]
    arrays["spike_adjoint"][timestep] = spike_adjoint
    arrays["local_contribution"][timestep] = arrays["surrogate"][timestep] * spike_adjoint
    arrays["temporal_contribution"][timestep] = arrays["reset_derivative"][timestep] * future
    # Written recurrence preserves the approved output-before-hidden dependency.
    adjoint = future + arrays["surrogate"][timestep] * (spike_adjoint - layer.threshold * future)
    arrays["membrane_adjoint"][timestep] = adjoint
    arrays["weight_contributions"][timestep] = np.outer(adjoint, trace.input_spikes[timestep])
    for quantity, values in arrays.items():
        if not np.all(np.isfinite(values[timestep])):
            raise SimulationError(f"timestep {timestep}: non-finite {quantity}")


def _updated_network(
    network: TwoLayerNetwork,
    learning_rate: float,
    hidden_gradient: NDArrayFloat,
    output_gradient: NDArrayFloat,
) -> TwoLayerNetwork:
    layers = []
    for name, layer, gradient in (
        ("hidden", network.hidden, hidden_gradient),
        ("output", network.output, output_gradient),
    ):
        try:
            with np.errstate(over="raise", invalid="raise"):
                weights = layer.weights - learning_rate * gradient
        except FloatingPointError as error:
            raise SimulationError(f"{name}: non-finite SGD weights") from error
        if not np.all(np.isfinite(weights)):
            raise SimulationError(f"{name}: non-finite SGD weights")
        layers.append(
            DenseLIFNetwork(
                weights=weights,
                threshold=layer.threshold,
                beta=layer.beta,
                reset_mode=layer.reset_mode,
                initial_membrane=layer.initial_membrane,
            )
        )
    return TwoLayerNetwork(hidden=layers[0], output=layers[1])


def propose_sgd(
    input_spikes: ArrayLike,
    network: TwoLayerNetwork,
    *,
    target_rates: ArrayLike,
    learning_rate: float,
) -> SGDProposal:
    """Compute a matching forward, full BPTT, and both candidate matrices without applying."""
    rate = _learning_rate(learning_rate)
    targets = _targets(target_rates, network.output.weights.shape[0])
    snapshot = TwoLayerNetwork(network.hidden, network.output)
    forward = simulate_two_layer(input_spikes, snapshot)
    objective = rate_loss(forward.output.output_spikes, targets)
    gradients = []
    for name, trace, layer in (
        ("hidden", forward.hidden, snapshot.hidden),
        ("output", forward.output, snapshot.output),
    ):
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                gradients.append(_gradient_arrays(trace, layer))
        except FloatingPointError as error:
            raise SimulationError(f"{name}: non-finite surrogate or reset derivative") from error
    hidden, output = gradients
    timesteps, outputs = forward.output.output_spikes.shape
    direct = (objective.output_rate - targets) / (outputs * timesteps)
    for timestep in range(timesteps - 1, -1, -1):
        for name, arrays, layer, trace in (
            ("output", output, snapshot.output, forward.output),
            ("hidden", hidden, snapshot.hidden, forward.hidden),
        ):
            try:
                with np.errstate(over="raise", invalid="raise"):
                    incoming = (
                        direct
                        if name == "output"
                        else (snapshot.output.weights.T @ output["membrane_adjoint"][timestep])
                    )
                    _backward_step(arrays, layer, trace, timestep, incoming)
            except (FloatingPointError, SimulationError) as error:
                raise SimulationError(
                    f"{name} timestep {timestep}: non-finite backward adjoint or gradient"
                ) from error
    for name, arrays in (("hidden", hidden), ("output", output)):
        try:
            with np.errstate(over="raise", invalid="raise"):
                arrays["weight_gradient"] = np.sum(arrays["weight_contributions"], axis=0)
        except FloatingPointError as error:
            raise SimulationError(f"{name}: non-finite summed weight gradient") from error
        if not np.all(np.isfinite(arrays["weight_gradient"])):
            raise SimulationError(f"{name}: non-finite summed weight gradient")
    proposed = _updated_network(
        snapshot, rate, hidden["weight_gradient"], output["weight_gradient"]
    )
    return SGDProposal(
        network=snapshot,
        forward=forward,
        objective=objective,
        learning_rate=rate,
        hidden=LayerGradient(**hidden),
        output=LayerGradient(**output),
        proposed_network=proposed,
    )


def apply_sgd(proposal: SGDProposal) -> TwoLayerNetwork:
    """Explicitly apply both recorded gradients into new, separately owned parameters."""
    if not isinstance(proposal, SGDProposal):
        raise ConfigurationError("proposal must be a package-produced SGDProposal")
    return _updated_network(
        proposal.network,
        proposal.learning_rate,
        proposal.hidden.weight_gradient,
        proposal.output.weight_gradient,
    )


__all__ = ["SGDProposal", "apply_sgd", "propose_sgd", "rate_loss"]
