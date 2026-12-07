"""Immutable dense LIF network configuration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np

from spikelab_snn.exceptions import ConfigurationError, ShapeError
from spikelab_snn.types import ArrayLike, NDArrayFloat, ResetMode
from spikelab_snn.validation import (
    as_float_array,
    as_spike_array,
    normalize_float_vector,
    validate_shape,
    validate_timesteps,
)


@dataclass(frozen=True, slots=True)
class DenseLIFNetwork:
    """Validated, immutable parameters for an unbatched dense LIF network.

    Scalar threshold, beta, and initial membrane values are broadcast across output
    neurons. All stored arrays are owned, C-contiguous, and read-only.
    """

    weights: NDArrayFloat
    threshold: NDArrayFloat
    beta: NDArrayFloat
    reset_mode: ResetMode
    initial_membrane: NDArrayFloat

    def __post_init__(self) -> None:
        """Normalize values and enforce the core network invariants."""
        weights = as_float_array(self.weights, name="weights", ndim=2)
        output_neurons, input_features = weights.shape
        if output_neurons == 0 or input_features == 0:
            raise ShapeError(
                f"weights must have non-zero output and input dimensions; got shape {weights.shape}"
            )

        threshold = normalize_float_vector(
            self.threshold,
            length=output_neurons,
            name="threshold",
            minimum=0.0,
            strict_minimum=True,
        )
        beta = normalize_float_vector(
            self.beta,
            length=output_neurons,
            name="beta",
            minimum=0.0,
            maximum=1.0,
        )
        initial_membrane = normalize_float_vector(
            self.initial_membrane,
            length=output_neurons,
            name="initial_membrane",
        )

        try:
            reset_mode = ResetMode(self.reset_mode)
        except ValueError as error:
            supported = ", ".join(mode.value for mode in ResetMode)
            raise ConfigurationError(
                f"reset_mode must be one of {supported}; got {self.reset_mode!r}"
            ) from error

        for array in (weights, threshold, beta, initial_membrane):
            array.flags.writeable = False

        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "threshold", threshold)
        object.__setattr__(self, "beta", beta)
        object.__setattr__(self, "reset_mode", reset_mode)
        object.__setattr__(self, "initial_membrane", initial_membrane)

    def project(self, input_spikes: ArrayLike) -> NDArrayFloat:
        """Return ``W @ X[t]`` for every row of a time-major spike train.

        ``input_spikes`` must be a non-empty two-dimensional boolean array whose
        feature dimension matches the input dimension of ``weights``.
        """
        spikes = as_spike_array(input_spikes, name="input_spikes")
        validate_timesteps(spikes.shape[0], name="input_spikes timesteps")
        validate_shape(spikes, (None, self.weights.shape[1]), name="input_spikes")
        return cast(NDArrayFloat, np.matmul(spikes, self.weights.T))


@dataclass(frozen=True, slots=True)
class TwoLayerNetwork:
    """Owned dense hidden/output layers with same-timestep soft-reset propagation."""

    hidden: DenseLIFNetwork
    output: DenseLIFNetwork

    def __post_init__(self) -> None:
        for name, layer in (("hidden", self.hidden), ("output", self.output)):
            if not isinstance(layer, DenseLIFNetwork):
                raise ConfigurationError(f"{name} must be a DenseLIFNetwork")
            if layer.reset_mode is not ResetMode.SOFT:
                raise ConfigurationError(f"{name} reset_mode must be soft")
        if self.hidden.weights.shape[0] != self.output.weights.shape[1]:
            raise ShapeError("output input width must match hidden output width")
        for name, layer in (("hidden", self.hidden), ("output", self.output)):
            object.__setattr__(
                self,
                name,
                DenseLIFNetwork(
                    weights=layer.weights,
                    threshold=layer.threshold,
                    beta=layer.beta,
                    reset_mode=layer.reset_mode,
                    initial_membrane=layer.initial_membrane,
                ),
            )


__all__ = ["DenseLIFNetwork", "TwoLayerNetwork"]
