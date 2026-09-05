"""Adjacent-sample delta encoding into feature-major ON/OFF channels."""

from __future__ import annotations

import numpy as np

from spikelab_snn.encoding._common import positive_float
from spikelab_snn.exceptions import ConfigurationError, EncodingError
from spikelab_snn.types import ArrayLike, SpikeArray
from spikelab_snn.validation import (
    as_float_array,
    validate_finite,
    validate_shape,
    validate_timesteps,
)


class DeltaEncoder:
    """Emit one row per adjacent transition, without accumulating small changes."""

    __slots__ = ("_delta_threshold",)

    def __init__(self, *, delta_threshold: float) -> None:
        """Configure a finite positive threshold in the sampled input's units."""
        self._delta_threshold = positive_float(delta_threshold, name="delta_threshold")

    def encode(self, values: ArrayLike, timesteps: int) -> SpikeArray:
        """Encode ``(T + 1, F)`` samples as Boolean ``(T, 2 * F)`` transitions."""
        timestep_count = validate_timesteps(timesteps)
        try:
            samples = as_float_array(values, name="samples", ndim=2)
        except ConfigurationError as error:
            raise EncodingError(str(error)) from error
        validate_shape(samples, (timestep_count + 1, None), name="samples")
        if samples.shape[1] == 0:
            raise EncodingError("samples must contain at least one feature")
        with np.errstate(over="ignore", invalid="ignore"):
            changes = np.diff(samples, axis=0)
        try:
            validate_finite(changes, name="adjacent differences")
        except ConfigurationError as error:
            raise EncodingError(str(error)) from error
        spikes = np.empty((timestep_count, 2 * samples.shape[1]), dtype=np.bool_)
        np.greater_equal(changes, self._delta_threshold, out=spikes[:, 0::2])
        np.less_equal(changes, -self._delta_threshold, out=spikes[:, 1::2])
        return spikes


__all__ = ["DeltaEncoder"]
