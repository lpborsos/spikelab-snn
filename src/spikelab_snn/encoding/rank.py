"""Competition-rank spike timing without magnitude normalization."""

from __future__ import annotations

import numpy as np

from spikelab_snn.exceptions import ConfigurationError, EncodingError
from spikelab_snn.types import ArrayLike, SpikeArray
from spikelab_snn.validation import as_float_array, validate_timesteps


class RankOrderEncoder:
    """Fire tied activations together at the count of strictly greater values."""

    def encode(self, values: ArrayLike, timesteps: int) -> SpikeArray:
        """Return one spike per feature, preserving competition-rank gaps."""
        count = validate_timesteps(timesteps)
        try:
            activations = as_float_array(values, name="values", ndim=1)
        except ConfigurationError as error:
            raise EncodingError(str(error)) from error
        if not activations.size:
            raise EncodingError("values must contain at least one feature")
        ordered = np.sort(activations)
        indices = activations.size - np.searchsorted(ordered, activations, side="right")
        if np.any(indices >= count):
            raise EncodingError("rank schedule exceeds timesteps; increase the simulation window")
        spikes = np.zeros((count, activations.size), dtype=np.bool_)
        spikes[indices, np.arange(activations.size)] = True
        return spikes


__all__ = ["RankOrderEncoder"]
