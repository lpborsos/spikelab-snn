"""Vectorized Bernoulli rate encoding."""

from __future__ import annotations

from numbers import Integral, Real

import numpy as np

from spikelab_snn.exceptions import ConfigurationError, EncodingError
from spikelab_snn.types import ArrayLike, SpikeArray
from spikelab_snn.validation import as_float_array, validate_timesteps


class RateEncoder:
    """Encode static values as independent Bernoulli spike trains.

    Exactly one of ``seed`` or ``rng`` is required. A seed creates a local
    :class:`numpy.random.Generator`; an injected generator lets callers manage
    a longer random stream explicitly.
    """

    __slots__ = ("_clip", "_max_expected_value", "_rng")

    def __init__(
        self,
        *,
        seed: int | None = None,
        rng: np.random.Generator | None = None,
        max_expected_value: float | None = None,
        clip: bool = False,
    ) -> None:
        """Configure probability normalization, validation, and randomness."""
        if (seed is None) == (rng is None):
            raise ConfigurationError("exactly one of seed or rng must be provided")
        if rng is not None and not isinstance(rng, np.random.Generator):
            raise ConfigurationError("rng must be a numpy.random.Generator")
        if seed is not None:
            if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
                raise ConfigurationError(f"seed must be a non-negative integer; got {seed!r}")
            rng = np.random.default_rng(int(seed))

        if not isinstance(clip, bool):
            raise ConfigurationError(f"clip must be a boolean; got {type(clip).__name__}")
        if max_expected_value is not None:
            if (
                isinstance(max_expected_value, bool)
                or not isinstance(max_expected_value, Real)
                or not np.isfinite(max_expected_value)
                or max_expected_value <= 0
            ):
                raise ConfigurationError(
                    "max_expected_value must be finite and greater than zero; "
                    f"got {max_expected_value!r}"
                )
            max_expected_value = float(max_expected_value)

        assert rng is not None
        self._rng = rng
        self._max_expected_value = max_expected_value
        self._clip = clip

    @property
    def max_expected_value(self) -> float | None:
        """Return the configured normalization maximum, if any."""
        return self._max_expected_value

    @property
    def clip(self) -> bool:
        """Return whether explicit probability clipping is enabled."""
        return self._clip

    def encode(self, values: ArrayLike, timesteps: int) -> SpikeArray:
        """Return a time-major boolean spike array with shape ``(T, N_in)``."""
        timestep_count = validate_timesteps(timesteps)
        try:
            probabilities = as_float_array(values, name="values", ndim=1)
        except ConfigurationError as error:
            raise EncodingError(str(error)) from error

        if self._max_expected_value is not None:
            probabilities /= self._max_expected_value

        if self._clip:
            np.clip(probabilities, 0.0, 1.0, out=probabilities)
        else:
            invalid = (probabilities < 0.0) | (probabilities > 1.0)
            if np.any(invalid):
                index = int(np.flatnonzero(invalid)[0])
                raise EncodingError(
                    "rate probabilities must be between 0 and 1; "
                    f"got {probabilities[index]} at index {index}"
                )

        return self._rng.random((timestep_count, probabilities.size)) < probabilities


__all__ = ["RateEncoder"]
