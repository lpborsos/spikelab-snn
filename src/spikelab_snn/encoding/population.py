"""Gaussian feature populations with explicitly supported temporal outputs."""

from __future__ import annotations

import numpy as np

from spikelab_snn.encoding._common import positive_float
from spikelab_snn.encoding.latency import LinearLatencyEncoder
from spikelab_snn.encoding.poisson import PoissonEncoder
from spikelab_snn.encoding.rate import RateEncoder
from spikelab_snn.exceptions import ConfigurationError, EncodingError
from spikelab_snn.types import ArrayLike, Encoder, NDArrayFloat, SpikeArray
from spikelab_snn.validation import as_float_array, validate_shape


class PopulationEncoder:
    """Represent each feature in supplied center order before temporal encoding."""

    __slots__ = ("_centers", "_output", "_sigma", "_sigmas")

    def __init__(
        self,
        *,
        centers: ArrayLike,
        output: Encoder,
        sigma: float | None = None,
        sigmas: ArrayLike | None = None,
    ) -> None:
        """Own centers and either a shared width or a complete neuron-width matrix."""
        if not isinstance(output, (LinearLatencyEncoder, RateEncoder, PoissonEncoder)):
            raise ConfigurationError(
                "population output must be LinearLatencyEncoder, RateEncoder, or PoissonEncoder"
            )
        if isinstance(output, LinearLatencyEncoder):
            if output.min_expected_value != 0.0 or output.max_expected_value != 1.0:
                raise ConfigurationError("population linear output must use response range [0, 1]")
        elif output.max_expected_value is not None:
            raise ConfigurationError("population output must not renormalize responses")
        if isinstance(output, RateEncoder) and output.clip:
            raise ConfigurationError("population rate output has no clipping policy")
        if sigma is not None and sigmas is not None:
            raise ConfigurationError("sigma and sigmas are mutually exclusive")

        self._centers = as_float_array(centers, name="centers", ndim=1)
        if not self._centers.size:
            raise ConfigurationError("centers must contain at least one center")
        self._centers.flags.writeable = False
        self._sigmas: NDArrayFloat | None = None
        self._sigma: float | None = None
        if sigmas is None:
            self._sigma = positive_float(1.0 if sigma is None else sigma, name="sigma")
        else:
            widths = as_float_array(sigmas, name="sigmas", ndim=2)
            validate_shape(widths, (None, self._centers.size), name="sigmas")
            if widths.shape[0] == 0 or np.any(widths <= 0):
                raise ConfigurationError("sigmas must contain finite positive widths")
            widths.flags.writeable = False
            self._sigmas = widths
        self._output = output

    @property
    def centers(self) -> NDArrayFloat:
        """Return owned, read-only centers in their supplied order."""
        return self._centers

    @property
    def sigma(self) -> float | None:
        """Return the shared width, or None when per-neuron widths were supplied."""
        return self._sigma

    @property
    def sigmas(self) -> NDArrayFloat | None:
        """Return the owned, read-only per-neuron matrix, if supplied."""
        return self._sigmas

    @property
    def output(self) -> Encoder:
        """Return the configured temporal encoder, including its advancing RNG."""
        return self._output

    def responses(self, values: ArrayLike) -> NDArrayFloat:
        """Return Gaussian strengths shaped ``(features, centers)`` without normalization."""
        try:
            features = as_float_array(values, name="values", ndim=1)
        except ConfigurationError as error:
            raise EncodingError(str(error)) from error
        if not features.size:
            raise EncodingError("values must contain at least one feature")
        if self._sigmas is not None:
            validate_shape(self._sigmas, (features.size, self._centers.size), name="sigmas")
            widths: float | NDArrayFloat = self._sigmas
        else:
            assert self._sigma is not None
            widths = self._sigma

        with np.errstate(over="ignore", under="ignore"):
            distances = features[:, None] - self._centers[None, :]
            overflowed = np.isinf(distances)
            distances /= widths
            if np.any(overflowed):
                # Opposite large values can overflow before division by a large width.
                scaled_difference = features[:, None] / widths - self._centers[None, :] / widths
                np.copyto(distances, scaled_difference, where=overflowed)
            np.square(distances, out=distances)
            distances *= -0.5
            np.exp(distances, out=distances)
        return distances

    def encode(self, values: ArrayLike, timesteps: int) -> SpikeArray:
        """Flatten strengths feature-major and delegate to the selected output encoder."""
        return self._output.encode(self.responses(values).reshape(-1), timesteps)


__all__ = ["PopulationEncoder"]
