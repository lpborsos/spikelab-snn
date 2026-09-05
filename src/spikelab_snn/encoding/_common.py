"""Validation shared by physical-time and expanded encoders."""

from __future__ import annotations

from math import ceil, floor, inf
from numbers import Integral, Real

import numpy as np

from spikelab_snn.exceptions import ConfigurationError, EncodingError
from spikelab_snn.types import ArrayLike, NDArrayFloat, SpikeArray
from spikelab_snn.validation import as_float_array, validate_timesteps


def positive_float(value: object, *, name: str) -> float:
    """Validate a finite positive scalar without accepting booleans."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ConfigurationError(f"{name} must be a finite positive real number")
    try:
        result = float(value)
    except OverflowError as error:
        raise ConfigurationError(f"{name} must be finite") from error
    if not np.isfinite(result) or result <= 0:
        raise ConfigurationError(f"{name} must be finite and greater than zero")
    return result


def physical_window(timesteps: int, timestep_ms: float | None) -> tuple[int, float, float]:
    """Return step count, explicit resolution, and the half-open window end."""
    count = validate_timesteps(timesteps)
    if timestep_ms is None:
        raise ConfigurationError("timestep_ms is required for physical-time encoding")
    step = positive_float(timestep_ms, name="timestep_ms")
    try:
        duration = count * step
    except OverflowError as error:
        raise ConfigurationError("timesteps * timestep_ms must be finite") from error
    if not np.isfinite(duration):
        raise ConfigurationError("timesteps * timestep_ms must be finite")
    return count, step, duration


def normalized_values(values: ArrayLike, max_expected_value: float | None) -> NDArrayFloat:
    """Copy a static vector and validate its normalized magnitude domain."""
    try:
        normalized = as_float_array(values, name="values", ndim=1)
    except ConfigurationError as error:
        raise EncodingError(str(error)) from error
    if normalized.size == 0:
        raise EncodingError("values must contain at least one feature")
    if max_expected_value is not None:
        maximum = positive_float(max_expected_value, name="max_expected_value")
        with np.errstate(over="ignore"):
            normalized /= maximum
    if np.any((normalized < 0) | (normalized > 1)):
        raise EncodingError("normalized values must be between 0 and 1")
    return normalized


def local_rng(seed: int | None, rng: np.random.Generator | None) -> np.random.Generator:
    """Construct or retain exactly one explicitly configured local generator."""
    if (seed is None) == (rng is None):
        raise ConfigurationError("exactly one of seed or rng must be provided")
    if rng is not None:
        if not isinstance(rng, np.random.Generator):
            raise ConfigurationError("rng must be a numpy.random.Generator")
        return rng
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ConfigurationError("seed must be a non-negative integer")
    return np.random.default_rng(int(seed))


def fill_periodic_channel(
    spikes: SpikeArray,
    *,
    step_ms: float,
    duration_ms: float,
    offset_ms: float,
    interval_ms: float,
    event_count: int | None = None,
) -> None:
    """Bin a bounded arithmetic event schedule into one owned output column."""
    if offset_ms >= duration_ms:
        return
    if interval_ms < step_ms:
        # Sub-bin intervals cover contiguous bins; enumerating collisions adds no information.
        last_ms = inf
        if event_count is not None:
            numerator, denominator = interval_ms.as_integer_ratio()
            try:
                last_ms = offset_ms + (event_count - 1) * numerator / denominator
            except OverflowError:
                last_ms = inf
        stop = spikes.size if last_ms >= duration_ms else floor(last_ms / step_ms) + 1
        start = min(floor(offset_ms / step_ms), spikes.size - 1)
        spikes[start:stop] = True
        return
    visible_count = ceil((duration_ms - offset_ms) / interval_ms)
    if event_count is not None:
        visible_count = min(visible_count, event_count)
    times = offset_ms + np.arange(visible_count, dtype=np.float64) * interval_ms
    times = times[times < duration_ms]
    indices = np.floor(times / step_ms).astype(np.intp)
    # Only in-window times remain; division can still round the final index up to T.
    np.minimum(indices, spikes.size - 1, out=indices)
    spikes[indices] = True
