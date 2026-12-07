"""Boundary validation and normalization shared by numerical components."""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Integral, Real

import numpy as np

from spikelab_snn.exceptions import ConfigurationError, ShapeError
from spikelab_snn.types import ArrayLike, NDArrayFloat, ShapeDimension, SpikeArray


def validate_timesteps(timesteps: int, *, name: str = "timesteps") -> int:
    """Return a positive Python timestep count or raise ``ConfigurationError``."""
    if isinstance(timesteps, bool) or not isinstance(timesteps, Integral):
        raise ConfigurationError(
            f"{name} must be a positive integer; got {type(timesteps).__name__}"
        )
    normalized = int(timesteps)
    if normalized <= 0:
        raise ConfigurationError(f"{name} must be greater than zero; got {normalized}")
    return normalized


def validate_expected_range(
    min_expected_value: float,
    max_expected_value: float,
) -> tuple[float, float]:
    """Return finite ordered bounds with a representable float64 width."""
    bounds: list[float] = []
    for name, value in (
        ("min_expected_value", min_expected_value),
        ("max_expected_value", max_expected_value),
    ):
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ConfigurationError(f"{name} must be a finite real number; got {value!r}")
        try:
            bound = float(value)
        except OverflowError as error:
            raise ConfigurationError(f"{name} must be a finite real number") from error
        if not np.isfinite(bound):
            raise ConfigurationError(f"{name} must be a finite real number; got {value!r}")
        bounds.append(bound)
    lower, upper = bounds
    if lower >= upper:
        raise ConfigurationError("min_expected_value must be less than max_expected_value")
    if not np.isfinite(upper - lower):
        raise ConfigurationError("max_expected_value - min_expected_value must be finite")
    return lower, upper


def validate_shape(
    array: np.ndarray[tuple[int, ...], np.dtype[np.generic]],
    expected: Sequence[ShapeDimension],
    *,
    name: str,
) -> None:
    """Require an exact rank and all specified dimension lengths."""
    expected_shape = tuple(expected)
    rank_matches = array.ndim == len(expected_shape)
    dimensions_match = rank_matches and all(
        required is None or actual == required
        for actual, required in zip(array.shape, expected_shape, strict=True)
    )
    if dimensions_match:
        return

    dimensions = ", ".join("*" if size is None else str(size) for size in expected_shape)
    rendered = f"({dimensions}{',' if len(expected_shape) == 1 else ''})"
    raise ShapeError(
        f"{name} has shape {array.shape} ({array.ndim} dimensions); expected {rendered} "
        f"({len(expected_shape)} dimensions)"
    )


def validate_finite(array: NDArrayFloat, *, name: str) -> None:
    """Reject NaN and positive or negative infinity."""
    invalid = np.argwhere(~np.isfinite(array))
    if len(invalid) == 0:
        return
    first_index = tuple(int(index) for index in invalid[0])
    raise ConfigurationError(
        f"{name} must contain only finite values; invalid value at {first_index}"
    )


def as_float_array(
    values: ArrayLike,
    *,
    name: str,
    ndim: int | None = None,
) -> NDArrayFloat:
    """Create an owned, C-contiguous float64 array and validate its boundary contract."""
    try:
        array = np.array(values, dtype=np.float64, order="C", copy=True)
    except (TypeError, ValueError, OverflowError) as error:
        raise ConfigurationError(f"{name} must contain numeric values") from error

    if ndim is not None:
        validate_shape(array, (None,) * ndim, name=name)
    validate_finite(array, name=name)
    return array


def as_spike_array(
    values: ArrayLike,
    *,
    name: str = "spikes",
    ndim: int = 2,
) -> SpikeArray:
    """Create an owned boolean spike array without silently coercing its dtype."""
    try:
        candidate = np.asarray(values)
    except (TypeError, ValueError) as error:
        raise ConfigurationError(f"{name} must be a rectangular boolean array") from error

    validate_shape(candidate, (None,) * ndim, name=name)
    if candidate.dtype != np.dtype(np.bool_):
        raise ConfigurationError(f"{name} must have dtype bool; got {candidate.dtype}")
    return np.array(candidate, dtype=np.bool_, order="C", copy=True)


def normalize_float_vector(
    values: ArrayLike,
    *,
    length: int,
    name: str,
    minimum: float | None = None,
    maximum: float | None = None,
    strict_minimum: bool = False,
) -> NDArrayFloat:
    """Normalize a finite scalar or one-dimensional input to an owned vector."""
    if length <= 0:
        raise ConfigurationError(f"{name} target length must be greater than zero; got {length}")

    array = as_float_array(values, name=name)
    if array.ndim == 0:
        vector = np.full(length, array.item(), dtype=np.float64)
    elif array.ndim == 1:
        validate_shape(array, (length,), name=name)
        vector = array
    else:
        raise ShapeError(
            f"{name} has shape {array.shape} ({array.ndim} dimensions); expected a scalar or "
            f"({length},) (1 dimension)"
        )

    if minimum is not None:
        invalid = vector <= minimum if strict_minimum else vector < minimum
        if np.any(invalid):
            relation = "greater than" if strict_minimum else "greater than or equal to"
            raise ConfigurationError(
                f"{name} must be {relation} {minimum}; got {vector[invalid][0]}"
            )
    if maximum is not None and np.any(vector > maximum):
        raise ConfigurationError(
            f"{name} must be less than or equal to {maximum}; got {vector[vector > maximum][0]}"
        )
    return vector


__all__ = [
    "as_float_array",
    "as_spike_array",
    "normalize_float_vector",
    "validate_expected_range",
    "validate_finite",
    "validate_shape",
    "validate_timesteps",
]
