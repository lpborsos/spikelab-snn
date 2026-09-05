"""Deterministic single-spike latency encoders."""

from __future__ import annotations

from enum import StrEnum
from numbers import Real
from typing import TypeVar

import numpy as np

from spikelab_snn.exceptions import ConfigurationError, EncodingError
from spikelab_snn.types import ArrayLike, SpikeArray
from spikelab_snn.validation import (
    as_float_array,
    validate_expected_range,
    validate_timesteps,
)

PolicyT = TypeVar("PolicyT", bound=StrEnum)


class ZeroPolicy(StrEnum):
    """Behavior for normalized zero (the raw minimum) in linear latency encoding."""

    NONE = "none"
    LAST = "last"


class NonPositivePolicy(StrEnum):
    """Behavior for non-positive inputs in reciprocal latency encoding."""

    NO_SPIKE = "no_spike"
    ERROR = "error"


class OutOfRangePolicy(StrEnum):
    """Behavior when a reciprocal spike would occur after the timeline."""

    ERROR = "error"
    CLIP = "clip"
    NO_SPIKE = "no_spike"


def _policy_value(
    value: PolicyT | str,
    enum_type: type[PolicyT],
    *,
    name: str,
) -> PolicyT:
    try:
        return enum_type(value)
    except (TypeError, ValueError) as error:
        supported = ", ".join(policy.value for policy in enum_type)
        raise ConfigurationError(f"{name} must be one of {supported}; got {value!r}") from error


def _values_vector(values: ArrayLike) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
    try:
        return as_float_array(values, name="values", ndim=1)
    except ConfigurationError as error:
        raise EncodingError(str(error)) from error


class LinearLatencyEncoder:
    """Normalize a declared raw range and encode deterministic linear spike timing."""

    _min_expected_value: float
    _max_expected_value: float
    _zero_policy: ZeroPolicy

    __slots__ = ("_max_expected_value", "_min_expected_value", "_zero_policy")

    def __init__(
        self,
        *,
        min_expected_value: float = 0.0,
        max_expected_value: float = 1.0,
        zero_policy: ZeroPolicy | str = ZeroPolicy.NONE,
    ) -> None:
        """Configure the raw range and whether its minimum emits a final spike."""
        self._min_expected_value, self._max_expected_value = validate_expected_range(
            min_expected_value, max_expected_value
        )
        self._zero_policy = _policy_value(zero_policy, ZeroPolicy, name="zero_policy")

    @property
    def min_expected_value(self) -> float:
        """Return the inclusive raw minimum mapped to normalized zero."""
        return self._min_expected_value

    @property
    def max_expected_value(self) -> float:
        """Return the inclusive raw maximum mapped to normalized one."""
        return self._max_expected_value

    @property
    def zero_policy(self) -> ZeroPolicy:
        """Return the configured behavior for the raw minimum."""
        return self._zero_policy

    def encode(self, values: ArrayLike, timesteps: int) -> SpikeArray:
        """Return a time-major boolean array containing at most one spike per channel."""
        timestep_count = validate_timesteps(timesteps)
        normalized = _values_vector(values)

        invalid = (normalized < self._min_expected_value) | (normalized > self._max_expected_value)
        if np.any(invalid):
            index = int(np.flatnonzero(invalid)[0])
            raise EncodingError(
                f"linear latency values must be between {self._min_expected_value:g} "
                f"and {self._max_expected_value:g}; "
                f"got {normalized[index]} at index {index}"
            )

        positive = normalized > self._min_expected_value
        normalized -= self._min_expected_value
        normalized /= self._max_expected_value - self._min_expected_value

        spikes = np.zeros((timestep_count, normalized.size), dtype=np.bool_)
        positive_channels = np.flatnonzero(positive)
        if positive_channels.size:
            spike_indices = np.floor(
                ((1.0 - normalized[positive]) * (timestep_count - 1)) + 0.5
            ).astype(np.intp)
            spikes[spike_indices, positive_channels] = True

        if self._zero_policy is ZeroPolicy.LAST:
            spikes[-1, ~positive] = True
        return spikes


class ReciprocalLatencyEncoder:
    """Encode values with the explicit ``ceil(scale / value) - 1`` formula."""

    _non_positive_policy: NonPositivePolicy
    _out_of_range_policy: OutOfRangePolicy
    _scale: float

    __slots__ = ("_non_positive_policy", "_out_of_range_policy", "_scale")

    def __init__(
        self,
        *,
        scale: float,
        non_positive_policy: NonPositivePolicy | str = NonPositivePolicy.NO_SPIKE,
        out_of_range_policy: OutOfRangePolicy | str = OutOfRangePolicy.ERROR,
    ) -> None:
        """Configure reciprocal timing and exceptional-input policies."""
        if (
            isinstance(scale, bool)
            or not isinstance(scale, Real)
            or not np.isfinite(scale)
            or scale <= 0.0
        ):
            raise ConfigurationError(f"scale must be finite and greater than zero; got {scale!r}")
        self._scale = float(scale)
        self._non_positive_policy = _policy_value(
            non_positive_policy,
            NonPositivePolicy,
            name="non_positive_policy",
        )
        self._out_of_range_policy = _policy_value(
            out_of_range_policy,
            OutOfRangePolicy,
            name="out_of_range_policy",
        )

    @property
    def scale(self) -> float:
        """Return the reciprocal timing scale."""
        return self._scale

    @property
    def non_positive_policy(self) -> NonPositivePolicy:
        """Return the configured non-positive-input behavior."""
        return self._non_positive_policy

    @property
    def out_of_range_policy(self) -> OutOfRangePolicy:
        """Return the configured late-spike behavior."""
        return self._out_of_range_policy

    def encode(self, values: ArrayLike, timesteps: int) -> SpikeArray:
        """Return a time-major boolean array containing at most one spike per channel."""
        timestep_count = validate_timesteps(timesteps)
        encoded_values = _values_vector(values)

        non_positive = encoded_values <= 0.0
        if self._non_positive_policy is NonPositivePolicy.ERROR and np.any(non_positive):
            index = int(np.flatnonzero(non_positive)[0])
            raise EncodingError(
                "reciprocal latency values must be greater than zero; "
                f"got {encoded_values[index]} at index {index}"
            )

        spikes = np.zeros((timestep_count, encoded_values.size), dtype=np.bool_)
        positive_channels = np.flatnonzero(encoded_values > 0.0)
        if not positive_channels.size:
            return spikes

        with np.errstate(over="ignore"):
            one_based_times = self._scale / encoded_values[positive_channels]
        out_of_range = one_based_times > timestep_count
        if self._out_of_range_policy is OutOfRangePolicy.ERROR and np.any(out_of_range):
            local_index = int(np.flatnonzero(out_of_range)[0])
            channel = int(positive_channels[local_index])
            raise EncodingError(
                "reciprocal latency spike index exceeds the available timesteps; "
                f"value at index {channel} requires one-based time "
                f"{one_based_times[local_index]!r}, but timesteps is {timestep_count}"
            )

        in_range_channels = positive_channels[~out_of_range]
        if in_range_channels.size:
            spike_indices = np.ceil(one_based_times[~out_of_range]).astype(np.intp) - 1
            spikes[spike_indices, in_range_channels] = True

        if self._out_of_range_policy is OutOfRangePolicy.CLIP:
            spikes[-1, positive_channels[out_of_range]] = True
        return spikes


__all__ = [
    "LinearLatencyEncoder",
    "NonPositivePolicy",
    "OutOfRangePolicy",
    "ReciprocalLatencyEncoder",
    "ZeroPolicy",
]
