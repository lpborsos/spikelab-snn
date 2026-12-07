"""Shared public types for SpikeLab SNN."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from enum import StrEnum
from math import isfinite
from numbers import Integral, Real
from types import MappingProxyType
from typing import Protocol, TypeAlias, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from spikelab_snn.exceptions import ConfigurationError

NDArrayFloat: TypeAlias = NDArray[np.float64]
"""A NumPy array containing the library's default floating-point dtype."""

SpikeArray: TypeAlias = NDArray[np.bool_]
"""A time-major NumPy spike array where ``True`` denotes a spike."""

ShapeDimension: TypeAlias = int | None
"""One expected array dimension; ``None`` accepts any length."""


@dataclass(frozen=True, slots=True)
class SpikeEvent:
    """One signed event at a relative millisecond timestamp and source channel."""

    time_ms: float
    channel: int
    polarity: int

    def __post_init__(self) -> None:
        if isinstance(self.time_ms, bool) or not isinstance(self.time_ms, Real):
            raise ConfigurationError("event time_ms must be a finite non-negative real number")
        try:
            time_ms = float(self.time_ms)
        except OverflowError as error:
            raise ConfigurationError("event time_ms must be finite") from error
        if not isfinite(time_ms) or time_ms < 0:
            raise ConfigurationError("event time_ms must be finite and non-negative")
        if (
            isinstance(self.channel, bool)
            or not isinstance(self.channel, Integral)
            or self.channel < 0
        ):
            raise ConfigurationError("event channel must be a non-negative integer")
        if (
            isinstance(self.polarity, bool)
            or not isinstance(self.polarity, Integral)
            or self.polarity not in (-1, 1)
        ):
            raise ConfigurationError("event polarity must be 1 (ON) or -1 (OFF)")
        object.__setattr__(self, "time_ms", time_ms)
        object.__setattr__(self, "channel", int(self.channel))
        object.__setattr__(self, "polarity", int(self.polarity))


@dataclass(frozen=True, slots=True)
class SimulationResult:
    """Owned, read-only traces and metadata from one complete simulation."""

    input_spikes: SpikeArray
    synaptic_current: NDArrayFloat
    membrane_pre_reset: NDArrayFloat
    output_spikes: SpikeArray
    membrane_post_reset: NDArrayFloat
    metadata: Mapping[str, object]

    def __post_init__(self) -> None:
        """Defensively copy every trace and expose immutable top-level state."""
        input_spikes = _readonly_copy(self.input_spikes, dtype=np.bool_)
        synaptic_current = _readonly_copy(self.synaptic_current, dtype=np.float64)
        membrane_pre_reset = _readonly_copy(self.membrane_pre_reset, dtype=np.float64)
        output_spikes = _readonly_copy(self.output_spikes, dtype=np.bool_)
        membrane_post_reset = _readonly_copy(self.membrane_post_reset, dtype=np.float64)

        object.__setattr__(self, "input_spikes", input_spikes)
        object.__setattr__(self, "synaptic_current", synaptic_current)
        object.__setattr__(self, "membrane_pre_reset", membrane_pre_reset)
        object.__setattr__(self, "output_spikes", output_spikes)
        object.__setattr__(self, "membrane_post_reset", membrane_post_reset)
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))


@dataclass(frozen=True, slots=True)
class TwoLayerResult:
    """Named immutable traces from the shared two-layer forward calculation."""

    hidden: SimulationResult
    output: SimulationResult


@dataclass(frozen=True, slots=True)
class RateLoss:
    """Hard output rates, owned targets, and mean half-squared rate error."""

    output_rate: NDArrayFloat
    target_rates: NDArrayFloat
    loss: float

    def __post_init__(self) -> None:
        for name in ("output_rate", "target_rates"):
            object.__setattr__(self, name, _readonly_copy(getattr(self, name), dtype=np.float64))


@dataclass(frozen=True, slots=True)
class LayerGradient:
    """Per-timestep surrogate/BPTT diagnostics and the shared-weight gradient."""

    surrogate: NDArrayFloat
    reset_derivative: NDArrayFloat
    spike_adjoint: NDArrayFloat
    temporal_adjoint: NDArrayFloat
    local_contribution: NDArrayFloat
    temporal_contribution: NDArrayFloat
    membrane_adjoint: NDArrayFloat
    weight_contributions: NDArrayFloat
    weight_gradient: NDArrayFloat

    def __post_init__(self) -> None:
        for field in fields(self):
            object.__setattr__(
                self, field.name, _readonly_copy(getattr(self, field.name), dtype=np.float64)
            )


def _readonly_copy(
    values: np.ndarray[tuple[int, ...], np.dtype[np.generic]],
    *,
    dtype: type[np.bool_] | type[np.float64],
) -> np.ndarray[tuple[int, ...], np.dtype[np.bool_]] | NDArrayFloat:
    """Return an owned, C-contiguous, read-only trace."""
    result = np.array(values, dtype=dtype, order="C", copy=True)
    result.flags.writeable = False
    return cast(
        np.ndarray[tuple[int, ...], np.dtype[np.bool_]] | NDArrayFloat,
        result,
    )


class ResetMode(StrEnum):
    """Supported LIF membrane reset policies."""

    HARD = "hard"
    SOFT = "soft"


class Encoder(Protocol):
    """Structural interface implemented by spike encoders."""

    def encode(self, values: ArrayLike, timesteps: int) -> SpikeArray:
        """Encode a compatible array payload into time-major Boolean spikes."""
        ...


__all__ = [
    "ArrayLike",
    "Encoder",
    "LayerGradient",
    "NDArrayFloat",
    "RateLoss",
    "ResetMode",
    "ShapeDimension",
    "SimulationResult",
    "SpikeArray",
    "SpikeEvent",
    "TwoLayerResult",
]
