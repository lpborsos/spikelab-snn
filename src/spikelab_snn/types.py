"""Shared public types for SpikeLab SNN."""

from __future__ import annotations

from enum import StrEnum
from typing import Protocol, TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

NDArrayFloat: TypeAlias = NDArray[np.float64]
"""A NumPy array containing the library's default floating-point dtype."""

SpikeArray: TypeAlias = NDArray[np.bool_]
"""A time-major NumPy spike array where ``True`` denotes a spike."""

ShapeDimension: TypeAlias = int | None
"""One expected array dimension; ``None`` accepts any length."""


class ResetMode(StrEnum):
    """Supported LIF membrane reset policies."""

    HARD = "hard"
    SOFT = "soft"


class Encoder(Protocol):
    """Structural interface implemented by spike encoders."""

    def encode(self, values: NDArrayFloat, timesteps: int) -> SpikeArray:
        """Encode one static feature vector into a time-major spike array."""
        ...


__all__ = [
    "ArrayLike",
    "Encoder",
    "NDArrayFloat",
    "ResetMode",
    "ShapeDimension",
    "SpikeArray",
]
