"""Project-specific exceptions exposed to library callers."""

from __future__ import annotations


class SpikeLabSNNError(Exception):
    """Base class for expected SpikeLab SNN failures."""


class ConfigurationError(SpikeLabSNNError):
    """Raised when configuration values are invalid."""


class ShapeError(SpikeLabSNNError):
    """Raised when array dimensions or lengths are incompatible."""


class EncodingError(SpikeLabSNNError):
    """Raised when input values cannot be encoded as spikes."""


class SimulationError(SpikeLabSNNError):
    """Raised when a simulation cannot be completed."""


class SerializationError(SpikeLabSNNError):
    """Raised when simulation data cannot be serialized or loaded."""
