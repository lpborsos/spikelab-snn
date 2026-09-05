"""Magnitude-dependent phase within a repeating physical period."""

from __future__ import annotations

from enum import StrEnum

import numpy as np

from spikelab_snn.encoding._common import (
    fill_periodic_channel,
    normalized_values,
    physical_window,
    positive_float,
)
from spikelab_snn.exceptions import ConfigurationError
from spikelab_snn.types import ArrayLike, SpikeArray


class PhaseZeroPolicy(StrEnum):
    """Whether zero magnitude is silent or begins after one full period."""

    NONE = "none"
    PERIOD = "period"


class PhaseEncoder:
    """Generate repeated events without wrapping a zero input's initial delay."""

    def __init__(
        self,
        *,
        period_ms: float,
        timestep_ms: float | None = None,
        max_expected_value: float | None = None,
        zero_policy: str = "none",
    ) -> None:
        """Set a positive period, explicit physical clock, and zero-input policy."""
        self._period_ms = positive_float(period_ms, name="period_ms")
        self._timestep_ms = (
            None if timestep_ms is None else positive_float(timestep_ms, name="timestep_ms")
        )
        self._max_expected_value = (
            None
            if max_expected_value is None
            else positive_float(max_expected_value, name="max_expected_value")
        )
        try:
            self._zero_policy = PhaseZeroPolicy(zero_policy)
        except ValueError as error:
            raise ConfigurationError("phase zero_policy must be none or period") from error

    def encode(self, values: ArrayLike, timesteps: int) -> SpikeArray:
        """Reset the event origin per call and floor-bin the in-window repetitions."""
        count, step, duration = physical_window(timesteps, self._timestep_ms)
        strengths = normalized_values(values, self._max_expected_value)
        spikes = np.zeros((count, strengths.size), dtype=np.bool_)
        for channel, strength in enumerate(strengths):
            if strength == 0 and self._zero_policy is PhaseZeroPolicy.NONE:
                continue
            fill_periodic_channel(
                spikes[:, channel],
                step_ms=step,
                duration_ms=duration,
                offset_ms=(1.0 - float(strength)) * self._period_ms,
                interval_ms=self._period_ms,
            )
        return spikes


__all__ = ["PhaseEncoder", "PhaseZeroPolicy"]
