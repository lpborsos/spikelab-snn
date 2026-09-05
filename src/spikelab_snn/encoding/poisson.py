"""Continuous exponential arrivals binned into Boolean spike trains."""

from __future__ import annotations

from math import floor, isfinite

import numpy as np

from spikelab_snn.encoding._common import (
    local_rng,
    normalized_values,
    physical_window,
    positive_float,
)
from spikelab_snn.types import ArrayLike, SpikeArray


class PoissonEncoder:
    """Generate independent constant-rate arrival schedules with a local RNG.

    Every call starts elapsed time at zero while retaining the generator stream.
    Multiple arrivals in a bin collapse to one Boolean spike; generation work
    still scales with the number of continuous arrivals, not occupied bins.
    """

    __slots__ = ("_max_expected_value", "_max_rate_hz", "_rng", "_timestep_ms")

    def __init__(
        self,
        *,
        max_rate_hz: float,
        timestep_ms: float | None = None,
        seed: int | None = None,
        rng: np.random.Generator | None = None,
        max_expected_value: float | None = None,
    ) -> None:
        """Configure positive Hz, explicit milliseconds, and exactly one RNG source."""
        self._max_rate_hz = positive_float(max_rate_hz, name="max_rate_hz")
        self._timestep_ms = (
            None if timestep_ms is None else positive_float(timestep_ms, name="timestep_ms")
        )
        self._max_expected_value = (
            None
            if max_expected_value is None
            else positive_float(max_expected_value, name="max_expected_value")
        )
        self._rng = local_rng(seed, rng)

    @property
    def max_rate_hz(self) -> float:
        """Return the arrival rate for normalized magnitude one."""
        return self._max_rate_hz

    @property
    def timestep_ms(self) -> float | None:
        """Return the explicit physical bin width, if configured."""
        return self._timestep_ms

    @property
    def max_expected_value(self) -> float | None:
        """Return the raw magnitude normalization maximum, if configured."""
        return self._max_expected_value

    def encode(self, values: ArrayLike, timesteps: int) -> SpikeArray:
        """Sample exponential waits, then floor-bin in-window continuous arrivals."""
        count, step_ms, duration_ms = physical_window(timesteps, self._timestep_ms)
        strengths = normalized_values(values, self._max_expected_value)
        spikes = np.zeros((count, strengths.size), dtype=np.bool_)
        for channel, strength in enumerate(strengths):
            rate_hz = float(strength) * self._max_rate_hz
            if rate_hz == 0.0:
                continue
            elapsed_ms = 0.0
            while True:
                wait_ms = float(self._rng.exponential()) / rate_hz * 1000.0
                arrival_ms = elapsed_ms + wait_ms
                if not isfinite(arrival_ms) or arrival_ms >= duration_ms:
                    break
                # A representable zero wait must not invent a time-zero arrival.
                if arrival_ms <= elapsed_ms:
                    continue
                elapsed_ms = arrival_ms
                # The arrival is in-window even if division rounds its index up to T.
                index = min(floor(elapsed_ms / step_ms), count - 1)
                spikes[index, channel] = True
        return spikes


__all__ = ["PoissonEncoder"]
