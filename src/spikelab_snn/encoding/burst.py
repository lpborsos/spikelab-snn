"""Fixed-count bursts with magnitude-controlled physical inter-spike spacing."""

from __future__ import annotations

import numpy as np

from spikelab_snn.encoding._common import (
    fill_periodic_channel,
    normalized_values,
    physical_window,
    positive_float,
)
from spikelab_snn.exceptions import ConfigurationError
from spikelab_snn.types import ArrayLike, SpikeArray
from spikelab_snn.validation import validate_timesteps


class BurstEncoder:
    """Start each feature's burst at zero, retaining only in-window events."""

    def __init__(
        self,
        *,
        burst_spikes: int,
        isi_min_ms: float,
        isi_max_ms: float,
        timestep_ms: float | None = None,
        max_expected_value: float | None = None,
    ) -> None:
        """Set a fixed event count and ordered positive ISI bounds in milliseconds."""
        self._burst_spikes = validate_timesteps(burst_spikes, name="burst_spikes")
        self._isi_min_ms = positive_float(isi_min_ms, name="isi_min_ms")
        self._isi_max_ms = positive_float(isi_max_ms, name="isi_max_ms")
        if self._isi_min_ms > self._isi_max_ms:
            raise ConfigurationError("isi_min_ms must not exceed isi_max_ms")
        self._timestep_ms = (
            None if timestep_ms is None else positive_float(timestep_ms, name="timestep_ms")
        )
        self._max_expected_value = (
            None
            if max_expected_value is None
            else positive_float(max_expected_value, name="max_expected_value")
        )

    def encode(self, values: ArrayLike, timesteps: int) -> SpikeArray:
        """Interpolate physical ISIs, then bin each finite arithmetic schedule."""
        count, step, duration = physical_window(timesteps, self._timestep_ms)
        strengths = normalized_values(values, self._max_expected_value)
        intervals = self._isi_max_ms - strengths * (self._isi_max_ms - self._isi_min_ms)
        # Preserve the specified endpoint when subtracting large ISIs loses the minimum.
        intervals[strengths == 1.0] = self._isi_min_ms
        spikes = np.zeros((count, strengths.size), dtype=np.bool_)
        for channel, interval in enumerate(intervals):
            fill_periodic_channel(
                spikes[:, channel],
                step_ms=step,
                duration_ms=duration,
                offset_ms=0.0,
                interval_ms=float(interval),
                event_count=self._burst_spikes,
            )
        return spikes


__all__ = ["BurstEncoder"]
