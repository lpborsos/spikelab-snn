"""Boolean spike passthrough and signed physical-time event binning."""

from __future__ import annotations

from collections.abc import Sequence
from math import floor

import numpy as np

from spikelab_snn.encoding._common import physical_window, positive_float
from spikelab_snn.exceptions import ConfigurationError, EncodingError
from spikelab_snn.types import ArrayLike, SpikeArray, SpikeEvent
from spikelab_snn.validation import as_spike_array, validate_shape, validate_timesteps


class DirectEncoder:
    """Accept encoded Boolean columns or bin ON/OFF events by source feature."""

    __slots__ = ("_timestep_ms",)

    def __init__(self, *, timestep_ms: float | None = None) -> None:
        """Set an optional physical clock; event input requires it explicitly."""
        self._timestep_ms = (
            None if timestep_ms is None else positive_float(timestep_ms, name="timestep_ms")
        )

    def encode(self, values: ArrayLike, timesteps: int) -> SpikeArray:
        """Return an owned Boolean ``(T, E)`` matrix without expanding columns."""
        timestep_count = validate_timesteps(timesteps)
        try:
            spikes = as_spike_array(values)
        except ConfigurationError as error:
            raise EncodingError(str(error)) from error
        validate_shape(spikes, (timestep_count, None), name="spikes")
        if spikes.shape[1] == 0:
            raise EncodingError("spikes must contain at least one encoded channel")
        return spikes

    def encode_events(
        self,
        events: Sequence[SpikeEvent],
        timesteps: int,
        *,
        channel_count: int,
    ) -> SpikeArray:
        """Bin signed events into feature-major ``[ON, OFF]`` channel pairs.

        Bins are half-open and collisions merge into Boolean occupancy. Input
        order is preserved, and empty collections retain the supplied width.
        """
        timestep_count, step, duration = physical_window(timesteps, self._timestep_ms)
        source_count = validate_timesteps(channel_count, name="channel_count")
        if isinstance(events, (str, bytes)) or not isinstance(events, Sequence):
            raise EncodingError("events must be a sequence of SpikeEvent records")
        spikes = np.zeros((timestep_count, 2 * source_count), dtype=np.bool_)
        for index, event in enumerate(events):
            if not isinstance(event, SpikeEvent):
                raise EncodingError(f"events[{index}] must be a SpikeEvent record")
            if event.channel >= source_count:
                raise EncodingError(
                    f"events[{index}] channel {event.channel} is outside [0, {source_count})"
                )
            if event.time_ms >= duration:
                raise EncodingError(
                    f"events[{index}] time_ms must be within [0, {duration}); got {event.time_ms}"
                )
            # An in-window timestamp can divide to T after floating-point rounding.
            row = min(floor(event.time_ms / step), timestep_count - 1)
            column = 2 * event.channel + (event.polarity == -1)
            spikes[row, column] = True
        return spikes


__all__ = ["DirectEncoder"]
