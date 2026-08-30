"""Pure output decoders and model-category summaries."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Protocol

import numpy as np

from spikelab_snn.exceptions import ShapeError
from spikelab_snn.types import ArrayLike, NDArrayFloat, SpikeArray
from spikelab_snn.validation import as_spike_array, validate_timesteps


@dataclass(frozen=True, slots=True)
class SpikeCountResult:
    """Spike counts and deterministic winner metadata."""

    counts: tuple[int, ...]
    winner: int
    ties: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class FirstSpikeResult:
    """Earliest spike times and deterministic winner metadata."""

    first_spikes: tuple[int | None, ...]
    winner: int | None
    ties: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class ParameterSummary:
    """Counts separated into parameters, hyperparameters, and runtime state."""

    parameters: Mapping[str, int]
    hyperparameters: Mapping[str, int]
    runtime_state: Mapping[str, int]


class _NetworkSummarySource(Protocol):
    weights: NDArrayFloat
    threshold: NDArrayFloat
    beta: NDArrayFloat
    initial_membrane: NDArrayFloat


class SpikeCountDecoder:
    """Decode output activity by counting spikes per neuron."""

    __slots__ = ()

    def decode(self, output_spikes: ArrayLike) -> SpikeCountResult:
        """Return every count, the lowest-index winner, and all tied winners."""
        spikes = _validated_output_spikes(output_spikes)
        counts_array = np.count_nonzero(spikes, axis=0)
        maximum = int(counts_array.max())
        ties = tuple(int(index) for index in np.flatnonzero(counts_array == maximum))
        return SpikeCountResult(
            counts=tuple(int(count) for count in counts_array),
            winner=ties[0],
            ties=ties,
        )


class FirstSpikeDecoder:
    """Decode output activity by each neuron's earliest spike."""

    __slots__ = ()

    def decode(self, output_spikes: ArrayLike) -> FirstSpikeResult:
        """Return earliest times, the lowest-index winner, and all tied winners."""
        spikes = _validated_output_spikes(output_spikes)
        has_spike = np.any(spikes, axis=0)
        first_indices = np.argmax(spikes, axis=0)
        first_spikes = tuple(
            int(first_indices[index]) if has_spike[index] else None
            for index in range(spikes.shape[1])
        )
        if not np.any(has_spike):
            return FirstSpikeResult(first_spikes=first_spikes, winner=None, ties=())

        earliest = int(first_indices[has_spike].min())
        ties = tuple(
            int(index) for index in np.flatnonzero(has_spike & (first_indices == earliest))
        )
        return FirstSpikeResult(first_spikes=first_spikes, winner=ties[0], ties=ties)


def summarize_parameters(network: _NetworkSummarySource) -> ParameterSummary:
    """Count a dense network's fixed weights, hyperparameters, and initial state."""
    return ParameterSummary(
        parameters=MappingProxyType({"weights": int(network.weights.size)}),
        hyperparameters=MappingProxyType(
            {
                "threshold": int(network.threshold.size),
                "beta": int(network.beta.size),
            }
        ),
        runtime_state=MappingProxyType({"membrane_potential": int(network.initial_membrane.size)}),
    )


def _validated_output_spikes(output_spikes: ArrayLike) -> SpikeArray:
    spikes = as_spike_array(output_spikes, name="output_spikes")
    validate_timesteps(spikes.shape[0], name="output_spikes timesteps")
    if spikes.shape[1] == 0:
        raise ShapeError("output_spikes must contain at least one output neuron")
    return spikes


__all__ = [
    "FirstSpikeDecoder",
    "FirstSpikeResult",
    "ParameterSummary",
    "SpikeCountDecoder",
    "SpikeCountResult",
    "summarize_parameters",
]
