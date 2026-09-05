"""Spike encoders."""

from spikelab_snn.encoding.burst import BurstEncoder
from spikelab_snn.encoding.delta import DeltaEncoder
from spikelab_snn.encoding.direct import DirectEncoder
from spikelab_snn.encoding.latency import (
    LinearLatencyEncoder,
    NonPositivePolicy,
    OutOfRangePolicy,
    ReciprocalLatencyEncoder,
    ZeroPolicy,
)
from spikelab_snn.encoding.phase import PhaseEncoder, PhaseZeroPolicy
from spikelab_snn.encoding.poisson import PoissonEncoder
from spikelab_snn.encoding.population import PopulationEncoder
from spikelab_snn.encoding.rank import RankOrderEncoder
from spikelab_snn.encoding.rate import RateEncoder
from spikelab_snn.types import SpikeEvent

__all__ = [
    "BurstEncoder",
    "DeltaEncoder",
    "DirectEncoder",
    "LinearLatencyEncoder",
    "NonPositivePolicy",
    "OutOfRangePolicy",
    "PhaseEncoder",
    "PhaseZeroPolicy",
    "PoissonEncoder",
    "PopulationEncoder",
    "RankOrderEncoder",
    "RateEncoder",
    "ReciprocalLatencyEncoder",
    "SpikeEvent",
    "ZeroPolicy",
]
