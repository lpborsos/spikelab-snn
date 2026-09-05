"""Construction and typed input application shared by single and dataset execution."""

from __future__ import annotations

from spikelab_snn.config import (
    BurstEncoderConfig,
    DeltaEncoderConfig,
    DirectEncoderConfig,
    EncoderConfig,
    InputConfig,
    LinearLatencyEncoderConfig,
    PoissonEncoderConfig,
    PopulationEncoderConfig,
    RankOrderEncoderConfig,
    RateEncoderConfig,
    ReciprocalLatencyEncoderConfig,
    SimulationConfig,
    SimulationSettings,
)
from spikelab_snn.encoding import (
    BurstEncoder,
    DeltaEncoder,
    DirectEncoder,
    LinearLatencyEncoder,
    PhaseEncoder,
    PoissonEncoder,
    PopulationEncoder,
    RankOrderEncoder,
    RateEncoder,
    ReciprocalLatencyEncoder,
)
from spikelab_snn.exceptions import ConfigurationError
from spikelab_snn.simulation import simulate
from spikelab_snn.types import Encoder, SimulationResult, SpikeArray


def build_encoder(config: EncoderConfig, settings: SimulationSettings) -> Encoder:
    """Construct one encoder whose local random stream survives successive records."""
    if isinstance(config, RateEncoderConfig):
        return RateEncoder(
            seed=config.seed, max_expected_value=config.max_expected_value, clip=config.clip
        )
    if isinstance(config, LinearLatencyEncoderConfig):
        return LinearLatencyEncoder(
            min_expected_value=config.min_expected_value,
            max_expected_value=config.max_expected_value,
            zero_policy=config.zero_policy,
        )
    if isinstance(config, ReciprocalLatencyEncoderConfig):
        return ReciprocalLatencyEncoder(
            scale=config.scale,
            out_of_range_policy=config.out_of_range,
            non_positive_policy=config.non_positive,
        )
    if isinstance(config, DirectEncoderConfig):
        return DirectEncoder(timestep_ms=settings.timestep_ms)
    if isinstance(config, DeltaEncoderConfig):
        return DeltaEncoder(delta_threshold=config.delta_threshold)
    if isinstance(config, PoissonEncoderConfig):
        return PoissonEncoder(
            max_rate_hz=config.max_rate_hz,
            timestep_ms=settings.timestep_ms,
            seed=config.seed,
            max_expected_value=config.max_expected_value,
        )
    if isinstance(config, PopulationEncoderConfig):
        return PopulationEncoder(
            centers=config.centers,
            sigma=config.sigma,
            sigmas=config.sigmas,
            output=build_encoder(config.output, settings),
        )
    if isinstance(config, RankOrderEncoderConfig):
        return RankOrderEncoder()
    if isinstance(config, BurstEncoderConfig):
        return BurstEncoder(
            burst_spikes=config.burst_spikes,
            isi_min_ms=config.isi_min_ms,
            isi_max_ms=config.isi_max_ms,
            timestep_ms=settings.timestep_ms,
            max_expected_value=config.max_expected_value,
        )
    return PhaseEncoder(
        period_ms=config.period_ms,
        timestep_ms=settings.timestep_ms,
        max_expected_value=config.max_expected_value,
        zero_policy=config.zero_policy,
    )


def encode_input(encoder: Encoder, input_config: InputConfig, timesteps: int) -> SpikeArray:
    """Apply a typed record without reconstructing or reseeding its encoder."""
    if input_config.events is not None:
        if not isinstance(encoder, DirectEncoder):
            raise ConfigurationError("event input requires the direct encoder")
        assert input_config.channel_count is not None
        return encoder.encode_events(
            input_config.events, timesteps, channel_count=input_config.channel_count
        )
    if input_config.values is not None:
        return encoder.encode(input_config.values, timesteps)
    if input_config.samples is not None:
        return encoder.encode(input_config.samples, timesteps)
    assert input_config.spikes is not None
    return encoder.encode(input_config.spikes, timesteps)


def run_config(config: SimulationConfig) -> SimulationResult:
    """Encode and simulate one independent record using the unchanged dense LIF core."""
    encoder = build_encoder(config.encoder, config.simulation)
    spikes = encode_input(encoder, config.input, config.simulation.timesteps)
    return simulate(spikes, config.network)


__all__ = ["build_encoder", "encode_input", "run_config"]
