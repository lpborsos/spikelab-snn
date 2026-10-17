"""Construction and typed input application shared by single and dataset execution."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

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
from spikelab_snn.network import TwoLayerNetwork
from spikelab_snn.simulation import simulate, simulate_two_layer
from spikelab_snn.training import SGDProposal, apply_sgd, propose_sgd, rate_loss
from spikelab_snn.types import (
    ArrayLike,
    Encoder,
    RateLoss,
    SimulationResult,
    SpikeArray,
    TwoLayerResult,
)
from spikelab_snn.validation import as_spike_array, validate_timesteps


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


@dataclass(frozen=True, slots=True)
class _TrainingUpdate:
    iteration: int
    proposal: SGDProposal
    applied_network: TwoLayerNetwork


@dataclass(frozen=True, slots=True)
class _TrainingComplete:
    updates_completed: int
    initial_objective: RateLoss
    final_network: TwoLayerNetwork
    final_forward: TwoLayerResult
    final_objective: RateLoss


def _run_training(
    input_spikes: ArrayLike,
    network: TwoLayerNetwork,
    *,
    target_rates: ArrayLike,
    learning_rate: float,
    updates: int,
) -> Iterator[_TrainingUpdate | _TrainingComplete]:
    """Stream a fixed-count run; keep only current diagnostics and the initial objective."""
    count = validate_timesteps(updates, name="updates")
    spikes = as_spike_array(input_spikes, name="input_spikes")
    proposal = propose_sgd(spikes, network, target_rates=target_rates, learning_rate=learning_rate)
    initial_objective = proposal.objective
    targets = initial_objective.target_rates
    rate = proposal.learning_rate
    for iteration in range(count):
        if iteration:
            proposal = propose_sgd(spikes, network, target_rates=targets, learning_rate=rate)
        network = apply_sgd(proposal)
        yield _TrainingUpdate(iteration, proposal, network)
        del proposal
    final_forward = simulate_two_layer(spikes, network)
    yield _TrainingComplete(
        updates_completed=count,
        initial_objective=initial_objective,
        final_network=network,
        final_forward=final_forward,
        final_objective=rate_loss(final_forward.output.output_spikes, targets),
    )


__all__ = ["build_encoder", "encode_input", "run_config"]
