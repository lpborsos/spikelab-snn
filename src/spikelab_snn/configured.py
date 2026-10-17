"""Construction and typed input application shared by single and dataset execution."""

from __future__ import annotations

import json
import platform
from collections.abc import Iterator
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

from spikelab_snn import __version__
from spikelab_snn.config import (
    BurstEncoderConfig,
    DeltaEncoderConfig,
    DirectEncoderConfig,
    EncoderConfig,
    InferenceConfig,
    InputConfig,
    LinearLatencyEncoderConfig,
    PoissonEncoderConfig,
    PopulationEncoderConfig,
    RankOrderEncoderConfig,
    RateEncoderConfig,
    ReciprocalLatencyEncoderConfig,
    SimulationConfig,
    SimulationSettings,
    TrainingConfig,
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
from spikelab_snn.exceptions import ConfigurationError, SerializationError
from spikelab_snn.network import TwoLayerNetwork
from spikelab_snn.serialization import allocate_run_directory, load_model, save_model
from spikelab_snn.simulation import simulate, simulate_two_layer
from spikelab_snn.training import SGDProposal, apply_sgd, propose_sgd, rate_loss
from spikelab_snn.types import (
    ArrayLike,
    Encoder,
    LayerGradient,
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


def _network_record(network: TwoLayerNetwork) -> dict[str, object]:
    return {
        name: {
            "weights": layer.weights.tolist(),
            "threshold": layer.threshold.tolist(),
            "beta": layer.beta.tolist(),
            "initial_membrane": layer.initial_membrane.tolist(),
            "reset_mode": layer.reset_mode.value,
        }
        for name, layer in (("hidden", network.hidden), ("output", network.output))
    }


def _forward_record(forward: TwoLayerResult) -> dict[str, object]:
    return {
        name: {
            field: getattr(layer, field).tolist()
            for field in (
                "input_spikes",
                "synaptic_current",
                "membrane_pre_reset",
                "output_spikes",
                "membrane_post_reset",
            )
        }
        for name, layer in (("hidden", forward.hidden), ("output", forward.output))
    }


def _objective_record(objective: RateLoss) -> dict[str, object]:
    return {
        "target_rates": objective.target_rates.tolist(),
        "output_rate": objective.output_rate.tolist(),
        "loss": objective.loss,
    }


def _gradient_record(gradient: LayerGradient) -> dict[str, object]:
    return {field.name: getattr(gradient, field.name).tolist() for field in fields(gradient)}


def _proposal_record(proposal: SGDProposal) -> dict[str, object]:
    return {
        "network": _network_record(proposal.network),
        "forward": _forward_record(proposal.forward),
        "objective": _objective_record(proposal.objective),
        "learning_rate": proposal.learning_rate,
        "hidden": _gradient_record(proposal.hidden),
        "output": _gradient_record(proposal.output),
        "proposed_network": _network_record(proposal.proposed_network),
        "applied": False,
    }


def _environment_record() -> dict[str, object]:
    return {
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "platform": platform.platform(),
    }


def _report(kind: str, **values: object) -> dict[str, object]:
    return {
        "format": "spikelab-snn-training-report",
        "schema_version": 1,
        "package_version": __version__,
        "kind": kind,
        **values,
    }


def _training_reports(
    config: TrainingConfig, *, output: Path | None = None
) -> Iterator[dict[str, object]]:
    """Translate the numerical stream; allocate artifacts only after final inference."""
    if config.mode == "walkthrough":
        if output is not None:
            raise ConfigurationError("--output requires training mode apply")
        proposal = propose_sgd(
            config.input_spikes,
            config.network,
            target_rates=config.target_rates,
            learning_rate=config.learning_rate,
        )
        yield _report(
            "walkthrough",
            proposal=_proposal_record(proposal),
            updates_completed=0,
            environment=_environment_record(),
        )
        return

    assert config.updates is not None
    for step in _run_training(
        config.input_spikes,
        config.network,
        target_rates=config.target_rates,
        learning_rate=config.learning_rate,
        updates=config.updates,
    ):
        if isinstance(step, _TrainingUpdate):
            yield _report(
                "update",
                iteration=step.iteration,
                updates_completed=step.iteration + 1,
                proposal=_proposal_record(step.proposal),
                applied_network=_network_record(step.applied_network),
                applied=True,
            )
        else:
            environment = _environment_record()
            directory = None
            if output is not None:
                evidence = {
                    "format": "spikelab-snn-training-evidence",
                    "schema_version": 1,
                    "package_version": __version__,
                    "environment": environment,
                    "configuration": config.as_dict(),
                    "updates_completed": step.updates_completed,
                    "initial_loss": step.initial_objective.loss,
                    "initial_output_rate": step.initial_objective.output_rate.tolist(),
                    "final_loss": step.final_objective.loss,
                    "final_output_rate": step.final_objective.output_rate.tolist(),
                }
                text = json.dumps(evidence, indent=2, sort_keys=True, allow_nan=False) + "\n"
                directory = allocate_run_directory(output)
                save_model(step.final_network, directory)
                try:
                    (directory / "training-evidence.json").write_text(text, encoding="utf-8")
                except OSError as error:
                    raise SerializationError(
                        f"unable to write training evidence in {directory}: {error}"
                    ) from error
            yield _report(
                "complete",
                updates_completed=step.updates_completed,
                initial_loss=step.initial_objective.loss,
                initial_output_rate=step.initial_objective.output_rate.tolist(),
                final_network=_network_record(step.final_network),
                final_forward=_forward_record(step.final_forward),
                final_objective=_objective_record(step.final_objective),
                model_directory=None if directory is None else str(directory),
                environment=environment,
            )


def _inference_report(config: InferenceConfig, model: Path) -> dict[str, object]:
    network = load_model(model)
    forward = simulate_two_layer(config.input_spikes, network)
    return _report(
        "inference",
        network=_network_record(network),
        forward=_forward_record(forward),
        updates_completed=0,
        environment=_environment_record(),
    )


__all__ = ["build_encoder", "encode_input", "run_config"]
