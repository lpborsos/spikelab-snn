"""Immutable typed inputs, encoding settings, and complete TOML configuration."""

from __future__ import annotations

import os
import tomllib
from collections.abc import Callable, Mapping
from dataclasses import KW_ONLY, MISSING, dataclass, field, fields
from enum import StrEnum
from numbers import Integral
from pathlib import Path
from typing import Literal, TypeAlias, TypeVar

import numpy as np

from spikelab_snn.encoding._common import physical_window, positive_float
from spikelab_snn.encoding.latency import NonPositivePolicy, OutOfRangePolicy, ZeroPolicy
from spikelab_snn.encoding.phase import PhaseZeroPolicy
from spikelab_snn.exceptions import ConfigurationError, SpikeLabSNNError
from spikelab_snn.network import DenseLIFNetwork, TwoLayerNetwork
from spikelab_snn.types import NDArrayFloat, SpikeArray, SpikeEvent
from spikelab_snn.validation import (
    as_float_array,
    as_spike_array,
    validate_expected_range,
    validate_shape,
    validate_timesteps,
)

EnumT = TypeVar("EnumT", bound=StrEnum)
ReturnT = TypeVar("ReturnT")


class EncoderType(StrEnum):
    """Concrete encoders supported by configuration and command-line selection."""

    RATE = "rate"
    LINEAR_LATENCY = "linear_latency"
    RECIPROCAL_LATENCY = "reciprocal_latency"
    DIRECT = "direct"
    DELTA = "delta"
    POISSON = "poisson"
    POPULATION = "population"
    RANK_ORDER = "rank_order"
    BURST = "burst"
    PHASE = "phase"


@dataclass(frozen=True, slots=True)
class SimulationSettings:
    """Step count and an optional explicitly supplied physical clock."""

    timesteps: int
    timestep_ms: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "timesteps", validate_timesteps(self.timesteps))
        if self.timestep_ms is not None:
            _, step, _ = physical_window(self.timesteps, self.timestep_ms)
            object.__setattr__(self, "timestep_ms", step)

    def as_dict(self) -> dict[str, object]:
        """Serialize the clock without inventing a physical timestep."""
        result: dict[str, object] = {"timesteps": self.timesteps}
        if self.timestep_ms is not None:
            result["timestep_ms"] = self.timestep_ms
        return result


@dataclass(frozen=True, slots=True)
class InputConfig:
    """Exactly one owned static, sampled, event, or already-binned payload."""

    values: NDArrayFloat | None = None
    _: KW_ONLY
    samples: NDArrayFloat | None = None
    events: tuple[SpikeEvent, ...] | None = None
    spikes: SpikeArray | None = None
    channel_count: int | None = None

    def __post_init__(self) -> None:
        payloads = (self.values, self.samples, self.events, self.spikes)
        if sum(value is not None for value in payloads) != 1:
            raise ConfigurationError(
                "input requires exactly one of values, samples, events, spikes"
            )
        if self.events is not None:
            if not isinstance(self.events, (list, tuple)) or any(
                not isinstance(event, SpikeEvent) for event in self.events
            ):
                raise ConfigurationError("events must contain SpikeEvent records")
            if self.channel_count is None:
                raise ConfigurationError("channel_count is required for events")
            count = validate_timesteps(self.channel_count, name="channel_count")
            if any(event.channel >= count for event in self.events):
                raise ConfigurationError("event channel must be less than channel_count")
            object.__setattr__(self, "events", tuple(self.events))
            object.__setattr__(self, "channel_count", count)
            return
        if self.channel_count is not None:
            raise ConfigurationError("channel_count is only applicable to events")
        if self.spikes is not None:
            spikes = as_spike_array(self.spikes)
            if 0 in spikes.shape:
                raise ConfigurationError("spikes must have at least one row and channel")
            spikes.flags.writeable = False
            object.__setattr__(self, "spikes", spikes)
            return
        name = "values" if self.values is not None else "samples"
        value = self.values if self.values is not None else self.samples
        array = _numeric_array(value, name=name, ndim=1 if name == "values" else 2)
        if array.size == 0 or (name == "samples" and array.shape[0] < 2):
            raise ConfigurationError(f"{name} must contain features and enough sample rows")
        array.flags.writeable = False
        object.__setattr__(self, name, array)

    @property
    def kind(self) -> str:
        """Return the explicit payload tag, never inferred polarity provenance."""
        for name in ("values", "samples", "events", "spikes"):
            if getattr(self, name) is not None:
                return name
        raise AssertionError("InputConfig has no payload")

    @property
    def features(self) -> int:
        """Return source feature count, or encoded width for already-binned input."""
        if self.values is not None:
            return int(self.values.size)
        if self.samples is not None:
            return int(self.samples.shape[1])
        if self.spikes is not None:
            return int(self.spikes.shape[1])
        assert self.channel_count is not None
        return self.channel_count

    def as_dict(self) -> dict[str, object]:
        """Return a tagged JSON-compatible payload."""
        if self.events is not None:
            return {
                "events": [
                    {"time_ms": event.time_ms, "channel": event.channel, "polarity": event.polarity}
                    for event in self.events
                ],
                "channel_count": self.channel_count,
            }
        array = self.values if self.values is not None else self.samples
        if array is not None:
            return {self.kind: array.tolist()}
        assert self.spikes is not None
        return {"spikes": self.spikes.tolist()}


@dataclass(frozen=True, slots=True)
class RateEncoderConfig:
    """Validated settings for the existing Bernoulli rate encoder."""

    seed: int
    max_expected_value: float | None = None
    clip: bool = False
    type: EncoderType = field(default=EncoderType.RATE, init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "seed", _non_negative_integer(self.seed, name="seed"))
        if self.max_expected_value is not None:
            object.__setattr__(
                self,
                "max_expected_value",
                positive_float(self.max_expected_value, name="max_expected_value"),
            )
        _require_boolean(self.clip, name="clip")


@dataclass(frozen=True, slots=True)
class LinearLatencyEncoderConfig:
    """Full-window linear TTFS settings, including the existing raw range."""

    zero_policy: ZeroPolicy = ZeroPolicy.NONE
    min_expected_value: float = 0.0
    max_expected_value: float = 1.0
    type: EncoderType = field(default=EncoderType.LINEAR_LATENCY, init=False)

    def __post_init__(self) -> None:
        lower, upper = validate_expected_range(self.min_expected_value, self.max_expected_value)
        object.__setattr__(self, "min_expected_value", lower)
        object.__setattr__(self, "max_expected_value", upper)
        object.__setattr__(
            self, "zero_policy", _enum_value(self.zero_policy, ZeroPolicy, name="zero_policy")
        )


@dataclass(frozen=True, slots=True)
class ReciprocalLatencyEncoderConfig:
    """The original scale-over-value latency rule and boundary policies."""

    scale: float
    out_of_range: OutOfRangePolicy = OutOfRangePolicy.ERROR
    non_positive: NonPositivePolicy = NonPositivePolicy.NO_SPIKE
    type: EncoderType = field(default=EncoderType.RECIPROCAL_LATENCY, init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "scale", positive_float(self.scale, name="scale"))
        object.__setattr__(
            self,
            "out_of_range",
            _enum_value(self.out_of_range, OutOfRangePolicy, name="out_of_range"),
        )
        object.__setattr__(
            self,
            "non_positive",
            _enum_value(self.non_positive, NonPositivePolicy, name="non_positive"),
        )


@dataclass(frozen=True, slots=True)
class DirectEncoderConfig:
    """Direct input has no sensor threshold or magnitude policy."""

    type: EncoderType = field(default=EncoderType.DIRECT, init=False)


@dataclass(frozen=True, slots=True)
class DeltaEncoderConfig:
    """Positive threshold for adjacent sampled differences."""

    delta_threshold: float
    type: EncoderType = field(default=EncoderType.DELTA, init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "delta_threshold", positive_float(self.delta_threshold, name="delta_threshold")
        )


@dataclass(frozen=True, slots=True)
class PoissonEncoderConfig:
    """Continuous arrival rate and reproducible local random stream."""

    seed: int
    max_rate_hz: float
    max_expected_value: float | None = None
    type: EncoderType = field(default=EncoderType.POISSON, init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "seed", _non_negative_integer(self.seed, name="seed"))
        object.__setattr__(
            self, "max_rate_hz", positive_float(self.max_rate_hz, name="max_rate_hz")
        )
        if self.max_expected_value is not None:
            object.__setattr__(
                self,
                "max_expected_value",
                positive_float(self.max_expected_value, name="max_expected_value"),
            )


PopulationOutputConfig: TypeAlias = (
    RateEncoderConfig | LinearLatencyEncoderConfig | PoissonEncoderConfig
)


@dataclass(frozen=True, slots=True)
class PopulationEncoderConfig:
    """Ordered Gaussian centers, one width form, and one supported temporal stage."""

    centers: NDArrayFloat
    output: PopulationOutputConfig
    sigma: float | None = None
    sigmas: NDArrayFloat | None = None
    type: EncoderType = field(default=EncoderType.POPULATION, init=False)

    def __post_init__(self) -> None:
        centers = _numeric_array(self.centers, name="centers", ndim=1)
        if not centers.size:
            raise ConfigurationError("centers must not be empty")
        centers.flags.writeable = False
        object.__setattr__(self, "centers", centers)
        if self.sigma is not None and self.sigmas is not None:
            raise ConfigurationError("sigma and sigmas are mutually exclusive")
        if self.sigmas is None:
            object.__setattr__(
                self,
                "sigma",
                positive_float(1.0 if self.sigma is None else self.sigma, name="sigma"),
            )
        else:
            widths = _numeric_array(self.sigmas, name="sigmas", ndim=2)
            validate_shape(widths, (None, centers.size), name="sigmas")
            if not widths.size or np.any(widths <= 0):
                raise ConfigurationError("sigmas must contain finite positive widths")
            widths.flags.writeable = False
            object.__setattr__(self, "sigmas", widths)
        if isinstance(self.output, LinearLatencyEncoderConfig):
            if self.output.min_expected_value != 0 or self.output.max_expected_value != 1:
                raise ConfigurationError("population linear output must use response range [0, 1]")
        elif isinstance(self.output, (RateEncoderConfig, PoissonEncoderConfig)):
            if self.output.max_expected_value is not None:
                raise ConfigurationError("population output must not renormalize responses")
            if isinstance(self.output, RateEncoderConfig) and self.output.clip:
                raise ConfigurationError("population rate output has no clipping policy")
        else:
            raise ConfigurationError("population output must be linear_latency, rate, or poisson")


@dataclass(frozen=True, slots=True)
class RankOrderEncoderConfig:
    """Competition ranking has no configurable magnitude or tie policy."""

    type: EncoderType = field(default=EncoderType.RANK_ORDER, init=False)


@dataclass(frozen=True, slots=True)
class BurstEncoderConfig:
    """Fixed burst count and positive physical ISI bounds."""

    burst_spikes: int
    isi_min_ms: float
    isi_max_ms: float
    max_expected_value: float | None = None
    type: EncoderType = field(default=EncoderType.BURST, init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "burst_spikes", validate_timesteps(self.burst_spikes, name="burst_spikes")
        )
        for name in ("isi_min_ms", "isi_max_ms", "max_expected_value"):
            value = getattr(self, name)
            if value is not None or name != "max_expected_value":
                object.__setattr__(self, name, positive_float(value, name=name))
        if self.isi_min_ms > self.isi_max_ms:
            raise ConfigurationError("isi_min_ms must not exceed isi_max_ms")


@dataclass(frozen=True, slots=True)
class PhaseEncoderConfig:
    """Positive physical period and a non-wrapping zero-magnitude policy."""

    period_ms: float
    max_expected_value: float | None = None
    zero_policy: PhaseZeroPolicy = PhaseZeroPolicy.NONE
    type: EncoderType = field(default=EncoderType.PHASE, init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "period_ms", positive_float(self.period_ms, name="period_ms"))
        if self.max_expected_value is not None:
            object.__setattr__(
                self,
                "max_expected_value",
                positive_float(self.max_expected_value, name="max_expected_value"),
            )
        object.__setattr__(
            self, "zero_policy", _enum_value(self.zero_policy, PhaseZeroPolicy, name="zero_policy")
        )


EncoderConfig: TypeAlias = (
    RateEncoderConfig
    | LinearLatencyEncoderConfig
    | ReciprocalLatencyEncoderConfig
    | DirectEncoderConfig
    | DeltaEncoderConfig
    | PoissonEncoderConfig
    | PopulationEncoderConfig
    | RankOrderEncoderConfig
    | BurstEncoderConfig
    | PhaseEncoderConfig
)


@dataclass(frozen=True, slots=True)
class OutputConfig:
    """Artifact destinations and formats requested for a run."""

    directory: Path
    save_json: bool
    save_npz: bool
    save_plots: bool

    def __post_init__(self) -> None:
        if not isinstance(self.directory, Path):
            raise ConfigurationError("directory must be a pathlib.Path")
        for name in ("save_json", "save_npz", "save_plots"):
            _require_boolean(getattr(self, name), name=name)


@dataclass(frozen=True, slots=True)
class SimulationConfig:
    """Complete validated configuration with explicit encoded network width."""

    simulation: SimulationSettings
    input: InputConfig
    encoder: EncoderConfig
    network: DenseLIFNetwork
    output: OutputConfig

    def __post_init__(self) -> None:
        self.validate_input(self.input)

    def validate_input(self, input_config: InputConfig) -> None:
        """Validate an independent record against the same clock and network schema."""
        width = validate_encoding_input(self.encoder, input_config, self.simulation)
        network_width = self.network.weights.shape[1]
        if width != network_width:
            raise ConfigurationError(
                f"input.{input_config.kind} encoded width must match "
                "network.weights input dimension; "
                f"got {width} and {network_width}"
            )

    def input_metadata(self, input_config: InputConfig | None = None) -> dict[str, object]:
        """Describe channel identities and physical units for this input record."""
        return input_metadata(
            self.encoder, self.input if input_config is None else input_config, self.simulation
        )

    def as_dict(self) -> dict[str, object]:
        """Return the complete effective configuration as JSON-compatible values."""
        return {
            "simulation": self.simulation.as_dict(),
            "input": self.input.as_dict(),
            "input_metadata": self.input_metadata(),
            "encoder": encoder_to_dict(self.encoder),
            "network": {
                "weights": self.network.weights.tolist(),
                "threshold": self.network.threshold.tolist(),
                "beta": self.network.beta.tolist(),
                "reset_mode": self.network.reset_mode.value,
                "initial_membrane": self.network.initial_membrane.tolist(),
            },
            "output": {
                "directory": str(self.output.directory),
                "save_json": self.output.save_json,
                "save_npz": self.output.save_npz,
                "save_plots": self.output.save_plots,
            },
        }


@dataclass(frozen=True, slots=True)
class InferenceConfig:
    """Owned direct Boolean input, independent of the model's input width."""

    input_spikes: SpikeArray

    def __post_init__(self) -> None:
        spikes = _with_field_context("input.spikes", as_spike_array, self.input_spikes, ndim=2)
        _with_field_context("input.spikes", validate_timesteps, spikes.shape[0])
        if spikes.shape[1] == 0:
            raise ConfigurationError("input.spikes must have a nonempty feature dimension")
        spikes.flags.writeable = False
        object.__setattr__(self, "input_spikes", spikes)


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    """Validated fixed input and settings for explicit two-layer training."""

    network: TwoLayerNetwork
    input_spikes: SpikeArray
    target_rates: NDArrayFloat
    learning_rate: float
    mode: Literal["walkthrough", "apply"]
    updates: int | None

    def __post_init__(self) -> None:
        if not isinstance(self.network, TwoLayerNetwork):
            raise ConfigurationError("network must be a TwoLayerNetwork")
        spikes = InferenceConfig(self.input_spikes).input_spikes
        _with_field_context(
            "input.spikes",
            validate_shape,
            spikes,
            (None, self.network.hidden.weights.shape[1]),
            name="input.spikes",
        )
        targets = _with_field_context(
            "training.target_rates",
            _numeric_array,
            self.target_rates,
            name="target_rates",
            ndim=1,
        )
        _with_field_context(
            "training.target_rates",
            validate_shape,
            targets,
            (self.network.output.weights.shape[0],),
            name="target_rates",
        )
        if np.any((targets < 0) | (targets > 1)):
            raise ConfigurationError("training.target_rates must lie in [0, 1]")
        rate = _with_field_context(
            "training.learning_rate",
            _numeric_array,
            self.learning_rate,
            name="learning_rate",
            ndim=0,
        )
        if float(rate) <= 0:
            raise ConfigurationError("training.learning_rate must be positive")
        if not isinstance(self.mode, str) or self.mode not in ("walkthrough", "apply"):
            raise ConfigurationError("training.mode must be walkthrough or apply")
        if self.mode == "walkthrough":
            if self.updates is not None:
                raise ConfigurationError("training.updates is forbidden for walkthrough")
        else:
            updates = _with_field_context(
                "training.updates", validate_timesteps, self.updates, name="updates"
            )
            object.__setattr__(self, "updates", updates)
        targets.flags.writeable = False
        object.__setattr__(self, "input_spikes", spikes)
        object.__setattr__(self, "target_rates", targets)
        object.__setattr__(self, "learning_rate", float(rate))

    def as_dict(self) -> dict[str, object]:
        """Return replayable effective TOML fields with normalized vectors."""
        training: dict[str, object] = {
            "mode": self.mode,
            "target_rates": self.target_rates.tolist(),
            "learning_rate": self.learning_rate,
        }
        if self.mode == "apply":
            training["updates"] = self.updates
        return {
            "input": {"spikes": self.input_spikes.tolist()},
            "network": {
                name: {
                    "weights": layer.weights.tolist(),
                    "threshold": layer.threshold.tolist(),
                    "beta": layer.beta.tolist(),
                    "reset_mode": layer.reset_mode.value,
                    "initial_membrane": layer.initial_membrane.tolist(),
                }
                for name, layer in (
                    ("hidden", self.network.hidden),
                    ("output", self.network.output),
                )
            },
            "training": training,
        }


def _strict_table(value: object, *, name: str, allowed: set[str]) -> dict[str, object]:
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise ConfigurationError(f"field '{name}' must be a table with string keys")
    table = dict(value)
    _reject_unknown(table, allowed, name)
    return table


def _training_layer(value: object, *, name: str) -> DenseLIFNetwork:
    table = _strict_table(
        value,
        name=name,
        allowed={"weights", "threshold", "beta", "reset_mode", "initial_membrane"},
    )
    parameters: dict[str, object] = {}
    for key in ("weights", "threshold", "beta"):
        raw = _required(table, key, name)
        ndim = 2 if key == "weights" else (0 if np.isscalar(raw) else 1)
        parameters[key] = _with_field_context(
            f"{name}.{key}", _numeric_array, raw, name=key, ndim=ndim
        )
    reset = _required(table, "reset_mode", name)
    if not isinstance(reset, str) or reset != "soft":
        raise ConfigurationError(f"{name}.reset_mode must be soft")
    parameters["reset_mode"] = reset
    if "initial_membrane" in table:
        parameters["initial_membrane"] = _with_field_context(
            f"{name}.initial_membrane",
            _numeric_array,
            table["initial_membrane"],
            name="initial_membrane",
            ndim=1,
        )
    else:
        parameters["initial_membrane"] = 0.0
    return _with_field_context(name, DenseLIFNetwork, **parameters)


def parse_inference_config(data: Mapping[str, object]) -> InferenceConfig:
    """Parse only the strict direct-input inference schema."""
    root = _strict_table(data, name="root", allowed={"input"})
    table = _strict_table(_required(root, "input", "root"), name="input", allowed={"spikes"})
    return _with_field_context("input", InferenceConfig, _required(table, "spikes", "input"))


def parse_training_config(data: Mapping[str, object]) -> TrainingConfig:
    """Validate all training fields without performing forward or backward work."""
    root = _strict_table(data, name="root", allowed={"input", "network", "training"})
    spikes = parse_inference_config({"input": _required(root, "input", "root")}).input_spikes
    layers = _strict_table(
        _required(root, "network", "root"), name="network", allowed={"hidden", "output"}
    )
    network = _with_field_context(
        "network",
        TwoLayerNetwork,
        _training_layer(_required(layers, "hidden", "network"), name="network.hidden"),
        _training_layer(_required(layers, "output", "network"), name="network.output"),
    )
    training = _strict_table(
        _required(root, "training", "root"),
        name="training",
        allowed={"mode", "target_rates", "learning_rate", "updates"},
    )
    mode = _required(training, "mode", "training")
    if not isinstance(mode, str) or mode not in ("walkthrough", "apply"):
        raise ConfigurationError("training.mode must be walkthrough or apply")
    if mode == "walkthrough" and "updates" in training:
        raise ConfigurationError("training.updates is forbidden for walkthrough")
    updates = _required(training, "updates", "training") if mode == "apply" else None
    return _with_field_context(
        "training",
        TrainingConfig,
        network,
        spikes,
        _required(training, "target_rates", "training"),
        _required(training, "learning_rate", "training"),
        mode,
        updates,
    )


def load_training_config(path: str | os.PathLike[str]) -> TrainingConfig:
    """Read strict training TOML with source-path error context."""
    return _with_field_context(str(path), parse_training_config, read_config(path))


def load_inference_config(path: str | os.PathLike[str]) -> InferenceConfig:
    """Read strict inference TOML with source-path error context."""
    return _with_field_context(str(path), parse_inference_config, read_config(path))


def validate_encoding_input(
    encoder: EncoderConfig, input_config: InputConfig, settings: SimulationSettings
) -> int:
    """Validate payload compatibility and return encoded width without generating spikes."""
    if isinstance(encoder, DirectEncoderConfig):
        allowed = {"events", "spikes"}
    elif isinstance(encoder, DeltaEncoderConfig):
        allowed = {"samples"}
    else:
        allowed = {"values"}
    if input_config.kind not in allowed:
        raise ConfigurationError(
            f"encoder {encoder.type.value} requires input {' or '.join(sorted(allowed))}"
        )
    count = settings.timesteps
    if input_config.samples is not None:
        validate_shape(input_config.samples, (count + 1, None), name="input.samples")
    if input_config.spikes is not None:
        validate_shape(input_config.spikes, (count, None), name="input.spikes")
    physical = isinstance(encoder, (PoissonEncoderConfig, BurstEncoderConfig, PhaseEncoderConfig))
    if isinstance(encoder, PopulationEncoderConfig):
        physical = isinstance(encoder.output, PoissonEncoderConfig)
        if encoder.sigmas is not None:
            validate_shape(
                encoder.sigmas, (input_config.features, encoder.centers.size), name="sigmas"
            )
    if physical or input_config.events is not None:
        _, _, duration = physical_window(count, settings.timestep_ms)
        if input_config.events is not None and any(
            event.time_ms >= duration for event in input_config.events
        ):
            raise ConfigurationError(
                f"event time_ms must lie in the half-open window [0, {duration})"
            )
    if input_config.kind in {"events", "samples"}:
        return 2 * input_config.features
    if isinstance(encoder, PopulationEncoderConfig):
        return input_config.features * int(encoder.centers.size)
    return input_config.features


def input_metadata(
    encoder: EncoderConfig, input_config: InputConfig, settings: SimulationSettings
) -> dict[str, object]:
    """Describe known source features, encoded identities, and optional physical time."""
    width = validate_encoding_input(encoder, input_config, settings)
    channels: list[dict[str, object]] = []
    for feature in range(input_config.features):
        if input_config.kind in {"events", "samples"}:
            for polarity in ("ON", "OFF"):
                channels.append(
                    {
                        "index": len(channels),
                        "label": f"feature[{feature}].{polarity}",
                        "feature": feature,
                        "polarity": polarity,
                    }
                )
        elif isinstance(encoder, PopulationEncoderConfig):
            for center_index, center in enumerate(encoder.centers):
                sigma = (
                    encoder.sigma
                    if encoder.sigmas is None
                    else float(encoder.sigmas[feature, center_index])
                )
                channels.append(
                    {
                        "index": len(channels),
                        "label": f"feature[{feature}].center[{center_index}]",
                        "feature": feature,
                        "center_index": center_index,
                        "center": float(center),
                        "sigma": sigma,
                    }
                )
        else:
            direct = input_config.spikes is not None
            channels.append(
                {
                    "index": feature,
                    "label": f"{'channel' if direct else 'feature'}[{feature}]",
                    "feature": None if direct else feature,
                }
            )
    metadata: dict[str, object] = {
        "input_kind": input_config.kind,
        "raw_feature_count": None if input_config.spikes is not None else input_config.features,
        "encoded_channel_count": width,
        "channel_map": channels,
        "timestep_ms": settings.timestep_ms,
        "duration_ms": None
        if settings.timestep_ms is None
        else settings.timesteps * settings.timestep_ms,
    }
    if input_config.samples is not None:
        metadata["row_alignment"] = "row k: samples[k] -> samples[k+1] (no leading silent row)"
    return metadata


def encoder_to_dict(encoder: EncoderConfig) -> dict[str, object]:
    """Serialize effective representation and temporal-stage settings separately."""
    result: dict[str, object] = {}
    for descriptor in fields(encoder):
        value = getattr(encoder, descriptor.name)
        if descriptor.name == "output":
            stage = encoder_to_dict(value)
            allowed = _POPULATION_OUTPUT_FIELDS[value.type]
            result["output"] = {key: item for key, item in stage.items() if key in allowed}
        elif isinstance(value, np.ndarray):
            result[descriptor.name] = value.tolist()
        elif isinstance(value, StrEnum):
            result[descriptor.name] = value.value
        elif value is not None or descriptor.name == "max_expected_value":
            result[descriptor.name] = value
    return result


def encoder_seed(encoder: EncoderConfig) -> int | None:
    """Return the initial local RNG seed, including a population's temporal stage."""
    if isinstance(encoder, PopulationEncoderConfig):
        return encoder_seed(encoder.output)
    return encoder.seed if isinstance(encoder, (RateEncoderConfig, PoissonEncoderConfig)) else None


def read_config(path: str | os.PathLike[str]) -> dict[str, object]:
    """Read TOML before resolving explicit CLI overrides and typed validation."""
    source = Path(path)
    try:
        with source.open("rb") as config_file:
            return tomllib.load(config_file)
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as error:
        raise ConfigurationError(f"{source}: invalid TOML: {error}") from error
    except OSError as error:
        raise ConfigurationError(f"{source}: unable to read configuration: {error}") from error


def load_config(path: str | os.PathLike[str]) -> SimulationConfig:
    """Load and validate a complete simulation configuration with source context."""
    document = read_config(path)
    try:
        return parse_config(document)
    except SpikeLabSNNError as error:
        raise ConfigurationError(f"{path}: {error}") from error


def parse_config(document: dict[str, object]) -> SimulationConfig:
    """Validate a complete effective document; derived metadata is recomputed."""
    _reject_unknown(
        document, {"simulation", "input", "encoder", "network", "output", "input_metadata"}, "root"
    )
    return _with_field_context(
        "input",
        SimulationConfig,
        parse_settings(_table(document, "simulation")),
        parse_input(_table(document, "input")),
        parse_encoder(_table(document, "encoder")),
        _network_config(_table(document, "network")),
        _output_config(_table(document, "output")),
    )


def parse_settings(table: dict[str, object]) -> SimulationSettings:
    """Parse step count and an optional physical resolution."""
    _reject_unknown(table, {"timesteps", "timestep_ms"}, "simulation")
    return _with_field_context(
        "simulation",
        SimulationSettings,
        _required(table, "timesteps", "simulation"),
        table.get("timestep_ms"),
    )


def parse_input(table: dict[str, object]) -> InputConfig:
    """Parse exactly one tagged payload, including strictly typed signed events."""
    _reject_unknown(table, {"values", "samples", "events", "spikes", "channel_count"}, "input")
    parameters = dict(table)
    if "events" in parameters:
        raw_events = parameters["events"]
        if not isinstance(raw_events, (list, tuple)):
            raise ConfigurationError("input.events must be an array of records")
        events: list[SpikeEvent] = []
        for index, raw in enumerate(raw_events):
            context = f"input.events[{index}]"
            if not isinstance(raw, dict):
                raise ConfigurationError(f"{context} must be an event record")
            _reject_unknown(raw, {"time_ms", "channel", "polarity"}, context)
            events.append(
                _with_field_context(
                    context,
                    SpikeEvent,
                    _required(raw, "time_ms", context),
                    _required(raw, "channel", context),
                    _required(raw, "polarity", context),
                )
            )
        parameters["events"] = tuple(events)
    return _with_field_context("input", InputConfig, **parameters)


_POPULATION_OUTPUT_FIELDS = {
    EncoderType.LINEAR_LATENCY: {"type", "zero_policy"},
    EncoderType.RATE: {"type", "seed"},
    EncoderType.POISSON: {"type", "seed", "max_rate_hz"},
}
_ENCODER_CLASSES: dict[EncoderType, type[EncoderConfig]] = {
    EncoderType.RATE: RateEncoderConfig,
    EncoderType.LINEAR_LATENCY: LinearLatencyEncoderConfig,
    EncoderType.RECIPROCAL_LATENCY: ReciprocalLatencyEncoderConfig,
    EncoderType.DIRECT: DirectEncoderConfig,
    EncoderType.DELTA: DeltaEncoderConfig,
    EncoderType.POISSON: PoissonEncoderConfig,
    EncoderType.POPULATION: PopulationEncoderConfig,
    EncoderType.RANK_ORDER: RankOrderEncoderConfig,
    EncoderType.BURST: BurstEncoderConfig,
    EncoderType.PHASE: PhaseEncoderConfig,
}


def parse_encoder(table: dict[str, object]) -> EncoderConfig:
    """Parse only settings applicable to the selected concrete encoder."""
    mode = _with_field_context(
        "encoder.type", _enum_value, _required(table, "type", "encoder"), EncoderType, name="type"
    )
    constructor: Callable[..., EncoderConfig] = _ENCODER_CLASSES[mode]
    descriptors = fields(_ENCODER_CLASSES[mode])
    allowed = {descriptor.name for descriptor in descriptors}
    _reject_unknown(table, allowed, "encoder")
    parameters = {key: value for key, value in table.items() if key != "type"}
    if mode is EncoderType.POPULATION:
        for name in ("sigma", "sigmas"):
            if name in parameters and parameters[name] is None:
                raise ConfigurationError(f"encoder.{name} must be supplied as a numeric width")
        output = _table(table, "output")
        output_mode = _enum_value(
            _required(output, "type", "encoder.output"), EncoderType, name="output.type"
        )
        if output_mode not in _POPULATION_OUTPUT_FIELDS:
            raise ConfigurationError("encoder.output.type must be linear_latency, rate, or poisson")
        _reject_unknown(output, _POPULATION_OUTPUT_FIELDS[output_mode], "encoder.output")
        parameters["output"] = parse_encoder(output)
    for descriptor in descriptors:
        if (
            descriptor.init
            and descriptor.default is MISSING
            and descriptor.default_factory is MISSING
        ):
            _required(parameters, descriptor.name, "encoder")
    return _with_field_context("encoder", constructor, **parameters)


def _network_config(table: dict[str, object]) -> DenseLIFNetwork:
    allowed = {"weights", "threshold", "beta", "reset_mode", "initial_membrane"}
    _reject_unknown(table, allowed, "network")
    return _with_field_context(
        "network",
        DenseLIFNetwork,
        **{key: _required(table, key, "network") for key in sorted(allowed)},
    )


def _output_config(table: dict[str, object]) -> OutputConfig:
    allowed = {"directory", "save_json", "save_npz", "save_plots"}
    _reject_unknown(table, allowed, "output")
    return _with_field_context(
        "output",
        OutputConfig,
        directory=_path_value(_required(table, "directory", "output"), name="directory"),
        save_json=_required(table, "save_json", "output"),
        save_npz=_required(table, "save_npz", "output"),
        save_plots=_required(table, "save_plots", "output"),
    )


def _table(document: dict[str, object], name: str) -> dict[str, object]:
    value = _required(document, name, "root")
    if not isinstance(value, dict):
        raise ConfigurationError(f"field '{name}' must be a table")
    return value


def _required(table: dict[str, object], name: str, section: str) -> object:
    try:
        return table[name]
    except KeyError as error:
        field_name = name if section == "root" else f"{section}.{name}"
        raise ConfigurationError(f"missing required field '{field_name}'") from error


def _reject_unknown(table: dict[str, object], allowed: set[str], section: str) -> None:
    unknown = table.keys() - allowed
    if unknown:
        name = sorted(unknown)[0]
        field_name = name if section == "root" else f"{section}.{name}"
        raise ConfigurationError(f"unknown field '{field_name}'")


def _with_field_context(
    field_name: str, function: Callable[..., ReturnT], *args: object, **kwargs: object
) -> ReturnT:
    try:
        return function(*args, **kwargs)
    except SpikeLabSNNError as error:
        raise ConfigurationError(f"field '{field_name}': {error}") from error


def _enum_value(value: object, enum_type: type[EnumT], *, name: str) -> EnumT:
    supported = ", ".join(item.value for item in enum_type)
    if not isinstance(value, str):
        raise ConfigurationError(f"{name} must be one of {supported}; got {value!r}")
    try:
        return enum_type(value)
    except ValueError as error:
        raise ConfigurationError(f"{name} must be one of {supported}; got {value!r}") from error


def _numeric_array(value: object, *, name: str, ndim: int) -> NDArrayFloat:
    _reject_boolean_numbers(value, name=name)
    try:
        array = np.asarray(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ConfigurationError(f"{name} must be a rectangular array of real numbers") from error
    if array.dtype.kind not in "iuf":
        raise ConfigurationError(f"{name} must contain only real numbers, not booleans or strings")
    return as_float_array(array, name=name, ndim=ndim)


def _reject_boolean_numbers(value: object, *, name: str) -> None:
    if isinstance(value, (bool, np.bool_)):
        raise ConfigurationError(f"{name} must contain real numbers, not booleans")
    if isinstance(value, (list, tuple)):
        for item in value:
            _reject_boolean_numbers(item, name=name)


def _non_negative_integer(value: object, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ConfigurationError(f"{name} must be a non-negative integer; got {value!r}")
    return int(value)


def _require_boolean(value: object, *, name: str) -> None:
    if not isinstance(value, bool):
        raise ConfigurationError(f"{name} must be a boolean; got {type(value).__name__}")


def _path_value(value: object, *, name: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ConfigurationError(f"{name} must be a non-empty path string")
    return Path(value)


__all__ = [
    "BurstEncoderConfig",
    "DeltaEncoderConfig",
    "DirectEncoderConfig",
    "EncoderConfig",
    "EncoderType",
    "InferenceConfig",
    "InputConfig",
    "LinearLatencyEncoderConfig",
    "OutputConfig",
    "PhaseEncoderConfig",
    "PoissonEncoderConfig",
    "PopulationEncoderConfig",
    "PopulationOutputConfig",
    "RankOrderEncoderConfig",
    "RateEncoderConfig",
    "ReciprocalLatencyEncoderConfig",
    "SimulationConfig",
    "SimulationSettings",
    "TrainingConfig",
    "encoder_seed",
    "encoder_to_dict",
    "input_metadata",
    "load_config",
    "load_inference_config",
    "load_training_config",
    "parse_config",
    "parse_encoder",
    "parse_inference_config",
    "parse_input",
    "parse_settings",
    "parse_training_config",
    "read_config",
    "validate_encoding_input",
]
