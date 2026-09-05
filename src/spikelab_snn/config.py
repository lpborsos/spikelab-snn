"""Immutable simulation configuration and TOML loading."""

from __future__ import annotations

import os
import tomllib
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from numbers import Integral, Real
from pathlib import Path
from typing import TypeAlias, TypeVar

import numpy as np

from spikelab_snn.encoding.latency import NonPositivePolicy, OutOfRangePolicy, ZeroPolicy
from spikelab_snn.exceptions import ConfigurationError, SpikeLabSNNError
from spikelab_snn.network import DenseLIFNetwork
from spikelab_snn.types import NDArrayFloat
from spikelab_snn.validation import (
    as_float_array,
    validate_expected_range,
    validate_timesteps,
)

EnumT = TypeVar("EnumT", bound=StrEnum)

ReturnT = TypeVar("ReturnT")


class EncoderType(StrEnum):
    """Encoder implementations supported by TOML configuration."""

    RATE = "rate"
    LINEAR_LATENCY = "linear_latency"
    RECIPROCAL_LATENCY = "reciprocal_latency"


@dataclass(frozen=True, slots=True)
class SimulationSettings:
    """Settings controlling one simulation run."""

    timesteps: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "timesteps", validate_timesteps(self.timesteps))


@dataclass(frozen=True, slots=True)
class InputConfig:
    """Static values supplied to the configured encoder."""

    values: NDArrayFloat

    def __post_init__(self) -> None:
        values = as_float_array(self.values, name="values", ndim=1)
        if values.size == 0:
            raise ConfigurationError("values must contain at least one input feature")
        values.flags.writeable = False
        object.__setattr__(self, "values", values)


@dataclass(frozen=True, slots=True)
class RateEncoderConfig:
    """Validated settings for Bernoulli rate encoding."""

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
                _positive_float(self.max_expected_value, name="max_expected_value"),
            )
        _require_boolean(self.clip, name="clip")


@dataclass(frozen=True, slots=True)
class LinearLatencyEncoderConfig:
    """Validated settings for linear latency encoding."""

    zero_policy: ZeroPolicy = ZeroPolicy.NONE
    min_expected_value: float = 0.0
    max_expected_value: float = 1.0
    type: EncoderType = field(default=EncoderType.LINEAR_LATENCY, init=False)

    def __post_init__(self) -> None:
        lower, upper = validate_expected_range(self.min_expected_value, self.max_expected_value)
        object.__setattr__(self, "min_expected_value", lower)
        object.__setattr__(self, "max_expected_value", upper)
        object.__setattr__(
            self,
            "zero_policy",
            _enum_value(self.zero_policy, ZeroPolicy, name="zero_policy"),
        )


@dataclass(frozen=True, slots=True)
class ReciprocalLatencyEncoderConfig:
    """Validated settings for reciprocal latency encoding."""

    scale: float
    out_of_range: OutOfRangePolicy = OutOfRangePolicy.ERROR
    non_positive: NonPositivePolicy = NonPositivePolicy.NO_SPIKE
    type: EncoderType = field(default=EncoderType.RECIPROCAL_LATENCY, init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "scale", _positive_float(self.scale, name="scale"))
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


EncoderConfig: TypeAlias = (
    RateEncoderConfig | LinearLatencyEncoderConfig | ReciprocalLatencyEncoderConfig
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
    """Complete validated configuration for one encoded simulation."""

    simulation: SimulationSettings
    input: InputConfig
    encoder: EncoderConfig
    network: DenseLIFNetwork
    output: OutputConfig

    def __post_init__(self) -> None:
        input_features = self.input.values.size
        network_features = self.network.weights.shape[1]
        if input_features != network_features:
            raise ConfigurationError(
                "input.values length must match network.weights input dimension; "
                f"got {input_features} and {network_features}"
            )

    def as_dict(self) -> dict[str, object]:
        """Return the complete configuration as JSON-compatible values."""
        encoder: dict[str, object] = {"type": self.encoder.type.value}
        if isinstance(self.encoder, RateEncoderConfig):
            encoder.update(
                {
                    "seed": self.encoder.seed,
                    "max_expected_value": self.encoder.max_expected_value,
                    "clip": self.encoder.clip,
                }
            )
        elif isinstance(self.encoder, LinearLatencyEncoderConfig):
            encoder.update(
                {
                    "zero_policy": self.encoder.zero_policy.value,
                    "min_expected_value": self.encoder.min_expected_value,
                    "max_expected_value": self.encoder.max_expected_value,
                }
            )
        else:
            encoder.update(
                {
                    "scale": self.encoder.scale,
                    "out_of_range": self.encoder.out_of_range.value,
                    "non_positive": self.encoder.non_positive.value,
                }
            )

        return {
            "simulation": {"timesteps": self.simulation.timesteps},
            "input": {"values": self.input.values.tolist()},
            "encoder": encoder,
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


def load_config(path: str | os.PathLike[str]) -> SimulationConfig:
    """Load and validate a complete simulation configuration from ``path``."""
    source = Path(path)
    try:
        with source.open("rb") as config_file:
            document = tomllib.load(config_file)
    except tomllib.TOMLDecodeError as error:
        raise ConfigurationError(f"{source}: invalid TOML: {error}") from error
    except OSError as error:
        raise ConfigurationError(f"{source}: unable to read configuration: {error}") from error

    try:
        return _parse_document(document)
    except ConfigurationError as error:
        raise ConfigurationError(f"{source}: {error}") from error


def _parse_document(document: dict[str, object]) -> SimulationConfig:
    _reject_unknown(document, {"simulation", "input", "encoder", "network", "output"}, "root")
    simulation = _simulation_settings(_table(document, "simulation"))
    input_config = _input_config(_table(document, "input"))
    encoder = _encoder_config(_table(document, "encoder"))
    network = _network_config(_table(document, "network"))
    output = _output_config(_table(document, "output"))
    return _with_field_context(
        "input.values",
        SimulationConfig,
        simulation,
        input_config,
        encoder,
        network,
        output,
    )


def _simulation_settings(table: dict[str, object]) -> SimulationSettings:
    _reject_unknown(table, {"timesteps"}, "simulation")
    return _with_field_context(
        "simulation.timesteps", SimulationSettings, _required(table, "timesteps", "simulation")
    )


def _input_config(table: dict[str, object]) -> InputConfig:
    _reject_unknown(table, {"values"}, "input")
    return _with_field_context("input.values", InputConfig, _required(table, "values", "input"))


def _encoder_config(table: dict[str, object]) -> EncoderConfig:
    raw_type = _required(table, "type", "encoder")
    encoder_type = _with_field_context(
        "encoder.type", _enum_value, raw_type, EncoderType, name="type"
    )

    if encoder_type is EncoderType.RATE:
        allowed = {"type", "seed", "max_expected_value", "clip"}
        _reject_unknown(table, allowed, "encoder")
        return _with_field_context(
            "encoder",
            RateEncoderConfig,
            seed=_required(table, "seed", "encoder"),
            max_expected_value=table.get("max_expected_value"),
            clip=table.get("clip", False),
        )
    if encoder_type is EncoderType.LINEAR_LATENCY:
        allowed = {"type", "zero_policy", "min_expected_value", "max_expected_value"}
        _reject_unknown(table, allowed, "encoder")
        return _with_field_context(
            "encoder",
            LinearLatencyEncoderConfig,
            zero_policy=table.get("zero_policy", ZeroPolicy.NONE),
            min_expected_value=table.get("min_expected_value", 0.0),
            max_expected_value=table.get("max_expected_value", 1.0),
        )

    _reject_unknown(table, {"type", "scale", "out_of_range", "non_positive"}, "encoder")
    return _with_field_context(
        "encoder",
        ReciprocalLatencyEncoderConfig,
        scale=_required(table, "scale", "encoder"),
        out_of_range=table.get("out_of_range", OutOfRangePolicy.ERROR),
        non_positive=table.get("non_positive", NonPositivePolicy.NO_SPIKE),
    )


def _network_config(table: dict[str, object]) -> DenseLIFNetwork:
    fields = {"weights", "threshold", "beta", "reset_mode", "initial_membrane"}
    _reject_unknown(table, fields, "network")
    return _with_field_context(
        "network",
        DenseLIFNetwork,
        weights=_required(table, "weights", "network"),
        threshold=_required(table, "threshold", "network"),
        beta=_required(table, "beta", "network"),
        reset_mode=_required(table, "reset_mode", "network"),
        initial_membrane=_required(table, "initial_membrane", "network"),
    )


def _output_config(table: dict[str, object]) -> OutputConfig:
    fields = {"directory", "save_json", "save_npz", "save_plots"}
    _reject_unknown(table, fields, "output")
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


def _required(table: dict[str, object], field: str, section: str) -> object:
    try:
        return table[field]
    except KeyError as error:
        name = field if section == "root" else f"{section}.{field}"
        raise ConfigurationError(f"missing required field '{name}'") from error


def _reject_unknown(table: dict[str, object], allowed: set[str], section: str) -> None:
    unknown = table.keys() - allowed
    if unknown:
        field = sorted(unknown)[0]
        name = field if section == "root" else f"{section}.{field}"
        raise ConfigurationError(f"unknown field '{name}'")


def _with_field_context(
    field: str,
    function: Callable[..., ReturnT],
    *args: object,
    **kwargs: object,
) -> ReturnT:
    try:
        return function(*args, **kwargs)
    except SpikeLabSNNError as error:
        raise ConfigurationError(f"field '{field}': {error}") from error


def _enum_value(value: object, enum_type: type[EnumT], *, name: str) -> EnumT:
    supported = ", ".join(item.value for item in enum_type)
    if not isinstance(value, str):
        raise ConfigurationError(f"{name} must be one of {supported}; got {value!r}")
    try:
        return enum_type(value)
    except ValueError as error:
        raise ConfigurationError(f"{name} must be one of {supported}; got {value!r}") from error


def _positive_float(value: object, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ConfigurationError(f"{name} must be finite and greater than zero; got {value!r}")
    normalized = float(value)
    if not np.isfinite(normalized) or normalized <= 0:
        raise ConfigurationError(f"{name} must be finite and greater than zero; got {value!r}")
    return normalized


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
    "EncoderConfig",
    "EncoderType",
    "InputConfig",
    "LinearLatencyEncoderConfig",
    "OutputConfig",
    "RateEncoderConfig",
    "ReciprocalLatencyEncoderConfig",
    "SimulationConfig",
    "SimulationSettings",
    "load_config",
]
