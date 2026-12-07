"""Simulation result persistence using JSON, NPZ, and optional CSV files."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from typing import cast
from zipfile import BadZipFile
from zlib import error as ZlibError

import numpy as np
from numpy.typing import NDArray

from spikelab_snn import __version__
from spikelab_snn.decoding import FirstSpikeDecoder, SpikeCountDecoder
from spikelab_snn.exceptions import ConfigurationError, SerializationError, ShapeError
from spikelab_snn.network import DenseLIFNetwork, TwoLayerNetwork
from spikelab_snn.types import NDArrayFloat, ResetMode, SimulationResult, SpikeArray

TraceArray = NDArray[np.generic]

_TRACE_NAMES = (
    "input_spikes",
    "synaptic_current",
    "membrane_pre_reset",
    "output_spikes",
    "membrane_post_reset",
)
_CSV_NAMES = (
    "input_spikes",
    "output_spikes",
    "membrane_pre_reset",
    "membrane_post_reset",
)


@dataclass(frozen=True, slots=True)
class ArtifactPaths:
    """Paths written for one serialized simulation result."""

    summary: Path | None
    traces: Path | None
    csv: tuple[Path, ...]


def allocate_run_directory(directory: str | os.PathLike[str]) -> Path:
    """Atomically allocate an epoch-prefixed sibling for one CLI run."""
    requested = Path(directory)
    if not requested.name:
        raise SerializationError("artifact directory must include a run name")

    parent = requested.parent
    try:
        parent.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise SerializationError(f"unable to prepare artifact parent {parent}: {error}") from error

    epoch_ns = time.time_ns()
    while True:
        run_directory = parent / f"{epoch_ns}-{requested.name}"
        try:
            run_directory.mkdir()
        except FileExistsError:
            epoch_ns += 1
            continue
        except OSError as error:
            raise SerializationError(
                f"unable to allocate artifact directory {run_directory}: {error}"
            ) from error
        return run_directory


def save_result(
    result: SimulationResult,
    directory: str | os.PathLike[str],
    *,
    configuration: Mapping[str, object],
    seed: int | None = None,
    save_json: bool = True,
    save_npz: bool = True,
    save_csv: bool = False,
    force: bool = False,
) -> ArtifactPaths:
    """Save selected result artifacts without overwriting unless ``force`` is true."""
    for name, value in (
        ("save_json", save_json),
        ("save_npz", save_npz),
        ("save_csv", save_csv),
        ("force", force),
    ):
        if not isinstance(value, bool):
            raise SerializationError(f"{name} must be a boolean")
    if not (save_json or save_npz or save_csv):
        raise SerializationError("at least one output format must be enabled")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0):
        raise SerializationError(f"seed must be a non-negative integer or None; got {seed!r}")

    traces = _validated_traces(result)
    summary = _summary(result, configuration, None if seed is None else int(seed))
    try:
        summary_text = json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n"
    except (TypeError, ValueError) as error:
        raise SerializationError(f"configuration is not JSON serializable: {error}") from error

    output_directory = Path(directory)
    summary_path = output_directory / "summary.json" if save_json else None
    traces_path = output_directory / "traces.npz" if save_npz else None
    csv_paths = tuple(output_directory / f"{name}.csv" for name in _CSV_NAMES) if save_csv else ()
    targets = tuple(path for path in (summary_path, traces_path, *csv_paths) if path is not None)
    existing = tuple(path for path in targets if path.exists())
    if existing and not force:
        names = ", ".join(str(path) for path in existing)
        raise SerializationError(f"refusing to overwrite existing artifact(s): {names}")

    try:
        output_directory.mkdir(parents=True, exist_ok=True)
        if summary_path is not None:
            summary_path.write_text(summary_text, encoding="utf-8")
        if traces_path is not None:
            np.savez(
                traces_path,
                input_spikes=traces["input_spikes"],
                synaptic_current=traces["synaptic_current"],
                membrane_pre_reset=traces["membrane_pre_reset"],
                output_spikes=traces["output_spikes"],
                membrane_post_reset=traces["membrane_post_reset"],
            )
        for path in csv_paths:
            name = path.stem
            values = traces[name]
            if values.dtype == np.bool_:
                np.savetxt(path, values, delimiter=",", fmt="%d")
            else:
                np.savetxt(path, values, delimiter=",", fmt="%.17g")
    except (OSError, ValueError) as error:
        raise SerializationError(
            f"unable to write artifacts in {output_directory}: {error}"
        ) from error

    return ArtifactPaths(summary=summary_path, traces=traces_path, csv=csv_paths)


def load_result(directory: str | os.PathLike[str]) -> SimulationResult:
    """Load and validate ``summary.json`` and ``traces.npz`` from a result directory."""
    artifact_directory = Path(directory)
    summary_path = artifact_directory / "summary.json"
    traces_path = artifact_directory / "traces.npz"

    try:
        summary_value = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise SerializationError(f"unable to load {summary_path}: {error}") from error
    if not isinstance(summary_value, dict):
        raise SerializationError(f"{summary_path} must contain a JSON object")
    summary = cast(dict[str, object], summary_value)

    try:
        with np.load(traces_path, allow_pickle=False) as archive:
            missing = set(_TRACE_NAMES) - set(archive.files)
            unknown = set(archive.files) - set(_TRACE_NAMES)
            if missing:
                raise SerializationError(
                    f"{traces_path} is missing trace array(s): {', '.join(sorted(missing))}"
                )
            if unknown:
                raise SerializationError(
                    f"{traces_path} contains unknown trace array(s): {', '.join(sorted(unknown))}"
                )
            traces = {name: np.array(archive[name], copy=True) for name in _TRACE_NAMES}
    except SerializationError:
        raise
    except (OSError, ValueError) as error:
        raise SerializationError(f"unable to load {traces_path}: {error}") from error

    validated = _validated_trace_mapping(traces)
    _validate_summary(summary, validated, summary_path)
    return SimulationResult(
        input_spikes=cast(SpikeArray, validated["input_spikes"]),
        synaptic_current=cast(NDArrayFloat, validated["synaptic_current"]),
        membrane_pre_reset=cast(NDArrayFloat, validated["membrane_pre_reset"]),
        output_spikes=cast(SpikeArray, validated["output_spikes"]),
        membrane_post_reset=cast(NDArrayFloat, validated["membrane_post_reset"]),
        metadata=summary,
    )


def _summary(
    result: SimulationResult,
    configuration: Mapping[str, object],
    seed: int | None,
) -> dict[str, object]:
    counts = SpikeCountDecoder().decode(result.output_spikes)
    first_spikes = FirstSpikeDecoder().decode(result.output_spikes)
    return {
        "configuration": dict(configuration),
        "seed": seed,
        "shapes": {name: list(getattr(result, name).shape) for name in _TRACE_NAMES},
        "spike_counts": list(counts.counts),
        "first_spike_times": list(first_spikes.first_spikes),
        "package_version": __version__,
    }


def _validated_traces(result: SimulationResult) -> dict[str, TraceArray]:
    traces = {name: getattr(result, name) for name in _TRACE_NAMES}
    return _validated_trace_mapping(traces)


def _validated_trace_mapping(
    traces: Mapping[str, TraceArray],
) -> dict[str, TraceArray]:
    input_spikes = traces["input_spikes"]
    output_spikes = traces["output_spikes"]
    float_names = ("synaptic_current", "membrane_pre_reset", "membrane_post_reset")

    for name, values in traces.items():
        if values.ndim != 2:
            raise SerializationError(f"{name} must be two-dimensional; got shape {values.shape}")
    for name, values in (("input_spikes", input_spikes), ("output_spikes", output_spikes)):
        if values.dtype != np.bool_:
            raise SerializationError(f"{name} must have dtype bool; got {values.dtype}")
    for name in float_names:
        values = traces[name]
        if values.dtype != np.float64:
            raise SerializationError(f"{name} must have dtype float64; got {values.dtype}")
        if not np.all(np.isfinite(values)):
            raise SerializationError(f"{name} must contain only finite values")

    timesteps = input_spikes.shape[0]
    if timesteps == 0:
        raise SerializationError("trace arrays must contain at least one timestep")
    if input_spikes.shape[1] == 0 or output_spikes.shape[1] == 0:
        raise SerializationError("spike traces must contain at least one feature")
    output_shape = output_spikes.shape
    for name in float_names:
        if traces[name].shape != output_shape:
            raise SerializationError(
                f"{name} has shape {traces[name].shape}; expected {output_shape}"
            )
    if output_spikes.shape[0] != timesteps:
        raise SerializationError(
            "input_spikes and output_spikes must contain the same number of timesteps"
        )
    return dict(traces)


def _validate_summary(
    summary: Mapping[str, object],
    traces: Mapping[str, TraceArray],
    path: Path,
) -> None:
    required = {
        "configuration",
        "seed",
        "shapes",
        "spike_counts",
        "first_spike_times",
        "package_version",
    }
    missing = required - summary.keys()
    if missing:
        raise SerializationError(f"{path} is missing field(s): {', '.join(sorted(missing))}")
    if not isinstance(summary["configuration"], dict):
        raise SerializationError(f"{path}: configuration must be a JSON object")
    if not isinstance(summary["package_version"], str):
        raise SerializationError(f"{path}: package_version must be a string")
    seed = summary["seed"]
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or seed < 0):
        raise SerializationError(f"{path}: seed must be a non-negative integer or null")

    expected_shapes = {name: list(values.shape) for name, values in traces.items()}
    if summary["shapes"] != expected_shapes:
        raise SerializationError(f"{path}: shapes do not match traces.npz")
    counts = SpikeCountDecoder().decode(traces["output_spikes"])
    if summary["spike_counts"] != list(counts.counts):
        raise SerializationError(f"{path}: spike_counts do not match traces.npz")
    first_spikes = FirstSpikeDecoder().decode(traces["output_spikes"])
    if summary["first_spike_times"] != list(first_spikes.first_spikes):
        raise SerializationError(f"{path}: first_spike_times do not match traces.npz")


@dataclass(frozen=True, slots=True)
class ModelPaths:
    """Paths to the separate inference model, not a simulation result."""

    metadata: Path
    parameters: Path


_MODEL_ARRAY_FIELDS = ("weights", "threshold", "beta", "initial_membrane")
_MODEL_CONVENTIONS = {
    "format": "spikelab-snn-two-layer-model",
    "layer_order": "hidden_then_output",
    "reset_mode": "soft",
    "initial_state": "per_sequence",
    "dtype": "float64",
}


def save_model(
    network: TwoLayerNetwork, directory: str | os.PathLike[str], *, force: bool = False
) -> ModelPaths:
    """Save lossless inference parameters, requiring explicit overwrite permission."""
    if not isinstance(force, bool):
        raise SerializationError("force must be a boolean")
    if not isinstance(network, TwoLayerNetwork):
        raise SerializationError("network must be a TwoLayerNetwork")
    arrays = {
        f"{name}_{field}": getattr(layer, field)
        for name, layer in (("hidden", network.hidden), ("output", network.output))
        for field in _MODEL_ARRAY_FIELDS
    }
    metadata = {
        **_MODEL_CONVENTIONS,
        "schema_version": 1,
        "package_version": __version__,
        "dimensions": {
            "input": network.hidden.weights.shape[1],
            "hidden": network.hidden.weights.shape[0],
            "output": network.output.weights.shape[0],
        },
    }
    _model_network(metadata, arrays)
    text = json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + "\n"
    root = Path(directory)
    paths = ModelPaths(root / "model.json", root / "parameters.npz")
    for path in (paths.metadata, paths.parameters):
        if path.exists() and not force:
            raise SerializationError(f"refusing to overwrite existing artifact: {path}")
    try:
        root.mkdir(parents=True, exist_ok=True)
        paths.metadata.write_text(text, encoding="utf-8")
        np.savez(paths.parameters, **arrays)
    except (OSError, ValueError) as error:
        raise SerializationError(f"unable to write model in {root}: {error}") from error
    return paths


def _unique_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> object:
    raise ValueError(f"non-finite JSON token: {value}")


def load_model(directory: str | os.PathLike[str]) -> TwoLayerNetwork:
    """Validate and load an inference-only model without reading training evidence."""
    root = Path(directory)
    try:
        metadata = json.loads(
            (root / "model.json").read_text(encoding="utf-8"),
            object_pairs_hook=_unique_json_object,
            parse_constant=_reject_json_constant,
        )
        loaded = np.load(root / "parameters.npz", allow_pickle=False)
        if not isinstance(loaded, np.lib.npyio.NpzFile):
            raise ValueError("parameters.npz must be an NPZ archive")
        with loaded as archive:
            names = {
                f"{layer}_{field}"
                for layer in ("hidden", "output")
                for field in _MODEL_ARRAY_FIELDS
            }
            if len(archive.files) != len(names) or set(archive.files) != names:
                raise ValueError("parameters.npz must contain exactly the eight model arrays")
            arrays = {name: archive[name] for name in names}
        return _model_network(metadata, arrays)
    except SerializationError:
        raise
    except (
        OSError,
        ValueError,
        TypeError,
        UnicodeError,
        EOFError,
        BadZipFile,
        RuntimeError,
        ZlibError,
    ) as error:
        raise SerializationError(f"unable to load model in {root}: {error}") from error


def _model_network(metadata: object, arrays: Mapping[str, TraceArray]) -> TwoLayerNetwork:
    if not isinstance(metadata, dict) or set(metadata) != {
        *_MODEL_CONVENTIONS,
        "schema_version",
        "package_version",
        "dimensions",
    }:
        raise SerializationError("model.json must contain exactly the model metadata fields")
    for key, expected in _MODEL_CONVENTIONS.items():
        if metadata[key] != expected:
            raise SerializationError(f"model {key} must be {expected!r}")
    version = metadata["schema_version"]
    if type(version) is not int or version != 1:
        raise SerializationError("unsupported model schema_version; expected integer 1")
    if not isinstance(metadata["package_version"], str) or not metadata["package_version"].strip():
        raise SerializationError("model package_version must be a nonempty string")
    dimensions = metadata["dimensions"]
    if not isinstance(dimensions, dict) or set(dimensions) != {"input", "hidden", "output"}:
        raise SerializationError("model dimensions must contain input, hidden, output")
    if any(type(value) is not int or value <= 0 for value in dimensions.values()):
        raise SerializationError("model dimensions must be positive non-Boolean integers")
    layers = []
    for name, input_name in (("hidden", "input"), ("output", "hidden")):
        width = dimensions[name]
        for field in _MODEL_ARRAY_FIELDS:
            key = f"{name}_{field}"
            array = arrays[key]
            if not isinstance(array, np.ndarray):
                raise SerializationError(f"{key} must be a NumPy array")
            shape = (width, dimensions[input_name]) if field == "weights" else (width,)
            if array.dtype.kind != "f" or array.dtype.itemsize != 8:
                raise SerializationError(f"{key} must have float64 dtype")
            if array.shape != shape:
                raise SerializationError(f"{key} must have shape {shape}; got {array.shape}")
            if not np.all(np.isfinite(array)):
                raise SerializationError(f"{key} must contain finite values")
        try:
            layers.append(
                DenseLIFNetwork(
                    weights=cast(NDArrayFloat, arrays[f"{name}_weights"]),
                    threshold=cast(NDArrayFloat, arrays[f"{name}_threshold"]),
                    beta=cast(NDArrayFloat, arrays[f"{name}_beta"]),
                    initial_membrane=cast(NDArrayFloat, arrays[f"{name}_initial_membrane"]),
                    reset_mode=ResetMode.SOFT,
                )
            )
        except (ConfigurationError, ShapeError) as error:
            raise SerializationError(f"invalid {name} model settings: {error}") from error
    return TwoLayerNetwork(hidden=layers[0], output=layers[1])


__all__ = [
    "ArtifactPaths",
    "ModelPaths",
    "allocate_run_directory",
    "load_model",
    "load_result",
    "save_model",
    "save_result",
]
