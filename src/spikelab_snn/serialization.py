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

import numpy as np
from numpy.typing import NDArray

from spikelab_snn import __version__
from spikelab_snn.decoding import FirstSpikeDecoder, SpikeCountDecoder
from spikelab_snn.exceptions import SerializationError
from spikelab_snn.types import NDArrayFloat, SimulationResult, SpikeArray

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


__all__ = ["ArtifactPaths", "allocate_run_directory", "load_result", "save_result"]
