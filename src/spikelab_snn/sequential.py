"""Sequential dataset orchestration for configured CLI simulations."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import TextIO, cast

import numpy as np

from spikelab_snn import __version__
from spikelab_snn.config import (
    InputConfig,
    SimulationConfig,
    encoder_seed,
    encoder_to_dict,
    parse_input,
)
from spikelab_snn.configured import build_encoder, encode_input
from spikelab_snn.decoding import FirstSpikeDecoder, SpikeCountDecoder
from spikelab_snn.exceptions import ConfigurationError, SerializationError, SpikeLabSNNError
from spikelab_snn.serialization import allocate_run_directory, save_result
from spikelab_snn.simulation import simulate
from spikelab_snn.types import SimulationResult, SpikeArray

_MANIFEST_FORMAT = "spikelab-snn-sequential-dataset"
_MANIFEST_SCHEMA_VERSION = 1


SampleEmitter = Callable[[Mapping[str, object], SimulationResult], None]


def iter_dataset_inputs(
    *,
    inputs_json: str | None,
    inputs_file: Path | None,
    stdin: TextIO,
    expected_features: int,
) -> Iterator[InputConfig]:
    """Yield typed independent examples from JSON arrays or JSON Lines."""
    if (inputs_json is None) == (inputs_file is None):
        raise ConfigurationError("exactly one of --inputs-json or --inputs-file is required")

    if inputs_json is not None:
        yield from _iter_json_array(
            inputs_json, source="--inputs-json", expected_features=expected_features
        )
        return

    assert inputs_file is not None
    if str(inputs_file) == "-":
        yield from _iter_json_lines(
            stdin, source="standard input", expected_features=expected_features
        )
        return

    if inputs_file.is_dir():
        raise ConfigurationError(f"input path is a directory: {inputs_file}")
    suffix = inputs_file.suffix.lower()
    if suffix not in {".json", ".jsonl"}:
        raise ConfigurationError(f"input path must end in .json or .jsonl; got {inputs_file}")

    try:
        with inputs_file.open(encoding="utf-8") as source_file:
            if suffix == ".json":
                yield from _iter_json_array(
                    source_file.read(), source=str(inputs_file), expected_features=expected_features
                )
            else:
                yield from _iter_json_lines(
                    source_file, source=str(inputs_file), expected_features=expected_features
                )
    except ConfigurationError:
        raise
    except OSError as error:
        raise ConfigurationError(f"unable to read input path {inputs_file}: {error}") from error


def run_sequential_dataset(
    config: SimulationConfig,
    inputs: Iterator[InputConfig],
    *,
    configuration_source: Path,
    save_csv: bool,
    emit_sample: SampleEmitter,
) -> dict[str, object]:
    """Validate and encode every record before simulating or reporting any sample."""
    encoder = build_encoder(config.encoder, config.simulation)
    encoded_samples: list[tuple[InputConfig, SpikeArray]] = []
    for sample_index, input_config in enumerate(inputs):
        try:
            config.validate_input(input_config)
            spikes = encode_input(encoder, input_config, config.simulation.timesteps)
        except SpikeLabSNNError as error:
            raise type(error)(f"sample {sample_index}: {error}") from error
        encoded_samples.append((input_config, spikes))
    if not encoded_samples:
        raise ConfigurationError("dataset must contain at least one input record")
    artifacts_enabled = config.output.save_json or config.output.save_npz or save_csv
    artifact_run = (
        DatasetArtifactRun(
            config,
            configuration_source=configuration_source,
            save_csv=save_csv,
        )
        if artifacts_enabled
        else None
    )

    samples_processed = 0
    aggregate_spikes = 0
    simulation_seconds = 0.0
    try:
        if artifact_run is not None:
            artifact_run.prepare()
        for sample_index, (input_config, input_spikes) in enumerate(encoded_samples):
            started = time.perf_counter()
            result = simulate(input_spikes, config.network)
            duration = time.perf_counter() - started
            report = _sample_report(sample_index, input_config, result, duration, config)
            if artifact_run is not None:
                report["artifact_paths"] = artifact_run.save_sample(
                    sample_index, input_config, result
                )
                artifact_run.append(report)
            emit_sample(report, result)
            samples_processed += 1
            aggregate_spikes += sum(cast(list[int], report["spike_counts"]))
            simulation_seconds += duration

        summary: dict[str, object] = {
            "record_type": "summary",
            "status": "complete",
            "samples_processed": samples_processed,
            "aggregate_output_spike_count": aggregate_spikes,
            "simulation_seconds": simulation_seconds,
        }
        if artifact_run is not None:
            summary["artifact_directory"] = str(artifact_run.directory)
            artifact_run.append(summary)
        return summary
    finally:
        if artifact_run is not None:
            artifact_run.close()


class DatasetArtifactRun:
    """Own one staged, append-only sequential dataset artifact run."""

    def __init__(
        self,
        config: SimulationConfig,
        *,
        configuration_source: Path,
        save_csv: bool,
    ) -> None:
        self._config = config
        self._root = allocate_run_directory(config.output.directory)
        self._configuration_source = configuration_source
        self._save_csv = save_csv
        self._manifest: TextIO | None = None

    @property
    def directory(self) -> Path:
        """Return the allocated directory for this run."""
        return self._root

    def prepare(self) -> None:
        """Create the staged layout and flush the manifest header."""
        root = self._root
        header = {
            "record_type": "manifest",
            "format": _MANIFEST_FORMAT,
            "schema_version": _MANIFEST_SCHEMA_VERSION,
            "status": "incomplete",
            "package_version": __version__,
            "encoder_type": self._config.encoder.type.value,
            "seed": encoder_seed(self._config.encoder),
            "effective_encoder": encoder_to_dict(self._config.encoder),
            "input_metadata": self._config.input_metadata(),
            "configuration_source": str(self._configuration_source),
            "artifact_directory": str(root),
        }
        try:
            (root / "samples").mkdir(parents=True)
            self._manifest = (root / "manifest.jsonl").open("x", encoding="utf-8")
            self.append(header)
        except (OSError, ValueError) as error:
            self.close()
            raise SerializationError(
                f"unable to prepare dataset artifacts in {root}: {error}"
            ) from error

    def save_sample(
        self,
        sample_index: int,
        input_config: InputConfig,
        result: SimulationResult,
    ) -> list[str]:
        """Write one sample through a staging directory and atomically publish it."""
        if sample_index > 999_999:
            raise SerializationError("dataset artifacts support at most 1000000 samples")
        name = f"{sample_index:06d}"
        staging = self._root / "samples" / f".{name}.tmp"
        target = self._root / "samples" / name
        configuration = self._config.as_dict()
        configuration["input"] = input_config.as_dict()
        configuration["input_metadata"] = self._config.input_metadata(input_config)
        try:
            paths = save_result(
                result,
                staging,
                configuration=configuration,
                seed=encoder_seed(self._config.encoder),
                save_json=self._config.output.save_json,
                save_npz=self._config.output.save_npz,
                save_csv=self._save_csv,
            )
            staging.rename(target)
        except SerializationError:
            raise
        except OSError as error:
            raise SerializationError(f"unable to publish sample {sample_index}: {error}") from error

        names = (
            *(("summary.json",) if paths.summary is not None else ()),
            *(("traces.npz",) if paths.traces is not None else ()),
            *(path.name for path in paths.csv),
        )
        return [(Path("samples") / name / filename).as_posix() for filename in names]

    def append(self, record: Mapping[str, object]) -> None:
        """Append and durably flush one manifest record."""
        if self._manifest is None:
            raise SerializationError("dataset manifest is not open")
        try:
            self._manifest.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
            self._manifest.flush()
        except (OSError, TypeError, ValueError) as error:
            raise SerializationError(f"unable to write dataset manifest: {error}") from error

    def close(self) -> None:
        """Close the manifest when it was opened."""
        if self._manifest is not None:
            try:
                self._manifest.close()
            except OSError as error:
                raise SerializationError(f"unable to close dataset manifest: {error}") from error
            finally:
                self._manifest = None


def _iter_json_array(text: str, *, source: str, expected_features: int) -> Iterator[InputConfig]:
    try:
        value = json.loads(text)
    except json.JSONDecodeError as error:
        raise ConfigurationError(f"{source}: malformed JSON: {error}") from error
    if not isinstance(value, list):
        raise ConfigurationError(f"{source}: dataset must be a JSON array")
    for sample_index, record in enumerate(value):
        yield _validated_input(record, sample_index, expected_features, source=source)


def _iter_json_lines(
    lines: TextIO, *, source: str, expected_features: int
) -> Iterator[InputConfig]:
    sample_index = 0
    try:
        for source_line, text in enumerate(lines, start=1):
            if not text.strip():
                continue
            try:
                record = json.loads(text)
            except json.JSONDecodeError as error:
                raise ConfigurationError(
                    f"{source}: sample {sample_index}, source line {source_line}: "
                    f"malformed JSON: {error}"
                ) from error
            yield _validated_input(
                record, sample_index, expected_features, source=source, source_line=source_line
            )
            sample_index += 1
    except ConfigurationError:
        raise
    except OSError as error:
        raise ConfigurationError(f"unable to read {source}: {error}") from error


def _validated_input(
    record: object,
    sample_index: int,
    expected_features: int,
    *,
    source: str,
    source_line: int | None = None,
) -> InputConfig:
    location = f"sample {sample_index}"
    if source_line is not None:
        location += f", source line {source_line}"
    location = f"{source}: {location}"
    if isinstance(record, dict):
        try:
            input_config = parse_input(record)
        except SpikeLabSNNError as error:
            raise ConfigurationError(f"{location}: {error}") from error
        if input_config.features != expected_features:
            raise ConfigurationError(
                f"{location}: {input_config.kind} input has {input_config.features} features; "
                f"expected {expected_features}"
            )
        return input_config
    if not isinstance(record, list):
        raise ConfigurationError(f"{location}: input vector must be a JSON array")
    if not record:
        raise ConfigurationError(f"{location}: input vector must not be empty")
    normalized: list[float] = []
    for value in record:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigurationError(f"{location}: input vector must contain only real numbers")
        try:
            number = float(value)
        except (OverflowError, TypeError, ValueError) as error:
            raise ConfigurationError(
                f"{location}: input vector must contain finite real numbers"
            ) from error
        if not np.isfinite(number):
            raise ConfigurationError(f"{location}: input vector must contain only finite values")
        normalized.append(number)
    if len(normalized) != expected_features:
        raise ConfigurationError(
            f"{location}: input vector has {len(normalized)} features; expected {expected_features}"
        )
    return InputConfig(values=np.array(normalized, dtype=np.float64))


def _sample_report(
    sample_index: int,
    input_config: InputConfig,
    result: SimulationResult,
    simulation_seconds: float,
    config: SimulationConfig,
) -> dict[str, object]:
    counts = SpikeCountDecoder().decode(result.output_spikes)
    first_spikes = FirstSpikeDecoder().decode(result.output_spikes)
    return {
        "record_type": "sample",
        "sample_index": sample_index,
        "raw_input_values": (
            input_config.values.tolist() if input_config.values is not None else None
        ),
        "raw_input": input_config.as_dict(),
        "input_metadata": config.input_metadata(input_config),
        "effective_encoder": encoder_to_dict(config.encoder),
        "input_shape": list(result.input_spikes.shape),
        "output_shape": list(result.output_spikes.shape),
        "spike_counts": list(counts.counts),
        "first_spike_times": list(first_spikes.first_spikes),
        "spike_count_winner": counts.winner,
        "spike_count_ties": list(counts.ties),
        "first_spike_winner": first_spikes.winner,
        "first_spike_ties": list(first_spikes.ties),
        "encoder_type": config.encoder.type.value,
        "seed": encoder_seed(config.encoder),
        "simulation_seconds": simulation_seconds,
        "artifact_paths": [],
    }


__all__ = ["iter_dataset_inputs", "run_sequential_dataset"]
