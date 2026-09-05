"""Command-line entry point for SpikeLab SNN."""

from __future__ import annotations

import argparse
import json
import secrets
import sys
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np

from spikelab_snn import __version__
from spikelab_snn.config import (
    EncoderType,
    LinearLatencyEncoderConfig,
    OutputConfig,
    RateEncoderConfig,
    SimulationConfig,
    encoder_seed,
    encoder_to_dict,
    input_metadata,
    parse_config,
    parse_encoder,
    parse_input,
    parse_settings,
    read_config,
)
from spikelab_snn.configured import build_encoder, encode_input, run_config
from spikelab_snn.decoding import FirstSpikeDecoder, SpikeCountDecoder
from spikelab_snn.exceptions import (
    ConfigurationError,
    SerializationError,
    SpikeLabSNNError,
)
from spikelab_snn.presets import handwritten_config
from spikelab_snn.sequential import iter_dataset_inputs, run_sequential_dataset
from spikelab_snn.serialization import (
    ArtifactPaths,
    allocate_run_directory,
    load_result,
    save_result,
)
from spikelab_snn.types import ResetMode, SimulationResult, SpikeArray


def build_parser() -> argparse.ArgumentParser:
    """Build the complete command-line parser."""
    parser = argparse.ArgumentParser(
        prog="spikelab-snn", description="Inspect and run SpikeLab SNN simulations."
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", metavar="COMMAND")

    demo = commands.add_parser("demo", help="Run a bundled demonstration.")
    demo_commands = demo.add_subparsers(dest="demo", metavar="DEMO", required=True)
    handwritten = demo_commands.add_parser("handwritten", help="Run a complete teaching example.")
    handwritten.add_argument(
        "--output",
        type=Path,
        metavar="DIRECTORY",
        help="Save artifacts; JSON and NPZ are the default formats.",
    )
    handwritten.add_argument("--save-json", action="store_true", help="Save summary.json.")
    handwritten.add_argument("--save-npz", action="store_true", help="Save traces.npz.")
    handwritten.add_argument("--save-csv", action="store_true", help="Save trace CSV files.")
    handwritten.add_argument(
        "--direct-input",
        choices=("events", "spikes"),
        help="Select the direct demonstration payload.",
    )
    _add_encoder_arguments(handwritten)
    _add_json_argument(handwritten)
    handwritten.set_defaults(handler=_demo_handwritten)

    encode = commands.add_parser("encode", help="Encode a typed input as Boolean spike trains.")
    encode_commands = encode.add_subparsers(dest="encoder", metavar="ENCODER", required=True)
    for mode in EncoderType:
        command = encode_commands.add_parser(mode.value, help=f"Use {mode.value} encoding.")
        command.add_argument("--config", type=Path, help="Read input, encoder and clock from TOML.")
        _add_encoder_arguments(command, selection=False)
        _add_json_argument(command)
        command.set_defaults(handler=_encode)
    latency = encode_commands.add_parser("latency", help="Use linear or reciprocal latency.")
    latency.add_argument(
        "--method",
        choices=("linear", "reciprocal"),
        help="Latency formula; defaults to configured mode or linear.",
    )
    latency.add_argument("--config", type=Path, help="Read input, encoder and clock from TOML.")
    _add_encoder_arguments(latency, selection=False)
    _add_json_argument(latency)
    latency.set_defaults(handler=_encode)

    simulation = commands.add_parser("simulate", help="Run a TOML-configured simulation.")
    simulation.add_argument("--config", type=Path, required=True, metavar="FILE")
    dataset = simulation.add_mutually_exclusive_group()
    dataset.add_argument(
        "--inputs-json", metavar="JSON", help="Array of independent input records."
    )
    dataset.add_argument(
        "--inputs-file",
        type=Path,
        metavar="PATH",
        help="JSON/JSONL dataset, or '-' for standard input JSONL.",
    )
    simulation.add_argument("--csv", action="store_true", help="Also save trace CSV files.")
    _add_encoder_arguments(simulation)
    _add_json_argument(simulation)
    simulation.set_defaults(handler=_simulate_config)

    inspect = commands.add_parser("inspect", help="Inspect a saved simulation result.")
    inspect.add_argument("--result", type=Path, required=True, metavar="DIRECTORY")
    _add_json_argument(inspect)
    inspect.set_defaults(handler=_inspect_result)
    return parser


_ENCODER_ALIASES = {
    "linear": "linear_latency",
    "linear-latency": "linear_latency",
    "reciprocal": "reciprocal_latency",
    "reciprocal-latency": "reciprocal_latency",
    "temporal": "reciprocal_latency",
    "rank-order": "rank_order",
}
_ENCODER_SCALARS = {
    "seed": int,
    "min_expected_value": float,
    "max_expected_value": float,
    "scale": float,
    "delta_threshold": float,
    "max_rate_hz": float,
    "burst_spikes": int,
    "isi_min_ms": float,
    "isi_max_ms": float,
    "period_ms": float,
}
_ENCODER_POLICIES = {
    "zero_policy": ("none", "last", "period"),
    "out_of_range": ("error", "clip", "no_spike"),
    "non_positive": ("no_spike", "error"),
}


def _add_encoder_arguments(parser: argparse.ArgumentParser, *, selection: bool = True) -> None:
    if selection:
        parser.add_argument(
            "--encode",
            choices=tuple(EncoderType) + tuple(_ENCODER_ALIASES),
            metavar="MODE",
            help="Select an encoder; omitted fields retain TOML values.",
        )
    parser.add_argument("--timesteps", type=int, help="Positive number of output spike rows.")
    parser.add_argument("--timestep-ms", type=float, help="Explicit positive physical bin width.")
    payload = parser.add_mutually_exclusive_group()
    payload.add_argument("--values", type=float, nargs="+", metavar="VALUE")
    payload.add_argument("--samples-json", metavar="JSON", help="Delta samples shaped (T+1, F).")
    payload.add_argument(
        "--events-json", metavar="JSON", help="Signed time_ms/channel/polarity records."
    )
    payload.add_argument(
        "--spikes-json", metavar="JSON", help="Already-binned Boolean matrix (T, E)."
    )
    parser.add_argument("--channel-count", type=int, help="Source channel count for event input.")
    for name, converter in _ENCODER_SCALARS.items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=converter)
    for name, choices in _ENCODER_POLICIES.items():
        parser.add_argument(f"--{name.replace('_', '-')}", choices=choices)
    parser.add_argument(
        "--clip",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable configured Bernoulli clipping.",
    )
    parser.add_argument(
        "--normalized",
        action="store_true",
        help="Clear an optional magnitude normalization maximum.",
    )
    parser.add_argument("--centers", type=float, nargs="+", help="Ordered Gaussian centers.")
    widths = parser.add_mutually_exclusive_group()
    widths.add_argument("--sigma", type=float, help="One shared Gaussian width.")
    widths.add_argument("--sigmas-json", metavar="JSON", help="Exact (F, K) Gaussian width matrix.")
    parser.add_argument(
        "--output-encoder",
        choices=("linear_latency", "linear", "rate", "poisson"),
        help="Population temporal stage, separate from representation settings.",
    )
    parser.add_argument("--output-seed", type=int)
    parser.add_argument("--output-zero-policy", choices=("none", "last"))
    parser.add_argument("--output-max-rate-hz", type=float)


def _add_json_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Emit machine-readable JSON only.",
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line interface and map expected failures to exit codes."""
    parser = build_parser()
    arguments = parser.parse_args(argv)
    handler = getattr(arguments, "handler", None)
    if handler is None:
        parser.print_help()
        return 0

    try:
        handler(arguments)
    except ConfigurationError as error:
        return _print_error(error, exit_code=2)
    except SerializationError as error:
        return _print_error(error, exit_code=4)
    except SpikeLabSNNError as error:
        return _print_error(error, exit_code=3)
    return 0


def _print_error(error: Exception, *, exit_code: int) -> int:
    print(f"spikelab-snn: error: {error}", file=sys.stderr)
    return exit_code


def _demo_handwritten(arguments: argparse.Namespace) -> None:
    output = _demo_output(arguments)
    mode = _canonical_encoder(arguments.encode or "reciprocal_latency")
    if arguments.direct_input is not None and mode != "direct":
        raise ConfigurationError("--direct-input is only valid for the direct demonstration")
    preset = handwritten_config(
        mode,
        population_output=arguments.output_encoder or "linear_latency",
        direct_input=arguments.direct_input or "events",
    )
    document = replace(preset, output=output).as_dict()
    config = parse_config(_merge_encoding_options(document, arguments, generate_seed=True))
    result = run_config(config)
    paths = _save_configured_result(
        result,
        config,
        save_csv=arguments.save_csv,
    )
    _emit_simulation_report(
        _simulation_report(result, config, paths),
        result,
        json_output=arguments.json_output,
    )


def _demo_output(arguments: argparse.Namespace) -> OutputConfig:
    explicit_format = arguments.save_json or arguments.save_npz or arguments.save_csv
    if arguments.output is None:
        if explicit_format:
            raise ConfigurationError("--output is required when a save format is selected")
        return OutputConfig(Path("."), save_json=False, save_npz=False, save_plots=False)
    return OutputConfig(
        arguments.output,
        save_json=arguments.save_json or not explicit_format,
        save_npz=arguments.save_npz or not explicit_format,
        save_plots=False,
    )


def _encode(arguments: argparse.Namespace) -> None:
    document = {} if arguments.config is None else read_config(arguments.config)
    if arguments.encoder == "latency":
        configured_mode = _document_table(document, "encoder").get("type", "linear_latency")
        selected = (
            _canonical_encoder(arguments.method) if arguments.method else str(configured_mode)
        )
        if selected not in {"linear_latency", "reciprocal_latency"}:
            raise ConfigurationError("encode latency requires linear or reciprocal latency")
    else:
        selected = arguments.encoder
    document = _merge_encoding_options(document, arguments, selected=selected)
    settings = parse_settings(_document_table(document, "simulation"))
    payload = parse_input(_document_table(document, "input"))
    encoder_config = parse_encoder(_document_table(document, "encoder"))
    metadata = input_metadata(encoder_config, payload, settings)
    spikes = encode_input(build_encoder(encoder_config, settings), payload, settings.timesteps)
    effective_encoder = encoder_to_dict(encoder_config)
    report: dict[str, object] = {
        "encoder_type": encoder_config.type.value,
        "raw_input_values": None if payload.values is None else payload.values.tolist(),
        "raw_input": payload.as_dict(),
        "input_metadata": metadata,
        "effective_encoder": effective_encoder,
        "configuration": {
            "simulation": settings.as_dict(),
            "input": payload.as_dict(),
            "encoder": effective_encoder,
            "input_metadata": metadata,
        },
        "shape": list(spikes.shape),
        "spikes": spikes.astype(np.uint8).tolist(),
        "package_version": __version__,
        "seed": encoder_seed(encoder_config),
    }
    if isinstance(encoder_config, LinearLatencyEncoderConfig):
        report["min_expected_value"] = encoder_config.min_expected_value
        report["max_expected_value"] = encoder_config.max_expected_value
    _emit_encoding_report(
        report,
        spikes,
        settings=tuple(
            (key.replace("_", " ").capitalize(), value)
            for key, value in effective_encoder.items()
            if key != "type"
        ),
        json_output=arguments.json_output,
    )


def _simulate_config(arguments: argparse.Namespace) -> None:
    document = _merge_encoding_options(read_config(arguments.config), arguments, generate_seed=True)
    try:
        config = parse_config(document)
    except SpikeLabSNNError as error:
        raise ConfigurationError(f"{arguments.config}: {error}") from error
    if arguments.inputs_json is None and arguments.inputs_file is None:
        result = run_config(config)
        paths = _save_configured_result(
            result,
            config,
            save_csv=arguments.csv,
        )
        _emit_simulation_report(
            _simulation_report(result, config, paths),
            result,
            json_output=arguments.json_output,
        )
        return

    vectors = iter_dataset_inputs(
        inputs_json=arguments.inputs_json,
        inputs_file=arguments.inputs_file,
        stdin=sys.stdin,
        expected_features=config.input.features,
    )
    timeline_table = (
        None if arguments.json_output else _SequentialTimelineTable(config, save_csv=arguments.csv)
    )
    try:
        summary = run_sequential_dataset(
            config,
            vectors,
            configuration_source=arguments.config,
            save_csv=arguments.csv,
            emit_sample=lambda report, result: _emit_dataset_sample(
                report,
                result,
                json_output=arguments.json_output,
                timeline_table=timeline_table,
            ),
        )
    finally:
        if timeline_table is not None:
            timeline_table.close()
    if arguments.json_output:
        _emit_json(summary, flush=True)
    else:
        _print_dataset_summary(summary, config)


def _document_table(document: Mapping[str, object], name: str) -> dict[str, object]:
    value = document.get(name, {})
    if not isinstance(value, dict):
        raise ConfigurationError(f"{name} must be a table")
    return dict(value)


def _json_payload(value: str, *, option: str) -> object:
    try:
        return json.loads(value)
    except json.JSONDecodeError as error:
        raise ConfigurationError(f"{option}: malformed JSON: {error}") from error


def _merge_encoding_options(
    document: dict[str, object],
    arguments: argparse.Namespace,
    *,
    selected: str | None = None,
    generate_seed: bool = False,
) -> dict[str, object]:
    result = dict(document)
    current = _document_table(document, "encoder")
    explicit_mode = selected or getattr(arguments, "encode", None)
    mode = _canonical_encoder(explicit_mode) if explicit_mode else current.get("type")
    if mode is None:
        raise ConfigurationError("encoder.type is required")
    if not isinstance(mode, str):
        raise ConfigurationError("encoder.type must be a supported mode name")
    switching = mode != current.get("type")
    encoder: dict[str, object] = {"type": mode} if switching else current
    for name in (*_ENCODER_SCALARS, *_ENCODER_POLICIES, "clip", "centers"):
        value = getattr(arguments, name)
        if value is not None:
            encoder[name] = value
    if arguments.normalized:
        if mode not in {"rate", "poisson", "burst", "phase"}:
            raise ConfigurationError("--normalized requires an optional-magnitude encoder")
        if arguments.max_expected_value is not None:
            raise ConfigurationError("--normalized and --max-expected-value are mutually exclusive")
        encoder.pop("max_expected_value", None)
    if arguments.sigma is not None:
        encoder.pop("sigmas", None)
        encoder["sigma"] = arguments.sigma
    if arguments.sigmas_json is not None:
        encoder.pop("sigma", None)
        encoder["sigmas"] = _json_payload(arguments.sigmas_json, option="--sigmas-json")
    output_options = {
        key: getattr(arguments, f"output_{key}")
        for key in ("seed", "zero_policy", "max_rate_hz")
        if getattr(arguments, f"output_{key}") is not None
    }
    if arguments.output_encoder is not None or output_options:
        if mode != "population":
            raise ConfigurationError("--output-* encoder options require population encoding")
        stage = _document_table(encoder, "output")
        output_mode = (
            _canonical_encoder(arguments.output_encoder)
            if arguments.output_encoder is not None
            else stage.get("type")
        )
        stage_switch = output_mode != stage.get("type")
        if stage_switch:
            stage = {"type": output_mode}
        stage.update(output_options)
        if (
            generate_seed
            and stage_switch
            and output_mode in {"rate", "poisson"}
            and "seed" not in stage
        ):
            stage["seed"] = secrets.randbits(128)
        encoder["output"] = stage
    if generate_seed and switching and mode in {"rate", "poisson"} and "seed" not in encoder:
        encoder["seed"] = secrets.randbits(128)
    result["encoder"] = encoder
    settings = _document_table(document, "simulation")
    for name in ("timesteps", "timestep_ms"):
        value = getattr(arguments, name)
        if value is not None:
            settings[name] = value
    result["simulation"] = settings
    payload = _document_table(document, "input")
    if arguments.values is not None:
        payload = {"values": arguments.values}
    for name in ("samples", "events", "spikes"):
        value = getattr(arguments, f"{name}_json")
        if value is not None:
            count = payload.get("channel_count")
            payload = {name: _json_payload(value, option=f"--{name}-json")}
            if name == "events" and count is not None:
                payload["channel_count"] = count
    if arguments.channel_count is not None:
        payload["channel_count"] = arguments.channel_count
    result["input"] = payload
    return result


def _canonical_encoder(value: str) -> str:
    return _ENCODER_ALIASES.get(value, value)


def _save_configured_result(
    result: SimulationResult,
    config: SimulationConfig,
    *,
    save_csv: bool,
) -> ArtifactPaths | None:
    output = config.output
    if not (output.save_json or output.save_npz or save_csv):
        return None
    run_directory = allocate_run_directory(output.directory)
    return save_result(
        result,
        run_directory,
        configuration=config.as_dict(),
        seed=_config_seed(config),
        save_json=output.save_json,
        save_npz=output.save_npz,
        save_csv=save_csv,
    )


def _config_seed(config: SimulationConfig) -> int | None:
    return encoder_seed(config.encoder)


def _simulation_report(
    result: SimulationResult,
    config: SimulationConfig,
    paths: ArtifactPaths | None,
) -> dict[str, object]:
    counts = SpikeCountDecoder().decode(result.output_spikes)
    first_spikes = FirstSpikeDecoder().decode(result.output_spikes)
    network = config.network
    report: dict[str, object] = {
        "encoder_type": config.encoder.type.value,
        "raw_input_values": None if config.input.values is None else config.input.values.tolist(),
        "raw_input": config.input.as_dict(),
        "input_metadata": config.input_metadata(),
        "effective_encoder": encoder_to_dict(config.encoder),
        "configuration": config.as_dict(),
        "input_shape": list(result.input_spikes.shape),
        "output_shape": list(result.output_spikes.shape),
        "network_dimensions": {
            "output_neurons": int(network.weights.shape[0]),
            "input_features": int(network.weights.shape[1]),
        },
        "beta": network.beta.tolist(),
        "threshold": network.threshold.tolist(),
        "reset_mode": network.reset_mode.value,
        "update_convention": "U_pre[t] = beta * U_post[t-1] + I[t]",
        "reset_convention": _reset_convention(network.reset_mode),
        "input_spikes": result.input_spikes.astype(np.uint8).tolist(),
        "output_spikes": result.output_spikes.astype(np.uint8).tolist(),
        "spike_counts": list(counts.counts),
        "first_spike_times": list(first_spikes.first_spikes),
        "artifact_paths": _artifact_paths(paths),
        "package_version": __version__,
        "seed": _config_seed(config),
    }
    if isinstance(config.encoder, LinearLatencyEncoderConfig):
        report["min_expected_value"] = config.encoder.min_expected_value
    if isinstance(config.encoder, (RateEncoderConfig, LinearLatencyEncoderConfig)):
        report["max_expected_value"] = config.encoder.max_expected_value
    return report


def _reset_convention(reset_mode: ResetMode) -> str:
    if reset_mode is ResetMode.HARD:
        return "hard: firing neurons reset to zero"
    return "soft: firing neurons subtract one threshold"


def _artifact_paths(paths: ArtifactPaths | None) -> list[str]:
    if paths is None:
        return []
    return [str(path) for path in (paths.summary, paths.traces, *paths.csv) if path is not None]


def _inspect_result(arguments: argparse.Namespace) -> None:
    result = load_result(arguments.result)
    summary = dict(result.metadata)
    if arguments.json_output:
        _emit_json(summary)
        return

    configuration = summary.get("configuration")
    values: Sequence[object] = ()
    encoder_type: object = "unknown"
    metadata: object = None
    if isinstance(configuration, Mapping):
        metadata = configuration.get("input_metadata")
        input_config = configuration.get("input")
        if isinstance(input_config, Mapping):
            configured_values = input_config.get("values")
            if isinstance(configured_values, list):
                values = configured_values
        encoder_config = configuration.get("encoder")
        if isinstance(encoder_config, Mapping):
            encoder_type = encoder_config.get("type", "unknown")

    _print_timeline_table(
        sample_index=0,
        values=values,
        input_spikes=result.input_spikes,
        output_spikes=result.output_spikes,
        spike_counts=summary["spike_counts"],
        first_spike_times=summary["first_spike_times"],
        metadata=metadata,
    )
    print()
    _print_table(
        ("RESULT", "VALUE"),
        (
            ("Encoder", _encoder_label(encoder_type)),
            ("Input shape", list(result.input_spikes.shape)),
            ("Output shape", list(result.output_spikes.shape)),
            ("Summary", str(arguments.result / "summary.json")),
            ("Trace arrays", str(arguments.result / "traces.npz")),
            ("Package version", summary["package_version"]),
            ("Seed", summary["seed"]),
        ),
        flush=True,
    )
    if isinstance(configuration, Mapping):
        _print_metadata_table(
            _encoding_metadata_rows(
                {
                    "effective_encoder": configuration.get("encoder"),
                    "input_metadata": metadata,
                }
            )
        )


def _emit_encoding_report(
    report: Mapping[str, object],
    spikes: SpikeArray,
    *,
    settings: Sequence[tuple[str, object]],
    json_output: bool,
) -> None:
    if json_output:
        _emit_json(report)
        return
    counts = np.count_nonzero(spikes, axis=0).tolist()
    first_spikes: list[int | None] = []
    for timeline in spikes.T:
        indices = np.flatnonzero(timeline)
        first_spikes.append(int(indices[0]) if indices.size else None)
    _print_timeline_table(
        sample_index=0,
        values=report["raw_input_values"],
        input_spikes=spikes,
        output_spikes=None,
        spike_counts=counts,
        first_spike_times=first_spikes,
        metadata=report.get("input_metadata"),
    )
    _print_metadata_table(
        (
            ("Encoder", _encoder_label(report["encoder_type"])),
            *settings,
            *_encoding_metadata_rows(report),
            ("Timeline shape", report["shape"]),
            ("Seed", report["seed"]),
            ("Package version", report["package_version"]),
        )
    )


def _emit_simulation_report(
    report: Mapping[str, object],
    result: SimulationResult,
    *,
    json_output: bool,
) -> None:
    if json_output:
        _emit_json(report)
        return
    _print_timeline_table(
        sample_index=0,
        values=report["raw_input_values"],
        input_spikes=result.input_spikes,
        output_spikes=result.output_spikes,
        spike_counts=report["spike_counts"],
        first_spike_times=report["first_spike_times"],
        metadata=report.get("input_metadata"),
    )
    _print_metadata_table(
        (
            ("Encoder", _encoder_label(report["encoder_type"])),
            *(
                (("Min expected value", report["min_expected_value"]),)
                if "min_expected_value" in report
                else ()
            ),
            *(
                (("Max expected value", report["max_expected_value"]),)
                if "max_expected_value" in report
                else ()
            ),
            ("Input shape", report["input_shape"]),
            ("Output shape", report["output_shape"]),
            ("Network", _network_label(report["network_dimensions"])),
            ("Beta", report["beta"]),
            ("Threshold", report["threshold"]),
            ("Reset", _sentence_case(report["reset_convention"])),
            ("Update", report["update_convention"]),
            ("Package version", report["package_version"]),
            ("Seed", report["seed"]),
            *_encoding_metadata_rows(report),
        )
    )
    _print_artifact_table(report["artifact_paths"])


class _SequentialTimelineTable:
    _HEADERS = (
        "SAMPLE ID",
        "INPUT VALUE",
        "INPUT TIMELINE",
        "OUTPUT TIMELINE",
        "SPIKE COUNT",
        "FIRST SPIKE",
        "ARTIFACTS",
    )

    def __init__(self, config: SimulationConfig, *, save_csv: bool) -> None:
        timesteps = config.simulation.timesteps
        channels = max(config.network.weights.shape)
        artifact_names = _configured_artifact_names(config, save_csv=save_csv)
        self._widths = (
            max(len(self._HEADERS[0]), len(f"S999999-T{channels}")),
            max(len(self._HEADERS[1]), 19),
            max(len(self._HEADERS[2]), 2 * timesteps + 1),
            max(len(self._HEADERS[3]), 2 * timesteps + 1),
            max(len(self._HEADERS[4]), len(str(timesteps))),
            max(len(self._HEADERS[5]), len(str(timesteps - 1)), len("None")),
            max(len(self._HEADERS[6]), len(artifact_names)),
        )
        self._opened = False
        self._metadata_printed = False

    def emit(self, report: Mapping[str, object], result: SimulationResult) -> None:
        metadata = report.get("input_metadata")
        expanded = _needs_channel_layout(metadata)
        physical = isinstance(metadata, Mapping) and metadata.get("timestep_ms") is not None
        if not self._metadata_printed and (expanded or physical):
            _print_metadata_table(_encoding_metadata_rows(report))
            self._metadata_printed = True
        if expanded:
            sample_index = report["sample_index"]
            assert isinstance(sample_index, int)
            _print_timeline_table(
                sample_index=sample_index,
                values=report["raw_input_values"],
                input_spikes=result.input_spikes,
                output_spikes=result.output_spikes,
                spike_counts=report["spike_counts"],
                first_spike_times=report["first_spike_times"],
                metadata=metadata,
            )
            _print_artifact_table(report["artifact_paths"])
            return
        if not self._opened:
            border = _table_border(self._widths)
            print(border)
            print(_table_line(self._HEADERS, self._widths))
            print(border)
            self._opened = True

        sample_index = report["sample_index"]
        assert isinstance(sample_index, int)
        rows = _timeline_rows(
            sample_index=sample_index,
            values=report["raw_input_values"],
            input_spikes=result.input_spikes,
            output_spikes=result.output_spikes,
            spike_counts=report["spike_counts"],
            first_spike_times=report["first_spike_times"],
            artifacts=_artifact_names(report["artifact_paths"]),
        )
        for row in rows:
            rendered = tuple(_human_value(value) for value in row)
            print(_table_line(rendered, self._widths), flush=True)

    def close(self) -> None:
        if self._opened:
            print(_table_border(self._widths), flush=True)
            self._opened = False


def _emit_dataset_sample(
    report: Mapping[str, object],
    result: SimulationResult,
    *,
    json_output: bool,
    timeline_table: _SequentialTimelineTable | None,
) -> None:
    if json_output:
        _emit_json(report, flush=True)
        return
    assert timeline_table is not None
    timeline_table.emit(report, result)


def _print_dataset_summary(
    report: Mapping[str, object],
    config: SimulationConfig,
) -> None:
    print()
    rows: list[tuple[object, object]] = [
        ("Encoder", _encoder_label(config.encoder.type.value)),
        ("Samples processed", report["samples_processed"]),
        ("Output spikes", report["aggregate_output_spike_count"]),
    ]
    if "artifact_directory" in report:
        rows.append(("Artifact root", report["artifact_directory"]))
    rows.append(("Status", _sentence_case(report["status"])))
    _print_table(("RUN SUMMARY", "VALUE"), rows, flush=True)


def _print_timeline_table(
    *,
    sample_index: int,
    values: object,
    input_spikes: SpikeArray,
    output_spikes: SpikeArray | None,
    spike_counts: object,
    first_spike_times: object,
    metadata: object = None,
) -> None:
    if _needs_channel_layout(metadata):
        _print_channel_tables(
            sample_index=sample_index,
            values=values,
            input_spikes=input_spikes,
            output_spikes=output_spikes,
            metadata=metadata,
        )
        return
    rows = _timeline_rows(
        sample_index=sample_index,
        values=values,
        input_spikes=input_spikes,
        output_spikes=output_spikes,
        spike_counts=spike_counts,
        first_spike_times=first_spike_times,
    )
    _print_table(
        (
            "SAMPLE ID",
            "INPUT VALUE",
            "INPUT TIMELINE",
            "OUTPUT TIMELINE",
            "SPIKE COUNT",
            "FIRST SPIKE",
        ),
        rows,
        flush=True,
    )


def _needs_channel_layout(metadata: object) -> bool:
    if not isinstance(metadata, Mapping):
        return False
    if metadata.get("input_kind") in {"events", "samples", "spikes"}:
        return True
    channels = metadata.get("channel_map")
    return isinstance(channels, list) and any(
        isinstance(channel, Mapping) and "center_index" in channel for channel in channels
    )


def _print_channel_tables(
    *,
    sample_index: int,
    values: object,
    input_spikes: SpikeArray,
    output_spikes: SpikeArray | None,
    metadata: object,
) -> None:
    assert isinstance(metadata, Mapping)
    channels = metadata.get("channel_map", [])
    assert isinstance(channels, list)
    raw = values if isinstance(values, list) else []
    rows: list[tuple[object, ...]] = []
    for index, timeline in enumerate(input_spikes.T):
        channel = channels[index] if index < len(channels) else {}
        feature = channel.get("feature")
        value = raw[feature] if isinstance(feature, int) and 0 <= feature < len(raw) else "N/A"
        times = np.flatnonzero(timeline)
        rows.append(
            (
                sample_index,
                channel.get("label", f"channel[{index}]"),
                value,
                timeline.astype(np.uint8).tolist(),
                int(times.size),
                int(times[0]) if times.size else None,
            )
        )
    _print_table(
        (
            "SAMPLE ID",
            "INPUT CHANNEL",
            "FEATURE VALUE",
            "INPUT TIMELINE",
            "SPIKE COUNT",
            "FIRST SPIKE (STEP)",
        ),
        rows,
        flush=True,
    )
    if output_spikes is not None:
        outputs: list[tuple[object, ...]] = []
        for index, timeline in enumerate(output_spikes.T):
            times = np.flatnonzero(timeline)
            outputs.append(
                (
                    sample_index,
                    f"neuron[{index}]",
                    timeline.astype(np.uint8).tolist(),
                    int(times.size),
                    int(times[0]) if times.size else None,
                )
            )
        _print_table(
            ("SAMPLE ID", "OUTPUT NEURON", "OUTPUT TIMELINE", "SPIKE COUNT", "FIRST SPIKE (STEP)"),
            outputs,
            flush=True,
        )


def _encoding_metadata_rows(report: Mapping[str, object]) -> tuple[tuple[str, object], ...]:
    rows: list[tuple[str, object]] = [("Effective encoder", report.get("effective_encoder"))]
    metadata = report.get("input_metadata")
    if isinstance(metadata, Mapping):
        rows.extend(
            (
                ("Input kind", metadata.get("input_kind")),
                ("Raw features", metadata.get("raw_feature_count")),
                ("Encoded channels", metadata.get("encoded_channel_count")),
                ("Timestep (ms)", metadata.get("timestep_ms")),
                ("Duration (ms)", metadata.get("duration_ms")),
            )
        )
    return tuple(rows)


def _timeline_rows(
    *,
    sample_index: int,
    values: object,
    input_spikes: SpikeArray,
    output_spikes: SpikeArray | None,
    spike_counts: object,
    first_spike_times: object,
    artifacts: str | None = None,
) -> list[tuple[object, ...]]:
    input_values = values if isinstance(values, Sequence) else ()
    counts = spike_counts if isinstance(spike_counts, Sequence) else ()
    first_spikes = first_spike_times if isinstance(first_spike_times, Sequence) else ()
    output_features = 0 if output_spikes is None else output_spikes.shape[1]
    row_count = max(len(input_values), input_spikes.shape[1], output_features)
    rows: list[tuple[object, ...]] = []
    for timeline_index in range(row_count):
        input_value = input_values[timeline_index] if timeline_index < len(input_values) else "N/A"
        input_timeline: object = "N/A"
        if timeline_index < input_spikes.shape[1]:
            input_timeline = input_spikes[:, timeline_index].astype(np.uint8).tolist()
        output_timeline: object = "N/A"
        if output_spikes is not None and timeline_index < output_spikes.shape[1]:
            output_timeline = output_spikes[:, timeline_index].astype(np.uint8).tolist()
        count = counts[timeline_index] if timeline_index < len(counts) else "N/A"
        first_spike = first_spikes[timeline_index] if timeline_index < len(first_spikes) else "N/A"
        row: tuple[object, ...] = (
            f"S{sample_index}-T{timeline_index + 1}",
            input_value,
            input_timeline,
            output_timeline,
            count,
            first_spike,
        )
        if artifacts is not None:
            row = (*row, artifacts if timeline_index == 0 else "")
        rows.append(row)
    return rows


def _print_metadata_table(rows: Sequence[Sequence[object]]) -> None:
    print()
    _print_table(("SETTING", "VALUE"), rows, flush=True)


def _print_artifact_table(paths: object) -> None:
    if not isinstance(paths, Sequence) or isinstance(paths, (str, bytes)) or not paths:
        return
    print()
    rows = [(_artifact_label(Path(str(path)).name), path) for path in paths]
    _print_table(("ARTIFACT", "PATH"), rows, flush=True)


def _configured_artifact_names(config: SimulationConfig, *, save_csv: bool) -> str:
    names = (
        *(("summary.json",) if config.output.save_json else ()),
        *(("traces.npz",) if config.output.save_npz else ()),
        *(
            (
                "input_spikes.csv",
                "output_spikes.csv",
                "membrane_pre_reset.csv",
                "membrane_post_reset.csv",
            )
            if save_csv
            else ()
        ),
    )
    return ", ".join(names) if names else "None"


def _artifact_names(paths: object) -> str:
    if not isinstance(paths, Sequence) or isinstance(paths, (str, bytes)) or not paths:
        return "None"
    return ", ".join(Path(str(path)).name for path in paths)


def _artifact_label(name: str) -> str:
    if name == "summary.json":
        return "Summary JSON"
    if name == "traces.npz":
        return "Trace arrays"
    return f"{name.removesuffix('.csv').replace('_', ' ').capitalize()} CSV"


def _encoder_label(value: object) -> str:
    return str(value).replace("_", " ").capitalize()


def _network_label(value: object) -> object:
    if isinstance(value, Mapping):
        inputs = value.get("input_features")
        outputs = value.get("output_neurons")
        if isinstance(inputs, int) and isinstance(outputs, int):
            return f"{inputs} input channels -> {outputs} output neurons"
    return value


def _sentence_case(value: object) -> str:
    text = str(value)
    return text[:1].upper() + text[1:]


def _print_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[object]],
    *,
    flush: bool,
) -> None:
    rendered_rows = [[_human_value(value) for value in row] for row in rows]
    rendered = [list(headers), *rendered_rows]
    widths = tuple(max(len(row[index]) for row in rendered) for index in range(len(headers)))
    border = _table_border(widths)
    output = [border, _table_line(headers, widths), border]
    output.extend(_table_line(row, widths) for row in rendered_rows)
    output.append(border)
    print("\n".join(output), flush=flush)


def _table_border(widths: Sequence[int]) -> str:
    return "+" + "+".join("-" * (width + 2) for width in widths) + "+"


def _table_line(row: Sequence[str], widths: Sequence[int]) -> str:
    return (
        "| "
        + " | ".join(value.ljust(width) for value, width in zip(row, widths, strict=True))
        + " |"
    )


def _emit_json(report: Mapping[str, object], *, flush: bool = False) -> None:
    print(json.dumps(report, sort_keys=True, allow_nan=False), flush=flush)


def _human_value(value: object) -> str:
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))
    if value is None:
        return "None"
    if isinstance(value, float):
        return f"{value:.12g}"
    return str(value)


__all__ = ["build_parser", "main"]
