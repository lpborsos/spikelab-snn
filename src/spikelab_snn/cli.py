"""Command-line entry point for SpikeLab SNN."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from spikelab_snn import __version__
from spikelab_snn.config import (
    InputConfig,
    LinearLatencyEncoderConfig,
    OutputConfig,
    RateEncoderConfig,
    ReciprocalLatencyEncoderConfig,
    SimulationConfig,
    SimulationSettings,
    load_config,
)
from spikelab_snn.decoding import FirstSpikeDecoder, SpikeCountDecoder
from spikelab_snn.encoding import (
    LinearLatencyEncoder,
    RateEncoder,
    ReciprocalLatencyEncoder,
)
from spikelab_snn.encoding.latency import NonPositivePolicy, OutOfRangePolicy, ZeroPolicy
from spikelab_snn.exceptions import (
    ConfigurationError,
    SerializationError,
    SpikeLabSNNError,
)
from spikelab_snn.network import DenseLIFNetwork
from spikelab_snn.sequential import iter_dataset_inputs, run_sequential_dataset
from spikelab_snn.serialization import ArtifactPaths, load_result, save_result
from spikelab_snn.simulation import simulate
from spikelab_snn.types import ResetMode, SimulationResult, SpikeArray


def build_parser() -> argparse.ArgumentParser:
    """Build the complete command-line parser."""
    parser = argparse.ArgumentParser(
        prog="spikelab-snn",
        description="Inspect and run SpikeLab SNN simulations.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", metavar="COMMAND")

    demo = commands.add_parser("demo", help="Run a bundled demonstration.")
    demo_commands = demo.add_subparsers(dest="demo", metavar="DEMO", required=True)
    handwritten = demo_commands.add_parser(
        "handwritten",
        help="Run the corrected two-input, two-neuron example.",
    )
    handwritten.add_argument(
        "--output",
        type=Path,
        metavar="DIRECTORY",
        help="Save artifacts in DIRECTORY; JSON and NPZ are the default formats.",
    )
    handwritten.add_argument("--save-json", action="store_true", help="Save summary.json.")
    handwritten.add_argument("--save-npz", action="store_true", help="Save traces.npz.")
    handwritten.add_argument("--save-csv", action="store_true", help="Save trace CSV files.")
    handwritten.add_argument("--force", action="store_true", help="Overwrite existing artifacts.")
    _add_json_argument(handwritten)
    handwritten.set_defaults(handler=_demo_handwritten)

    encode = commands.add_parser("encode", help="Encode static values as spike trains.")
    encode_commands = encode.add_subparsers(dest="encoder", metavar="ENCODER", required=True)

    rate = encode_commands.add_parser("rate", help="Use Bernoulli rate encoding.")
    _add_encoding_arguments(rate)
    rate.add_argument("--seed", type=int, required=True, help="Non-negative local RNG seed.")
    rate.add_argument(
        "--max-expected-value",
        type=float,
        help="Normalize values by this positive maximum before encoding.",
    )
    rate.add_argument(
        "--clip",
        action="store_true",
        help="Explicitly clip probabilities to [0, 1].",
    )
    rate.set_defaults(handler=_encode_rate)

    latency = encode_commands.add_parser("latency", help="Use deterministic latency encoding.")
    _add_encoding_arguments(latency)
    latency.add_argument(
        "--method",
        choices=("linear", "reciprocal"),
        default="linear",
        help="Latency formula to use (default: linear).",
    )
    latency.add_argument("--scale", type=float, help="Positive reciprocal-latency scale.")
    latency.add_argument(
        "--zero-policy",
        choices=tuple(policy.value for policy in ZeroPolicy),
        default=ZeroPolicy.NONE.value,
        help="Linear-latency behavior for zero-valued inputs.",
    )
    latency.add_argument(
        "--out-of-range",
        choices=tuple(policy.value for policy in OutOfRangePolicy),
        default=OutOfRangePolicy.ERROR.value,
        help="Reciprocal-latency behavior for spikes beyond the timeline.",
    )
    latency.add_argument(
        "--non-positive",
        choices=tuple(policy.value for policy in NonPositivePolicy),
        default=NonPositivePolicy.NO_SPIKE.value,
        help="Reciprocal-latency behavior for non-positive values.",
    )
    latency.set_defaults(handler=_encode_latency)

    simulate_parser = commands.add_parser("simulate", help="Run a TOML-configured simulation.")
    simulate_parser.add_argument(
        "--config",
        type=Path,
        required=True,
        metavar="FILE",
        help="TOML simulation configuration.",
    )
    dataset_input = simulate_parser.add_mutually_exclusive_group()
    dataset_input.add_argument(
        "--inputs-json",
        metavar="JSON",
        help="Process a JSON array of input vectors sequentially.",
    )
    dataset_input.add_argument(
        "--inputs-file",
        type=Path,
        metavar="PATH",
        help="Process a .json/.jsonl dataset, or JSON Lines from '-' standard input.",
    )
    simulate_parser.add_argument("--csv", action="store_true", help="Also save trace CSV files.")
    simulate_parser.add_argument(
        "--force", action="store_true", help="Overwrite existing configured artifacts."
    )
    _add_json_argument(simulate_parser)
    simulate_parser.set_defaults(handler=_simulate_config)

    inspect = commands.add_parser("inspect", help="Inspect a saved simulation result.")
    inspect.add_argument(
        "--result",
        type=Path,
        required=True,
        metavar="DIRECTORY",
        help="Directory containing summary.json and traces.npz.",
    )
    _add_json_argument(inspect)
    inspect.set_defaults(handler=_inspect_result)
    return parser


def _add_encoding_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--values",
        type=float,
        nargs="+",
        required=True,
        metavar="VALUE",
        help="One or more static input values.",
    )
    parser.add_argument("--timesteps", type=int, required=True, help="Number of output timesteps.")
    _add_json_argument(parser)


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
    config = _handwritten_config(output)
    result = _run_config(config)
    paths = _save_configured_result(
        result,
        config,
        save_csv=arguments.save_csv,
        force=arguments.force,
    )
    _emit(_simulation_report(result, config, paths), json_output=arguments.json_output)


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


def _handwritten_config(output: OutputConfig) -> SimulationConfig:
    return SimulationConfig(
        simulation=SimulationSettings(6),
        input=InputConfig(np.array([2.0, 3.0], dtype=np.float64)),
        encoder=ReciprocalLatencyEncoderConfig(scale=6.0),
        network=DenseLIFNetwork(
            weights=np.array([[0.5, 1.5], [-1.0, 2.0]], dtype=np.float64),
            threshold=np.array([0.1, 0.5], dtype=np.float64),
            beta=np.array([0.5, 0.5], dtype=np.float64),
            reset_mode=ResetMode.HARD,
            initial_membrane=np.zeros(2, dtype=np.float64),
        ),
        output=output,
    )


def _encode_rate(arguments: argparse.Namespace) -> None:
    encoder = RateEncoder(
        seed=arguments.seed,
        max_expected_value=arguments.max_expected_value,
        clip=arguments.clip,
    )
    spikes = encoder.encode(arguments.values, arguments.timesteps)
    report = _encoding_report(
        encoder_type="rate",
        values=arguments.values,
        spikes=spikes,
        seed=arguments.seed,
    )
    _emit(report, json_output=arguments.json_output)


def _encode_latency(arguments: argparse.Namespace) -> None:
    if arguments.method == "linear":
        if arguments.scale is not None:
            raise ConfigurationError("--scale is only valid with --method reciprocal")
        spikes = LinearLatencyEncoder(zero_policy=arguments.zero_policy).encode(
            arguments.values, arguments.timesteps
        )
        encoder_type = "linear_latency"
    else:
        if arguments.scale is None:
            raise ConfigurationError("--scale is required with --method reciprocal")
        spikes = ReciprocalLatencyEncoder(
            scale=arguments.scale,
            out_of_range_policy=arguments.out_of_range,
            non_positive_policy=arguments.non_positive,
        ).encode(arguments.values, arguments.timesteps)
        encoder_type = "reciprocal_latency"
    report = _encoding_report(
        encoder_type=encoder_type,
        values=arguments.values,
        spikes=spikes,
        seed=None,
    )
    _emit(report, json_output=arguments.json_output)


def _encoding_report(
    *,
    encoder_type: str,
    values: Sequence[float],
    spikes: SpikeArray,
    seed: int | None,
) -> dict[str, object]:
    return {
        "encoder_type": encoder_type,
        "raw_input_values": list(values),
        "shape": list(spikes.shape),
        "spikes": spikes.astype(np.uint8).tolist(),
        "package_version": __version__,
        "seed": seed,
    }


def _simulate_config(arguments: argparse.Namespace) -> None:
    config = load_config(arguments.config)
    if arguments.inputs_json is None and arguments.inputs_file is None:
        result = _run_config(config)
        paths = _save_configured_result(
            result,
            config,
            save_csv=arguments.csv,
            force=arguments.force,
        )
        _emit(_simulation_report(result, config, paths), json_output=arguments.json_output)
        return

    vectors = iter_dataset_inputs(
        inputs_json=arguments.inputs_json,
        inputs_file=arguments.inputs_file,
        stdin=sys.stdin,
        expected_features=int(config.network.weights.shape[1]),
    )
    summary = run_sequential_dataset(
        config,
        vectors,
        configuration_source=arguments.config,
        save_csv=arguments.csv,
        force=arguments.force,
        emit_sample=lambda report: _emit_dataset_record(report, json_output=arguments.json_output),
    )
    _emit_dataset_record(summary, json_output=arguments.json_output)


def _run_config(config: SimulationConfig) -> SimulationResult:
    encoder_config = config.encoder
    if isinstance(encoder_config, RateEncoderConfig):
        input_spikes = RateEncoder(
            seed=encoder_config.seed,
            max_expected_value=encoder_config.max_expected_value,
            clip=encoder_config.clip,
        ).encode(config.input.values, config.simulation.timesteps)
    elif isinstance(encoder_config, LinearLatencyEncoderConfig):
        input_spikes = LinearLatencyEncoder(zero_policy=encoder_config.zero_policy).encode(
            config.input.values, config.simulation.timesteps
        )
    else:
        input_spikes = ReciprocalLatencyEncoder(
            scale=encoder_config.scale,
            out_of_range_policy=encoder_config.out_of_range,
            non_positive_policy=encoder_config.non_positive,
        ).encode(config.input.values, config.simulation.timesteps)
    return simulate(input_spikes, config.network)


def _save_configured_result(
    result: SimulationResult,
    config: SimulationConfig,
    *,
    save_csv: bool,
    force: bool,
) -> ArtifactPaths | None:
    output = config.output
    if not (output.save_json or output.save_npz or save_csv):
        return None
    return save_result(
        result,
        output.directory,
        configuration=config.as_dict(),
        seed=_config_seed(config),
        save_json=output.save_json,
        save_npz=output.save_npz,
        save_csv=save_csv,
        force=force,
    )


def _config_seed(config: SimulationConfig) -> int | None:
    if isinstance(config.encoder, RateEncoderConfig):
        return config.encoder.seed
    return None


def _simulation_report(
    result: SimulationResult,
    config: SimulationConfig,
    paths: ArtifactPaths | None,
) -> dict[str, object]:
    counts = SpikeCountDecoder().decode(result.output_spikes)
    first_spikes = FirstSpikeDecoder().decode(result.output_spikes)
    network = config.network
    return {
        "encoder_type": config.encoder.type.value,
        "raw_input_values": config.input.values.tolist(),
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
        _emit(summary, json_output=True)
        return
    _print_inspection(summary)


def _emit_dataset_record(report: Mapping[str, object], *, json_output: bool) -> None:
    if json_output:
        print(json.dumps(report, sort_keys=True, allow_nan=False), flush=True)
        return
    if report["record_type"] == "sample":
        print(
            f"sample {report['sample_index']}: "
            f"spike counts={_human_value(report['spike_counts'])}; "
            f"first spike times={_human_value(report['first_spike_times'])}; "
            f"spike count winner={_human_value(report['spike_count_winner'])}; "
            f"spike count ties={_human_value(report['spike_count_ties'])}; "
            f"first spike winner={_human_value(report['first_spike_winner'])}; "
            f"first spike ties={_human_value(report['first_spike_ties'])}; "
            f"simulation seconds={report['simulation_seconds']}; "
            f"artifact paths={_human_value(report['artifact_paths'])}",
            flush=True,
        )
        return
    print(
        f"status: {report['status']}; "
        f"samples processed: {report['samples_processed']}; "
        f"aggregate output spike count: {report['aggregate_output_spike_count']}; "
        f"simulation seconds: {report['simulation_seconds']}",
        flush=True,
    )


def _emit(report: Mapping[str, object], *, json_output: bool) -> None:
    if json_output:
        print(json.dumps(report, sort_keys=True, allow_nan=False))
        return
    for name, value in report.items():
        print(f"{name.replace('_', ' ')}: {_human_value(value)}")


def _print_inspection(summary: Mapping[str, object]) -> None:
    ordered_fields = (
        "configuration",
        "shapes",
        "spike_counts",
        "first_spike_times",
        "package_version",
        "seed",
    )
    for name in ordered_fields:
        print(f"{name.replace('_', ' ')}: {_human_value(summary[name])}")


def _human_value(value: object) -> str:
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, sort_keys=True, allow_nan=False)
    if value is None:
        return "none"
    return str(value)


__all__ = ["build_parser", "main"]
