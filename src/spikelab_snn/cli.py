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
    EncoderConfig,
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
from spikelab_snn.serialization import (
    ArtifactPaths,
    allocate_run_directory,
    load_result,
    save_result,
)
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
    _add_simulation_encoder_arguments(handwritten)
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
        "--min-expected-value",
        type=float,
        help="Linear-latency input range minimum (default: 0).",
    )
    latency.add_argument(
        "--max-expected-value",
        type=float,
        help="Linear-latency input range maximum (default: 1).",
    )
    latency.add_argument(
        "--zero-policy",
        choices=tuple(policy.value for policy in ZeroPolicy),
        default=ZeroPolicy.NONE.value,
        help="Linear-latency behavior at the input range minimum (normalized zero).",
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
    _add_simulation_encoder_arguments(simulate_parser)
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


def _add_simulation_encoder_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--encode",
        choices=(
            "rate",
            "linear",
            "linear-latency",
            "linear_latency",
            "reciprocal",
            "reciprocal-latency",
            "reciprocal_latency",
            "temporal",
        ),
        metavar="MODE",
        help=(
            "Override the configured encoder with rate, linear-latency, "
            "reciprocal-latency, or temporal (an alias for reciprocal-latency)."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="Local rate RNG seed; generated and reported when omitted.",
    )
    parser.add_argument(
        "--min-expected-value",
        type=float,
        help="Explicit linear-latency input range minimum.",
    )
    parser.add_argument(
        "--max-expected-value",
        type=float,
        help="Explicit rate normalization maximum or linear-latency input range maximum.",
    )
    parser.add_argument(
        "--clip",
        action="store_true",
        default=None,
        help="Explicitly clip rate probabilities to [0, 1].",
    )
    parser.add_argument("--scale", type=float, help="Scale for reciprocal latency encoding.")
    parser.add_argument(
        "--zero-policy",
        choices=tuple(policy.value for policy in ZeroPolicy),
        help="Input range minimum (normalized zero) policy for linear latency encoding.",
    )
    parser.add_argument(
        "--out-of-range",
        choices=tuple(policy.value for policy in OutOfRangePolicy),
        help="Out-of-range policy for reciprocal latency encoding.",
    )
    parser.add_argument(
        "--non-positive",
        choices=tuple(policy.value for policy in NonPositivePolicy),
        help="Non-positive input policy for reciprocal latency encoding.",
    )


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
    encoder_mode = _canonical_encoder(arguments.encode or "reciprocal")
    config = _handwritten_config(output, encoder_mode=encoder_mode)
    config = _with_encoder_override(config, arguments)
    result = _run_config(config)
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


def _handwritten_config(
    output: OutputConfig,
    *,
    encoder_mode: str,
) -> SimulationConfig:
    if encoder_mode == "rate":
        values = np.array([0.4, 0.6], dtype=np.float64)
        encoder: EncoderConfig = RateEncoderConfig(seed=7)
    elif encoder_mode == "linear":
        values = np.array([2.0, 3.0], dtype=np.float64)
        encoder = LinearLatencyEncoderConfig(
            min_expected_value=0.0, max_expected_value=5.0, zero_policy=ZeroPolicy.LAST
        )
    else:
        values = np.array([2.0, 3.0], dtype=np.float64)
        encoder = ReciprocalLatencyEncoderConfig(scale=6.0)
    return SimulationConfig(
        simulation=SimulationSettings(6),
        input=InputConfig(values),
        encoder=encoder,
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
    _emit_encoding_report(
        report,
        spikes,
        settings=(("Encoding method", "Bernoulli"),),
        json_output=arguments.json_output,
    )


def _encode_latency(arguments: argparse.Namespace) -> None:
    if arguments.method == "linear":
        if arguments.scale is not None:
            raise ConfigurationError("--scale is only valid with --method reciprocal")
        encoder = LinearLatencyEncoder(
            min_expected_value=(
                arguments.min_expected_value if arguments.min_expected_value is not None else 0.0
            ),
            max_expected_value=(
                arguments.max_expected_value if arguments.max_expected_value is not None else 1.0
            ),
            zero_policy=arguments.zero_policy,
        )
        spikes = encoder.encode(arguments.values, arguments.timesteps)
        encoder_type = "linear_latency"
    else:
        if arguments.min_expected_value is not None or arguments.max_expected_value is not None:
            raise ConfigurationError(
                "--min-expected-value and --max-expected-value are only valid with --method linear"
            )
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
    settings: tuple[tuple[str, object], ...]
    if arguments.method == "linear":
        report["min_expected_value"] = encoder.min_expected_value
        report["max_expected_value"] = encoder.max_expected_value
        settings = (
            ("Min expected value", encoder.min_expected_value),
            ("Max expected value", encoder.max_expected_value),
            ("Zero policy", arguments.zero_policy),
        )
    else:
        settings = (("Scale", arguments.scale),)
    _emit_encoding_report(
        report,
        spikes,
        settings=settings,
        json_output=arguments.json_output,
    )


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
    config = _with_encoder_override(load_config(arguments.config), arguments)
    if arguments.inputs_json is None and arguments.inputs_file is None:
        result = _run_config(config)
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
        expected_features=int(config.network.weights.shape[1]),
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


def _with_encoder_override(
    config: SimulationConfig,
    arguments: argparse.Namespace,
) -> SimulationConfig:
    selected = arguments.encode
    provided = {
        name
        for name in (
            "seed",
            "min_expected_value",
            "max_expected_value",
            "clip",
            "scale",
            "zero_policy",
            "out_of_range",
            "non_positive",
        )
        if getattr(arguments, name) is not None
    }
    if selected is None:
        if provided:
            option = _override_option_name(next(iter(sorted(provided))))
            raise ConfigurationError(f"{option} requires --encode")
        return config

    mode = _canonical_encoder(selected)
    current = config.encoder
    if mode == "rate":
        _reject_override_options(provided, {"seed", "max_expected_value", "clip"}, mode)
        seed = arguments.seed
        if seed is None and isinstance(current, RateEncoderConfig):
            seed = current.seed
        if seed is None:
            seed = secrets.randbits(128)
        max_expected_value = arguments.max_expected_value
        if max_expected_value is None and isinstance(current, RateEncoderConfig):
            max_expected_value = current.max_expected_value
        clip = arguments.clip
        if clip is None:
            clip = current.clip if isinstance(current, RateEncoderConfig) else False
        encoder: EncoderConfig = RateEncoderConfig(
            seed=seed,
            max_expected_value=max_expected_value,
            clip=clip,
        )
    elif mode == "linear":
        _reject_override_options(
            provided, {"zero_policy", "min_expected_value", "max_expected_value"}, mode
        )
        zero_policy = arguments.zero_policy
        if zero_policy is None:
            zero_policy = (
                current.zero_policy
                if isinstance(current, LinearLatencyEncoderConfig)
                else ZeroPolicy.NONE
            )
        min_expected_value = arguments.min_expected_value
        if min_expected_value is None:
            min_expected_value = (
                current.min_expected_value
                if isinstance(current, LinearLatencyEncoderConfig)
                else 0.0
            )
        max_expected_value = arguments.max_expected_value
        if max_expected_value is None:
            max_expected_value = (
                current.max_expected_value
                if isinstance(current, LinearLatencyEncoderConfig)
                else 1.0
            )
        encoder = LinearLatencyEncoderConfig(
            min_expected_value=min_expected_value,
            max_expected_value=max_expected_value,
            zero_policy=zero_policy,
        )
    else:
        _reject_override_options(
            provided,
            {"scale", "out_of_range", "non_positive"},
            mode,
        )
        scale = arguments.scale
        if scale is None and isinstance(current, ReciprocalLatencyEncoderConfig):
            scale = current.scale
        if scale is None:
            raise ConfigurationError(
                "--scale is required when --encode reciprocal-latency replaces the encoder"
            )
        out_of_range = arguments.out_of_range
        if out_of_range is None:
            out_of_range = (
                current.out_of_range
                if isinstance(current, ReciprocalLatencyEncoderConfig)
                else OutOfRangePolicy.ERROR
            )
        non_positive = arguments.non_positive
        if non_positive is None:
            non_positive = (
                current.non_positive
                if isinstance(current, ReciprocalLatencyEncoderConfig)
                else NonPositivePolicy.NO_SPIKE
            )
        encoder = ReciprocalLatencyEncoderConfig(
            scale=scale,
            out_of_range=out_of_range,
            non_positive=non_positive,
        )
    return replace(config, encoder=encoder)


def _canonical_encoder(value: str) -> str:
    if value == "rate":
        return "rate"
    if value in {"linear", "linear-latency", "linear_latency"}:
        return "linear"
    return "reciprocal"


def _reject_override_options(
    provided: set[str],
    allowed: set[str],
    mode: str,
) -> None:
    invalid = provided - allowed
    if invalid:
        name = sorted(invalid)[0]
        raise ConfigurationError(f"{_override_option_name(name)} is not valid with --encode {mode}")


def _override_option_name(name: str) -> str:
    return f"--{name.replace('_', '-')}"


def _run_config(config: SimulationConfig) -> SimulationResult:
    encoder_config = config.encoder
    if isinstance(encoder_config, RateEncoderConfig):
        input_spikes = RateEncoder(
            seed=encoder_config.seed,
            max_expected_value=encoder_config.max_expected_value,
            clip=encoder_config.clip,
        ).encode(config.input.values, config.simulation.timesteps)
    elif isinstance(encoder_config, LinearLatencyEncoderConfig):
        input_spikes = LinearLatencyEncoder(
            min_expected_value=encoder_config.min_expected_value,
            max_expected_value=encoder_config.max_expected_value,
            zero_policy=encoder_config.zero_policy,
        ).encode(config.input.values, config.simulation.timesteps)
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
    report: dict[str, object] = {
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
    if isinstance(configuration, Mapping):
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
    )
    _print_metadata_table(
        (
            ("Encoder", _encoder_label(report["encoder_type"])),
            *settings,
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

    def emit(self, report: Mapping[str, object], result: SimulationResult) -> None:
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
) -> None:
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
            return f"{inputs} input features -> {outputs} output neurons"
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
