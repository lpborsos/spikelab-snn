"""Command-line entry point for SpikeLab SNN."""

from __future__ import annotations

import argparse
import json
import secrets
import sys
import textwrap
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
    load_inference_config,
    load_training_config,
    parse_config,
    parse_encoder,
    parse_input,
    parse_settings,
    read_config,
)
from spikelab_snn.configured import (
    _inference_report,
    _training_reports,
    build_encoder,
    encode_input,
    run_config,
)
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


class _HelpFormatter(argparse.RawDescriptionHelpFormatter):
    """Wrap prose without splitting option names; preserve example line breaks."""

    def _split_lines(self, text: str, width: int) -> list[str]:
        return textwrap.wrap(
            " ".join(text.split()), width, break_long_words=False, break_on_hyphens=False
        )

    def _fill_text(self, text: str, width: int, indent: str) -> str:
        if "\n" in text:
            return super()._fill_text(text, width, indent)
        return textwrap.fill(
            text,
            width,
            initial_indent=indent,
            subsequent_indent=indent,
            break_long_words=False,
            break_on_hyphens=False,
        )


def build_parser() -> argparse.ArgumentParser:
    """Build the complete command-line parser."""
    parser = argparse.ArgumentParser(
        prog="spikelab-snn",
        description="Encode inputs, run discrete LIF simulations, and inspect saved traces.",
        formatter_class=_HelpFormatter,
        epilog=(
            "Getting started:\n"
            "  spikelab-snn demo handwritten\n"
            "  spikelab-snn encode --help\n"
            "  spikelab-snn simulate --help\n\n"
            "Use COMMAND --help for options, input formats, and examples.\n"
            "The same commands are available through python -m spikelab_snn."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
        help="Show the installed package version and exit.",
    )
    commands = parser.add_subparsers(dest="command", title="commands", metavar="COMMAND")

    demo = commands.add_parser(
        "demo",
        help="Run a bundled demonstration.",
        description="Run a complete teaching example without a configuration file.",
        formatter_class=_HelpFormatter,
        epilog="Example:\n  spikelab-snn demo handwritten --encode delta",
    )
    demo_commands = demo.add_subparsers(
        dest="demo", title="demonstrations", metavar="DEMO", required=True
    )
    handwritten = demo_commands.add_parser(
        "handwritten",
        help="Run a complete teaching example.",
        usage="%(prog)s [OPTIONS]",
        description=(
            "Run a bundled input, encoder, and matching LIF network. Defaults to the "
            "reciprocal_latency example. Explicit options override the selected preset; "
            "omitted options retain its values, including stochastic seeds."
        ),
        formatter_class=_HelpFormatter,
        epilog=(
            "Examples:\n"
            "  spikelab-snn demo handwritten --encode delta\n"
            "  spikelab-snn demo handwritten --encode direct --direct-input spikes\n"
            "  spikelab-snn demo handwritten --encode population --output-encoder rate\n"
            "  spikelab-snn demo handwritten --output artifacts/demo\n\n"
            "Changing input width or population centers must still match the preset's\n"
            "weight columns. Use simulate --config FILE for a different network."
        ),
    )
    artifacts = handwritten.add_argument_group("artifact output")
    artifacts.add_argument(
        "--output",
        type=Path,
        metavar="DIRECTORY",
        help=(
            "Artifact path base; creates an epoch-nanosecond-prefixed sibling directory. "
            "Without this option no files are saved. With it, JSON and NPZ are saved "
            "unless explicit --save-* formats are selected."
        ),
    )
    artifacts.add_argument(
        "--save-json",
        action="store_true",
        help="Save summary.json metadata; requires --output. Combine with other --save-* flags.",
    )
    artifacts.add_argument(
        "--save-npz",
        action="store_true",
        help="Save all five lossless trace arrays in traces.npz; requires --output.",
    )
    artifacts.add_argument(
        "--save-csv",
        action="store_true",
        help="Save input/output spikes and pre/post-reset membrane CSV files; requires --output.",
    )
    handwritten.add_argument(
        "--direct-input",
        choices=("events", "spikes"),
        help=(
            "Direct demo only: events = timestamped ON/OFF records (default); "
            "spikes = the equivalent Boolean matrix without a physical clock."
        ),
    )
    _add_encoder_arguments(handwritten)
    _add_json_argument(handwritten)
    handwritten.set_defaults(handler=_demo_handwritten)

    encode = commands.add_parser(
        "encode",
        help="Encode a typed input as Boolean spike trains.",
        description=(
            "Encode one input without running a network or writing artifacts. Supply "
            "input, clock, and encoder settings through flags or --config FILE."
        ),
        formatter_class=_HelpFormatter,
        epilog=(
            "Examples:\n"
            "  spikelab-snn encode rate --values 0.1 0.8 --timesteps 6 --seed 7\n"
            "  spikelab-snn encode delta --config examples/handwritten-delta.toml\n\n"
            "Use encode ENCODER --help for parameters. Canonical encoder names are\n"
            "listed above; encode latency also accepts --method linear or reciprocal."
        ),
    )
    encode_commands = encode.add_subparsers(
        dest="encoder", title="encoders", metavar="ENCODER", required=True
    )
    descriptions = {
        EncoderType.RATE: "Bernoulli draws per step with normalized value as spike probability.",
        EncoderType.LINEAR_LATENCY: "One first spike per value, using full-window linear TTFS.",
        EncoderType.RECIPROCAL_LATENCY: "One spike at zero-based index ceil(scale / value) - 1.",
        EncoderType.DIRECT: "Pass through Boolean spikes or bin signed timestamped ON/OFF events.",
        EncoderType.DELTA: "Encode adjacent sample changes into feature-major ON/OFF channels.",
        EncoderType.POISSON: "Generate continuous exponential arrivals at magnitude-scaled rates.",
        EncoderType.POPULATION: "Gaussian features followed by linear TTFS, rate, or Poisson.",
        EncoderType.RANK_ORDER: "Fire at the count of strictly greater values; ties share a step.",
        EncoderType.BURST: "Fixed event count, starting at zero, with magnitude-dependent spacing.",
        EncoderType.PHASE: "Repeat magnitude-dependent offsets within a physical period.",
    }
    for mode in EncoderType:
        command = encode_commands.add_parser(
            mode.value,
            help=descriptions[mode],
            description=descriptions[mode],
            usage="%(prog)s [OPTIONS]",
            formatter_class=_HelpFormatter,
            epilog=_ENCODING_HELP_EPILOG,
        )
        command.add_argument(
            "--config",
            type=Path,
            metavar="FILE",
            help=(
                "UTF-8 TOML supplying [input], [encoder], and [simulation]; network/output "
                "tables are not needed. This subcommand selects the encoder. Explicit flags "
                "override TOML; omitted fields retain settings within the same mode."
            ),
        )
        _add_encoder_arguments(command, selection=False)
        _add_json_argument(command)
        command.set_defaults(handler=_encode)
    latency = encode_commands.add_parser(
        "latency",
        help="Select linear TTFS or reciprocal latency with --method.",
        usage="%(prog)s [OPTIONS]",
        description="Encode first-spike timing using the linear or reciprocal formula.",
        formatter_class=_HelpFormatter,
        epilog=_ENCODING_HELP_EPILOG,
    )
    latency.add_argument(
        "--method",
        choices=("linear", "reciprocal"),
        help=(
            "linear = full-window TTFS; reciprocal = ceil(scale/value)-1. "
            "Omitted: retain a configured latency mode, or use linear without a config."
        ),
    )
    latency.add_argument(
        "--config",
        type=Path,
        metavar="FILE",
        help=(
            "UTF-8 TOML with [input], [encoder], and [simulation]. Explicit flags override "
            "TOML; omitted fields retain settings within the same latency mode."
        ),
    )
    _add_encoder_arguments(latency, selection=False)
    _add_json_argument(latency)
    latency.set_defaults(handler=_encode)

    simulation = commands.add_parser(
        "simulate",
        help="Run a TOML-configured simulation.",
        usage="%(prog)s --config FILE [OPTIONS]",
        description=(
            "Run one configured input or a dataset of independent records. Explicit "
            "encoder/input/clock flags override TOML; omitted flags preserve configured "
            "values. Switching encoders discards old encoder settings. Network weights "
            "and output settings come from TOML, and weights must match encoded width."
        ),
        formatter_class=_HelpFormatter,
        epilog=(
            "Examples:\n"
            "  spikelab-snn simulate --config examples/handwritten-delta.toml\n"
            "  spikelab-snn simulate --config examples/handwritten-rate.toml --no-clip\n"
            "  spikelab-snn simulate --config examples/sequential.toml \\\n"
            "    --inputs-json '[[2,3],[3,2]]' --json\n\n"
            "Dataset records are finite static vectors or tagged objects containing\n"
            "values, samples, spikes, or events plus channel_count. Match the configured\n"
            "input kind, dimensions, and clock. The dataset replaces the fallback input;\n"
            "all records are validated and encoded before any output or artifacts.\n"
            "Membrane and encoding origins reset per record; only the RNG advances."
        ),
    )
    simulation.add_argument(
        "--config",
        type=Path,
        required=True,
        metavar="FILE",
        help=(
            "Required UTF-8 TOML with [simulation], [input], [encoder], [network], and "
            "[output]. Relative paths resolve from the current working directory."
        ),
    )
    dataset_group = simulation.add_argument_group(
        "sequential dataset", "Choose at most one source."
    )
    dataset = dataset_group.add_mutually_exclusive_group()
    dataset.add_argument(
        "--inputs-json",
        metavar="JSON",
        help=(
            "Nonempty JSON array of independent records, e.g. '[[2,3],[3,2]]' or "
            "'[{\"values\":[2,3]}]'. Use tagged objects for samples, events, or spikes."
        ),
    )
    dataset.add_argument(
        "--inputs-file",
        type=Path,
        metavar="PATH",
        help=(
            "UTF-8 .json array or .jsonl file with one record per nonblank line. "
            "Use '-' to read JSONL from standard input; suffixes are case-insensitive."
        ),
    )
    simulation.add_argument(
        "--csv",
        action="store_true",
        help=(
            "Also save input/output spikes and pre/post-reset membrane CSV files in "
            "the timestamp-prefixed run directory, even if TOML disables JSON/NPZ."
        ),
    )
    _add_encoder_arguments(simulation)
    _add_json_argument(simulation)
    simulation.set_defaults(handler=_simulate_config)

    inspect = commands.add_parser(
        "inspect",
        help="Inspect a saved simulation result.",
        description="Load saved traces and display timelines, channel identities, and metadata.",
        formatter_class=_HelpFormatter,
        epilog=(
            "Example:\n"
            "  spikelab-snn inspect --result artifacts/RUN --json\n\n"
            "For a sequential run, select a sample directory such as\n"
            "artifacts/RUN/samples/000000, not the dataset root. Inspection requires\n"
            "both summary.json and traces.npz; CSV-only exports cannot be loaded."
        ),
    )
    inspect.add_argument(
        "--result",
        type=Path,
        required=True,
        metavar="DIRECTORY",
        help="Required saved-result directory containing matching summary.json and traces.npz.",
    )
    _add_json_argument(inspect)
    inspect.set_defaults(handler=_inspect_result)
    train = commands.add_parser(
        "train",
        help="Inspect a two-layer SGD proposal or apply a declared update count.",
        description=(
            "Read strict direct-Boolean two-layer TOML. training.mode must explicitly "
            "select walkthrough (proposal only) or apply (positive updates count)."
        ),
        formatter_class=_HelpFormatter,
        epilog=(
            "Example:\n  spikelab-snn train --config training.toml --output artifacts/model --json"
        ),
    )
    train.add_argument(
        "--config",
        type=Path,
        required=True,
        metavar="FILE",
        help="Required training TOML: input spikes, hidden/output layers, and training settings.",
    )
    train.add_argument(
        "--output",
        type=Path,
        metavar="DIRECTORY",
        help=(
            "Apply mode only: save final model and training evidence in a unique "
            "<epoch_ns>-<name> sibling after successful calculation. No implicit overwrite."
        ),
    )
    train.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Emit versioned JSONL diagnostics: walkthrough, or updates then complete.",
    )
    train.set_defaults(handler=_train)

    infer = commands.add_parser(
        "infer",
        help="Run frozen two-layer inference from a saved model.",
        description=(
            "Load model.json and parameters.npz, then run both layers from their saved "
            "initial states. No target, learning settings, training, or model overrides."
        ),
        formatter_class=_HelpFormatter,
        epilog="Example:\n  spikelab-snn infer --model artifacts/RUN --config input.toml --json",
    )
    infer.add_argument(
        "--model",
        type=Path,
        required=True,
        metavar="DIRECTORY",
        help="Required trained-model directory; training evidence is not read.",
    )
    infer.add_argument(
        "--config",
        type=Path,
        required=True,
        metavar="FILE",
        help="Required TOML containing only [input] spikes, a nonempty Boolean matrix.",
    )
    infer.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Emit one versioned inference JSON record with both layers' forward traces.",
    )
    infer.set_defaults(handler=_infer)
    return parser


_ENCODER_ALIASES = {
    "linear": "linear_latency",
    "linear-latency": "linear_latency",
    "reciprocal": "reciprocal_latency",
    "reciprocal-latency": "reciprocal_latency",
    "temporal": "reciprocal_latency",
    "rank-order": "rank_order",
}
_ENCODER_SCALARS = (
    "seed",
    "min_expected_value",
    "max_expected_value",
    "scale",
    "delta_threshold",
    "max_rate_hz",
    "burst_spikes",
    "isi_min_ms",
    "isi_max_ms",
    "period_ms",
)
_ENCODER_POLICIES = {
    "zero_policy": ("none", "last", "period"),
    "out_of_range": ("error", "clip", "no_spike"),
    "non_positive": ("no_spike", "error"),
}


_ENCODING_HELP_EPILOG = (
    "Configuration rules:\n"
    "  Supply an input and positive --timesteps, directly or through TOML.\n"
    "  Only parameters for the selected encoder/output stage are valid; other\n"
    "  encoder groups above are reference information, not composable stages.\n"
    "  Required parameters have no implicit teaching-example defaults.\n"
    "  Standalone rate/poisson require --seed; population stochastic outputs\n"
    "  require --output-seed (or the corresponding configured seed).\n\n"
    "Examples:\n"
    "  spikelab-snn encode rate --values 0.1 0.8 --timesteps 6 --seed 7\n"
    "  spikelab-snn encode delta --timesteps 2 --delta-threshold 0.5 \\\n"
    "    --samples-json '[[0],[0.5],[0]]'\n"
    "  spikelab-snn encode population --values 3 --timesteps 6 \\\n"
    "    --centers 1 2 3 4 5 --sigma 1 --output-encoder linear_latency"
)


def _add_encoder_arguments(parser: argparse.ArgumentParser, *, selection: bool = True) -> None:
    if selection:
        parser.add_argument(
            "--encode",
            choices=tuple(EncoderType) + tuple(_ENCODER_ALIASES),
            metavar="MODE",
            help=(
                "Choices: %(choices)s. Aliases: linear / linear-latency = linear_latency; "
                "reciprocal / reciprocal-latency / temporal = reciprocal_latency; "
                "rank-order = rank_order. Omitted: retain TOML or the demo preset. "
                "Only options for the effective encoder are valid."
            ),
        )
    clock = parser.add_argument_group("run clock")
    clock.add_argument(
        "--timesteps",
        type=int,
        metavar="T",
        help="Positive integer output-row count, not milliseconds or delta sample count.",
    )
    clock.add_argument(
        "--timestep-ms",
        type=float,
        metavar="MS",
        help=(
            "Finite positive bin width in milliseconds; no implicit default. Required for "
            "events, poisson, burst, phase, and population poisson. Duration = T * MS; "
            "bins are half-open. Does not rescale LIF beta."
        ),
    )
    inputs = parser.add_argument_group(
        "input payload",
        "Choose one payload override, or retain the configured input. "
        "T = output rows; F = source features; E = encoded channels; K = population centers. "
        "Quote JSON arguments so the shell passes each as one value.",
    )
    payload = inputs.add_mutually_exclusive_group()
    payload.add_argument(
        "--values",
        type=float,
        nargs="+",
        metavar="VALUE",
        help=(
            "One or more finite static feature values. Rate/poisson/burst/phase use "
            "[0,1] unless scaled; linear latency uses its configured inclusive range. "
            "Rank/population accept finite signed values; reciprocal uses its policies."
        ),
    )
    payload.add_argument(
        "--samples-json",
        metavar="JSON",
        help=(
            "Delta only: finite time-major matrix (T+1,F), e.g. '[[0],[0.5],[0]]' for T=2. "
            "Row k encodes sample[k] -> sample[k+1]; no leading silent output row."
        ),
    )
    payload.add_argument(
        "--events-json",
        metavar="JSON",
        help=(
            'Direct only: list of {"time_ms":0,"channel":0,"polarity":1} records. '
            "0 <= time_ms < T*timestep_ms; integer channel in [0,channel_count); "
            "polarity 1=ON or -1=OFF. Empty/unsorted lists are valid. Requires "
            "--channel-count and --timestep-ms, directly or from TOML."
        ),
    )
    payload.add_argument(
        "--spikes-json",
        metavar="JSON",
        help=(
            "Direct only: time-major Boolean matrix (T,E), e.g. '[[true,false],[false,true]]'. "
            "Use true/false, not 0/1. Columns pass through without polarity expansion."
        ),
    )
    inputs.add_argument(
        "--channel-count",
        type=int,
        metavar="F",
        help=(
            "Positive integer source-channel count for direct events, including an empty "
            "list. Produces E=2*F columns ordered ON then OFF per feature."
        ),
    )
    magnitude = parser.add_argument_group("rate, Poisson, and magnitude scaling")
    magnitude.add_argument(
        "--seed",
        type=int,
        metavar="N",
        help=(
            "Non-negative integer local RNG seed for rate/poisson; population uses "
            "--output-seed. Required for standalone/configured stochastic encoding. "
            "Simulate generates and reports a seed when switching to a stochastic mode "
            "without one; demos retain the selected preset's seed."
        ),
    )
    magnitude.add_argument(
        "--max-expected-value",
        type=float,
        metavar="MAX",
        help=(
            "Rate/poisson/burst/phase: finite positive divisor, mapping [0,MAX] to [0,1]; "
            "omitted and unconfigured means already normalized. Linear latency: finite "
            "inclusive upper bound (default 1), greater than --min-expected-value with "
            "finite range width. Not valid for population or reciprocal latency."
        ),
    )
    magnitude.add_argument(
        "--normalized",
        action="store_true",
        help=(
            "Rate/poisson/burst/phase only: clear a configured normalization maximum "
            "and use values directly in [0,1]. Conflicts with --max-expected-value."
        ),
    )
    magnitude.add_argument(
        "--clip",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Rate only: --clip clamps normalized probabilities to [0,1]; --no-clip "
            "rejects values outside that range. Omitted: retain TOML; unresolved default "
            "is false. Not available for population rate."
        ),
    )
    magnitude.add_argument(
        "--max-rate-hz",
        type=float,
        metavar="HZ",
        help=(
            "Poisson only: required finite positive arrival rate at normalized magnitude 1. "
            "Rate = magnitude * HZ; zero is silent. Same-bin arrivals merge into one spike."
        ),
    )
    latency = parser.add_argument_group("latency and zero policies")
    latency.add_argument(
        "--min-expected-value",
        type=float,
        metavar="MIN",
        help=(
            "Linear latency only: finite inclusive lower input bound (default 0), "
            "strictly below MAX. Normalized minimum follows --zero-policy."
        ),
    )
    latency.add_argument(
        "--scale",
        type=float,
        metavar="SCALE",
        help="Reciprocal only: required finite positive scale; index = ceil(scale/value)-1.",
    )
    latency.add_argument(
        "--zero-policy",
        choices=_ENCODER_POLICIES["zero_policy"],
        help=(
            "Linear latency: none = raw minimum is silent (default), last = spike at T-1. "
            "Phase: none = zero magnitude is silent (default), period = first spike at "
            "one full period, then repeat. 'period' is invalid for linear latency; "
            "'last' is invalid for phase. Population TTFS uses --output-zero-policy."
        ),
    )
    latency.add_argument(
        "--out-of-range",
        choices=_ENCODER_POLICIES["out_of_range"],
        help=(
            "Reciprocal latency only, when index >= T: error = reject (default), "
            "clip = spike at T-1, no_spike = leave the channel silent."
        ),
    )
    latency.add_argument(
        "--non-positive",
        choices=_ENCODER_POLICIES["non_positive"],
        help=(
            "Reciprocal latency only, for values <= 0: no_spike = silence (default), "
            "error = reject the input."
        ),
    )
    delta = parser.add_argument_group("delta encoding")
    delta.add_argument(
        "--delta-threshold",
        type=float,
        metavar="DELTA",
        help=(
            "Required finite positive adjacent-change threshold in input units. "
            "Changes >= DELTA fire ON; <= -DELTA fire OFF. Smaller changes do not accumulate."
        ),
    )
    burst = parser.add_argument_group("burst and phase timing")
    burst.add_argument(
        "--burst-spikes",
        type=int,
        metavar="N",
        help=(
            "Burst only: required positive integer event count per feature, first event at "
            "zero even for zero magnitude. Collisions/window truncation can reduce visible spikes."
        ),
    )
    burst.add_argument(
        "--isi-min-ms",
        type=float,
        metavar="MS",
        help=(
            "Burst only: required finite positive shortest inter-spike interval, used at "
            "maximum magnitude. Must be <= --isi-max-ms."
        ),
    )
    burst.add_argument(
        "--isi-max-ms",
        type=float,
        metavar="MS",
        help=(
            "Burst only: required finite positive longest interval, used at zero magnitude. "
            "Must be >= --isi-min-ms; spacing interpolates linearly between bounds."
        ),
    )
    burst.add_argument(
        "--period-ms",
        type=float,
        metavar="MS",
        help=(
            "Phase only: required finite positive cycle duration. Positive magnitude s "
            "fires at (1-s)*MS, then every MS; zero follows --zero-policy."
        ),
    )
    population = parser.add_argument_group(
        "population representation",
        "Population only. Centers and widths use the same units as input values. "
        "Encoded columns are feature-major in supplied center order; weights must match F*K.",
    )
    population.add_argument(
        "--centers",
        type=float,
        nargs="+",
        metavar="CENTER",
        help="Required ordered finite Gaussian centers; at least one. K = list length.",
    )
    widths = population.add_mutually_exclusive_group()
    widths.add_argument(
        "--sigma",
        type=float,
        metavar="WIDTH",
        help=(
            "Finite positive shared Gaussian width (default 1 if neither width form resolves). "
            "Replaces configured sigmas; cannot be passed with --sigmas-json."
        ),
    )
    widths.add_argument(
        "--sigmas-json",
        metavar="JSON",
        help=(
            "Finite positive width matrix of exact shape (F,K), e.g. '[[0.5,1,1.5]]'. "
            "No row broadcasting. Replaces configured sigma; conflicts with --sigma."
        ),
    )
    stage = parser.add_argument_group(
        "population output stage",
        "Population only. Gaussian responses are already in [0,1]; no second normalization.",
    )
    stage.add_argument(
        "--output-encoder",
        choices=("linear_latency", "linear", "rate", "poisson"),
        metavar="MODE",
        help=(
            "Required output stage: linear_latency (alias linear) = TTFS; rate = Bernoulli; "
            "poisson = continuous arrivals requiring timestep-ms. Omitted: retain TOML, "
            "or use linear_latency for the population demo."
        ),
    )
    stage.add_argument(
        "--output-seed",
        type=int,
        metavar="N",
        help=(
            "Non-negative integer RNG seed for population rate/poisson. Required for "
            "standalone/TOML; simulate generates one on an unseeded stochastic stage switch. "
            "Omitted in demos: retain the preset seed."
        ),
    )
    stage.add_argument(
        "--output-zero-policy",
        choices=("none", "last"),
        help=(
            "Population linear TTFS only: none = exact zero response is silent (default); "
            "last = zero response spikes at T-1. Includes Gaussian underflow to zero."
        ),
    )
    stage.add_argument(
        "--output-max-rate-hz",
        type=float,
        metavar="HZ",
        help="Population Poisson only: required finite positive max rate; rate = response * HZ.",
    )


def _add_json_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help=(
            "Write JSON instead of human-readable tables; errors still go to stderr. "
            "Sequential simulation emits JSONL: one object per sample, then a summary."
        ),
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


def _train(arguments: argparse.Namespace) -> None:
    config = load_training_config(arguments.config)
    for report in _training_reports(config, output=arguments.output):
        _emit_training_report(report, json_output=arguments.json_output)


def _infer(arguments: argparse.Namespace) -> None:
    config = load_inference_config(arguments.config)
    report = _inference_report(config, arguments.model)
    _emit_training_report(report, json_output=arguments.json_output)


def _emit_training_report(report: Mapping[str, object], *, json_output: bool) -> None:
    if json_output:
        print(json.dumps(report, allow_nan=False, separators=(",", ":")), flush=True)
        return
    print(f"\nTwo-layer {report['kind']}", flush=True)
    rows: list[tuple[object, ...]] = []

    def append_rows(path: str, value: object) -> None:
        if isinstance(value, Mapping):
            for key, child in value.items():
                if path == "proposal" and key == "network":
                    key = "original_network"
                append_rows(f"{path}.{key}" if path else str(key), child)
        elif isinstance(value, list) and value and isinstance(value[0], list):
            for index, row in enumerate(value):
                rows.append((path, index, row))
        else:
            rows.append((path, "-", value))

    append_rows("", report)
    _print_table(("LAYER / FIELD", "TIME / INDEX", "VALUE"), rows, flush=True)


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
        if "row_alignment" in metadata:
            rows.append(("Input row alignment", metadata["row_alignment"]))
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
