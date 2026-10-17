"""Command-line integration contracts."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest

from spikelab_snn import __version__

_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def _run_cli(arguments: Sequence[str], *, cwd: Path) -> subprocess.CompletedProcess[str]:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(_REPOSITORY_ROOT / "src")
    return subprocess.run(
        [sys.executable, "-m", "spikelab_snn", *arguments],
        cwd=cwd,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )


@pytest.mark.parametrize(
    "arguments",
    [
        ["--help"],
        ["demo", "--help"],
        ["demo", "handwritten", "--help"],
        ["encode", "--help"],
        *[
            ["encode", mode, "--help"]
            for mode in (
                "rate",
                "linear_latency",
                "reciprocal_latency",
                "latency",
                "direct",
                "delta",
                "poisson",
                "population",
                "rank_order",
                "burst",
                "phase",
            )
        ],
        ["simulate", "--help"],
        ["inspect", "--help"],
    ],
)
def test_each_required_command_supports_help(tmp_path: Path, arguments: list[str]) -> None:
    completed = _run_cli(arguments, cwd=tmp_path)

    assert completed.returncode == 0
    assert "usage: spikelab-snn" in completed.stdout
    assert completed.stderr == ""


@pytest.mark.parametrize("command", [["simulate"], ["demo", "handwritten"]])
def test_selection_help_exposes_every_encoder_name_and_alias(
    command: list[str], tmp_path: Path
) -> None:
    completed = _run_cli([*command, "--help"], cwd=tmp_path)
    assert completed.returncode == 0 and completed.stderr == ""
    for choice in (
        "rate",
        "linear_latency",
        "reciprocal_latency",
        "direct",
        "delta",
        "poisson",
        "population",
        "rank_order",
        "burst",
        "phase",
        "linear",
        "linear-latency",
        "reciprocal",
        "reciprocal-latency",
        "temporal",
        "rank-order",
    ):
        assert choice in completed.stdout, f"{choice} is missing from {command} help"


def test_help_keeps_long_flags_intact_and_explains_structured_inputs(tmp_path: Path) -> None:
    completed = _run_cli(["simulate", "--help"], cwd=tmp_path)
    assert completed.returncode == 0 and completed.stderr == ""
    help_text = " ".join(completed.stdout.split())
    for schema in ("(T+1,F)", "(T,E)", "(F,K)", "time_ms", "channel", "polarity"):
        assert schema in help_text, f"{schema} is missing from input help"
    assert "1=ON" in help_text and "-1=OFF" in help_text
    # Flags in prose must remain copyable rather than breaking at internal hyphens.
    assert "--channel- count" not in help_text
    assert "--min- expected-value" not in help_text


def test_handwritten_demo_reports_complete_golden_result_as_json(tmp_path: Path) -> None:
    completed = _run_cli(["demo", "handwritten", "--json"], cwd=tmp_path)

    assert completed.returncode == 0
    assert completed.stderr == ""
    report = json.loads(completed.stdout)
    assert report["encoder_type"] == "reciprocal_latency"
    assert report["raw_input_values"] == [2.0, 3.0]
    assert report["input_shape"] == [6, 2]
    assert report["output_shape"] == [6, 2]
    assert report["input_spikes"] == [
        [0, 0],
        [0, 1],
        [1, 0],
        [0, 0],
        [0, 0],
        [0, 0],
    ]
    assert report["output_spikes"] == [
        [0, 0],
        [1, 1],
        [1, 0],
        [0, 0],
        [0, 0],
        [0, 0],
    ]
    assert report["spike_counts"] == [2, 1]
    assert report["first_spike_times"] == [1, 1]
    assert report["reset_mode"] == "hard"
    assert "U_post[t-1]" in report["update_convention"]
    assert report["artifact_paths"] == []


@pytest.mark.parametrize(
    ("mode", "encoder_type", "input_values"),
    [
        ("rate", "rate", [0.4, 0.6]),
        ("linear-latency", "linear_latency", [2.0, 3.0]),
        ("reciprocal-latency", "reciprocal_latency", [2.0, 3.0]),
        ("temporal", "reciprocal_latency", [2.0, 3.0]),
    ],
)
def test_handwritten_demo_runs_complete_network_with_each_encoder(
    tmp_path: Path,
    mode: str,
    encoder_type: str,
    input_values: list[float],
) -> None:
    completed = _run_cli(
        ["demo", "handwritten", "--encode", mode, "--json"],
        cwd=tmp_path,
    )

    assert completed.returncode == 0
    assert completed.stderr == ""
    report = json.loads(completed.stdout)
    assert report["encoder_type"] == encoder_type
    assert report["raw_input_values"] == input_values
    assert report["input_shape"] == [6, 2]
    assert report["output_shape"] == [6, 2]
    assert len(report["output_spikes"]) == 6
    assert len(report["spike_counts"]) == 2
    assert report["seed"] == (7 if mode == "rate" else None)


def test_temporal_alias_matches_reciprocal_handwritten_simulation(tmp_path: Path) -> None:
    temporal = _run_cli(
        ["demo", "handwritten", "--encode", "temporal", "--json"],
        cwd=tmp_path,
    )
    reciprocal = _run_cli(
        ["demo", "handwritten", "--encode", "reciprocal-latency", "--json"],
        cwd=tmp_path,
    )

    assert temporal.returncode == reciprocal.returncode == 0
    assert json.loads(temporal.stdout) == json.loads(reciprocal.stdout)


def test_handwritten_demo_human_output_uses_descriptive_timeline_tables(
    tmp_path: Path,
) -> None:
    completed = _run_cli(["demo", "handwritten"], cwd=tmp_path)

    assert completed.returncode == 0
    assert completed.stderr == ""
    rows = [
        [cell.strip() for cell in line.strip("|").split("|")]
        for line in completed.stdout.splitlines()
        if line.startswith("|")
    ]
    assert ["S0-T1", "2", "[0,0,1,0,0,0]", "[0,1,1,0,0,0]", "2", "1"] in rows
    assert ["S0-T2", "3", "[0,1,0,0,0,0]", "[0,1,0,0,0,0]", "1", "1"] in rows


def test_rate_simulation_settings_report_max_expected_value(tmp_path: Path) -> None:
    completed = _run_cli(
        [
            "simulate",
            "--encode",
            "rate",
            "--config",
            str(_REPOSITORY_ROOT / "examples" / "handwritten-rate.toml"),
        ],
        cwd=tmp_path,
    )

    assert completed.returncode == 0
    assert completed.stderr == ""
    assert "| Encoder            | Rate" in completed.stdout
    assert "| Max expected value | 5" in completed.stdout


def test_handwritten_demo_optionally_saves_each_trace_format(tmp_path: Path) -> None:
    output = tmp_path / "demo"
    completed = _run_cli(
        [
            "demo",
            "handwritten",
            "--output",
            str(output),
            "--save-json",
            "--save-npz",
            "--save-csv",
            "--json",
        ],
        cwd=tmp_path,
    )

    assert completed.returncode == 0
    report = json.loads(completed.stdout)
    expected_names = {
        "summary.json",
        "traces.npz",
        "input_spikes.csv",
        "output_spikes.csv",
        "membrane_pre_reset.csv",
        "membrane_post_reset.csv",
    }
    artifact_paths = [Path(path) for path in report["artifact_paths"]]
    assert {path.name for path in artifact_paths} == expected_names
    run_directory = artifact_paths[0].parent
    suffix = f"-{output.name}"
    assert run_directory.name.endswith(suffix)
    assert run_directory.name[: -len(suffix)].isdigit()
    assert {path.name for path in run_directory.iterdir()} == expected_names
    assert (run_directory / "output_spikes.csv").read_text(encoding="utf-8").splitlines() == [
        "0,0",
        "1,1",
        "1,0",
        "0,0",
        "0,0",
        "0,0",
    ]


def test_encode_commands_emit_deterministic_time_major_json(tmp_path: Path) -> None:
    rate = _run_cli(
        [
            "encode",
            "rate",
            "--values",
            "0",
            "1",
            "--timesteps",
            "2",
            "--seed",
            "7",
            "--json",
        ],
        cwd=tmp_path,
    )
    latency = _run_cli(
        [
            "encode",
            "latency",
            "--method",
            "reciprocal",
            "--scale",
            "6",
            "--values",
            "2",
            "3",
            "--timesteps",
            "6",
            "--json",
        ],
        cwd=tmp_path,
    )

    assert rate.returncode == 0
    expected = {
        "encoder_type": "rate",
        "package_version": __version__,
        "raw_input_values": [0.0, 1.0],
        "seed": 7,
        "shape": [2, 2],
        "spikes": [[0, 1], [0, 1]],
    }
    rate_report = json.loads(rate.stdout)
    assert {key: rate_report[key] for key in expected} == expected
    assert latency.returncode == 0
    assert json.loads(latency.stdout)["spikes"] == [
        [0, 0],
        [0, 1],
        [1, 0],
        [0, 0],
        [0, 0],
        [0, 0],
    ]


def test_linear_latency_cli_normalizes_raw_values_and_handles_minimum(tmp_path: Path) -> None:
    completed = _run_cli(
        [
            "encode",
            "latency",
            "--method",
            "linear",
            "--values",
            "0",
            "2",
            "3",
            "5",
            "--timesteps",
            "6",
            "--min-expected-value",
            "0",
            "--max-expected-value",
            "5",
            "--zero-policy",
            "last",
            "--json",
        ],
        cwd=tmp_path,
    )

    assert completed.returncode == 0
    assert completed.stderr == ""
    report = json.loads(completed.stdout)
    assert report["raw_input_values"] == [0, 2, 3, 5]
    assert report["spikes"] == [
        [0, 0, 0, 1],
        [0, 0, 0, 0],
        [0, 0, 1, 0],
        [0, 1, 0, 0],
        [0, 0, 0, 0],
        [1, 0, 0, 0],
    ]
    assert report["min_expected_value"] == 0
    assert report["max_expected_value"] == 5


@pytest.mark.parametrize(
    ("options", "exit_code", "diagnostic"),
    [
        (["--min-expected-value", "5", "--max-expected-value", "5"], 2, "max_expected_value"),
        (["--min-expected-value", "0", "--max-expected-value", "1"], 3, "index"),
    ],
)
def test_latency_cli_rejects_invalid_or_inapplicable_ranges(
    tmp_path: Path, options: list[str], exit_code: int, diagnostic: str
) -> None:
    completed = _run_cli(
        ["encode", "latency", "--values", "2", "3", "--timesteps", "6", *options, "--json"],
        cwd=tmp_path,
    )

    assert completed.returncode == exit_code
    assert completed.stdout == ""
    assert diagnostic in completed.stderr
    assert "Traceback" not in completed.stderr


def test_successful_human_cli_modes_share_ascii_table_style(tmp_path: Path) -> None:
    output = tmp_path / "result"
    config = _write_config(tmp_path, output)
    saved = _run_cli(["simulate", "--config", str(config), "--json"], cwd=tmp_path)
    result_directory = Path(json.loads(saved.stdout)["artifact_paths"][0]).parent
    commands = (
        ["demo", "handwritten"],
        ["encode", "rate", "--values", "0", "1", "--timesteps", "2", "--seed", "7"],
        [
            "encode",
            "latency",
            "--method",
            "reciprocal",
            "--scale",
            "6",
            "--values",
            "2",
            "3",
            "--timesteps",
            "6",
        ],
        ["simulate", "--config", str(config)],
        ["inspect", "--result", str(result_directory)],
    )

    for command in commands:
        completed = _run_cli(command, cwd=tmp_path)

        assert completed.returncode == 0
        assert completed.stderr == ""
        assert completed.stdout.startswith("+")
        assert "| SAMPLE ID" in completed.stdout
        assert "| INPUT VALUE" in completed.stdout
        assert "| INPUT TIMELINE" in completed.stdout
        assert "| OUTPUT TIMELINE" in completed.stdout
        assert "| SPIKE COUNT" in completed.stdout
        assert "| FIRST SPIKE" in completed.stdout

    inspected = _run_cli(["inspect", "--result", str(result_directory)], cwd=tmp_path)
    assert "| RESULT          | VALUE" in inspected.stdout
    assert "| Summary         | " in inspected.stdout
    assert str(result_directory / "summary.json") in inspected.stdout
    assert "| Trace arrays    | " in inspected.stdout
    assert str(result_directory / "traces.npz") in inspected.stdout


def test_simulate_saves_configured_artifacts_and_inspect_reloads_them(tmp_path: Path) -> None:
    output = tmp_path / "result"
    config = _write_config(tmp_path, output)

    simulated = _run_cli(["simulate", "--config", str(config), "--json"], cwd=tmp_path)

    assert simulated.returncode == 0
    assert simulated.stderr == ""
    report = json.loads(simulated.stdout)
    assert report["spike_counts"] == [2, 1]
    artifact_paths = [Path(path) for path in report["artifact_paths"]]
    assert [path.name for path in artifact_paths] == ["summary.json", "traces.npz"]
    run_directory = artifact_paths[0].parent
    suffix = f"-{output.name}"
    assert run_directory.name.endswith(suffix)
    assert run_directory.name[: -len(suffix)].isdigit()
    assert (run_directory / "summary.json").is_file()
    assert (run_directory / "traces.npz").is_file()

    inspected = _run_cli(["inspect", "--result", str(run_directory), "--json"], cwd=tmp_path)

    assert inspected.returncode == 0
    assert inspected.stderr == ""
    summary = json.loads(inspected.stdout)
    assert summary["configuration"]["encoder"]["type"] == "reciprocal_latency"
    assert summary["shapes"]["input_spikes"] == [6, 2]
    assert summary["shapes"]["output_spikes"] == [6, 2]
    assert summary["spike_counts"] == [2, 1]
    assert summary["first_spike_times"] == [1, 1]
    assert summary["package_version"] == __version__
    assert summary["seed"] is None


def test_simulate_encoder_override_drives_output_and_serialized_metadata(
    tmp_path: Path,
) -> None:
    output = tmp_path / "overridden"
    config = _write_config(tmp_path, output)

    completed = _run_cli(
        [
            "simulate",
            "--config",
            str(config),
            "--encode",
            "rate",
            "--seed",
            "11",
            "--max-expected-value",
            "3",
            "--json",
        ],
        cwd=tmp_path,
    )

    assert completed.returncode == 0
    assert completed.stderr == ""
    report = json.loads(completed.stdout)
    assert report["encoder_type"] == "rate"
    assert report["seed"] == 11
    assert report["max_expected_value"] == 3.0
    assert report["input_shape"] == [6, 2]
    assert report["output_shape"] == [6, 2]
    summary_path = next(
        Path(path) for path in report["artifact_paths"] if path.endswith("summary.json")
    )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["seed"] == 11
    assert summary["configuration"]["encoder"] == {
        "type": "rate",
        "seed": 11,
        "max_expected_value": 3.0,
        "clip": False,
    }


@pytest.mark.parametrize(
    ("options", "minimum", "maximum", "input_spikes"),
    [
        ([], -5, 5, [[0, 0], [0, 1], [1, 0], [0, 0], [0, 0], [0, 0]]),
        (
            ["--min-expected-value", "1"],
            1,
            5,
            [[0, 0], [0, 0], [0, 0], [0, 1], [1, 0], [0, 0]],
        ),
        (
            ["--max-expected-value", "15"],
            -5,
            15,
            [[0, 0], [0, 0], [0, 0], [1, 1], [0, 0], [0, 0]],
        ),
    ],
)
def test_linear_simulation_preserves_unoverridden_bounds_and_saves_effective_range(
    tmp_path: Path,
    options: list[str],
    minimum: float,
    maximum: float,
    input_spikes: list[list[int]],
) -> None:
    config = _write_config(
        tmp_path,
        tmp_path / "linear",
        encoder_toml='type = "linear_latency"\nmin_expected_value = -5\nmax_expected_value = 5',
    )
    completed = _run_cli(
        ["simulate", "--config", str(config), "--encode", "linear", *options, "--json"],
        cwd=tmp_path,
    )

    assert completed.returncode == 0
    assert completed.stderr == ""
    report = json.loads(completed.stdout)
    assert report["input_spikes"] == input_spikes
    assert report["min_expected_value"] == minimum
    assert report["max_expected_value"] == maximum
    summary_path = next(
        Path(path) for path in report["artifact_paths"] if path.endswith("summary.json")
    )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["configuration"]["encoder"] == {
        "type": "linear_latency",
        "min_expected_value": minimum,
        "max_expected_value": maximum,
        "zero_policy": "none",
    }


def test_simulate_rate_override_generates_reported_reproducible_seed(
    tmp_path: Path,
) -> None:
    output = tmp_path / "automatic-seed"
    config = _write_config(tmp_path, output)
    base_arguments = [
        "simulate",
        "--config",
        str(config),
        "--encode",
        "rate",
        "--max-expected-value",
        "3",
        "--json",
    ]

    automatic = _run_cli(base_arguments, cwd=tmp_path)

    assert automatic.returncode == 0
    assert automatic.stderr == ""
    automatic_report = json.loads(automatic.stdout)
    seed = automatic_report["seed"]
    assert isinstance(seed, int)
    assert 0 <= seed < 2**128
    reproduced = _run_cli([*base_arguments[:-1], "--seed", str(seed), "--json"], cwd=tmp_path)
    assert reproduced.returncode == 0
    reproduced_report = json.loads(reproduced.stdout)
    assert reproduced_report["seed"] == seed
    assert reproduced_report["input_spikes"] == automatic_report["input_spikes"]
    assert reproduced_report["output_spikes"] == automatic_report["output_spikes"]
    assert reproduced_report["spike_counts"] == automatic_report["spike_counts"]

    summary_path = next(
        Path(path) for path in automatic_report["artifact_paths"] if path.endswith("summary.json")
    )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["seed"] == seed
    assert summary["configuration"]["encoder"]["seed"] == seed


def test_known_failures_use_documented_exit_codes_without_tracebacks(tmp_path: Path) -> None:
    invalid_usage = _run_cli(["demo"], cwd=tmp_path)
    missing_config = _run_cli(
        ["simulate", "--config", str(tmp_path / "missing.toml")], cwd=tmp_path
    )
    validation_failure = _run_cli(
        [
            "encode",
            "latency",
            "--method",
            "reciprocal",
            "--scale",
            "6",
            "--values",
            "0.5",
            "--timesteps",
            "2",
        ],
        cwd=tmp_path,
    )
    output = tmp_path / "existing"
    config = _write_config(tmp_path, output)
    first_save = _run_cli(["simulate", "--config", str(config), "--json"], cwd=tmp_path)
    second_save = _run_cli(["simulate", "--config", str(config), "--json"], cwd=tmp_path)

    assert invalid_usage.returncode == 2
    assert "the following arguments are required: DEMO" in invalid_usage.stderr
    assert missing_config.returncode == 2
    assert "unable to read configuration" in missing_config.stderr
    assert validation_failure.returncode == 3
    assert "exceeds the available timesteps" in validation_failure.stderr
    assert first_save.returncode == 0
    assert second_save.returncode == 0
    first_directory = Path(json.loads(first_save.stdout)["artifact_paths"][0]).parent
    second_directory = Path(json.loads(second_save.stdout)["artifact_paths"][0]).parent
    assert first_directory != second_directory
    for completed in (invalid_usage, missing_config, validation_failure):
        assert completed.stdout == ""
        assert "Traceback" not in completed.stderr


def _write_config(
    tmp_path: Path,
    output: Path,
    *,
    encoder_toml: str = (
        'type = "reciprocal_latency"\nscale = 6.0\n'
        'out_of_range = "error"\nnon_positive = "no_spike"'
    ),
) -> Path:
    path = tmp_path / "simulation.toml"
    path.write_text(
        f'''[simulation]
timesteps = 6

[input]
values = [2.0, 3.0]

[encoder]
{encoder_toml}

[network]
weights = [[0.5, 1.5], [-1.0, 2.0]]
threshold = [0.1, 0.5]
beta = [0.5, 0.5]
reset_mode = "hard"
initial_membrane = [0.0, 0.0]

[output]
directory = "{output.as_posix()}"
save_json = true
save_npz = true
save_plots = false
''',
        encoding="utf-8",
    )
    return path
