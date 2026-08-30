"""Command-line integration contracts."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest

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
        ["demo", "handwritten", "--help"],
        ["encode", "rate", "--help"],
        ["encode", "latency", "--help"],
        ["simulate", "--help"],
        ["inspect", "--help"],
    ],
)
def test_each_required_command_supports_help(tmp_path: Path, arguments: list[str]) -> None:
    completed = _run_cli(arguments, cwd=tmp_path)

    assert completed.returncode == 0
    assert "usage: spikelab-snn" in completed.stdout
    assert completed.stderr == ""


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


def test_handwritten_demo_human_output_states_timelines_and_conventions(tmp_path: Path) -> None:
    completed = _run_cli(["demo", "handwritten"], cwd=tmp_path)

    assert completed.returncode == 0
    assert "input spikes: [[0, 0], [0, 1], [1, 0]" in completed.stdout
    assert "output spikes: [[0, 0], [1, 1], [1, 0]" in completed.stdout
    assert "spike counts: [2, 1]" in completed.stdout
    assert "reset convention: hard: firing neurons reset to zero" in completed.stdout
    assert "update convention: U_pre[t] = beta * U_post[t-1] + I[t]" in completed.stdout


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
    assert json.loads(rate.stdout) == {
        "encoder_type": "rate",
        "package_version": "0.1.0",
        "raw_input_values": [0.0, 1.0],
        "seed": 7,
        "shape": [2, 2],
        "spikes": [[0, 1], [0, 1]],
    }
    assert latency.returncode == 0
    assert json.loads(latency.stdout)["spikes"] == [
        [0, 0],
        [0, 1],
        [1, 0],
        [0, 0],
        [0, 0],
        [0, 0],
    ]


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
    assert summary["package_version"] == "0.1.0"
    assert summary["seed"] is None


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


def _write_config(tmp_path: Path, output: Path) -> Path:
    path = tmp_path / "simulation.toml"
    path.write_text(
        f'''[simulation]
timesteps = 6

[input]
values = [2.0, 3.0]

[encoder]
type = "reciprocal_latency"
scale = 6.0
out_of_range = "error"
non_positive = "no_spike"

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
