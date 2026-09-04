"""Process-boundary tests for executable examples and the benchmark."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def _run_python(*arguments: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(_REPOSITORY_ROOT / "src")
    return subprocess.run(
        [sys.executable, *arguments],
        cwd=cwd,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_handwritten_config_executes_complete_reference_example(tmp_path: Path) -> None:
    completed = _run_python(
        "-m",
        "spikelab_snn",
        "simulate",
        "--config",
        str(_REPOSITORY_ROOT / "examples" / "handwritten-reciprocal-latency.toml"),
        "--json",
        cwd=tmp_path,
    )

    assert completed.returncode == 0
    assert completed.stderr == ""
    report = json.loads(completed.stdout)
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


@pytest.mark.parametrize(
    ("filename", "encoder_type", "input_spikes", "spike_counts"),
    [
        (
            "handwritten-rate.toml",
            "rate",
            [[0, 0], [0, 1], [1, 0], [1, 0], [0, 1], [1, 1]],
            [5, 3],
        ),
        (
            "handwritten-linear-latency.toml",
            "linear_latency",
            [[0, 0], [0, 0], [0, 1], [1, 0], [0, 0], [0, 0]],
            [2, 1],
        ),
    ],
)
def test_additional_handwritten_encoder_configs_run_complete_network(
    tmp_path: Path,
    filename: str,
    encoder_type: str,
    input_spikes: list[list[int]],
    spike_counts: list[int],
) -> None:
    completed = _run_python(
        "-m",
        "spikelab_snn",
        "simulate",
        "--config",
        str(_REPOSITORY_ROOT / "examples" / filename),
        "--json",
        cwd=tmp_path,
    )

    assert completed.returncode == 0
    assert completed.stderr == ""
    report = json.loads(completed.stdout)
    assert report["encoder_type"] == encoder_type
    assert report["input_spikes"] == input_spikes
    assert report["output_shape"] == [6, 2]
    assert report["spike_counts"] == spike_counts


def test_sequential_config_executes_inline_dataset_example(tmp_path: Path) -> None:
    completed = _run_python(
        "-m",
        "spikelab_snn",
        "simulate",
        "--config",
        str(_REPOSITORY_ROOT / "examples" / "sequential.toml"),
        "--inputs-json",
        "[[2, 3], [4, 5], [6, 7]]",
        "--json",
        cwd=tmp_path,
    )

    assert completed.returncode == 0
    assert completed.stderr == ""
    records = [json.loads(line) for line in completed.stdout.splitlines()]
    assert [record["sample_index"] for record in records[:-1]] == [0, 1, 2]
    assert records[-1]["record_type"] == "summary"
    assert records[-1]["samples_processed"] == 3
    output = tmp_path / str(records[-1]["artifact_directory"])
    assert (output / "manifest.jsonl").is_file()
    for sample_index in range(3):
        sample = output / "samples" / f"{sample_index:06d}"
        assert {path.name for path in sample.iterdir()} == {"summary.json", "traces.npz"}


def test_seeded_rate_encoding_example_is_reproducible(tmp_path: Path) -> None:
    script = str(_REPOSITORY_ROOT / "examples" / "rate_encoding.py")
    first = _run_python(script, cwd=tmp_path)
    second = _run_python(script, cwd=tmp_path)

    assert first.returncode == second.returncode == 0
    assert first.stderr == second.stderr == ""
    assert first.stdout == second.stdout
    assert first.stdout == (
        "[[0 0]\n [0 1]\n [1 0]\n [1 0]\n [0 1]\n [1 1]\n [1 1]\n [0 1]\n [0 0]\n [0 0]]\n"
    )


def test_reset_comparison_example_shows_distinct_reset_traces(tmp_path: Path) -> None:
    completed = _run_python(
        str(_REPOSITORY_ROOT / "examples" / "reset_comparison.py"), cwd=tmp_path
    )

    assert completed.returncode == 0
    assert completed.stderr == ""
    traces = json.loads(completed.stdout)
    assert traces["hard"] == {
        "membrane_pre_reset": [0.75, 1.5, 0.75],
        "output_spikes": [0, 1, 0],
        "membrane_post_reset": [0.75, 0.0, 0.75],
    }
    assert traces["soft"] == {
        "membrane_pre_reset": [0.75, 1.5, 1.25],
        "output_spikes": [0, 1, 1],
        "membrane_post_reset": [0.75, 0.5, 0.25],
    }


def test_inhibitory_weight_example_reduces_synaptic_current(tmp_path: Path) -> None:
    completed = _run_python(
        str(_REPOSITORY_ROOT / "examples" / "inhibitory_weight.py"), cwd=tmp_path
    )

    assert completed.returncode == 0
    assert completed.stderr == ""
    trace = json.loads(completed.stdout)
    assert trace == {
        "input_spikes": [[1, 0], [1, 1], [0, 1]],
        "synaptic_current": [1.0, 0.25, -0.75],
        "output_spikes": [1, 0, 0],
        "membrane_post_reset": [0.0, 0.25, -0.625],
    }


def test_benchmark_runs_representative_dimensions_without_a_time_gate(tmp_path: Path) -> None:
    completed = _run_python(
        str(_REPOSITORY_ROOT / "benchmarks" / "benchmark_dense_lif.py"),
        "--repeats",
        "1",
        cwd=tmp_path,
    )

    assert completed.returncode == 0
    assert completed.stderr == ""
    report = json.loads(completed.stdout)
    assert report["benchmark"] == "dense_lif"
    assert report["dimensions"] == {
        "input_features": 100,
        "output_neurons": 100,
        "timesteps": 1_000,
    }
    assert report["repeats"] == 1
    assert report["median_seconds"] > 0.0
    assert report["minimum_seconds"] > 0.0
    assert report["output_spike_count"] >= 0
    assert set(report["environment"]) == {"platform", "python", "numpy", "spikelab_snn"}
