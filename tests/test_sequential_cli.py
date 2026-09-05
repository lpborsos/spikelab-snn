"""Sequential configured-input CLI integration contracts."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from spikelab_snn.encoding import RateEncoder

_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def _environment() -> dict[str, str]:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(_REPOSITORY_ROOT / "src")
    return environment


def _run_cli(
    arguments: Sequence[str], *, cwd: Path, stdin: str | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "spikelab_snn", *arguments],
        cwd=cwd,
        env=_environment(),
        input=stdin,
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )


def _records(stdout: str) -> list[dict[str, object]]:
    return [json.loads(line) for line in stdout.splitlines()]


def _run_directories(requested: Path) -> list[Path]:
    suffix = f"-{requested.name}"
    return sorted(
        path
        for path in requested.parent.iterdir()
        if path.is_dir() and path.name.endswith(suffix) and path.name[: -len(suffix)].isdigit()
    )


def _only_run_directory(requested: Path) -> Path:
    directories = _run_directories(requested)
    assert len(directories) == 1
    return directories[0]


def _write_config(
    tmp_path: Path,
    *,
    output: Path | None = None,
    save_json: bool = False,
    save_npz: bool = False,
    save_plots: bool = False,
    encoder: str = "reciprocal",
    timesteps: int = 6,
    initial_membrane: str = "[0.0, 0.0]",
    weights: str = "[[0.5, 1.5], [-1.0, 2.0]]",
    threshold: str = "[0.1, 0.5]",
    beta: str = "[0.5, 0.5]",
) -> Path:
    output = tmp_path / "unused-output" if output is None else output
    if encoder == "rate":
        encoder_table = """type = "rate"
seed = 17
max_expected_value = 1.0
clip = false"""
    else:
        encoder_table = '''type = "reciprocal_latency"
scale = 6.0
out_of_range = "error"
non_positive = "no_spike"'''
    path = tmp_path / f"simulation-{len(list(tmp_path.glob('simulation-*.toml')))}.toml"
    path.write_text(
        f'''[simulation]
timesteps = {timesteps}

[input]
values = [2.0, 3.0]

[encoder]
{encoder_table}

[network]
weights = {weights}
threshold = {threshold}
beta = {beta}
reset_mode = "hard"
initial_membrane = {initial_membrane}

[output]
directory = "{output.as_posix()}"
save_json = {str(save_json).lower()}
save_npz = {str(save_npz).lower()}
save_plots = {str(save_plots).lower()}
''',
        encoding="utf-8",
    )
    return path


def test_inline_dataset_emits_ordered_samples_and_exact_completion_summary(tmp_path: Path) -> None:
    config = _write_config(tmp_path)

    completed = _run_cli(
        [
            "simulate",
            "--config",
            str(config),
            "--inputs-json",
            "[[2, 3], [4, 5], [6, 7]]",
            "--json",
        ],
        cwd=tmp_path,
    )

    assert completed.returncode == 0
    assert completed.stderr == ""
    records = _records(completed.stdout)
    assert [record["record_type"] for record in records] == ["sample"] * 3 + ["summary"]
    assert [record["sample_index"] for record in records[:-1]] == [0, 1, 2]
    first = records[0]
    assert first["raw_input_values"] == [2.0, 3.0]
    assert first["input_shape"] == [6, 2]
    assert first["output_shape"] == [6, 2]
    assert first["spike_counts"] == [2, 1]
    assert first["first_spike_times"] == [1, 1]
    assert first["spike_count_winner"] == 0
    assert first["spike_count_ties"] == [0]
    assert first["first_spike_winner"] == 0
    assert first["first_spike_ties"] == [0, 1]
    assert first["encoder_type"] == "reciprocal_latency"
    assert first["seed"] is None
    assert first["artifact_paths"] == []
    summary = records[-1]
    assert summary["status"] == "complete"
    assert summary["samples_processed"] == 3
    assert summary["aggregate_output_spike_count"] == sum(
        sum(record["spike_counts"])
        for record in records[:-1]  # type: ignore[arg-type]
    )
    assert summary["simulation_seconds"] == sum(
        record["simulation_seconds"]
        for record in records[:-1]  # type: ignore[misc]
    )


@pytest.mark.parametrize("suffix", [".json", ".JSONL"])
def test_file_formats_match_standard_input_json_lines(tmp_path: Path, suffix: str) -> None:
    config = _write_config(tmp_path)
    records = [[2, 3], [4, 5]]
    dataset = tmp_path / f"samples{suffix}"
    if suffix.lower() == ".json":
        dataset.write_text(json.dumps(records), encoding="utf-8")
    else:
        dataset.write_text("[2, 3]\n\n[4, 5]\n", encoding="utf-8")

    from_file = _run_cli(
        ["simulate", "--config", str(config), "--inputs-file", str(dataset), "--json"],
        cwd=tmp_path,
    )
    from_stdin = _run_cli(
        ["simulate", "--config", str(config), "--inputs-file", "-", "--json"],
        cwd=tmp_path,
        stdin="[2, 3]\n\n[4, 5]\n",
    )

    assert from_file.returncode == from_stdin.returncode == 0
    file_records = _records(from_file.stdout)
    stdin_records = _records(from_stdin.stdout)
    for file_record, stdin_record in zip(file_records, stdin_records, strict=True):
        ignored = {"simulation_seconds"}
        assert {key: value for key, value in file_record.items() if key not in ignored} == {
            key: value for key, value in stdin_record.items() if key not in ignored
        }


@pytest.mark.parametrize(
    ("source_name", "setup", "expected"),
    [
        ("missing.jsonl", None, "unable to read input path"),
        ("samples.txt", "file", "must end in .json or .jsonl"),
        ("dataset.jsonl", "directory", "input path is a directory"),
    ],
)
def test_input_path_failures_use_configuration_exit_code(
    tmp_path: Path, source_name: str, setup: str | None, expected: str
) -> None:
    config = _write_config(tmp_path)
    source = tmp_path / source_name
    if setup == "file":
        source.write_text("[2, 3]\n", encoding="utf-8")
    elif setup == "directory":
        source.mkdir()

    completed = _run_cli(
        ["simulate", "--config", str(config), "--inputs-file", str(source), "--json"],
        cwd=tmp_path,
    )

    assert completed.returncode == 2
    assert completed.stdout == ""
    assert expected in completed.stderr
    assert "Traceback" not in completed.stderr


def test_dataset_options_are_mutually_exclusive(tmp_path: Path) -> None:
    config = _write_config(tmp_path)

    completed = _run_cli(
        [
            "simulate",
            "--config",
            str(config),
            "--inputs-json",
            "[[2, 3]]",
            "--inputs-file",
            "samples.jsonl",
        ],
        cwd=tmp_path,
    )

    assert completed.returncode == 2
    assert "not allowed with argument" in completed.stderr


@pytest.mark.parametrize(
    ("dataset", "expected"),
    [
        ("[]", "dataset must contain at least one"),
        ("[true]", "sample 0: input vector must be a JSON array"),
        ("[[2, true]]", "sample 0: input vector must contain only real numbers"),
        ("[[2, 3, 4]]", "sample 0: input vector has 3 features; expected 2"),
        ("[[2, NaN]]", "sample 0: input vector must contain only finite values"),
    ],
)
def test_inline_record_validation_stops_with_configuration_error(
    tmp_path: Path, dataset: str, expected: str
) -> None:
    config = _write_config(tmp_path)

    completed = _run_cli(
        ["simulate", "--config", str(config), "--inputs-json", dataset, "--json"],
        cwd=tmp_path,
    )

    assert completed.returncode == 2
    assert completed.stdout == ""
    assert expected in completed.stderr


def test_malformed_stream_is_fully_validated_before_any_sample_is_emitted(
    tmp_path: Path,
) -> None:
    config = _write_config(tmp_path)

    completed = _run_cli(
        ["simulate", "--config", str(config), "--inputs-file", "-", "--json"],
        cwd=tmp_path,
        stdin="\n[2, 3]\nnot-json\n[4, 5]\n",
    )

    assert completed.returncode == 2
    assert completed.stdout == ""
    assert "sample 1, source line 3" in completed.stderr
    assert "malformed JSON" in completed.stderr


def test_encoder_domain_failure_retains_spikelab_error_exit_code(tmp_path: Path) -> None:
    config = _write_config(tmp_path)

    completed = _run_cli(
        ["simulate", "--config", str(config), "--inputs-json", "[[0.5, 3]]", "--json"],
        cwd=tmp_path,
    )

    assert completed.returncode == 3
    assert completed.stdout == ""
    assert "exceeds the available timesteps" in completed.stderr


def test_rate_dataset_rejects_late_out_of_range_value_before_any_side_effect(
    tmp_path: Path,
) -> None:
    output = tmp_path / "sequential"
    config = _write_config(
        tmp_path,
        output=output,
        save_json=True,
        save_npz=True,
        encoder="rate",
    )

    completed = _run_cli(
        [
            "simulate",
            "--config",
            str(config),
            "--inputs-json",
            "[[2, 3], [4, 5], [6, 7]]",
            "--encode",
            "rate",
            "--max-expected-value",
            "5",
        ],
        cwd=tmp_path,
    )

    assert completed.returncode == 3
    assert completed.stdout == ""
    assert "rate probabilities must be between 0 and 1; got 1.2 at index 0" in completed.stderr
    assert _run_directories(output) == []


def test_human_dataset_output_streams_all_samples_in_one_timeline_table(
    tmp_path: Path,
) -> None:
    output = tmp_path / "sequential"
    config = _write_config(tmp_path, output=output, save_json=True, save_npz=True)

    completed = _run_cli(
        ["simulate", "--config", str(config), "--inputs-json", "[[2, 3], [4, 5]]"],
        cwd=tmp_path,
    )

    assert completed.returncode == 0
    assert completed.stderr == ""
    assert completed.stdout.count("| SAMPLE ID") == 1
    assert (
        "| S0-T1      | 2                   | [0,0,1,0,0,0]  | [0,1,1,0,0,0]   | "
        "2           | 1           | summary.json, traces.npz |"
    ) in completed.stdout
    assert (
        "| S0-T2      | 3                   | [0,1,0,0,0,0]  | [0,1,0,0,0,0]   | "
        "1           | 1           |                          |"
    ) in completed.stdout
    assert (
        "| S1-T1      | 4                   | [0,1,0,0,0,0]  | [0,1,0,0,0,0]   | "
        "1           | 1           | summary.json, traces.npz |"
    ) in completed.stdout
    assert (
        "| S1-T2      | 5                   | [0,1,0,0,0,0]  | [0,1,0,0,0,0]   | "
        "1           | 1           |                          |"
    ) in completed.stdout
    assert completed.stdout.count("summary.json, traces.npz") == 2
    assert "| Encoder           | Reciprocal latency " in completed.stdout
    assert "| Samples processed | 2                  " in completed.stdout
    assert "| Output spikes     | 5                  " in completed.stdout
    assert "| Status            | Complete           " in completed.stdout
    assert "| Artifact root     | " in completed.stdout
    assert "membrane" not in completed.stdout


@pytest.mark.parametrize(
    ("save_json", "save_npz", "csv", "expected_files"),
    [
        (True, False, False, {"summary.json"}),
        (False, True, False, {"traces.npz"}),
        (
            False,
            False,
            True,
            {
                "input_spikes.csv",
                "output_spikes.csv",
                "membrane_pre_reset.csv",
                "membrane_post_reset.csv",
            },
        ),
    ],
)
def test_conditional_artifacts_use_staged_layout_and_complete_manifest(
    tmp_path: Path,
    save_json: bool,
    save_npz: bool,
    csv: bool,
    expected_files: set[str],
) -> None:
    output = tmp_path / f"run-{save_json}-{save_npz}-{csv}"
    config = _write_config(tmp_path, output=output, save_json=save_json, save_npz=save_npz)
    arguments = [
        "simulate",
        "--config",
        str(config),
        "--inputs-json",
        "[[2, 3], [4, 5]]",
        "--json",
    ]
    if csv:
        arguments.append("--csv")

    completed = _run_cli(arguments, cwd=tmp_path)

    assert completed.returncode == 0
    run_directory = _only_run_directory(output)
    records = _records(completed.stdout)
    for index, record in enumerate(records[:-1]):
        sample = run_directory / "samples" / f"{index:06d}"
        assert {path.name for path in sample.iterdir()} == expected_files
        assert not (run_directory / "samples" / f".{index:06d}.tmp").exists()
        assert record["artifact_paths"] == [
            (Path("samples") / f"{index:06d}" / name).as_posix()
            for name in sorted(expected_files, key=_artifact_order)
        ]
    manifest = _records((run_directory / "manifest.jsonl").read_text(encoding="utf-8"))
    expected_header = {
        "record_type": "manifest",
        "format": "spikelab-snn-sequential-dataset",
        "schema_version": 1,
        "status": "incomplete",
        "encoder_type": "reciprocal_latency",
        "seed": None,
    }
    assert {name: manifest[0][name] for name in expected_header} == expected_header
    assert manifest[0]["artifact_directory"] == str(run_directory)
    assert manifest[-1]["record_type"] == "summary"
    assert manifest[-1]["status"] == "complete"
    assert manifest[-1] == records[-1]
    assert records[-1]["artifact_directory"] == str(run_directory)
    assert [entry["sample_index"] for entry in manifest[1:-1]] == [0, 1]
    assert manifest[1:-1] == records[:-1]
    if save_json:
        first_config = json.loads(
            (run_directory / "samples" / "000000" / "summary.json").read_text(encoding="utf-8")
        )["configuration"]
        second_config = json.loads(
            (run_directory / "samples" / "000001" / "summary.json").read_text(encoding="utf-8")
        )["configuration"]
        assert first_config["input"]["values"] == [2.0, 3.0]
        assert second_config["input"]["values"] == [4.0, 5.0]


def _artifact_order(name: str) -> int:
    return [
        "summary.json",
        "traces.npz",
        "input_spikes.csv",
        "output_spikes.csv",
        "membrane_pre_reset.csv",
        "membrane_post_reset.csv",
    ].index(name)


def test_save_plots_alone_creates_no_dataset_root(tmp_path: Path) -> None:
    output = tmp_path / "plots-only"
    config = _write_config(tmp_path, output=output, save_plots=True)

    completed = _run_cli(
        ["simulate", "--config", str(config), "--inputs-json", "[[2, 3]]", "--json"],
        cwd=tmp_path,
    )

    assert completed.returncode == 0
    assert not output.exists()
    assert _records(completed.stdout)[0]["artifact_paths"] == []


def test_consecutive_runs_allocate_distinct_epoch_named_directories(tmp_path: Path) -> None:
    output = tmp_path / "dataset"
    config = _write_config(tmp_path, output=output, save_json=True)
    command = [
        "simulate",
        "--config",
        str(config),
        "--inputs-json",
        "[[2, 3]]",
        "--json",
    ]

    first = _run_cli(command, cwd=tmp_path)
    second = _run_cli(command, cwd=tmp_path)

    assert first.returncode == 0
    assert second.returncode == 0
    assert first.stderr == ""
    assert second.stderr == ""
    run_directories = _run_directories(output)
    assert len(run_directories) == 2
    reported = {
        _records(first.stdout)[-1]["artifact_directory"],
        _records(second.stdout)[-1]["artifact_directory"],
    }
    assert reported == {str(path) for path in run_directories}
    for run_directory in run_directories:
        assert (run_directory / "manifest.jsonl").is_file()
        assert (run_directory / "samples" / "000000" / "summary.json").is_file()


def test_invalid_stream_creates_no_artifact_run(tmp_path: Path) -> None:
    output = tmp_path / "partial"
    config = _write_config(tmp_path, output=output, save_npz=True)

    completed = _run_cli(
        ["simulate", "--config", str(config), "--inputs-file", "-", "--json"],
        cwd=tmp_path,
        stdin="[2, 3]\ninvalid\n",
    )

    assert completed.returncode == 2
    assert completed.stdout == ""
    assert _run_directories(output) == []


def test_sequential_encoder_override_uses_one_effective_rate_stream(
    tmp_path: Path,
) -> None:
    output = tmp_path / "override-rate-run"
    config = _write_config(tmp_path, output=output, save_npz=True)

    completed = _run_cli(
        [
            "simulate",
            "--config",
            str(config),
            "--encode",
            "rate",
            "--inputs-json",
            "[[0.5, 0.5], [0.5, 0.5]]",
            "--json",
        ],
        cwd=tmp_path,
    )

    assert completed.returncode == 0
    assert completed.stderr == ""
    records = _records(completed.stdout)
    assert [record["encoder_type"] for record in records[:-1]] == ["rate", "rate"]
    seed = records[0]["seed"]
    assert isinstance(seed, int)
    assert 0 <= seed < 2**128
    assert [record["seed"] for record in records[:-1]] == [seed, seed]
    run_directory = _only_run_directory(output)
    with np.load(run_directory / "samples" / "000000" / "traces.npz") as first_archive:
        first = first_archive["input_spikes"]
    with np.load(run_directory / "samples" / "000001" / "traces.npz") as second_archive:
        second = second_archive["input_spikes"]
    shared = RateEncoder(rng=np.random.default_rng(seed))
    np.testing.assert_array_equal(first, shared.encode([0.5, 0.5], 6))
    np.testing.assert_array_equal(second, shared.encode([0.5, 0.5], 6))
    manifest = _records((run_directory / "manifest.jsonl").read_text(encoding="utf-8"))
    assert manifest[0]["encoder_type"] == "rate"
    assert manifest[0]["seed"] == seed


def test_linear_dataset_uses_fixed_range_for_every_sample_and_saved_config(
    tmp_path: Path,
) -> None:
    output = tmp_path / "linear-dataset"
    config = _write_config(tmp_path, output=output, save_json=True, save_npz=True)
    completed = _run_cli(
        [
            "simulate",
            "--config",
            str(config),
            "--encode",
            "linear",
            "--min-expected-value",
            "0",
            "--max-expected-value",
            "5",
            "--zero-policy",
            "last",
            "--inputs-json",
            "[[2, 3], [0, 5]]",
            "--json",
        ],
        cwd=tmp_path,
    )

    assert completed.returncode == 0
    assert completed.stderr == ""
    records = _records(completed.stdout)
    assert records[-1]["samples_processed"] == 2
    run_directory = _only_run_directory(output)
    expected_inputs = (
        [[0, 0], [0, 0], [0, 1], [1, 0], [0, 0], [0, 0]],
        [[0, 1], [0, 0], [0, 0], [0, 0], [0, 0], [1, 0]],
    )
    expected_outputs = (
        [[0, 0], [0, 0], [1, 1], [1, 0], [0, 0], [0, 0]],
        [[1, 1], [0, 0], [0, 0], [0, 0], [0, 0], [1, 0]],
    )
    for index, (input_spikes, output_spikes) in enumerate(
        zip(expected_inputs, expected_outputs, strict=True)
    ):
        sample = run_directory / "samples" / f"{index:06d}"
        with np.load(sample / "traces.npz") as archive:
            np.testing.assert_array_equal(archive["input_spikes"], input_spikes)
            np.testing.assert_array_equal(archive["output_spikes"], output_spikes)
        summary = json.loads((sample / "summary.json").read_text(encoding="utf-8"))
        assert summary["configuration"]["encoder"] == {
            "type": "linear_latency",
            "min_expected_value": 0.0,
            "max_expected_value": 5.0,
            "zero_policy": "last",
        }


def test_linear_dataset_rejects_late_out_of_range_input_before_side_effects(
    tmp_path: Path,
) -> None:
    output = tmp_path / "invalid-linear"
    config = _write_config(tmp_path, output=output, save_json=True, save_npz=True)
    completed = _run_cli(
        [
            "simulate",
            "--config",
            str(config),
            "--encode",
            "linear",
            "--min-expected-value",
            "0",
            "--max-expected-value",
            "5",
            "--inputs-json",
            "[[2, 3], [4, 6]]",
            "--json",
        ],
        cwd=tmp_path,
    )

    assert completed.returncode == 3
    assert completed.stdout == ""
    assert "index 1" in completed.stderr
    assert "Traceback" not in completed.stderr
    assert _run_directories(output) == []


def test_rate_encoding_advances_one_local_random_stream(tmp_path: Path) -> None:
    output = tmp_path / "rate-run"
    config = _write_config(
        tmp_path,
        output=output,
        save_npz=True,
        encoder="rate",
        timesteps=8,
        weights="[[1.0, 0.0], [0.0, 1.0]]",
        threshold="[0.5, 0.5]",
        beta="[0.0, 0.0]",
    )

    completed = _run_cli(
        [
            "simulate",
            "--config",
            str(config),
            "--inputs-json",
            "[[0.5, 0.5], [0.5, 0.5]]",
            "--json",
        ],
        cwd=tmp_path,
    )

    assert completed.returncode == 0
    run_directory = _only_run_directory(output)
    with np.load(run_directory / "samples" / "000000" / "traces.npz") as first_archive:
        first = first_archive["input_spikes"]
    with np.load(run_directory / "samples" / "000001" / "traces.npz") as second_archive:
        second = second_archive["input_spikes"]
    shared = RateEncoder(rng=np.random.default_rng(17), max_expected_value=1.0)
    expected_first = shared.encode([0.5, 0.5], 8)
    expected_second = shared.encode([0.5, 0.5], 8)
    reseeded_second = RateEncoder(seed=17, max_expected_value=1.0).encode([0.5, 0.5], 8)
    np.testing.assert_array_equal(first, expected_first)
    np.testing.assert_array_equal(second, expected_second)
    assert not np.array_equal(second, reseeded_second)


def test_each_sample_starts_from_configured_initial_membrane(tmp_path: Path) -> None:
    output = tmp_path / "reset-run"
    config = _write_config(
        tmp_path,
        output=output,
        save_npz=True,
        timesteps=2,
        initial_membrane="[0.4, 0.4]",
        weights="[[0.7, 0.0], [0.0, 0.7]]",
        threshold="[1.0, 1.0]",
        beta="[1.0, 1.0]",
    )

    completed = _run_cli(
        [
            "simulate",
            "--config",
            str(config),
            "--inputs-json",
            "[[6, 0], [0, 6]]",
            "--json",
        ],
        cwd=tmp_path,
    )

    assert completed.returncode == 0
    run_directory = _only_run_directory(output)
    with np.load(run_directory / "samples" / "000000" / "traces.npz") as first_archive:
        first_terminal = first_archive["membrane_post_reset"][-1]
    with np.load(run_directory / "samples" / "000001" / "traces.npz") as second_archive:
        second_pre_reset = second_archive["membrane_pre_reset"]
    np.testing.assert_allclose(first_terminal, [0.0, 0.4])
    np.testing.assert_allclose(second_pre_reset, [[0.4, 1.1], [0.4, 0.0]])
    assert not np.array_equal(second_pre_reset[0], first_terminal + np.array([0.0, 0.7]))
