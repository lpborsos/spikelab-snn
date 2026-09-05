"""Real CLI, TOML, artifact, and independent-record evidence for PRD-0.2.0."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from spikelab_snn.config import load_config
from spikelab_snn.serialization import load_result

_ROOT = Path(__file__).resolve().parents[1]
_NAMES = (
    "direct-events",
    "direct-spikes",
    "delta",
    "poisson",
    "population-linear-latency",
    "population-rate",
    "population-poisson",
    "rank-order",
    "burst",
    "phase",
)
_POISSON = [
    [[117, 288, 383, 532, 567]],
    [[1, 469, 565, 615, 705, 758, 907]],
]
_POPULATION_POISSON = [
    [
        [522],
        [93, 241, 275, 833, 834],
        [57, 87, 141, 172, 262, 370, 558, 580, 895, 968],
        [145, 158, 167, 369, 497, 859, 937],
        [872],
    ],
    [
        [16, 233, 982],
        [230, 231, 380, 421, 480, 987],
        [379, 554, 778, 793, 823, 847, 962],
        [20, 84, 260, 271, 287, 431, 740],
        [521],
    ],
]
_STRENGTHS = np.array(
    [0.1353352832366127, 0.6065306597126334, 1, 0.6065306597126334, 0.1353352832366127]
)


def _run(
    arguments: list[str], cwd: Path, *, stdin: str | None = None
) -> subprocess.CompletedProcess[str]:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(_ROOT / "src")
    return subprocess.run(
        [sys.executable, "-m", "spikelab_snn", *arguments],
        cwd=cwd,
        env=environment,
        capture_output=True,
        text=True,
        input=stdin,
        check=False,
        timeout=20,
    )


def _report(arguments: list[str], cwd: Path) -> dict[str, object]:
    completed = _run([*arguments, "--json"], cwd)
    assert completed.returncode == 0, completed.stderr
    assert completed.stderr == ""
    return json.loads(completed.stdout)


def _path(name: str) -> Path:
    return _ROOT / "examples" / f"handwritten-{name}.toml"


def _expected(name: str, record: int = 0) -> np.ndarray:
    # Seed oracles use independent PCG64 unit-exponential draws, cumulative sums,
    # and the specified rates; no production encoder generated these coordinates.
    if name in {"direct-events", "direct-spikes"}:
        return np.array([[0, 0], [1, 0], [0, 0], [0, 1], [0, 0]], dtype=np.bool_)
    if name == "delta":
        return np.array([[0, 0], [1, 0], [0, 1], [0, 0], [1, 0]], dtype=np.bool_)
    if name == "rank-order":
        return np.array([[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0]], dtype=np.bool_)
    if name == "population-linear-latency":
        result = np.zeros((6, 5), dtype=np.bool_)
        result[[4, 2, 0, 2, 4], np.arange(5)] = True
        return result
    if name == "population-rate":
        draws = np.random.default_rng(7).random((record + 1, 6, 5))
        return draws[record] < _STRENGTHS
    if name == "poisson":
        columns, count = _POISSON[record], 1000
    elif name == "population-poisson":
        columns, count = _POPULATION_POISSON[record], 1000
    elif name == "burst":
        columns, count = [[0, 26, 52, 78]], 100
    else:
        columns, count = [[40, 140, 240]], 250
    result = np.zeros((count, len(columns)), dtype=np.bool_)
    for column, times in enumerate(columns):
        result[times, column] = True
    return result


def _expected_current(name: str, spikes: np.ndarray) -> np.ndarray:
    if name in {"direct-events", "direct-spikes", "delta"}:
        return (spikes[:, 0].astype(float) - spikes[:, 1]).reshape(-1, 1)
    return np.sum(spikes, axis=1, dtype=np.float64).reshape(-1, 1)


def _assert_traces(name: str, result: object, expected: np.ndarray) -> None:
    current = _expected_current(name, expected)
    output = current >= 0.5
    post = current.copy()
    post[output] = 0
    np.testing.assert_array_equal(result.input_spikes, expected)
    np.testing.assert_array_equal(result.synaptic_current, current)
    np.testing.assert_array_equal(result.membrane_pre_reset, current)
    np.testing.assert_array_equal(result.output_spikes, output)
    np.testing.assert_array_equal(result.membrane_post_reset, post)
    assert result.input_spikes.dtype == np.bool_ and result.output_spikes.dtype == np.bool_
    assert result.synaptic_current.dtype == np.float64


@pytest.mark.parametrize("name", _NAMES)
def test_each_handwritten_file_demo_and_saved_trace_match_the_worked_example(
    name: str, tmp_path: Path
) -> None:
    config = load_config(_path(name))
    report = _report(["simulate", "--config", str(_path(name))], tmp_path)
    expected = _expected(name)
    np.testing.assert_array_equal(report["input_spikes"], expected)
    np.testing.assert_array_equal(report["output_spikes"], _expected_current(name, expected) >= 0.5)
    artifact = tmp_path / Path(report["artifact_paths"][0]).parent
    restored = load_result(artifact)
    _assert_traces(name, restored, expected)
    with np.load(artifact / "traces.npz", allow_pickle=False) as archive:
        assert set(archive.files) == {
            "input_spikes",
            "synaptic_current",
            "membrane_pre_reset",
            "output_spikes",
            "membrane_post_reset",
        }
    inspected = _report(["inspect", "--result", str(artifact)], tmp_path)
    assert inspected["configuration"] == report["configuration"]
    assert inspected["seed"] == report["seed"]
    assert report["input_metadata"]["encoded_channel_count"] == expected.shape[1]
    assert report["configuration"]["input"] == config.input.as_dict()
    if name == "delta":
        assert report["input_metadata"]["row_alignment"] == (
            "row k: samples[k] -> samples[k+1] (no leading silent row)"
        )
    else:
        assert "row_alignment" not in report["input_metadata"]
    demo_args = ["demo", "handwritten", "--encode", config.encoder.type.value]
    if name.startswith("direct"):
        demo_args += ["--direct-input", name.removeprefix("direct-")]
    if name.startswith("population"):
        demo_args += ["--output-encoder", config.encoder.output.type.value]
    demo = _report(demo_args, tmp_path)
    np.testing.assert_array_equal(demo["input_spikes"], expected)
    np.testing.assert_array_equal(demo["output_spikes"], report["output_spikes"])


def _encoder_flags(table: dict[str, object], *, stage: bool = False) -> list[str]:
    flags: list[str] = []
    for key, value in table.items():
        if key == "type":
            if stage:
                flags += ["--output-encoder", str(value)]
            continue
        if value is None:
            continue
        if key == "output":
            flags += _encoder_flags(value, stage=True)
        elif key == "clip":
            flags += ["--clip" if value else "--no-clip"]
        elif key == "sigmas":
            flags += ["--sigmas-json", json.dumps(value)]
        elif key == "centers":
            flags += ["--centers", *(str(item) for item in value)]
        else:
            flags += ["--" + ("output-" if stage else "") + key.replace("_", "-"), str(value)]
    return flags


@pytest.mark.parametrize("name", _NAMES)
def test_standalone_cli_and_toml_settings_are_numerically_equivalent(
    name: str, tmp_path: Path
) -> None:
    config = load_config(_path(name))
    mode = config.encoder.type.value
    from_file = _report(["encode", mode, "--config", str(_path(name))], tmp_path)
    flags = ["encode", mode, "--timesteps", str(config.simulation.timesteps)]
    if config.simulation.timestep_ms is not None:
        flags += ["--timestep-ms", str(config.simulation.timestep_ms)]
    payload = config.input.as_dict()
    if config.input.kind == "values":
        flags += ["--values", *(str(value) for value in payload["values"])]
    else:
        flags += [f"--{config.input.kind}-json", json.dumps(payload[config.input.kind])]
        if config.input.kind == "events":
            flags += ["--channel-count", str(config.input.channel_count)]
    flags += _encoder_flags(config.as_dict()["encoder"])
    explicit = _report(flags, tmp_path)
    assert explicit == from_file
    np.testing.assert_array_equal(explicit["spikes"], _expected(name))
    assert not (tmp_path / "artifacts").exists()


@pytest.mark.parametrize("name", _NAMES)
def test_sequential_records_reset_state_and_schedules_but_advance_local_rng(
    name: str, tmp_path: Path
) -> None:
    config = load_config(_path(name))
    payload = config.input.as_dict()
    record = payload["values"] if config.input.kind == "values" else payload
    completed = _run(
        [
            "simulate",
            "--config",
            str(_path(name)),
            "--inputs-json",
            json.dumps([record, record]),
            "--json",
        ],
        tmp_path,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stderr == ""
    reports = [json.loads(line) for line in completed.stdout.splitlines()]
    assert len(reports) == 3 and reports[-1]["samples_processed"] == 2
    root = tmp_path / reports[-1]["artifact_directory"]
    count = 0
    for index, report in enumerate(reports[:-1]):
        expected = _expected(name, index)
        restored = load_result(root / "samples" / f"{index:06d}")
        _assert_traces(name, restored, expected)
        assert report["sample_index"] == index and report["raw_input"] == payload
        assert restored.metadata["configuration"]["input"] == payload
        assert restored.metadata["configuration"]["input_metadata"] == report["input_metadata"]
        if name == "delta":
            assert report["input_metadata"]["row_alignment"] == (
                "row k: samples[k] -> samples[k+1] (no leading silent row)"
            )
        expected_count = int(np.count_nonzero(_expected_current(name, expected) >= 0.5))
        assert report["spike_counts"] == [expected_count]
        count += expected_count
    assert reports[-1]["aggregate_output_spike_count"] == count
    manifest = [json.loads(line) for line in (root / "manifest.jsonl").read_text().splitlines()]
    assert manifest[0]["effective_encoder"] == config.as_dict()["encoder"]
    assert manifest[1:-1] == reports[:-1] and manifest[-1] == reports[-1]


@pytest.mark.parametrize(
    "name,bad",
    [
        (
            "direct-events",
            {"events": [{"time_ms": 50, "channel": 0, "polarity": 1}], "channel_count": 1},
        ),
        ("direct-spikes", {"spikes": [[1, 0]] * 5}),
        ("delta", {"samples": [[0], [1]]}),
        ("population-rate", {"values": [float("nan")]}),
        ("phase", [6]),
    ],
)
def test_invalid_late_record_emits_no_samples_and_creates_no_artifacts(
    name: str, bad: object, tmp_path: Path
) -> None:
    config = load_config(_path(name))
    valid = config.input.as_dict()
    completed = _run(
        [
            "simulate",
            "--config",
            str(_path(name)),
            "--inputs-json",
            json.dumps([valid, bad]),
            "--json",
        ],
        tmp_path,
    )
    assert completed.returncode in (2, 3)
    assert completed.stdout == "" and "sample 1" in completed.stderr
    assert "Traceback" not in completed.stderr
    assert not (tmp_path / "artifacts").exists()


def test_typed_jsonl_stdin_accepts_empty_events_and_keeps_line_diagnostics(tmp_path: Path) -> None:
    valid = {"events": [], "channel_count": 1}
    completed = _run(
        ["simulate", "--config", str(_path("direct-events")), "--inputs-file", "-", "--json"],
        tmp_path,
        stdin=json.dumps(valid) + "\n\n" + json.dumps(valid) + "\n",
    )
    assert completed.returncode == 0, completed.stderr
    reports = [json.loads(line) for line in completed.stdout.splitlines()]
    assert [report["spike_counts"] for report in reports[:-1]] == [[0], [0]]
    bad_dir = tmp_path / "invalid"
    bad_dir.mkdir()
    bad = _run(
        ["simulate", "--config", str(_path("direct-events")), "--inputs-file", "-", "--json"],
        bad_dir,
        stdin=json.dumps(valid) + "\n\n{\n",
    )
    assert bad.returncode == 2 and bad.stdout == ""
    assert "source line 3" in bad.stderr and "sample 1" in bad.stderr
    assert not (bad_dir / "artifacts").exists()


def test_parameter_only_delta_override_changes_encoding_and_saved_effective_threshold(
    tmp_path: Path,
) -> None:
    report = _report(
        ["simulate", "--config", str(_path("delta")), "--delta-threshold", "0.75"], tmp_path
    )
    np.testing.assert_array_equal(report["input_spikes"], [[0, 0], [0, 0], [0, 1], [0, 0], [0, 0]])
    assert report["spike_counts"] == [0]
    artifact = tmp_path / Path(report["artifact_paths"][0]).parent
    saved = load_result(artifact)
    assert saved.metadata["configuration"]["encoder"]["delta_threshold"] == 0.75


def test_population_width_overrides_replace_the_other_configured_form(tmp_path: Path) -> None:
    first = _report(
        [
            "simulate",
            "--config",
            str(_path("population-linear-latency")),
            "--sigmas-json",
            "[[0.5,0.5,0.5,0.5,0.5]]",
        ],
        tmp_path,
    )
    expected = np.zeros((6, 5), dtype=np.bool_)
    expected[[5, 4, 0, 4, 5], np.arange(5)] = True
    np.testing.assert_array_equal(first["input_spikes"], expected)
    assert "sigma" not in first["effective_encoder"]
    assert [channel["sigma"] for channel in first["input_metadata"]["channel_map"]] == [0.5] * 5
    path = tmp_path / "widths.toml"
    path.write_text(
        "\n".join(
            "sigmas = [[0.5,0.5,0.5,0.5,0.5]]" if line.startswith("sigma =") else line
            for line in _path("population-linear-latency").read_text().splitlines()
        )
        + "\n",
        encoding="utf-8",
    )
    second = _report(["simulate", "--config", str(path), "--sigma", "2"], tmp_path)
    expected[:] = False
    expected[[2, 1, 0, 1, 2], np.arange(5)] = True
    np.testing.assert_array_equal(second["input_spikes"], expected)
    assert "sigmas" not in second["effective_encoder"]
    assert second["effective_encoder"]["sigma"] == 2


def test_population_output_switch_preserves_representation_and_uses_stage_seed(
    tmp_path: Path,
) -> None:
    report = _report(
        [
            "simulate",
            "--config",
            str(_path("population-linear-latency")),
            "--output-encoder",
            "rate",
            "--output-seed",
            "19",
        ],
        tmp_path,
    )
    np.testing.assert_array_equal(
        report["input_spikes"], np.random.default_rng(19).random((6, 5)) < _STRENGTHS
    )
    assert report["effective_encoder"]["centers"] == [1, 2, 3, 4, 5]
    assert report["effective_encoder"]["output"] == {"type": "rate", "seed": 19}
    assert report["seed"] == 19


def test_physical_overrides_can_complete_a_toml_clock_before_validation(tmp_path: Path) -> None:
    path = tmp_path / "clock.toml"
    path.write_text(
        "\n".join(
            line
            for line in _path("phase").read_text().splitlines()
            if not line.startswith("timestep_ms =")
        )
        + "\n",
        encoding="utf-8",
    )
    missing = _run(["simulate", "--config", str(path), "--json"], tmp_path)
    assert missing.returncode == 2 and missing.stdout == "" and "timestep_ms" in missing.stderr
    assert not (tmp_path / "artifacts").exists()
    report = _report(
        [
            "simulate",
            "--config",
            str(path),
            "--timestep-ms",
            "1",
            "--period-ms",
            "10",
            "--timesteps",
            "25",
            "--values",
            "0",
            "--zero-policy",
            "period",
        ],
        tmp_path,
    )
    expected = np.zeros((25, 1), dtype=np.bool_)
    expected[[10, 20], 0] = True
    np.testing.assert_array_equal(report["input_spikes"], expected)
    assert report["input_metadata"]["duration_ms"] == 25
    assert report["effective_encoder"]["max_expected_value"] == 5


def test_normalized_flag_clears_only_optional_magnitude_scaling(tmp_path: Path) -> None:
    report = _report(
        [
            "encode",
            "phase",
            "--config",
            str(_path("phase")),
            "--period-ms",
            "10",
            "--timesteps",
            "10",
            "--values",
            "0.5",
            "--normalized",
        ],
        tmp_path,
    )
    expected = np.zeros((10, 1), dtype=np.bool_)
    expected[5, 0] = True
    np.testing.assert_array_equal(report["spikes"], expected)
    assert report["effective_encoder"]["max_expected_value"] is None


def test_explicit_false_disables_configured_clipping_and_seed_only_override_works(
    tmp_path: Path,
) -> None:
    path = tmp_path / "rate.toml"
    path.write_text(
        "[simulation]\ntimesteps=4\n[input]\nvalues=[2.0]\n"
        '[encoder]\ntype="rate"\nseed=7\nclip=true\n',
        encoding="utf-8",
    )
    clipped = _report(["encode", "rate", "--config", str(path)], tmp_path)
    np.testing.assert_array_equal(clipped["spikes"], [[True]] * 4)
    invalid = _run(["encode", "rate", "--config", str(path), "--no-clip", "--json"], tmp_path)
    assert invalid.returncode == 3 and invalid.stdout == "" and "Traceback" not in invalid.stderr
    seeded = _report(
        ["simulate", "--config", str(_ROOT / "examples" / "handwritten-rate.toml"), "--seed", "19"],
        tmp_path,
    )
    np.testing.assert_array_equal(
        seeded["input_spikes"], np.random.default_rng(19).random((6, 2)) < [0.4, 0.6]
    )
    assert seeded["seed"] == 19


@pytest.mark.parametrize(
    "arguments",
    [
        ["demo", "handwritten", "--encode", "linear", "--seed", "7"],
        ["demo", "handwritten", "--seed", "7"],
        ["demo", "handwritten", "--encode", "rate", "--min-expected-value", "0"],
        ["demo", "handwritten", "--max-expected-value", "5"],
        ["demo", "handwritten", "--direct-input", "spikes"],
        ["demo", "handwritten", "--encode", "rank_order", "--no-clip"],
        ["demo", "handwritten", "--encode", "delta", "--normalized"],
        ["demo", "handwritten", "--encode", "phase", "--normalized", "--max-expected-value", "5"],
        ["demo", "handwritten", "--encode", "population", "--sigma", "1", "--sigmas-json", "[[1]]"],
        ["demo", "handwritten", "--encode", "population", "--zero-policy", "none"],
        ["demo", "handwritten", "--encode", "population", "--sigmas-json", "null"],
        [
            "demo",
            "handwritten",
            "--encode",
            "population",
            "--output-encoder",
            "rate",
            "--output-zero-policy",
            "none",
        ],
        ["demo", "handwritten", "--encode", "phase", "--output-seed", "7"],
        ["demo", "handwritten", "--encode", "direct", "--events-json", "{"],
        [
            "encode",
            "latency",
            "--method",
            "reciprocal",
            "--values",
            "2",
            "--timesteps",
            "3",
            "--scale",
            "2",
            "--zero-policy",
            "none",
        ],
        [
            "encode",
            "latency",
            "--method",
            "reciprocal",
            "--values",
            "2",
            "--timesteps",
            "3",
            "--scale",
            "2",
            "--min-expected-value",
            "0",
        ],
    ],
)
def test_irrelevant_conflicting_or_malformed_cli_options_fail_without_effects(
    arguments: list[str], tmp_path: Path
) -> None:
    completed = _run([*arguments, "--json"], tmp_path)
    assert completed.returncode == 2
    assert completed.stdout == "" and "error:" in completed.stderr
    assert "Traceback" not in completed.stderr and not (tmp_path / "artifacts").exists()


def test_expanded_human_tables_identify_channels_separately_from_output_neurons(
    tmp_path: Path,
) -> None:
    completed = _run(["demo", "handwritten", "--encode", "delta"], tmp_path)
    assert completed.returncode == 0 and completed.stderr == ""
    rows = [
        [cell.strip() for cell in line.strip("|").split("|")]
        for line in completed.stdout.splitlines()
        if line.startswith("|")
    ]
    assert ["0", "feature[0].ON", "N/A", "[0,1,0,0,1]", "2", "1"] in rows
    assert ["0", "feature[0].OFF", "N/A", "[0,0,1,0,0]", "1", "2"] in rows
    assert ["0", "neuron[0]", "[0,1,0,0,1]", "2", "1"] in rows
    assert "samples[k] -> samples[k+1]" in completed.stdout


def test_event_dataset_restores_initial_membrane_and_does_not_bridge_records(
    tmp_path: Path,
) -> None:
    path = tmp_path / "independent.toml"
    path.write_text(
        "[simulation]\ntimesteps=2\ntimestep_ms=1\n"
        '[input]\nevents=[]\nchannel_count=1\n[encoder]\ntype="direct"\n'
        "[network]\nweights=[[2,-1]]\nbeta=0.5\nthreshold=10\n"
        'initial_membrane=1\nreset_mode="hard"\n'
        '[output]\ndirectory="artifacts/independent"\nsave_json=true\n'
        "save_npz=true\nsave_plots=false\n",
        encoding="utf-8",
    )
    records = [
        {"events": [{"time_ms": 0, "channel": 0, "polarity": 1}], "channel_count": 1},
        {"events": [], "channel_count": 1},
    ]
    completed = _run(
        ["simulate", "--config", str(path), "--inputs-json", json.dumps(records), "--json"],
        tmp_path,
    )
    assert completed.returncode == 0 and completed.stderr == ""
    reports = [json.loads(line) for line in completed.stdout.splitlines()]
    root = tmp_path / reports[-1]["artifact_directory"]
    for index, (current, membrane) in enumerate(
        (([[2], [0]], [[2.5], [1.25]]), ([[0], [0]], [[0.5], [0.25]]))
    ):
        result = load_result(root / "samples" / f"{index:06d}")
        np.testing.assert_array_equal(result.synaptic_current, current)
        np.testing.assert_array_equal(result.membrane_pre_reset, membrane)
        np.testing.assert_array_equal(result.membrane_post_reset, membrane)
        np.testing.assert_array_equal(result.output_spikes, [[False], [False]])
        assert result.metadata["configuration"]["input"] == records[index]


def test_nonstring_toml_mode_with_override_is_a_handled_configuration_error(tmp_path: Path) -> None:
    path = tmp_path / "invalid-mode.toml"
    path.write_text(
        _path("phase").read_text().replace('type = "phase"', 'type = ["phase"]'),
        encoding="utf-8",
    )
    completed = _run(["simulate", "--config", str(path), "--normalized", "--json"], tmp_path)
    assert completed.returncode == 2 and completed.stdout == ""
    assert "encoder.type" in completed.stderr and "Traceback" not in completed.stderr
    assert not (tmp_path / "artifacts").exists()
