"""Result serialization and round-trip contracts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from spikelab_snn import __version__
from spikelab_snn.config import (
    ReciprocalLatencyEncoderConfig,
    SimulationConfig,
    load_config,
)
from spikelab_snn.encoding import ReciprocalLatencyEncoder
from spikelab_snn.exceptions import SerializationError
from spikelab_snn.serialization import allocate_run_directory, load_result, save_result
from spikelab_snn.simulation import simulate
from spikelab_snn.types import SimulationResult

_TRACE_NAMES = (
    "input_spikes",
    "synaptic_current",
    "membrane_pre_reset",
    "output_spikes",
    "membrane_post_reset",
)


def test_run_directory_allocation_increments_a_colliding_epoch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requested = tmp_path / "artifacts" / "sequential"
    collision = requested.parent / "123-sequential"
    collision.mkdir(parents=True)
    monkeypatch.setattr("spikelab_snn.serialization.time.time_ns", lambda: 123)

    allocated = allocate_run_directory(requested)

    assert allocated == requested.parent / "124-sequential"
    assert allocated.is_dir()
    assert collision.is_dir()


def test_result_serialization_round_trip_preserves_metadata_and_all_traces(
    tmp_path: Path,
) -> None:
    config, result = _handwritten_result()
    directory = tmp_path / "run"

    paths = save_result(result, directory, configuration=config.as_dict())

    assert paths.summary == directory / "summary.json"
    assert paths.traces == directory / "traces.npz"
    assert paths.csv == ()

    summary = json.loads(paths.summary.read_text(encoding="utf-8"))
    assert summary == {
        "configuration": config.as_dict(),
        "seed": None,
        "shapes": {
            "input_spikes": [6, 2],
            "synaptic_current": [6, 2],
            "membrane_pre_reset": [6, 2],
            "output_spikes": [6, 2],
            "membrane_post_reset": [6, 2],
        },
        "spike_counts": [2, 1],
        "first_spike_times": [1, 1],
        "package_version": __version__,
    }

    with np.load(paths.traces, allow_pickle=False) as archive:
        assert set(archive.files) == set(_TRACE_NAMES)
        for name in _TRACE_NAMES:
            np.testing.assert_array_equal(archive[name], getattr(result, name))
            assert archive[name].dtype == getattr(result, name).dtype

    loaded = load_result(directory)
    for name in _TRACE_NAMES:
        np.testing.assert_array_equal(getattr(loaded, name), getattr(result, name))
        assert getattr(loaded, name).dtype == getattr(result, name).dtype
        assert not getattr(loaded, name).flags.writeable
    assert loaded.metadata["configuration"] == config.as_dict()
    assert loaded.metadata["package_version"] == __version__


def test_optional_csv_exports_match_authoritative_traces(tmp_path: Path) -> None:
    config, result = _handwritten_result()
    directory = tmp_path / "csv"

    paths = save_result(
        result,
        directory,
        configuration=config.as_dict(),
        save_json=False,
        save_npz=False,
        save_csv=True,
    )

    assert paths.summary is None
    assert paths.traces is None
    assert {path.name for path in paths.csv} == {
        "input_spikes.csv",
        "output_spikes.csv",
        "membrane_pre_reset.csv",
        "membrane_post_reset.csv",
    }
    for path in paths.csv:
        np.testing.assert_array_equal(
            np.loadtxt(path, delimiter=","),
            getattr(result, path.stem),
        )


def test_existing_artifacts_require_force_and_remain_unchanged_on_rejection(
    tmp_path: Path,
) -> None:
    config, result = _handwritten_result()
    directory = tmp_path / "run"
    paths = save_result(result, directory, configuration=config.as_dict(), seed=1)
    assert paths.summary is not None
    assert paths.traces is not None
    original_summary = paths.summary.read_bytes()
    original_traces = paths.traces.read_bytes()

    with pytest.raises(SerializationError, match="refusing to overwrite"):
        save_result(result, directory, configuration=config.as_dict(), seed=2)

    assert paths.summary.read_bytes() == original_summary
    assert paths.traces.read_bytes() == original_traces

    save_result(result, directory, configuration=config.as_dict(), seed=2, force=True)
    assert json.loads(paths.summary.read_text(encoding="utf-8"))["seed"] == 2


def test_non_json_configuration_is_rejected_before_creating_directory(tmp_path: Path) -> None:
    _, result = _handwritten_result()
    directory = tmp_path / "run"

    with pytest.raises(SerializationError, match="not JSON serializable") as error_info:
        save_result(result, directory, configuration={"invalid": object()})

    assert isinstance(error_info.value.__cause__, TypeError)
    assert not directory.exists()


def test_no_enabled_output_format_is_rejected(tmp_path: Path) -> None:
    config, result = _handwritten_result()

    with pytest.raises(SerializationError, match="at least one output format"):
        save_result(
            result,
            tmp_path,
            configuration=config.as_dict(),
            save_json=False,
            save_npz=False,
            save_csv=False,
        )


def test_loader_rejects_pickled_object_arrays(tmp_path: Path) -> None:
    config, result = _handwritten_result()
    directory = tmp_path / "run"
    paths = save_result(result, directory, configuration=config.as_dict())
    assert paths.traces is not None
    arrays = {name: getattr(result, name) for name in _TRACE_NAMES}
    arrays["input_spikes"] = np.array([[object()]], dtype=object)
    np.savez(paths.traces, **arrays)

    with pytest.raises(SerializationError, match=r"unable to load.*traces\.npz") as error_info:
        load_result(directory)

    assert isinstance(error_info.value.__cause__, ValueError)


def test_loader_rejects_metadata_that_disagrees_with_npz(tmp_path: Path) -> None:
    config, result = _handwritten_result()
    directory = tmp_path / "run"
    paths = save_result(result, directory, configuration=config.as_dict())
    assert paths.summary is not None
    summary = json.loads(paths.summary.read_text(encoding="utf-8"))
    summary["spike_counts"] = [0, 0]
    paths.summary.write_text(json.dumps(summary), encoding="utf-8")

    with pytest.raises(SerializationError, match="spike_counts do not match"):
        load_result(directory)


def test_loader_wraps_missing_artifact_errors_with_path_context(tmp_path: Path) -> None:
    directory = tmp_path / "missing"

    with pytest.raises(SerializationError) as error_info:
        load_result(directory)

    assert str(directory / "summary.json") in str(error_info.value)
    assert isinstance(error_info.value.__cause__, OSError)


def _handwritten_result() -> tuple[SimulationConfig, SimulationResult]:
    config = load_config("examples/handwritten-reciprocal-latency.toml")
    encoder = config.encoder
    assert isinstance(encoder, ReciprocalLatencyEncoderConfig)
    input_spikes = ReciprocalLatencyEncoder(
        scale=encoder.scale,
        non_positive_policy=encoder.non_positive,
        out_of_range_policy=encoder.out_of_range,
    ).encode(config.input.values, config.simulation.timesteps)
    return config, simulate(input_spikes, config.network)
