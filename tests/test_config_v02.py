"""Typed payload, channel-schema, and physical-clock contracts for 0.2.0."""

from __future__ import annotations

import numpy as np
import pytest

from spikelab_snn.config import (
    InputConfig,
    SimulationSettings,
    input_metadata,
    parse_config,
    parse_encoder,
    parse_input,
)
from spikelab_snn.configured import run_config
from spikelab_snn.exceptions import ConfigurationError


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"values": [0], "samples": [[0], [1]]},
        {"values": [True, 0.5]},
        {"samples": [[0.0], [False]]},
        {"values": ["0"]},
        {"values": []},
        {"samples": [[1]]},
        {"samples": [[1], [1, 2]]},
        {"spikes": [[1], [0]]},
        {"spikes": []},
        {"spikes": [True]},
        {"events": []},
        {"events": {}, "channel_count": 1},
        {"events": [3], "channel_count": 1},
        {"events": [{"channel": 0}], "channel_count": 1},
        {"events": [{"time_ms": 0, "channel": 1, "polarity": 1}], "channel_count": 1},
        {"events": [{"time_ms": 0, "channel": 0, "polarity": 1, "value": 2}], "channel_count": 1},
        {"values": [1], "channel_count": 1},
        {"values": [float("nan")]},
        {"values": [10**400]},
        {"signal": [[0], [1]]},
    ],
)
def test_input_schema_rejects_ambiguous_untyped_and_malformed_payloads(
    payload: dict[str, object],
) -> None:
    with pytest.raises(ConfigurationError):
        parse_input(payload)


def test_input_objects_own_numeric_and_boolean_arrays() -> None:
    samples = np.array([[0, 1], [1, 0]], dtype=np.float64)
    spikes = np.array([[True, False]], dtype=np.bool_)
    signal = InputConfig(samples=samples)
    direct = InputConfig(spikes=spikes)
    samples[:] = 9
    spikes[:] = False
    np.testing.assert_array_equal(signal.samples, [[0, 1], [1, 0]])
    np.testing.assert_array_equal(direct.spikes, [[True, False]])
    assert not signal.samples.flags.writeable
    assert not direct.spikes.flags.writeable
    assert signal.samples.dtype == np.float64 and direct.spikes.dtype == np.bool_


@pytest.mark.parametrize("clock", [0, -1, True, float("nan"), float("inf"), "1"])
def test_physical_clock_rejects_nonpositive_or_nonreal_values(clock: object) -> None:
    with pytest.raises(ConfigurationError, match="timestep_ms"):
        SimulationSettings(3, timestep_ms=clock)


def test_physical_window_rejects_overflowing_duration() -> None:
    with pytest.raises(ConfigurationError, match="finite"):
        SimulationSettings(3, timestep_ms=1e308)


def test_channel_metadata_distinguishes_source_polarities_from_encoded_identity() -> None:
    direct = parse_encoder({"type": "direct"})
    events = parse_input({"events": [], "channel_count": 2})
    metadata = input_metadata(direct, events, SimulationSettings(3, timestep_ms=2))
    assert metadata["raw_feature_count"] == 2 and metadata["encoded_channel_count"] == 4
    assert metadata["duration_ms"] == 6
    assert [(channel["feature"], channel["polarity"]) for channel in metadata["channel_map"]] == [
        (0, "ON"),
        (0, "OFF"),
        (1, "ON"),
        (1, "OFF"),
    ]
    matrix = parse_input({"spikes": [[False, True, False, True]]})
    metadata = input_metadata(direct, matrix, SimulationSettings(1))
    assert metadata["raw_feature_count"] is None and metadata["encoded_channel_count"] == 4
    assert metadata["timestep_ms"] is None and metadata["duration_ms"] is None
    assert [channel["label"] for channel in metadata["channel_map"]] == [
        "channel[0]",
        "channel[1]",
        "channel[2]",
        "channel[3]",
    ]
    assert all(
        channel["feature"] is None and "polarity" not in channel
        for channel in metadata["channel_map"]
    )


@pytest.mark.parametrize(
    "encoder",
    [
        {"type": "direct", "delta_threshold": 1},
        {"type": "delta"},
        {"type": "poisson", "seed": 7},
        {"type": "poisson", "seed": True, "max_rate_hz": 1},
        {"type": "burst", "burst_spikes": 1, "isi_min_ms": 3, "isi_max_ms": 2},
        {"type": "phase", "period_ms": 1, "zero_policy": "last"},
        {"type": "population", "centers": [0], "output": {"type": "rank_order"}},
        {"type": "population", "centers": [0], "output": {"type": "rate", "seed": 7, "clip": True}},
        {
            "type": "population",
            "centers": [0],
            "sigma": 1,
            "sigmas": [[1]],
            "output": {"type": "linear_latency"},
        },
        {
            "type": "population",
            "centers": [0],
            "sigmas": [[0]],
            "output": {"type": "linear_latency"},
        },
        {"type": "population", "centers": [], "output": {"type": "linear_latency"}},
        {
            "type": "population",
            "centers": [0],
            "sigmas": None,
            "output": {"type": "linear_latency"},
        },
    ],
)
def test_encoder_schema_rejects_missing_irrelevant_and_ambiguous_settings(
    encoder: dict[str, object],
) -> None:
    with pytest.raises(ConfigurationError):
        parse_encoder(encoder)


@pytest.mark.parametrize(
    "encoder,payload,settings",
    [
        ({"type": "direct"}, {"events": [], "channel_count": 1}, {"timesteps": 2}),
        (
            {"type": "direct"},
            {"events": [{"time_ms": 2, "channel": 0, "polarity": 1}], "channel_count": 1},
            {"timesteps": 2, "timestep_ms": 1},
        ),
        ({"type": "direct"}, {"spikes": [[False]]}, {"timesteps": 2}),
        ({"type": "delta", "delta_threshold": 1}, {"samples": [[0], [1]]}, {"timesteps": 2}),
        ({"type": "delta", "delta_threshold": 1}, {"values": [0]}, {"timesteps": 2}),
        ({"type": "phase", "period_ms": 2}, {"values": [1]}, {"timesteps": 2}),
        ({"type": "poisson", "seed": 7, "max_rate_hz": 1}, {"values": [1]}, {"timesteps": 2}),
        (
            {
                "type": "population",
                "centers": [0],
                "output": {"type": "poisson", "seed": 7, "max_rate_hz": 1},
            },
            {"values": [1]},
            {"timesteps": 2},
        ),
    ],
)
def test_full_configuration_checks_input_kind_rows_and_clock_before_simulation(
    encoder: dict[str, object], payload: dict[str, object], settings: dict[str, object]
) -> None:
    with pytest.raises(ConfigurationError):
        parse_config(
            {
                "encoder": encoder,
                "input": payload,
                "simulation": settings,
                "network": {
                    "weights": [[1, -1]],
                    "threshold": 1,
                    "beta": 0,
                    "reset_mode": "hard",
                    "initial_membrane": 0,
                },
                "output": {
                    "directory": ".",
                    "save_json": False,
                    "save_npz": False,
                    "save_plots": False,
                },
            }
        )


def test_population_widths_channel_order_and_nonsymmetric_readout_survive_config_roundtrip() -> (
    None
):
    document = {
        "simulation": {"timesteps": 9},
        "input": {"values": [0, 1]},
        "encoder": {
            "type": "population",
            "centers": [0, 1],
            "sigmas": [[0.5, 1], [2, 0.5]],
            "output": {"type": "linear_latency"},
        },
        "network": {
            "weights": [[1, 10, 100, 1000], [-2, -3, -5, -7]],
            "threshold": [500, 1],
            "beta": 0,
            "reset_mode": "hard",
            "initial_membrane": 0,
        },
        "output": {"directory": ".", "save_json": False, "save_npz": False, "save_plots": False},
    }
    config = parse_config(document)
    serialized = config.as_dict()
    metadata = serialized["input_metadata"]
    assert [
        (channel["feature"], channel["center"], channel["sigma"])
        for channel in metadata["channel_map"]
    ] == [(0, 0, 0.5), (0, 1, 1), (1, 0, 2), (1, 1, 0.5)]
    expected_current = np.zeros((9, 2), dtype=np.float64)
    expected_current[[0, 1, 3]] = [[1001, -9], [100, -5], [10, -3]]
    expected_output = np.zeros((9, 2), dtype=np.bool_)
    expected_output[0, 0] = True
    for candidate in (config, parse_config(serialized)):
        result = run_config(candidate)
        np.testing.assert_array_equal(result.synaptic_current, expected_current)
        np.testing.assert_array_equal(result.membrane_pre_reset, expected_current)
        np.testing.assert_array_equal(result.output_spikes, expected_output)
        expected_post = expected_current.copy()
        expected_post[0, 0] = 0
        np.testing.assert_array_equal(result.membrane_post_reset, expected_post)
    document["network"]["weights"] = [[1, 2], [3, 4]]
    with pytest.raises(ConfigurationError, match="encoded width"):
        parse_config(document)
    document["network"]["weights"] = [[1, 2, 3, 4], [5, 6, 7, 8]]
    document["encoder"]["sigmas"] = [[1, 1]]
    with pytest.raises(ConfigurationError, match="sigmas"):
        parse_config(document)
