"""Behavioral contracts for Bernoulli rate encoding."""

from __future__ import annotations

import runpy
from pathlib import Path

import numpy as np
import pytest

from spikelab_snn.encoding import RateEncoder
from spikelab_snn.exceptions import ConfigurationError, EncodingError, ShapeError


def test_rate_encoder_matches_vectorized_independent_draws() -> None:
    values = np.array([0.2, 0.5, 0.8], dtype=np.float64)
    expected_rng = np.random.default_rng(19)
    expected = expected_rng.random((7, 3)) < values

    spikes = RateEncoder(seed=19).encode(values, timesteps=7)

    np.testing.assert_array_equal(spikes, expected)
    assert spikes.shape == (7, 3)
    assert spikes.dtype == np.dtype(np.bool_)


def test_rate_encoder_is_reproducible_for_same_seed() -> None:
    values = [0.4, 0.6]

    first = RateEncoder(seed=42).encode(values, timesteps=32)
    second = RateEncoder(seed=42).encode(values, timesteps=32)
    different = RateEncoder(seed=43).encode(values, timesteps=32)

    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, different)


def test_rate_encoder_normalizes_by_explicit_maximum() -> None:
    normalized = RateEncoder(seed=3).encode([0.25, 0.75], timesteps=10)
    scaled_encoder = RateEncoder(seed=3, max_expected_value=4.0)
    scaled = scaled_encoder.encode([1.0, 3.0], timesteps=10)

    np.testing.assert_array_equal(scaled, normalized)
    assert scaled_encoder.max_expected_value == 4.0
    assert not scaled_encoder.clip


@pytest.mark.parametrize("values", [[-0.01, 0.5], [0.5, 1.01]])
def test_rate_encoder_strict_mode_rejects_out_of_range_probabilities(
    values: list[float],
) -> None:
    with pytest.raises(EncodingError, match=r"between 0 and 1.*index"):
        RateEncoder(seed=1).encode(values, timesteps=2)


def test_rate_encoder_strict_mode_checks_scaled_probabilities() -> None:
    with pytest.raises(EncodingError, match=r"got 1\.5 at index 1"):
        RateEncoder(seed=1, max_expected_value=2.0).encode([1.0, 3.0], timesteps=2)


def test_rate_encoder_clips_only_when_explicitly_enabled() -> None:
    encoder = RateEncoder(seed=5, clip=True)

    spikes = encoder.encode([-2.0, 2.0], timesteps=5)

    np.testing.assert_array_equal(
        spikes,
        np.array([[False, True]] * 5, dtype=np.bool_),
    )
    assert encoder.clip


def test_rate_encoder_uses_injected_generator_stream() -> None:
    actual_rng = np.random.default_rng(11)
    expected_rng = np.random.default_rng(11)
    encoder = RateEncoder(rng=actual_rng)

    first = encoder.encode([0.5], timesteps=3)
    second = encoder.encode([0.5], timesteps=3)

    np.testing.assert_array_equal(first, expected_rng.random((3, 1)) < 0.5)
    np.testing.assert_array_equal(second, expected_rng.random((3, 1)) < 0.5)


def test_rate_encoder_does_not_modify_global_random_state() -> None:
    state_before = np.random.get_state()

    RateEncoder(seed=9).encode([0.4, 0.6], timesteps=4)

    state_after = np.random.get_state()
    assert state_after[0] == state_before[0]
    np.testing.assert_array_equal(state_after[1], state_before[1])
    assert state_after[2:] == state_before[2:]


def test_rate_encoder_does_not_mutate_caller_values() -> None:
    values = np.array([-1.0, 4.0], dtype=np.float64)
    original = values.copy()

    RateEncoder(seed=2, max_expected_value=2.0, clip=True).encode(values, timesteps=2)

    np.testing.assert_array_equal(values, original)


@pytest.mark.parametrize("values", [[0.5, np.nan], [0.5, np.inf], [0.5, -np.inf]])
def test_rate_encoder_rejects_non_finite_values(values: list[float]) -> None:
    with pytest.raises(EncodingError, match="finite") as error_info:
        RateEncoder(seed=1).encode(values, timesteps=2)

    assert isinstance(error_info.value.__cause__, ConfigurationError)


def test_rate_encoder_rejects_non_vector_values() -> None:
    with pytest.raises(ShapeError, match=r"values has shape \(1, 2\)"):
        RateEncoder(seed=1).encode([[0.2, 0.8]], timesteps=2)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({}, "exactly one"),
        ({"seed": 1, "rng": np.random.default_rng(1)}, "exactly one"),
        ({"seed": -1}, "non-negative integer"),
        ({"seed": True}, "non-negative integer"),
        ({"rng": object()}, "numpy.random.Generator"),
        ({"seed": 1, "clip": 1}, "clip must be a boolean"),
        ({"seed": 1, "max_expected_value": 0.0}, "greater than zero"),
        ({"seed": 1, "max_expected_value": np.inf}, "finite"),
    ],
)
def test_rate_encoder_rejects_invalid_configuration(
    kwargs: dict[str, object], message: str
) -> None:
    with pytest.raises(ConfigurationError, match=message):
        RateEncoder(**kwargs)  # type: ignore[arg-type]


def test_rate_encoder_rejects_invalid_timesteps() -> None:
    with pytest.raises(ConfigurationError, match="timesteps"):
        RateEncoder(seed=1).encode([0.5], timesteps=0)


def test_seeded_rate_encoding_example_is_executable(
    capsys: pytest.CaptureFixture[str],
) -> None:
    example = Path(__file__).parent.parent / "examples" / "rate_encoding.py"
    expected = RateEncoder(seed=7).encode([0.4, 0.6], timesteps=10)

    runpy.run_path(str(example), run_name="__main__")

    assert capsys.readouterr().out == f"{expected.astype(int)}\n"
