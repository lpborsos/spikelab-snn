"""Behavioral contracts for deterministic latency encoding."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from spikelab_snn.encoding import (
    LinearLatencyEncoder,
    NonPositivePolicy,
    OutOfRangePolicy,
    ReciprocalLatencyEncoder,
    ZeroPolicy,
)
from spikelab_snn.exceptions import ConfigurationError, EncodingError, ShapeError


def _spike_indices(spikes: np.ndarray[tuple[int, int], np.dtype[np.bool_]]) -> list[int]:
    return [int(np.flatnonzero(spikes[:, channel])[0]) for channel in range(spikes.shape[1])]


def test_linear_latency_encoder_maps_magnitude_to_single_spike_timing() -> None:
    spikes = LinearLatencyEncoder().encode([0.25, 0.5, 0.75, 1.0], timesteps=5)

    assert _spike_indices(spikes) == [3, 2, 1, 0]
    np.testing.assert_array_equal(spikes.sum(axis=0), [1, 1, 1, 1])
    assert spikes.shape == (5, 4)
    assert spikes.dtype == np.dtype(np.bool_)


def test_linear_latency_encoder_uses_explicit_round_half_up() -> None:
    spikes = LinearLatencyEncoder().encode([0.375, 0.625], timesteps=5)

    assert _spike_indices(spikes) == [3, 2]


def test_linear_latency_encoder_normalizes_the_declared_raw_range() -> None:
    values = np.array([2.0, 3.0], dtype=np.float64)
    original = values.copy()
    values.flags.writeable = False
    encoder = LinearLatencyEncoder(min_expected_value=0, max_expected_value=5)

    spikes = encoder.encode(values, timesteps=6)

    np.testing.assert_array_equal(
        spikes,
        [
            [False, False],
            [False, False],
            [False, True],
            [True, False],
            [False, False],
            [False, False],
        ],
    )
    assert spikes.dtype == np.dtype(np.bool_)
    np.testing.assert_array_equal(values, original)
    assert not values.flags.writeable
    assert (encoder.min_expected_value, encoder.max_expected_value) == (0.0, 5.0)
    with pytest.raises(AttributeError):
        encoder.max_expected_value = 10.0  # type: ignore[misc]


@pytest.mark.parametrize(
    ("lower", "upper", "values"),
    [
        pytest.param(-2.0, 2.0, [-2.0, 0.0, 2.0], id="raw-zero-is-interior"),
        pytest.param(2.0, 6.0, [2.0, 4.0, 6.0], id="positive-minimum"),
        pytest.param(-6.0, -2.0, [-6.0, -4.0, -2.0], id="negative-range"),
    ],
)
@pytest.mark.parametrize("zero_policy", [ZeroPolicy.NONE, ZeroPolicy.LAST])
def test_linear_latency_encoder_zero_policy_applies_to_raw_minimum(
    lower: float,
    upper: float,
    values: list[float],
    zero_policy: ZeroPolicy,
) -> None:
    encoder = LinearLatencyEncoder(
        min_expected_value=lower, max_expected_value=upper, zero_policy=zero_policy
    )

    spikes = encoder.encode(values, timesteps=5)

    expected = np.zeros((5, 3), dtype=np.bool_)
    expected[0, 2] = True
    expected[2, 1] = True
    expected[4, 0] = zero_policy is ZeroPolicy.LAST
    np.testing.assert_array_equal(spikes, expected)


def test_linear_latency_encoder_rounds_half_up_after_normalization() -> None:
    encoder = LinearLatencyEncoder(min_expected_value=-1, max_expected_value=1)

    spikes = encoder.encode([-0.25, 0.25], timesteps=5)

    np.testing.assert_array_equal(
        spikes,
        [
            [False, False],
            [False, False],
            [False, True],
            [True, False],
            [False, False],
        ],
    )


def test_linear_latency_encoder_does_not_drop_values_above_minimum_after_underflow() -> None:
    encoder = LinearLatencyEncoder(min_expected_value=0, max_expected_value=1e308)

    spikes = encoder.encode([0.0, np.nextafter(0.0, 1.0), 1e308], timesteps=2)

    np.testing.assert_array_equal(spikes, [[False, False, True], [False, True, False]])


@pytest.mark.parametrize(
    ("lower", "upper", "message"),
    [
        pytest.param(np.nan, 1.0, "min_expected_value", id="nan-minimum"),
        pytest.param(0.0, np.inf, "max_expected_value", id="infinite-maximum"),
        pytest.param(-np.inf, 1.0, "min_expected_value", id="infinite-minimum"),
        pytest.param(True, 2.0, "min_expected_value", id="boolean-bound"),
        pytest.param(0.0, "5", "max_expected_value", id="non-real-bound"),
        pytest.param(1.0, 1.0, "min_expected_value.*max_expected_value", id="equal-bounds"),
        pytest.param(2.0, 1.0, "min_expected_value.*max_expected_value", id="reversed-bounds"),
        pytest.param(-1e308, 1e308, "must be finite", id="overflowing-width"),
        pytest.param(0, 10**400, "max_expected_value", id="unrepresentable-bound"),
    ],
)
def test_linear_latency_encoder_rejects_invalid_raw_ranges(
    lower: float, upper: float, message: str
) -> None:
    with pytest.raises(ConfigurationError, match=message):
        LinearLatencyEncoder(min_expected_value=lower, max_expected_value=upper)


@pytest.mark.parametrize(
    "values",
    [
        pytest.param([np.nextafter(2.0, -np.inf), 3.0], id="below-minimum"),
        pytest.param([3.0, np.nextafter(5.0, np.inf)], id="above-maximum"),
    ],
)
def test_linear_latency_encoder_rejects_values_outside_declared_raw_range(
    values: list[float],
) -> None:
    raw_values = np.array(values)
    original = raw_values.copy()
    encoder = LinearLatencyEncoder(min_expected_value=2, max_expected_value=5)

    with pytest.raises(EncodingError, match=r"between 2 and 5.*index"):
        encoder.encode(raw_values, timesteps=4)

    np.testing.assert_array_equal(raw_values, original)


def test_linear_latency_encoder_default_zero_policy_emits_no_spike() -> None:
    encoder = LinearLatencyEncoder()

    spikes = encoder.encode([0.0, 1.0], timesteps=4)

    np.testing.assert_array_equal(spikes.sum(axis=0), [0, 1])
    assert encoder.zero_policy is ZeroPolicy.NONE


def test_linear_latency_encoder_last_zero_policy_spikes_at_final_timestep() -> None:
    encoder = LinearLatencyEncoder(zero_policy="last")

    spikes = encoder.encode([0.0, 0.25], timesteps=4)

    assert _spike_indices(spikes) == [3, 2]
    assert encoder.zero_policy is ZeroPolicy.LAST


@pytest.mark.parametrize("values", [[-0.01, 0.5], [0.5, 1.01]])
def test_linear_latency_encoder_rejects_out_of_range_values(values: list[float]) -> None:
    with pytest.raises(EncodingError, match=r"between 0 and 1.*index"):
        LinearLatencyEncoder().encode(values, timesteps=4)


def test_linear_latency_encoder_larger_positive_values_never_spike_later() -> None:
    values = np.linspace(0.01, 1.0, 100, dtype=np.float64)

    indices = np.array(_spike_indices(LinearLatencyEncoder().encode(values, timesteps=31)))

    assert np.all(np.diff(indices) <= 0)


def test_reciprocal_latency_encoder_matches_reference_formula() -> None:
    encoder = ReciprocalLatencyEncoder(scale=6)

    spikes = encoder.encode([2.0, 3.0], timesteps=6)

    assert _spike_indices(spikes) == [2, 1]
    np.testing.assert_array_equal(spikes.sum(axis=0), [1, 1])
    assert spikes.dtype == np.dtype(np.bool_)
    assert encoder.scale == 6.0


def test_reciprocal_latency_encoder_uses_ceil_at_integer_boundary() -> None:
    spikes = ReciprocalLatencyEncoder(scale=6).encode([2.0, 2.4, 4.0], timesteps=4)

    assert _spike_indices(spikes) == [2, 2, 1]


def test_reciprocal_latency_encoder_default_non_positive_policy_emits_no_spike() -> None:
    encoder = ReciprocalLatencyEncoder(scale=1)

    spikes = encoder.encode([-1.0, 0.0, 1.0], timesteps=2)

    np.testing.assert_array_equal(spikes.sum(axis=0), [0, 0, 1])
    assert encoder.non_positive_policy is NonPositivePolicy.NO_SPIKE


def test_reciprocal_latency_encoder_strict_non_positive_policy_raises() -> None:
    encoder = ReciprocalLatencyEncoder(scale=1, non_positive_policy="error")

    with pytest.raises(EncodingError, match=r"greater than zero.*index 1"):
        encoder.encode([1.0, 0.0], timesteps=2)

    assert encoder.non_positive_policy is NonPositivePolicy.ERROR


def test_reciprocal_latency_encoder_default_out_of_range_policy_raises() -> None:
    encoder = ReciprocalLatencyEncoder(scale=6)

    with pytest.raises(EncodingError, match="exceeds the available timesteps"):
        encoder.encode([1.0], timesteps=5)

    assert encoder.out_of_range_policy is OutOfRangePolicy.ERROR


def test_reciprocal_latency_encoder_clip_policy_emits_at_final_timestep() -> None:
    encoder = ReciprocalLatencyEncoder(scale=6, out_of_range_policy="clip")

    spikes = encoder.encode([1.0, 2.0], timesteps=4)

    assert _spike_indices(spikes) == [3, 2]
    assert encoder.out_of_range_policy is OutOfRangePolicy.CLIP


def test_reciprocal_latency_encoder_no_spike_policy_omits_late_spike() -> None:
    encoder = ReciprocalLatencyEncoder(scale=6, out_of_range_policy="no_spike")

    spikes = encoder.encode([1.0, 2.0], timesteps=4)

    np.testing.assert_array_equal(spikes.sum(axis=0), [0, 1])
    assert _spike_indices(spikes[:, 1:]) == [2]
    assert encoder.out_of_range_policy is OutOfRangePolicy.NO_SPIKE


def test_reciprocal_latency_encoder_handles_tiny_positive_value_by_policy() -> None:
    spikes = ReciprocalLatencyEncoder(scale=1, out_of_range_policy="no_spike").encode(
        [np.nextafter(0.0, 1.0)], timesteps=2
    )

    np.testing.assert_array_equal(spikes, np.zeros((2, 1), dtype=np.bool_))


@pytest.mark.parametrize(
    "encoder",
    [
        LinearLatencyEncoder(),
        ReciprocalLatencyEncoder(scale=1),
    ],
)
@pytest.mark.parametrize("values", [[0.5, np.nan], [0.5, np.inf], [0.5, -np.inf]])
def test_latency_encoders_reject_non_finite_values(
    encoder: LinearLatencyEncoder | ReciprocalLatencyEncoder,
    values: list[float],
) -> None:
    with pytest.raises(EncodingError, match="finite") as error_info:
        encoder.encode(values, timesteps=2)

    assert isinstance(error_info.value.__cause__, ConfigurationError)


@pytest.mark.parametrize(
    "encoder",
    [
        LinearLatencyEncoder(),
        ReciprocalLatencyEncoder(scale=1),
    ],
)
def test_latency_encoders_reject_non_vector_values(
    encoder: LinearLatencyEncoder | ReciprocalLatencyEncoder,
) -> None:
    with pytest.raises(ShapeError, match=r"values has shape \(1, 2\)"):
        encoder.encode([[0.2, 0.8]], timesteps=2)


@pytest.mark.parametrize(
    "encoder",
    [
        LinearLatencyEncoder(),
        ReciprocalLatencyEncoder(scale=1),
    ],
)
def test_latency_encoders_do_not_mutate_caller_values(
    encoder: LinearLatencyEncoder | ReciprocalLatencyEncoder,
) -> None:
    values = np.array([0.5, 1.0], dtype=np.float64)
    original = values.copy()

    encoder.encode(values, timesteps=3)

    np.testing.assert_array_equal(values, original)


@pytest.mark.parametrize(
    ("factory", "message"),
    [
        (lambda: LinearLatencyEncoder(zero_policy="invalid"), "zero_policy"),
        (lambda: ReciprocalLatencyEncoder(scale=0), "scale"),
        (lambda: ReciprocalLatencyEncoder(scale=np.inf), "scale"),
        (lambda: ReciprocalLatencyEncoder(scale=True), "scale"),
        (
            lambda: ReciprocalLatencyEncoder(scale=1, non_positive_policy="invalid"),
            "non_positive_policy",
        ),
        (
            lambda: ReciprocalLatencyEncoder(scale=1, out_of_range_policy="invalid"),
            "out_of_range_policy",
        ),
    ],
)
def test_latency_encoders_reject_invalid_configuration(
    factory: Callable[[], object],
    message: str,
) -> None:
    with pytest.raises(ConfigurationError, match=message):
        factory()


@pytest.mark.parametrize(
    "encoder",
    [
        LinearLatencyEncoder(),
        ReciprocalLatencyEncoder(scale=1),
    ],
)
def test_latency_encoders_reject_invalid_timesteps(
    encoder: LinearLatencyEncoder | ReciprocalLatencyEncoder,
) -> None:
    with pytest.raises(ConfigurationError, match="timesteps"):
        encoder.encode([0.5], timesteps=0)
