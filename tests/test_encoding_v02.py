"""Numerical contracts from math-spec and PRD-0.2.0 Sections 10, 11 and 19."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pytest

from spikelab_snn.encoding import (
    BurstEncoder,
    DeltaEncoder,
    DirectEncoder,
    LinearLatencyEncoder,
    PhaseEncoder,
    PoissonEncoder,
    PopulationEncoder,
    RankOrderEncoder,
    RateEncoder,
    ReciprocalLatencyEncoder,
    SpikeEvent,
)
from spikelab_snn.exceptions import ConfigurationError, EncodingError, ShapeError


class ExponentialDraws(np.random.Generator):
    """Supply specified unit-exponential variates at the RNG boundary only."""

    def __init__(self, draws: list[float]) -> None:
        super().__init__(np.random.PCG64(0))
        self.draws: Iterator[float] = iter(draws)

    def exponential(self, scale: float = 1.0, size: object = None) -> float:
        assert scale == 1.0 and size is None
        return next(self.draws)


def test_direct_events_bin_unsorted_collisions_and_opposite_polarities() -> None:
    events = (
        SpikeEvent(3.99, 1, -1),
        SpikeEvent(0, 0, 1),
        SpikeEvent(1, 1, 1),
        SpikeEvent(1.25, 1, 1),
        SpikeEvent(1, 1, -1),
        SpikeEvent(0.99, 0, -1),
    )
    spikes = DirectEncoder(timestep_ms=1).encode_events(events, 4, channel_count=2)
    np.testing.assert_array_equal(spikes, [[1, 1, 0, 0], [0, 0, 1, 1], [0, 0, 0, 0], [0, 0, 0, 1]])
    assert spikes.dtype == np.bool_
    np.testing.assert_array_equal(
        DirectEncoder(timestep_ms=1).encode_events((), 3, channel_count=2),
        np.zeros((3, 4), dtype=np.bool_),
    )


@pytest.mark.parametrize("event", [SpikeEvent(4, 0, 1), SpikeEvent(1, 2, -1)])
def test_direct_events_reject_excluded_end_and_unknown_channel(event: SpikeEvent) -> None:
    with pytest.raises(EncodingError):
        DirectEncoder(timestep_ms=1).encode_events([event], 4, channel_count=2)


def test_direct_fractional_final_bin_accepts_in_window_time_but_rejects_endpoint() -> None:
    encoder = DirectEncoder(timestep_ms=1.3)
    events = [SpikeEvent(0, 0, 1), SpikeEvent(1.3, 0, -1), SpikeEvent(3.9, 0, 1)]
    spikes = encoder.encode_events(events, 3, channel_count=1)
    np.testing.assert_array_equal(spikes, [[1, 0], [0, 1], [1, 0]])
    assert spikes.dtype == np.bool_
    for timestamp in (3 * 1.3, np.nextafter(3 * 1.3, np.inf)):
        with pytest.raises(EncodingError, match="time_ms"):
            encoder.encode_events([SpikeEvent(timestamp, 0, 1)], 3, channel_count=1)


@pytest.mark.parametrize(
    "fields",
    [
        (-1, 0, 1),
        (float("nan"), 0, 1),
        (1, -1, 1),
        (1, 0, 0),
        (1, True, 1),
        (True, 0, 1),
        (1, 0, True),
    ],
)
def test_event_record_rejects_invalid_scalar_fields(fields: tuple[object, ...]) -> None:
    with pytest.raises(ConfigurationError):
        SpikeEvent(*fields)


def test_direct_boolean_passthrough_owns_without_expanding_encoded_columns() -> None:
    source = np.array([[1, 0, 1], [0, 1, 0]], dtype=np.bool_)
    before = source.copy()
    spikes = DirectEncoder().encode(source, 2)
    np.testing.assert_array_equal(spikes, before)
    spikes[0, 0] = False
    np.testing.assert_array_equal(source, before)
    with pytest.raises(EncodingError):
        DirectEncoder().encode([[1, 0], [0, 1]], 2)
    with pytest.raises(ShapeError):
        DirectEncoder().encode(source, 3)
    with pytest.raises(EncodingError):
        DirectEncoder().encode(np.zeros((2, 0), dtype=np.bool_), 2)
    with pytest.raises(ConfigurationError, match="timestep_ms"):
        DirectEncoder().encode_events([], 2, channel_count=1)


def test_delta_uses_adjacent_transitions_and_feature_major_polarities() -> None:
    samples = np.array([[2, 0], [2.1, 0.5], [2.7, 0], [1.9, 0], [2, 0], [2.7, 0]])
    before = samples.copy()
    spikes = DeltaEncoder(delta_threshold=0.5).encode(samples, 5)
    np.testing.assert_array_equal(
        spikes, [[0, 0, 1, 0], [1, 0, 0, 1], [0, 1, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0]]
    )
    assert spikes.shape == (5, 4) and spikes.dtype == np.bool_
    np.testing.assert_array_equal(samples, before)
    small_changes = np.array([[0], [0.25], [0.5], [0.75], [1.0]])
    np.testing.assert_array_equal(
        DeltaEncoder(delta_threshold=0.5).encode(small_changes, 4), np.zeros((4, 2), dtype=np.bool_)
    )
    np.testing.assert_array_equal(
        DeltaEncoder(delta_threshold=0.5).encode([[3], [3]], 1), [[False, False]]
    )


@pytest.mark.parametrize(
    "samples,timesteps,error",
    [
        ([[0], [1], [2]], 3, ShapeError),
        ([[0, 1]], 1, ShapeError),
        ([0, 1], 1, ShapeError),
        ([[0], [float("inf")]], 1, EncodingError),
        ([[-1e308], [1e308]], 1, EncodingError),
        ([[], []], 1, EncodingError),
    ],
)
def test_delta_rejects_invalid_sample_contracts(
    samples: object, timesteps: int, error: type[Exception]
) -> None:
    with pytest.raises(error):
        DeltaEncoder(delta_threshold=0.5).encode(samples, timesteps)


def test_poisson_consumes_continuous_arrivals_before_boolean_collision_merging() -> None:
    rng = ExponentialDraws([1, 0.5, 0.5, 7])
    spikes = PoissonEncoder(max_rate_hz=1000, timestep_ms=1, rng=rng).encode([1], 2)
    # Continuous arrivals at 1 and 1.5 ms collide; the arrival at 2 is excluded.
    np.testing.assert_array_equal(spikes, [[False], [True]])
    assert spikes.dtype == np.bool_
    assert rng.exponential() == 7


def test_poisson_retains_arrival_that_rounds_to_the_window_end_index() -> None:
    encoder = PoissonEncoder(max_rate_hz=1000, timestep_ms=1.3, rng=ExponentialDraws([3.9, 1]))
    np.testing.assert_array_equal(encoder.encode([1], 3), [[False], [False], [True]])


def test_poisson_zero_rate_and_short_window_do_not_force_an_event() -> None:
    rng = ExponentialDraws([3, 9])
    encoder = PoissonEncoder(max_rate_hz=1000, timestep_ms=1, rng=rng)
    np.testing.assert_array_equal(encoder.encode([0, 1], 2), np.zeros((2, 2), dtype=np.bool_))
    assert rng.exponential() == 9


def test_poisson_rng_advances_but_each_call_resets_elapsed_origin() -> None:
    rng = ExponentialDraws([0.25, 1.0, 0.75, 1.0])
    encoder = PoissonEncoder(max_rate_hz=1000, timestep_ms=0.5, rng=rng)
    np.testing.assert_array_equal(encoder.encode([1], 2), [[True], [False]])
    np.testing.assert_array_equal(encoder.encode([1], 2), [[False], [True]])


def test_seeded_poisson_matches_injected_generator_and_normalization() -> None:
    raw = np.array([0, 2, 5], dtype=np.float64)
    before = raw.copy()
    seeded = PoissonEncoder(max_rate_hz=500, timestep_ms=1, seed=19, max_expected_value=5)
    injected = PoissonEncoder(max_rate_hz=500, timestep_ms=1, rng=np.random.default_rng(19))
    for _ in range(2):
        np.testing.assert_array_equal(seeded.encode(raw, 20), injected.encode([0, 0.4, 1], 20))
    np.testing.assert_array_equal(raw, before)
    # The explicit-arrival tests above prevent an always-silent implementation passing this check.


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"seed": 1, "rng": np.random.default_rng(1)},
        {"seed": -1},
        {"seed": True},
        {"rng": object()},
    ],
)
def test_poisson_requires_exactly_one_valid_local_rng(options: dict[str, object]) -> None:
    with pytest.raises(ConfigurationError):
        PoissonEncoder(max_rate_hz=10, timestep_ms=1, **options)


def test_population_gaussian_values_and_handwritten_ttfs() -> None:
    encoder = PopulationEncoder(centers=[1, 2, 3, 4, 5], output=LinearLatencyEncoder())
    np.testing.assert_allclose(
        encoder.responses([3]),
        [[0.1353352832366127, 0.6065306597126334, 1, 0.6065306597126334, 0.1353352832366127]],
        rtol=1e-15,
        atol=0,
    )
    np.testing.assert_array_equal(
        encoder.encode([3], 6),
        [
            [0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 1, 0, 1, 0],
            [0, 0, 0, 0, 0],
            [1, 0, 0, 0, 1],
            [0, 0, 0, 0, 0],
        ],
    )


def test_population_owns_per_neuron_widths_and_preserves_feature_major_order() -> None:
    centers = np.array([0, 1], dtype=np.float64)
    widths = np.array([[0.5, 1], [2, 0.5]], dtype=np.float64)
    values = np.array([0, 1], dtype=np.float64)
    encoder = PopulationEncoder(centers=centers, sigmas=widths, output=LinearLatencyEncoder())
    centers[:] = 100
    widths[:] = 100
    np.testing.assert_allclose(
        encoder.responses(values), [[1, np.exp(-0.5)], [np.exp(-0.125), 1]], rtol=1e-15, atol=0
    )
    expected = np.zeros((9, 4), dtype=np.bool_)
    expected[[0, 3, 1, 0], [0, 1, 2, 3]] = True
    np.testing.assert_array_equal(encoder.encode(values, 9), expected)
    np.testing.assert_array_equal(values, [0, 1])
    assert not encoder.centers.flags.writeable
    assert not encoder.sigmas.flags.writeable


def test_population_three_stages_and_underflowed_response_policies() -> None:
    rate = PopulationEncoder(centers=[0, 1e300], output=RateEncoder(seed=7))
    np.testing.assert_array_equal(rate.encode([0], 3), [[True, False]] * 3)
    poisson = PopulationEncoder(
        centers=[0, 1e300],
        output=PoissonEncoder(max_rate_hz=1000, timestep_ms=1, rng=ExponentialDraws([1, 2])),
    )
    np.testing.assert_array_equal(poisson.encode([0], 2), [[False, False], [True, False]])
    last = PopulationEncoder(centers=[0], output=LinearLatencyEncoder(zero_policy="last"))
    np.testing.assert_array_equal(last.encode([1e300], 3), [[False], [False], [True]])


def test_population_overflowing_difference_with_large_width_remains_gaussian() -> None:
    encoder = PopulationEncoder(centers=[-1e308], sigma=1e308, output=LinearLatencyEncoder())
    np.testing.assert_allclose(encoder.responses([1e308]), [[np.exp(-2)]], rtol=1e-15, atol=0)


@pytest.mark.parametrize(
    "widths",
    [
        {"sigma": 0},
        {"sigma": float("inf")},
        {"sigma": True},
        {"sigma": 1, "sigmas": [[1, 1]]},
        {"sigmas": [1, 1]},
        {"sigmas": [[1]]},
        {"sigmas": [[1, 0]]},
        {"sigmas": [[1, float("nan")]]},
    ],
)
def test_population_rejects_invalid_or_ambiguous_widths(widths: dict[str, object]) -> None:
    with pytest.raises((ConfigurationError, ShapeError)):
        PopulationEncoder(centers=[0, 1], output=LinearLatencyEncoder(), **widths)


def test_population_width_matrix_requires_every_source_feature() -> None:
    encoder = PopulationEncoder(centers=[0, 1], sigmas=[[1, 1]], output=LinearLatencyEncoder())
    with pytest.raises(ShapeError, match="sigmas"):
        encoder.encode([0, 1], 3)
    with pytest.raises(EncodingError):
        PopulationEncoder(centers=[0], output=LinearLatencyEncoder()).encode([], 2)
    with pytest.raises(ConfigurationError):
        PopulationEncoder(centers=[], output=LinearLatencyEncoder())


@pytest.mark.parametrize(
    "output",
    [
        RankOrderEncoder(),
        ReciprocalLatencyEncoder(scale=1),
        LinearLatencyEncoder(max_expected_value=5),
        RateEncoder(seed=1, max_expected_value=5),
        RateEncoder(seed=1, clip=True),
        PoissonEncoder(max_rate_hz=1, seed=1, timestep_ms=1, max_expected_value=5),
    ],
)
def test_population_rejects_unsupported_output_or_response_renormalization(output: object) -> None:
    with pytest.raises(ConfigurationError):
        PopulationEncoder(centers=[0], output=output)


def test_rank_order_uses_competition_ties_including_signed_activations() -> None:
    np.testing.assert_array_equal(
        RankOrderEncoder().encode([0.2, 0.9, 0.6, 0.4], 4),
        [[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0]],
    )
    values = np.array([0, 3, 3, -1], dtype=np.float64)
    np.testing.assert_array_equal(
        RankOrderEncoder().encode(values, 4),
        [[0, 1, 1, 0], [0, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1]],
    )
    np.testing.assert_array_equal(values, [0, 3, 3, -1])
    np.testing.assert_array_equal(RankOrderEncoder().encode([-2, -2], 1), [[True, True]])
    with pytest.raises(EncodingError):
        RankOrderEncoder().encode(values, 3)
    with pytest.raises(EncodingError):
        RankOrderEncoder().encode([], 1)
    with pytest.raises(EncodingError):
        RankOrderEncoder().encode([float("nan")], 1)


def test_burst_uses_fixed_count_with_zero_at_slowest_isi() -> None:
    encoder = BurstEncoder(
        burst_spikes=4, isi_min_ms=10, isi_max_ms=50, timestep_ms=1, max_expected_value=5
    )
    source = np.array([0, 3, 5], dtype=np.float64)
    expected = np.zeros((100, 3), dtype=np.bool_)
    expected[[0, 50], 0] = True
    expected[[0, 26, 52, 78], 1] = True
    expected[[0, 10, 20, 30], 2] = True
    np.testing.assert_array_equal(encoder.encode(source, 100), expected)
    np.testing.assert_array_equal(source, [0, 3, 5])


def test_burst_bins_fractional_times_without_cumulative_rounding() -> None:
    encoder = BurstEncoder(burst_spikes=5, isi_min_ms=2.5, isi_max_ms=2.5, timestep_ms=1)
    np.testing.assert_array_equal(encoder.encode([0], 10).ravel(), [1, 0, 1, 0, 0, 1, 0, 1, 0, 0])
    short = BurstEncoder(burst_spikes=1, isi_min_ms=2, isi_max_ms=4, timestep_ms=1)
    np.testing.assert_array_equal(short.encode([0, 1], 3), [[1, 1], [0, 0], [0, 0]])
    merged = BurstEncoder(burst_spikes=4, isi_min_ms=0.4, isi_max_ms=0.4, timestep_ms=1)
    np.testing.assert_array_equal(merged.encode([0], 4).ravel(), [1, 1, 0, 0])


def test_burst_interpolation_keeps_events_on_the_specified_bin_boundary() -> None:
    values = np.array([0.3], dtype=np.float64)
    encoder = BurstEncoder(burst_spikes=2, isi_min_ms=1, isi_max_ms=3, timestep_ms=2.4)
    spikes = encoder.encode(values, 3)
    np.testing.assert_array_equal(spikes, [[True], [True], [False]])
    np.testing.assert_array_equal(values, [0.3])
    assert spikes.dtype == np.bool_


def test_burst_maximum_magnitude_keeps_minimum_isi_despite_cancellation() -> None:
    encoder = BurstEncoder(burst_spikes=2, isi_min_ms=1, isi_max_ms=1e20, timestep_ms=1)
    np.testing.assert_array_equal(encoder.encode([1], 3), [[True], [True], [False]])


@pytest.mark.parametrize("interval", [3.9, 3 * 1.3], ids=["in_window", "excluded_endpoint"])
def test_periodic_encoders_preserve_fractional_final_bin_and_exclude_endpoint(
    interval: float,
) -> None:
    burst = BurstEncoder(burst_spikes=2, isi_min_ms=interval, isi_max_ms=interval, timestep_ms=1.3)
    phase = PhaseEncoder(period_ms=interval, timestep_ms=1.3)
    expected = [[True], [False], [interval == 3.9]]
    for encoder in (burst, phase):
        np.testing.assert_array_equal(encoder.encode([1], 3), expected)


def test_phase_handwritten_repeats_offset_and_preserves_caller_values() -> None:
    encoder = PhaseEncoder(period_ms=100, timestep_ms=1, max_expected_value=5)
    values = np.array([3], dtype=np.float64)
    expected = np.zeros((250, 1), dtype=np.bool_)
    expected[[40, 140, 240], 0] = True
    np.testing.assert_array_equal(encoder.encode(values, 250), expected)
    np.testing.assert_array_equal(encoder.encode(values, 250), expected)
    np.testing.assert_array_equal(values, [3])


def test_phase_zero_policy_changes_initial_onset_without_wrapping_to_zero() -> None:
    silent = PhaseEncoder(period_ms=2.5, timestep_ms=1)
    periodic = PhaseEncoder(period_ms=2.5, timestep_ms=1, zero_policy="period")
    expected = np.zeros((10, 3), dtype=np.bool_)
    expected[[1, 3, 6, 8], 1] = True
    expected[[0, 2, 5, 7], 2] = True
    np.testing.assert_array_equal(silent.encode([0, 0.6, 1], 10), expected)
    expected[[2, 5, 7], 0] = True
    np.testing.assert_array_equal(periodic.encode([0, 0.6, 1], 10), expected)
    merged = PhaseEncoder(period_ms=0.25, timestep_ms=1, zero_policy="period")
    np.testing.assert_array_equal(merged.encode([0, 1], 3), np.ones((3, 2), dtype=np.bool_))
    np.testing.assert_array_equal(
        PhaseEncoder(period_ms=4, timestep_ms=1).encode([0.5], 2), np.zeros((2, 1), dtype=np.bool_)
    )


@pytest.mark.parametrize(
    "factory",
    [
        lambda: PoissonEncoder(max_rate_hz=10, seed=7),
        lambda: BurstEncoder(burst_spikes=4, isi_min_ms=1, isi_max_ms=2),
        lambda: PhaseEncoder(period_ms=2),
    ],
)
def test_physical_encoders_require_explicit_clock(factory: object) -> None:
    with pytest.raises(ConfigurationError, match="timestep_ms"):
        factory().encode([1], 3)


@pytest.mark.parametrize("value", [-0.1, 1.1, float("nan"), float("inf")])
@pytest.mark.parametrize(
    "encoder",
    [
        PoissonEncoder(max_rate_hz=10, seed=7, timestep_ms=1),
        BurstEncoder(burst_spikes=4, isi_min_ms=1, isi_max_ms=2, timestep_ms=1),
        PhaseEncoder(period_ms=2, timestep_ms=1),
    ],
)
def test_physical_magnitudes_are_validated_without_clipping(encoder: object, value: float) -> None:
    with pytest.raises(EncodingError):
        encoder.encode([value], 3)


@pytest.mark.parametrize(
    "constructor,options",
    [
        (DeltaEncoder, {"delta_threshold": 0}),
        (PoissonEncoder, {"max_rate_hz": 0, "seed": 1}),
        (PoissonEncoder, {"max_rate_hz": 1, "seed": 1, "timestep_ms": 0}),
        (PoissonEncoder, {"max_rate_hz": 1, "seed": 1, "max_expected_value": 0}),
        (BurstEncoder, {"burst_spikes": True, "isi_min_ms": 1, "isi_max_ms": 2}),
        (BurstEncoder, {"burst_spikes": 1, "isi_min_ms": 3, "isi_max_ms": 2}),
        (PhaseEncoder, {"period_ms": 0}),
        (PhaseEncoder, {"period_ms": 1, "zero_policy": "last"}),
        (PhaseEncoder, {"period_ms": 1, "timestep_ms": float("nan")}),
    ],
)
def test_encoder_configuration_rejects_invalid_physical_settings(
    constructor: object, options: dict[str, object]
) -> None:
    with pytest.raises(ConfigurationError):
        constructor(**options)


@pytest.mark.parametrize("events", ["", b"", {}, [1]])
def test_direct_rejects_nonrecord_collections(events: object) -> None:
    with pytest.raises(EncodingError):
        DirectEncoder(timestep_ms=1).encode_events(events, 2, channel_count=1)


def test_physical_and_population_randomness_never_calls_global_rng(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden_global(*args: object, **kwargs: object) -> None:
        raise AssertionError("global NumPy RNG was used")

    for name in ("seed", "random", "random_sample", "exponential"):
        monkeypatch.setattr(np.random, name, forbidden_global)
    poisson = PoissonEncoder(max_rate_hz=10, max_expected_value=5, timestep_ms=1, seed=7)
    expected = np.zeros((1000, 1), dtype=np.bool_)
    expected[[117, 288, 383, 532, 567], 0] = True
    np.testing.assert_array_equal(poisson.encode([3], 1000), expected)
    population = PopulationEncoder(centers=[0, 1e300], output=RateEncoder(seed=7))
    np.testing.assert_array_equal(population.encode([0], 3), [[True, False]] * 3)
