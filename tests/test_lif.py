"""Behavioral contracts for the vectorized discrete LIF transition."""

from __future__ import annotations

import numpy as np

from spikelab_snn.network import DenseLIFNetwork
from spikelab_snn.neurons import LIFStep, lif_step
from spikelab_snn.types import ResetMode


def _vector(values: list[float]) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
    return np.array(values, dtype=np.float64)


def test_lif_step_applies_leak_before_integrating_current_from_initial_state() -> None:
    network = DenseLIFNetwork(
        weights=[[1.0], [1.0]],
        threshold=[2.0, 2.0],
        beta=[0.5, 0.25],
        reset_mode=ResetMode.HARD,
        initial_membrane=[0.8, -0.8],
    )
    current = _vector([0.3, 0.3])

    step = lif_step(
        current,
        network.initial_membrane,
        network.beta,
        network.threshold,
        network.reset_mode,
    )

    assert isinstance(step, LIFStep)
    np.testing.assert_allclose(step.membrane_pre_reset, [0.7, 0.1])
    np.testing.assert_array_equal(step.output_spikes, [False, False])
    np.testing.assert_allclose(step.membrane_post_reset, [0.7, 0.1])


def test_lif_step_threshold_equality_emits_boolean_spike_and_hard_resets() -> None:
    step = lif_step(
        synaptic_current=_vector([0.5, 0.49, -0.5]),
        previous_membrane=_vector([1.0, 1.0, 1.0]),
        beta=_vector([0.5, 0.5, 0.5]),
        threshold=_vector([1.0, 1.0, 1.0]),
        reset_mode=ResetMode.HARD,
    )

    np.testing.assert_allclose(step.membrane_pre_reset, [1.0, 0.99, 0.0])
    np.testing.assert_array_equal(step.output_spikes, [True, False, False])
    np.testing.assert_allclose(step.membrane_post_reset, [0.0, 0.99, 0.0])
    assert step.output_spikes.dtype == np.dtype(np.bool_)
    assert step.membrane_pre_reset.dtype == np.dtype(np.float64)
    assert step.membrane_post_reset.dtype == np.dtype(np.float64)


def test_lif_step_soft_reset_subtracts_one_threshold_only() -> None:
    step = lif_step(
        synaptic_current=_vector([1.2, 2.5, 0.4]),
        previous_membrane=_vector([0.0, 0.0, 0.0]),
        beta=_vector([0.5, 0.5, 0.5]),
        threshold=_vector([1.0, 1.0, 1.0]),
        reset_mode=ResetMode.SOFT,
    )

    np.testing.assert_array_equal(step.output_spikes, [True, True, False])
    np.testing.assert_allclose(step.membrane_post_reset, [0.2, 1.5, 0.4])

    next_step = lif_step(
        synaptic_current=_vector([0.0, 0.0, 0.0]),
        previous_membrane=step.membrane_post_reset,
        beta=_vector([1.0, 1.0, 1.0]),
        threshold=_vector([1.0, 1.0, 1.0]),
        reset_mode=ResetMode.SOFT,
    )

    np.testing.assert_array_equal(next_step.output_spikes, [False, True, False])
    np.testing.assert_allclose(next_step.membrane_post_reset, [0.2, 0.5, 0.4])


def test_lif_step_does_not_mutate_caller_owned_arrays() -> None:
    current = _vector([1.0, 0.0])
    previous = _vector([0.5, 0.5])
    beta = _vector([0.5, 0.5])
    threshold = _vector([1.0, 1.0])
    originals = tuple(array.copy() for array in (current, previous, beta, threshold))

    lif_step(current, previous, beta, threshold, ResetMode.HARD)

    for array, original in zip((current, previous, beta, threshold), originals, strict=True):
        np.testing.assert_array_equal(array, original)
