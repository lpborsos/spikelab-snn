"""Behavioral contracts for dense synaptic projection."""

from __future__ import annotations

import numpy as np
import pytest

from spikelab_snn.exceptions import ConfigurationError, ShapeError
from spikelab_snn.network import DenseLIFNetwork
from spikelab_snn.types import ResetMode


def _network(
    weights: list[list[float]] | np.ndarray[tuple[int, int], np.dtype[np.float64]],
) -> DenseLIFNetwork:
    output_neurons = len(weights)
    return DenseLIFNetwork(
        weights=weights,
        threshold=np.ones(output_neurons),
        beta=np.zeros(output_neurons),
        reset_mode=ResetMode.HARD,
        initial_membrane=np.zeros(output_neurons),
    )


def test_dense_projection_uses_outputs_by_inputs_orientation() -> None:
    network = _network(
        [
            [1.0, -2.0, 0.0],
            [3.0, 0.0, -4.0],
        ]
    )
    input_spikes = np.array(
        [
            [True, False, False],
            [False, True, True],
            [True, True, True],
        ],
        dtype=np.bool_,
    )

    current = network.project(input_spikes)

    np.testing.assert_array_equal(
        current,
        np.array(
            [
                [1.0, 3.0],
                [-2.0, -4.0],
                [-1.0, -1.0],
            ],
            dtype=np.float64,
        ),
    )
    assert current.shape == (3, 2)
    assert current.dtype == np.dtype(np.float64)


def test_dense_projection_has_no_implicit_bias() -> None:
    network = _network([[2.0, -3.0], [-1.0, 4.0]])

    current = network.project(np.zeros((3, 2), dtype=np.bool_))

    np.testing.assert_array_equal(current, np.zeros((3, 2), dtype=np.float64))


def test_zero_weights_produce_zero_synaptic_current() -> None:
    network = _network(np.zeros((2, 3), dtype=np.float64))
    input_spikes = np.ones((4, 3), dtype=np.bool_)

    current = network.project(input_spikes)

    np.testing.assert_array_equal(current, np.zeros((4, 2), dtype=np.float64))


def test_dense_projection_does_not_mutate_input_spikes() -> None:
    network = _network([[1.0, 2.0]])
    input_spikes = np.array([[True, False], [False, True]], dtype=np.bool_)
    original = input_spikes.copy()

    network.project(input_spikes)

    np.testing.assert_array_equal(input_spikes, original)


def test_dense_projection_rejects_incompatible_feature_dimension() -> None:
    network = _network([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

    with pytest.raises(
        ShapeError,
        match=r"input_spikes has shape \(2, 2\).+expected \(\*, 3\)",
    ):
        network.project(np.zeros((2, 2), dtype=np.bool_))


@pytest.mark.parametrize(
    ("input_spikes", "exception", "message"),
    [
        (np.array([True, False]), ShapeError, "input_spikes has shape"),
        (np.ones((2, 2), dtype=np.int8), ConfigurationError, "dtype bool"),
        (np.empty((0, 2), dtype=np.bool_), ConfigurationError, "timesteps"),
    ],
)
def test_dense_projection_rejects_invalid_spike_trains(
    input_spikes: np.ndarray[tuple[int, ...], np.dtype[np.generic]],
    exception: type[Exception],
    message: str,
) -> None:
    network = _network([[1.0, 2.0]])

    with pytest.raises(exception, match=message):
        network.project(input_spikes)
