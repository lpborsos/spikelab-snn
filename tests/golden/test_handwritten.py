"""Golden regression for the corrected handwritten two-input network."""

from __future__ import annotations

import numpy as np

from spikelab_snn.encoding import ReciprocalLatencyEncoder
from spikelab_snn.network import DenseLIFNetwork
from spikelab_snn.simulation import simulate
from spikelab_snn.types import ResetMode


def test_handwritten_example_matches_every_expected_timestep() -> None:
    """Verify encoding, projection, integration, spikes, and reset independently."""
    expected_input_spikes = np.array(
        [
            [False, False],
            [False, True],
            [True, False],
            [False, False],
            [False, False],
            [False, False],
        ],
        dtype=np.bool_,
    )
    expected_synaptic_current = np.array(
        [
            [0.0, 0.0],
            [1.5, 2.0],
            [0.5, -1.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
        ],
        dtype=np.float64,
    )
    expected_membrane_pre_reset = np.array(
        [
            [0.0, 0.0],
            [1.5, 2.0],
            [0.5, -1.0],
            [0.0, -0.5],
            [0.0, -0.25],
            [0.0, -0.125],
        ],
        dtype=np.float64,
    )
    expected_output_spikes = np.array(
        [
            [False, False],
            [True, True],
            [True, False],
            [False, False],
            [False, False],
            [False, False],
        ],
        dtype=np.bool_,
    )
    expected_membrane_post_reset = np.array(
        [
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, -1.0],
            [0.0, -0.5],
            [0.0, -0.25],
            [0.0, -0.125],
        ],
        dtype=np.float64,
    )

    input_spikes = ReciprocalLatencyEncoder(scale=6.0).encode([2.0, 3.0], timesteps=6)
    network = DenseLIFNetwork(
        weights=np.array([[0.5, 1.5], [-1.0, 2.0]], dtype=np.float64),
        threshold=np.array([0.1, 0.5], dtype=np.float64),
        beta=np.array([0.5, 0.5], dtype=np.float64),
        reset_mode=ResetMode.HARD,
        initial_membrane=np.array([0.0, 0.0], dtype=np.float64),
    )

    result = simulate(input_spikes, network)

    np.testing.assert_array_equal(result.input_spikes, expected_input_spikes)
    np.testing.assert_array_equal(result.synaptic_current, expected_synaptic_current)
    np.testing.assert_array_equal(result.membrane_pre_reset, expected_membrane_pre_reset)
    np.testing.assert_array_equal(result.output_spikes, expected_output_spikes)
    np.testing.assert_array_equal(result.membrane_post_reset, expected_membrane_post_reset)
    np.testing.assert_array_equal(result.output_spikes.sum(axis=0), [2, 1])
