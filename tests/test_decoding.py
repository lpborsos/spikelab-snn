"""Behavioral contracts for spike decoders and parameter summaries."""

from __future__ import annotations

import numpy as np
import pytest

from spikelab_snn.decoding import (
    FirstSpikeDecoder,
    SpikeCountDecoder,
    summarize_parameters,
)
from spikelab_snn.exceptions import ConfigurationError, ShapeError
from spikelab_snn.network import DenseLIFNetwork
from spikelab_snn.types import ResetMode


def test_spike_count_decoder_returns_exact_counts_and_tie_metadata() -> None:
    spikes = np.array(
        [
            [True, False, True],
            [False, True, True],
            [True, True, False],
        ],
        dtype=np.bool_,
    )

    decoded = SpikeCountDecoder().decode(spikes)

    assert decoded.counts == (2, 2, 2)
    assert decoded.winner == 0
    assert decoded.ties == (0, 1, 2)


def test_spike_count_decoder_treats_all_zero_outputs_as_a_tie() -> None:
    spikes = np.zeros((4, 3), dtype=np.bool_)

    decoded = SpikeCountDecoder().decode(spikes)

    assert decoded.counts == (0, 0, 0)
    assert decoded.winner == 0
    assert decoded.ties == (0, 1, 2)


def test_first_spike_decoder_returns_earliest_times_and_tie_metadata() -> None:
    spikes = np.array(
        [
            [False, False, False, False],
            [False, True, True, False],
            [True, False, False, False],
            [False, True, False, False],
        ],
        dtype=np.bool_,
    )

    decoded = FirstSpikeDecoder().decode(spikes)

    assert decoded.first_spikes == (2, 1, 1, None)
    assert decoded.winner == 1
    assert decoded.ties == (1, 2)


def test_first_spike_decoder_reports_no_winner_when_no_neuron_spikes() -> None:
    spikes = np.zeros((2, 3), dtype=np.bool_)

    decoded = FirstSpikeDecoder().decode(spikes)

    assert decoded.first_spikes == (None, None, None)
    assert decoded.winner is None
    assert decoded.ties == ()


@pytest.mark.parametrize("decoder", [SpikeCountDecoder(), FirstSpikeDecoder()])
def test_decoders_require_non_empty_time_major_boolean_outputs(
    decoder: SpikeCountDecoder | FirstSpikeDecoder,
) -> None:
    with pytest.raises(ConfigurationError, match="dtype bool"):
        decoder.decode(np.zeros((2, 2), dtype=np.int64))

    with pytest.raises(ShapeError, match="2 dimensions"):
        decoder.decode(np.zeros(2, dtype=np.bool_))

    with pytest.raises(ConfigurationError, match="timesteps must be greater than zero"):
        decoder.decode(np.zeros((0, 2), dtype=np.bool_))

    with pytest.raises(ShapeError, match="at least one output neuron"):
        decoder.decode(np.zeros((2, 0), dtype=np.bool_))


def test_parameter_summary_separates_weights_hyperparameters_and_state() -> None:
    network = DenseLIFNetwork(
        weights=np.zeros((3, 2), dtype=np.float64),
        threshold=np.array([1.0, 1.5, 2.0]),
        beta=0.5,
        reset_mode=ResetMode.HARD,
        initial_membrane=0.0,
    )

    summary = summarize_parameters(network)

    assert summary.parameters == {"weights": 6}
    assert summary.hyperparameters == {"threshold": 3, "beta": 3}
    assert summary.runtime_state == {"membrane_potential": 3}
    with pytest.raises(TypeError):
        summary.parameters["weights"] = 0  # type: ignore[index]
