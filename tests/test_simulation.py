"""Integration contracts for complete dense LIF simulation traces."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from spikelab_snn.exceptions import ConfigurationError, ShapeError
from spikelab_snn.network import DenseLIFNetwork
from spikelab_snn.simulation import simulate
from spikelab_snn.types import ResetMode, SimulationResult


def _network(*, reset_mode: ResetMode = ResetMode.HARD) -> DenseLIFNetwork:
    return DenseLIFNetwork(
        weights=[[1.0, -0.5], [0.25, 1.0]],
        threshold=[1.0, 1.0],
        beta=[0.5, 1.0],
        reset_mode=reset_mode,
        initial_membrane=[0.2, 0.0],
    )


def _input_spikes() -> np.ndarray[tuple[int, int], np.dtype[np.bool_]]:
    return np.array(
        [[True, False], [False, True], [True, True]],
        dtype=np.bool_,
    )


def test_simulate_records_every_hard_reset_trace_in_update_order() -> None:
    result = simulate(_input_spikes(), _network())

    assert isinstance(result, SimulationResult)
    np.testing.assert_array_equal(result.input_spikes, _input_spikes())
    np.testing.assert_allclose(
        result.synaptic_current,
        [[1.0, 0.25], [-0.5, 1.0], [0.5, 1.25]],
    )
    np.testing.assert_allclose(
        result.membrane_pre_reset,
        [[1.1, 0.25], [-0.5, 1.25], [0.25, 1.25]],
    )
    np.testing.assert_array_equal(
        result.output_spikes,
        [[True, False], [False, True], [False, True]],
    )
    np.testing.assert_allclose(
        result.membrane_post_reset,
        [[0.0, 0.25], [-0.5, 0.0], [0.25, 0.0]],
    )


def test_simulate_supports_soft_reset_across_timesteps() -> None:
    network = DenseLIFNetwork(
        weights=[[1.5]],
        threshold=[1.0],
        beta=[1.0],
        reset_mode=ResetMode.SOFT,
        initial_membrane=[0.0],
    )

    result = simulate(np.ones((2, 1), dtype=np.bool_), network)

    np.testing.assert_allclose(result.membrane_pre_reset, [[1.5], [2.0]])
    np.testing.assert_array_equal(result.output_spikes, [[True], [True]])
    np.testing.assert_allclose(result.membrane_post_reset, [[0.5], [1.0]])


def test_simulate_uses_run_initial_state_without_changing_network() -> None:
    network = _network()
    supplied_initial = np.array([1.0, -0.5], dtype=np.float64)

    overridden = simulate(_input_spikes(), network, initial_membrane=supplied_initial)
    restarted = simulate(_input_spikes(), network)

    np.testing.assert_allclose(overridden.membrane_pre_reset[0], [1.5, -0.25])
    np.testing.assert_allclose(restarted.membrane_pre_reset[0], [1.1, 0.25])
    np.testing.assert_array_equal(network.initial_membrane, [0.2, 0.0])


def test_simulate_does_not_mutate_caller_arrays() -> None:
    input_spikes = _input_spikes()
    initial_membrane = np.array([0.4, -0.2], dtype=np.float64)
    original_spikes = input_spikes.copy()
    original_initial = initial_membrane.copy()

    result = simulate(input_spikes, _network(), initial_membrane=initial_membrane)
    np.testing.assert_array_equal(input_spikes, original_spikes)
    np.testing.assert_array_equal(initial_membrane, original_initial)
    input_spikes[:] = False
    initial_membrane[:] = 99.0

    np.testing.assert_array_equal(result.input_spikes, original_spikes)
    np.testing.assert_array_equal(result.metadata["initial_membrane"], original_initial)
    np.testing.assert_array_equal(original_spikes, _input_spikes())
    np.testing.assert_array_equal(original_initial, [0.4, -0.2])


def test_simulation_result_is_frozen_with_owned_read_only_traces_and_metadata() -> None:
    network = _network()
    result = simulate(_input_spikes(), network)

    for trace in (
        result.input_spikes,
        result.synaptic_current,
        result.membrane_pre_reset,
        result.output_spikes,
        result.membrane_post_reset,
    ):
        assert trace.flags.c_contiguous
        assert not trace.flags.writeable
        with pytest.raises(ValueError, match="read-only"):
            trace.flat[0] = 0

    with pytest.raises(FrozenInstanceError):
        result.metadata = {}  # type: ignore[misc]
    with pytest.raises(TypeError):
        result.metadata["timesteps"] = 99  # type: ignore[index]

    assert result.metadata["timesteps"] == 3
    assert result.metadata["input_features"] == 2
    assert result.metadata["output_neurons"] == 2
    assert result.metadata["network"] is network
    initial_metadata = result.metadata["initial_membrane"]
    assert isinstance(initial_metadata, np.ndarray)
    np.testing.assert_array_equal(initial_metadata, [0.2, 0.0])
    assert not initial_metadata.flags.writeable


@pytest.mark.parametrize(
    ("initial_membrane", "exception", "message"),
    [
        ([0.0], ShapeError, "initial_membrane has shape"),
        ([[0.0, 0.0]], ShapeError, "initial_membrane has shape"),
        ([0.0, np.inf], ConfigurationError, "initial_membrane must contain only finite"),
    ],
)
def test_simulate_rejects_invalid_supplied_initial_state(
    initial_membrane: object,
    exception: type[Exception],
    message: str,
) -> None:
    with pytest.raises(exception, match=message):
        simulate(_input_spikes(), _network(), initial_membrane=initial_membrane)  # type: ignore[arg-type]
