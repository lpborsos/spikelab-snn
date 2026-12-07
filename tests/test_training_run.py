"""Fixed-count application composition: proposals, application, and final inference."""

import numpy as np
import pytest

from spikelab_snn.configured import _run_training, _TrainingComplete, _TrainingUpdate
from spikelab_snn.exceptions import ConfigurationError, SimulationError
from spikelab_snn.network import DenseLIFNetwork, TwoLayerNetwork
from spikelab_snn.types import ResetMode


def _network():
    layer = DenseLIFNetwork(
        weights=np.array([[0.8]]),
        threshold=np.ones(1),
        beta=np.array([0.5]),
        reset_mode=ResetMode.SOFT,
        initial_membrane=np.zeros(1),
    )
    return TwoLayerNetwork(layer, layer)


def test_fixed_count_run_reports_each_applied_step_and_last_iterate():
    network = _network()
    inputs, targets = np.ones((3, 1), dtype=bool), np.ones(1)
    run = _run_training(inputs, network, target_rates=targets, learning_rate=0.5, updates=2)
    first = next(run)
    assert isinstance(first, _TrainingUpdate)
    assert first.iteration == 0
    assert first.proposal.objective.loss == 0.5
    np.testing.assert_array_equal(first.proposal.forward.output.output_spikes, [[False]] * 3)
    # Caller mutation during streaming must not rewrite the active sequence or target.
    inputs[:] = False
    targets[:] = 0
    second, complete = list(run)
    assert isinstance(second, _TrainingUpdate)
    assert second.iteration == 1
    assert second.proposal.objective.loss == pytest.approx(2 / 9, rel=1e-12, abs=1e-14)
    np.testing.assert_array_equal(
        second.proposal.forward.output.output_spikes, [[False], [False], [True]]
    )
    assert isinstance(complete, _TrainingComplete)
    assert complete.updates_completed == 2
    assert complete.initial_objective.loss == 0.5
    assert complete.final_objective.loss == 0.0
    np.testing.assert_array_equal(complete.final_objective.output_rate, [1.0])
    np.testing.assert_array_equal(complete.final_forward.output.output_spikes, [[True]] * 3)
    for name in ("hidden", "output"):
        np.testing.assert_array_equal(getattr(network, name).weights, [[0.8]])
        np.testing.assert_array_equal(
            getattr(second.proposal.network, name).weights,
            getattr(first.applied_network, name).weights,
        )
        np.testing.assert_array_equal(
            getattr(complete.final_network, name).weights,
            getattr(second.applied_network, name).weights,
        )
        np.testing.assert_array_equal(getattr(complete.final_network, name).initial_membrane, [0])


@pytest.mark.parametrize("updates", [0, -1, True, np.bool_(True), 1.0, "2", None])
def test_invalid_count_rejects_before_any_update_record(updates):
    network = _network()
    run = _run_training([[True]], network, target_rates=[1], learning_rate=0.5, updates=updates)
    with pytest.raises(ConfigurationError, match="updates"):
        next(run)
    np.testing.assert_array_equal(network.hidden.weights, [[0.8]])
    np.testing.assert_array_equal(network.output.weights, [[0.8]])


def test_late_overflow_never_reports_completion_or_changes_previous_update():
    network = _network()
    run = _run_training([[True]] * 3, network, target_rates=[1], learning_rate=1e156, updates=2)
    first = next(run)
    assert isinstance(first, _TrainingUpdate)
    weights = first.applied_network.hidden.weights.copy()
    with pytest.raises(SimulationError, match="finite"):
        next(run)
    assert list(run) == []
    np.testing.assert_array_equal(first.applied_network.hidden.weights, weights)
    np.testing.assert_array_equal(network.hidden.weights, [[0.8]])
    np.testing.assert_array_equal(network.output.weights, [[0.8]])
