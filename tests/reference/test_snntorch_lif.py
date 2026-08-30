"""Optional dense LIF trace comparisons with explicitly aligned snnTorch conventions."""

from __future__ import annotations

import numpy as np
import pytest

from spikelab_snn.network import DenseLIFNetwork
from spikelab_snn.simulation import simulate
from spikelab_snn.types import ResetMode

torch = pytest.importorskip("torch")
snn = pytest.importorskip("snntorch")

pytestmark = pytest.mark.reference

_INPUT_SPIKES = np.array(
    [
        [True, False],
        [False, True],
        [True, True],
        [True, False],
        [False, True],
    ],
    dtype=np.bool_,
)
_WEIGHTS = np.array([[0.8, -0.25], [0.35, 0.9]], dtype=np.float64)
_THRESHOLD = np.array([1.0, 0.8], dtype=np.float64)
_BETA = np.array([0.5, 0.75], dtype=np.float64)
_INITIAL_MEMBRANE = np.array([0.1, -0.2], dtype=np.float64)


def _compare_with_snntorch(reset_mode: ResetMode, snntorch_reset: str) -> None:
    network = DenseLIFNetwork(
        weights=_WEIGHTS,
        threshold=_THRESHOLD,
        beta=_BETA,
        reset_mode=reset_mode,
        initial_membrane=_INITIAL_MEMBRANE,
    )
    result = simulate(_INPUT_SPIKES, network)

    neuron = snn.Leaky(
        beta=torch.as_tensor(_BETA, dtype=torch.float64),
        threshold=torch.as_tensor(_THRESHOLD, dtype=torch.float64),
        reset_mechanism=snntorch_reset,
        surrogate_disable=True,
        reset_delay=False,
    )
    weights = torch.as_tensor(_WEIGHTS, dtype=torch.float64)
    input_spikes = torch.as_tensor(_INPUT_SPIKES, dtype=torch.float64)
    membrane = torch.as_tensor(_INITIAL_MEMBRANE, dtype=torch.float64)
    reference_currents = []
    reference_spikes = []
    reference_membranes = []

    with torch.no_grad():
        for input_at_timestep in input_spikes:
            current = weights @ input_at_timestep
            spike, membrane = neuron(current, membrane)
            reference_currents.append(current.numpy())
            reference_spikes.append(spike.numpy())
            reference_membranes.append(membrane.numpy())

    reference_current_trace = np.stack(reference_currents)
    reference_spike_trace = np.stack(reference_spikes).astype(np.bool_)
    reference_membrane_trace = np.stack(reference_membranes)

    assert not np.any(np.isclose(result.membrane_pre_reset, _THRESHOLD, atol=1e-12))
    assert np.all(result.membrane_post_reset < _THRESHOLD)
    np.testing.assert_allclose(
        result.synaptic_current,
        reference_current_trace,
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_array_equal(result.output_spikes, reference_spike_trace)
    np.testing.assert_allclose(
        result.membrane_post_reset,
        reference_membrane_trace,
        rtol=1e-12,
        atol=1e-12,
    )


def test_hard_reset_strict_crossings_match_snntorch_zero_without_delay() -> None:
    _compare_with_snntorch(ResetMode.HARD, "zero")


def test_soft_reset_strict_crossings_match_snntorch_subtract_without_delay() -> None:
    _compare_with_snntorch(ResetMode.SOFT, "subtract")
