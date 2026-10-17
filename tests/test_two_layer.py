"""Frozen two-layer forward contracts from SPL03-003 and the approved arithmetic."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from spikelab_snn.exceptions import ConfigurationError, ShapeError, SimulationError
from spikelab_snn.network import DenseLIFNetwork, TwoLayerNetwork
from spikelab_snn.simulation import simulate_two_layer
from spikelab_snn.types import ArrayLike, ResetMode, SimulationResult, TwoLayerResult

_PARAMETER_ARRAYS = ("weights", "threshold", "beta", "initial_membrane")
_TRACE_ARRAYS = (
    "input_spikes",
    "synaptic_current",
    "membrane_pre_reset",
    "output_spikes",
    "membrane_post_reset",
)


def _layer(
    weights: ArrayLike,
    *,
    threshold: ArrayLike = 1.0,
    beta: ArrayLike = 0.5,
    initial_membrane: ArrayLike = 0.0,
    reset_mode: ResetMode = ResetMode.SOFT,
) -> DenseLIFNetwork:
    return DenseLIFNetwork(
        weights=weights,
        threshold=threshold,
        beta=beta,
        reset_mode=reset_mode,
        initial_membrane=initial_membrane,
    )


def _assert_trace(
    trace: SimulationResult,
    *,
    layer: str,
    inputs: ArrayLike,
    current: ArrayLike,
    pre: ArrayLike,
    spikes: ArrayLike,
    post: ArrayLike,
) -> None:
    assert isinstance(trace, SimulationResult)
    assert dict(trace.metadata) == {"layer": layer}
    expected_arrays = {
        "input_spikes": (inputs, np.bool_),
        "synaptic_current": (current, np.float64),
        "membrane_pre_reset": (pre, np.float64),
        "output_spikes": (spikes, np.bool_),
        "membrane_post_reset": (post, np.float64),
    }
    for name, (values, dtype) in expected_arrays.items():
        actual = getattr(trace, name)
        expected = np.asarray(values, dtype=dtype)
        assert actual.shape == expected.shape, name
        assert actual.dtype == np.dtype(dtype), name
        assert actual.flags.owndata, name
        assert actual.flags.c_contiguous, name
        assert not actual.flags.writeable, name
        if dtype is np.bool_:
            np.testing.assert_array_equal(actual, expected, err_msg=name)
        else:
            np.testing.assert_allclose(
                actual, expected, rtol=1e-12, atol=1e-14, equal_nan=False, err_msg=name
            )


def test_one_step_matches_approved_scalar_chain_with_same_timestep_propagation() -> None:
    # Worked examples section 1: the hidden equality spike drives output immediately.
    network = TwoLayerNetwork(_layer([[1.0]]), _layer([[1 / 2]]))

    result = simulate_two_layer([[True]], network)

    assert isinstance(result, TwoLayerResult)
    _assert_trace(
        result.hidden,
        layer="hidden",
        inputs=[[True]],
        current=[[1.0]],
        pre=[[1.0]],
        spikes=[[True]],
        post=[[0.0]],
    )
    _assert_trace(
        result.output,
        layer="output",
        inputs=[[True]],
        current=[[1 / 2]],
        pre=[[1 / 2]],
        spikes=[[False]],
        post=[[1 / 2]],
    )


def test_three_steps_match_approved_scalar_soft_reset_trace() -> None:
    # Worked examples section 2; fractions are references, not rounded table cells.
    network = TwoLayerNetwork(_layer([[4 / 5]]), _layer([[4 / 5]]))

    result = simulate_two_layer([[True], [True], [True]], network)

    _assert_trace(
        result.hidden,
        layer="hidden",
        inputs=[[True], [True], [True]],
        current=[[4 / 5], [4 / 5], [4 / 5]],
        pre=[[4 / 5], [6 / 5], [9 / 10]],
        spikes=[[False], [True], [False]],
        post=[[4 / 5], [1 / 5], [9 / 10]],
    )
    _assert_trace(
        result.output,
        layer="output",
        inputs=[[False], [True], [False]],
        current=[[0.0], [4 / 5], [0.0]],
        pre=[[0.0], [4 / 5], [2 / 5]],
        spikes=[[False], [False], [False]],
        post=[[0.0], [4 / 5], [2 / 5]],
    )


@pytest.mark.parametrize("timesteps", [1, 3], ids=["one-step", "three-step"])
def test_asymmetric_approved_matrix_oracles_preserve_orientation_and_time(timesteps: int) -> None:
    # Worked examples sections 5 and 6 have the same first row and original matrices.
    inputs = [[True, True], [True, False], [False, True]][:timesteps]
    network = TwoLayerNetwork(
        _layer([[1, 1 / 2], [-1 / 2, 5 / 4]]),
        _layer([[1 / 2, -1 / 4], [5 / 4, 3 / 4]]),
    )

    result = simulate_two_layer(inputs, network)

    _assert_trace(
        result.hidden,
        layer="hidden",
        inputs=inputs,
        current=[[3 / 2, 3 / 4], [1, -1 / 2], [1 / 2, 5 / 4]][:timesteps],
        pre=[[3 / 2, 3 / 4], [5 / 4, -1 / 8], [5 / 8, 19 / 16]][:timesteps],
        spikes=[[True, False], [True, False], [False, True]][:timesteps],
        post=[[1 / 2, 3 / 4], [1 / 4, -1 / 8], [5 / 8, 3 / 16]][:timesteps],
    )
    _assert_trace(
        result.output,
        layer="output",
        inputs=[[True, False], [True, False], [False, True]][:timesteps],
        current=[[1 / 2, 5 / 4], [1 / 2, 5 / 4], [-1 / 4, 3 / 4]][:timesteps],
        pre=[[1 / 2, 5 / 4], [3 / 4, 11 / 8], [1 / 8, 15 / 16]][:timesteps],
        spikes=[[False, True], [False, True], [False, False]][:timesteps],
        post=[[1 / 2, 1 / 4], [3 / 4, 3 / 8], [1 / 8, 15 / 16]][:timesteps],
    )


def test_distinct_layer_widths_and_per_neuron_settings_use_receiving_rows() -> None:
    network = TwoLayerNetwork(
        _layer(
            [[1, -1, 0], [0, 1 / 2, 1]],
            threshold=[1, 1 / 2],
            beta=[0, 1],
            initial_membrane=[7, 1 / 4],
        ),
        _layer([[2, -1]], beta=1, initial_membrane=1 / 2),
    )
    inputs = [[True, False, True], [False, True, False]]

    result = simulate_two_layer(inputs, network)

    assert network.hidden.weights.shape == (2, 3)
    assert network.output.weights.shape == (1, 2)
    _assert_trace(
        result.hidden,
        layer="hidden",
        inputs=inputs,
        current=[[1, 1], [-1, 1 / 2]],
        pre=[[1, 5 / 4], [-1, 5 / 4]],
        spikes=[[True, True], [False, True]],
        post=[[0, 3 / 4], [-1, 3 / 4]],
    )
    _assert_trace(
        result.output,
        layer="output",
        inputs=[[True, True], [False, True]],
        current=[[1], [-1]],
        pre=[[3 / 2], [-1 / 2]],
        spikes=[[True], [False]],
        post=[[1 / 2], [-1 / 2]],
    )


@pytest.mark.parametrize("layer_name", ["hidden", "output"])
@pytest.mark.parametrize(
    ("weight", "spike"),
    [
        (np.nextafter(1.0, -np.inf), False),
        (1.0, True),
        (np.nextafter(1.0, np.inf), True),
    ],
    ids=["just-below", "equal", "just-above"],
)
def test_threshold_decisions_are_exact_at_adjacent_float64_values(
    layer_name: str, weight: float, spike: bool
) -> None:
    network = TwoLayerNetwork(
        _layer([[weight if layer_name == "hidden" else 1.0]], beta=0),
        _layer([[weight if layer_name == "output" else 1.0]], beta=0),
    )

    result = simulate_two_layer([[True]], network)

    tested = getattr(result, layer_name)
    np.testing.assert_array_equal(tested.synaptic_current, [[weight]])
    np.testing.assert_array_equal(tested.membrane_pre_reset, [[weight]])
    np.testing.assert_array_equal(tested.output_spikes, [[spike]])
    np.testing.assert_array_equal(tested.membrane_post_reset, [[weight - int(spike)]])
    np.testing.assert_array_equal(result.output.input_spikes, result.hidden.output_spikes)
    np.testing.assert_array_equal(result.output.output_spikes, [[spike]])


@pytest.mark.parametrize("beta", [0.0, 1.0], ids=["no-memory", "full-memory"])
def test_silent_zero_weight_network_uses_each_layers_supplied_initial_state(beta: float) -> None:
    network = TwoLayerNetwork(
        _layer([[0.0]], beta=beta, initial_membrane=5 / 2),
        _layer([[0.0]], beta=beta, initial_membrane=7 / 2),
    )
    inputs = [[False], [False], [False]]
    hidden_spikes = [[True], [True], [False]] if beta == 1 else inputs
    output_spikes = [[True], [True], [True]] if beta == 1 else inputs

    result = simulate_two_layer(inputs, network)

    _assert_trace(
        result.hidden,
        layer="hidden",
        inputs=inputs,
        current=[[0.0], [0.0], [0.0]],
        pre=[[5 / 2], [3 / 2], [1 / 2]] if beta == 1 else [[0.0]] * 3,
        spikes=hidden_spikes,
        post=[[3 / 2], [1 / 2], [1 / 2]] if beta == 1 else [[0.0]] * 3,
    )
    _assert_trace(
        result.output,
        layer="output",
        inputs=hidden_spikes,
        current=[[0.0], [0.0], [0.0]],
        pre=[[7 / 2], [5 / 2], [3 / 2]] if beta == 1 else [[0.0]] * 3,
        spikes=output_spikes,
        post=[[5 / 2], [3 / 2], [1 / 2]] if beta == 1 else [[0.0]] * 3,
    )


def test_network_defensively_owns_both_layers_and_normalizes_float64_vectors() -> None:
    originals = {
        "weights": np.asfortranarray([[1.0, -0.5], [0.0, 1.25]], dtype=np.float32),
        "threshold": np.array([1.0, 0.5], dtype=np.float32),
        "beta": np.array([0.0, 1.0], dtype=np.float32),
        "initial_membrane": np.array([0.25, -0.5], dtype=np.float32),
    }
    snapshots = {name: array.copy() for name, array in originals.items()}
    source = _layer(**originals)

    network = TwoLayerNetwork(source, source)

    assert network.hidden is not source
    assert network.output is not source
    assert network.hidden is not network.output
    for name, original in originals.items():
        np.testing.assert_array_equal(original, snapshots[name])
        original[:] = 99
        for layer in (network.hidden, network.output):
            actual = getattr(layer, name)
            np.testing.assert_array_equal(actual, snapshots[name])
            assert actual.dtype == np.dtype(np.float64)
            assert actual.shape == ((2, 2) if name == "weights" else (2,))
            assert actual.flags.owndata
            assert actual.flags.c_contiguous
            assert not actual.flags.writeable
            assert not np.shares_memory(actual, original)
            assert not np.shares_memory(actual, getattr(source, name))
            with pytest.raises(ValueError, match="read-only"):
                actual.flat[0] = 99
        assert not np.shares_memory(getattr(network.hidden, name), getattr(network.output, name))
    for layer in (network.hidden, network.output):
        assert layer.reset_mode is ResetMode.SOFT
        with pytest.raises(FrozenInstanceError):
            layer.weights = np.zeros((2, 2))  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        network.hidden = source  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        network.output = source  # type: ignore[misc]


def test_frozen_inference_owns_traces_preserves_inputs_and_restarts_deterministically() -> None:
    network = TwoLayerNetwork(
        _layer([[3 / 4]], initial_membrane=1 / 2),
        _layer([[3 / 4]], initial_membrane=1 / 2),
    )
    # A non-contiguous view must be copied without altering the caller's backing array.
    backing = np.array([[True, False], [False, True], [True, False]], dtype=np.bool_)
    inputs = backing[:, ::2]
    original_backing = backing.copy()
    parameter_snapshots = {
        (name, field): getattr(getattr(network, name), field).copy()
        for name in ("hidden", "output")
        for field in _PARAMETER_ARRAYS
    }

    first = simulate_two_layer(inputs, network)
    second = simulate_two_layer(inputs, network)

    np.testing.assert_array_equal(backing, original_backing)
    for (name, field), snapshot in parameter_snapshots.items():
        np.testing.assert_array_equal(getattr(getattr(network, name), field), snapshot)
    for name in ("hidden", "output"):
        first_layer = getattr(first, name)
        second_layer = getattr(second, name)
        assert dict(first_layer.metadata) == {"layer": name}
        for field in _TRACE_ARRAYS:
            trace = getattr(first_layer, field)
            repeated = getattr(second_layer, field)
            np.testing.assert_array_equal(trace, repeated)
            assert not np.shares_memory(trace, repeated)
            assert not np.shares_memory(trace, inputs)
            assert trace.flags.owndata
            assert trace.flags.c_contiguous
            assert not trace.flags.writeable
            with pytest.raises(ValueError, match="read-only"):
                trace.flat[0] = 0
        with pytest.raises(FrozenInstanceError):
            first_layer.output_spikes = np.zeros((3, 1), dtype=np.bool_)
        with pytest.raises(TypeError):
            first_layer.metadata["layer"] = "changed"
    assert not np.shares_memory(first.hidden.output_spikes, first.output.input_spikes)
    with pytest.raises(FrozenInstanceError):
        first.hidden = second.hidden  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        first.output = second.output  # type: ignore[misc]

    inputs[:] = False
    np.testing.assert_array_equal(first.hidden.input_spikes, [[True], [False], [True]])
    np.testing.assert_array_equal(first.hidden.output_spikes, [[True], [False], [False]])
    np.testing.assert_array_equal(first.output.input_spikes, [[True], [False], [False]])
    np.testing.assert_array_equal(first.output.output_spikes, [[True], [False], [False]])


@pytest.mark.parametrize("layer_name", ["hidden", "output"])
def test_two_layer_network_rejects_hard_reset_in_either_layer(layer_name: str) -> None:
    hidden = _layer(
        [[1.0]], reset_mode=ResetMode.HARD if layer_name == "hidden" else ResetMode.SOFT
    )
    output = _layer(
        [[1.0]], reset_mode=ResetMode.HARD if layer_name == "output" else ResetMode.SOFT
    )

    with pytest.raises(ConfigurationError, match=rf"{layer_name}.*soft"):
        TwoLayerNetwork(hidden, output)

    np.testing.assert_array_equal(hidden.weights, [[1.0]])
    np.testing.assert_array_equal(output.weights, [[1.0]])


def test_two_layer_network_rejects_incompatible_inter_layer_widths() -> None:
    hidden = _layer([[1.0], [2.0]])
    output = _layer([[1.0]])

    with pytest.raises(ShapeError, match="width"):
        TwoLayerNetwork(hidden, output)

    np.testing.assert_array_equal(hidden.weights, [[1.0], [2.0]])
    np.testing.assert_array_equal(output.weights, [[1.0]])


@pytest.mark.parametrize(
    ("inputs", "exception", "message"),
    [
        (np.array([True, False]), ShapeError, "shape"),
        (np.ones((1, 1, 1), dtype=np.bool_), ShapeError, "shape"),
        (np.ones((1, 2), dtype=np.bool_), ShapeError, "shape"),
        (np.empty((1, 0), dtype=np.bool_), ShapeError, "shape"),
        (np.empty((0, 1), dtype=np.bool_), ConfigurationError, "timesteps"),
        (np.array([[1]], dtype=np.int64), ConfigurationError, "bool"),
        (np.array([[1.0]], dtype=np.float64), ConfigurationError, "bool"),
        (np.array([[True]], dtype=object), ConfigurationError, "bool"),
        ([[True], [False, True]], ConfigurationError, "input_spikes"),
    ],
    ids=[
        "rank-one",
        "rank-three",
        "wrong-width",
        "empty-width",
        "empty-time",
        "integer",
        "float",
        "object",
        "ragged",
    ],
)
def test_forward_rejects_malformed_spike_arrays_without_mutation(
    inputs: ArrayLike, exception: type[Exception], message: str
) -> None:
    network = TwoLayerNetwork(_layer([[1.0]]), _layer([[1.0]]))
    snapshot = inputs.copy() if isinstance(inputs, np.ndarray) else [row[:] for row in inputs]

    with pytest.raises(exception, match=message):
        simulate_two_layer(inputs, network)

    if isinstance(inputs, np.ndarray):
        np.testing.assert_array_equal(inputs, snapshot)
    else:
        assert inputs == snapshot
    np.testing.assert_array_equal(network.hidden.weights, [[1.0]])
    np.testing.assert_array_equal(network.output.weights, [[1.0]])


@pytest.mark.parametrize("layer_name", ["hidden", "output"])
@pytest.mark.parametrize("quantity", ["current", "membrane"])
def test_forward_overflow_reports_layer_timestep_and_quantity_without_mutation(
    layer_name: str, quantity: str
) -> None:
    maximum = np.finfo(np.float64).max
    if quantity == "current":
        hidden = _layer([[maximum, maximum]]) if layer_name == "hidden" else _layer(np.eye(2))
        output = _layer([[1.0]]) if layer_name == "hidden" else _layer([[maximum, maximum]])
        inputs = np.array([[True, True]], dtype=np.bool_)
    else:
        hidden = _layer(
            [[maximum if layer_name == "hidden" else 1.0]],
            beta=1,
            initial_membrane=maximum if layer_name == "hidden" else 0.0,
        )
        output = _layer(
            [[maximum if layer_name == "output" else 1.0]],
            beta=1,
            initial_membrane=maximum if layer_name == "output" else 0.0,
        )
        inputs = np.array([[True]], dtype=np.bool_)
    network = TwoLayerNetwork(hidden, output)
    original_inputs = inputs.copy()
    snapshots = {
        (name, field): getattr(getattr(network, name), field).copy()
        for name in ("hidden", "output")
        for field in _PARAMETER_ARRAYS
    }

    with pytest.raises(SimulationError) as caught:
        simulate_two_layer(inputs, network)

    diagnostic = str(caught.value).lower()
    assert layer_name in diagnostic
    assert quantity in diagnostic
    assert "timestep 0" in diagnostic or "t=0" in diagnostic
    np.testing.assert_array_equal(inputs, original_inputs)
    for (name, field), snapshot in snapshots.items():
        np.testing.assert_array_equal(getattr(getattr(network, name), field), snapshot)
