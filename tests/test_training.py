"""Approved training arithmetic, independently differentiated in forward mode."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

from spikelab_snn.exceptions import ConfigurationError, ShapeError, SimulationError
from spikelab_snn.network import DenseLIFNetwork, TwoLayerNetwork
from spikelab_snn.simulation import simulate_two_layer
from spikelab_snn.training import propose_sgd, rate_loss
from spikelab_snn.types import ResetMode

F = Fraction
INITIAL_WEIGHT = F(4, 5)
GRADIENT_FIELDS = (
    "surrogate",
    "reset_derivative",
    "spike_adjoint",
    "temporal_adjoint",
    "local_contribution",
    "temporal_contribution",
    "membrane_adjoint",
    "weight_contributions",
    "weight_gradient",
)


def _fraction(value):
    return value if isinstance(value, Fraction) else F(str(value))


def _layer(weights, *, threshold=1, beta=0.5, initial_membrane=0):
    return DenseLIFNetwork(
        weights=np.asarray(weights, dtype=np.float64),
        threshold=threshold,
        beta=beta,
        initial_membrane=initial_membrane,
        reset_mode=ResetMode.SOFT,
    )


def _scalar_network(w1=INITIAL_WEIGHT, w2=INITIAL_WEIGHT, **settings):
    return TwoLayerNetwork(_layer([[w1]], **settings), _layer([[w2]], **settings))


def _parameters(network):
    return [
        {
            "weights": [[_fraction(v) for v in row] for row in layer.weights],
            "threshold": [_fraction(v) for v in layer.threshold],
            "beta": [_fraction(v) for v in layer.beta],
            "initial": [_fraction(v) for v in layer.initial_membrane],
        }
        for layer in (network.hidden, network.output)
    ]


def _forward_sensitivity(parameters, inputs, targets, seed=None):
    """Scalar rational tangent sweep, never a reverse-time recurrence.

    A pre seed perturbs a pre-reset membrane; a post seed perturbs its
    post-reset state. A spike seed perturbs only the inter-layer/loss edge,
    excluding reset, matching the documented B diagnostic. A weight seed
    differentiates a shared matrix cell at every timestep. Hard spikes are
    primal values; only their tangent uses the approved surrogate slope.
    """
    states = [list(layer["initial"]) for layer in parameters]
    tangents = [[F(0) for _ in state] for state in states]
    traces = [[], []]
    output_tangents = []
    for t, row in enumerate(inputs):
        activation = [F(int(v)) for v in row]
        activation_tangent = [F(0) for _ in row]
        for layer_index, layer in enumerate(parameters):
            spikes, spike_tangents, records = [], [], []
            for j, weights in enumerate(layer["weights"]):
                current = sum(w * a for w, a in zip(weights, activation, strict=True))
                current_tangent = sum(
                    w * da for w, da in zip(weights, activation_tangent, strict=True)
                )
                if seed is not None and seed[:3] == ("weight", layer_index, j):
                    current_tangent += activation[seed[3]]
                pre = layer["beta"][j] * states[layer_index][j] + current
                dpre = layer["beta"][j] * tangents[layer_index][j] + current_tangent
                if seed == ("pre", layer_index, t, j):
                    dpre += 1
                threshold = layer["threshold"][j]
                spike = F(int(pre >= threshold))
                slope = 1 / (1 + abs(pre - threshold)) ** 2
                dspike = slope * dpre
                post = pre - threshold * spike
                dpost = dpre - threshold * dspike
                if seed == ("post", layer_index, t, j):
                    dpost += 1
                if seed == ("spike", layer_index, t, j):
                    dspike += 1
                states[layer_index][j] = post
                tangents[layer_index][j] = dpost
                records.append((current, pre, spike, post, slope))
                spikes.append(spike)
                spike_tangents.append(dspike)
            traces[layer_index].append(records)
            activation, activation_tangent = spikes, spike_tangents
        output_tangents.append(spike_tangents)
    timesteps, outputs = len(inputs), len(targets)
    rates = [sum(row[j][2] for row in traces[1]) / timesteps for j in range(outputs)]
    loss = sum((r - y) ** 2 for r, y in zip(rates, targets, strict=True)) / (2 * outputs)
    sensitivity = sum(
        (rates[j] - targets[j]) * sum(row[j] for row in output_tangents) / (outputs * timesteps)
        for j in range(outputs)
    )
    return traces, rates, loss, sensitivity


def _oracle(parameters, inputs, targets):
    targets = [_fraction(v) for v in targets]
    traces, rates, loss, _ = _forward_sensitivity(parameters, inputs, targets)
    diagnostics = []
    for layer_index, layer in enumerate(parameters):
        width, input_width = len(layer["weights"]), len(layer["weights"][0])
        values = {name: [] for name in GRADIENT_FIELDS}
        for t in range(len(inputs)):
            rows = {name: [] for name in GRADIENT_FIELDS[:-1]}
            for j in range(width):
                slope = traces[layer_index][t][j][4]
                reset = 1 - layer["threshold"][j] * slope
                b, q, d = [
                    _forward_sensitivity(parameters, inputs, targets, (kind, layer_index, t, j))[3]
                    for kind in ("spike", "post", "pre")
                ]
                for name, value in zip(
                    GRADIENT_FIELDS[:7], (slope, reset, b, q, slope * b, reset * q, d), strict=True
                ):
                    rows[name].append(value)
                activation = inputs[t] if layer_index == 0 else [v[2] for v in traces[0][t]]
                rows["weight_contributions"].append([d * int(a) for a in activation])
            for name, row in rows.items():
                values[name].append(row)
        values["weight_gradient"] = [
            [
                _forward_sensitivity(parameters, inputs, targets, ("weight", layer_index, j, k))[3]
                for k in range(input_width)
            ]
            for j in range(width)
        ]
        diagnostics.append(values)
    return traces, rates, loss, diagnostics


def _assert_float_array(actual, expected):
    reference = np.asarray(expected, dtype=np.float64)
    assert actual.shape == reference.shape
    assert actual.dtype == np.dtype(np.float64)
    assert actual.flags.c_contiguous
    assert actual.flags.owndata
    assert not actual.flags.writeable
    np.testing.assert_allclose(actual, reference, rtol=1e-12, atol=1e-14)


def _assert_proposal(proposal, parameters, inputs, targets):
    traces, rates, loss, diagnostics = _oracle(parameters, inputs, targets)
    assert proposal.applied is False
    assert type(proposal.learning_rate) is float
    assert type(proposal.objective.loss) is float
    np.testing.assert_allclose(proposal.objective.loss, float(loss), rtol=1e-12, atol=1e-14)
    _assert_float_array(proposal.objective.output_rate, rates)
    _assert_float_array(proposal.objective.target_rates, targets)
    for index, name in enumerate(("hidden", "output")):
        actual = getattr(proposal, name)
        for field in GRADIENT_FIELDS:
            _assert_float_array(getattr(actual, field), diagnostics[index][field])
        forward = getattr(proposal.forward, name)
        for field, column in (
            ("synaptic_current", 0),
            ("membrane_pre_reset", 1),
            ("membrane_post_reset", 3),
        ):
            _assert_float_array(
                getattr(forward, field), [[v[column] for v in row] for row in traces[index]]
            )
        np.testing.assert_array_equal(
            forward.output_spikes, [[bool(v[2]) for v in row] for row in traces[index]]
        )
        assert forward.output_spikes.dtype == np.dtype(np.bool_)
        expected_weights = [
            [w - _fraction(proposal.learning_rate) * g for w, g in zip(row, gradient, strict=True)]
            for row, gradient in zip(
                parameters[index]["weights"], diagnostics[index]["weight_gradient"], strict=True
            )
        ]
        _assert_float_array(getattr(proposal.proposed_network, name).weights, expected_weights)
    return diagnostics


@pytest.mark.parametrize("timesteps", [1, 3], ids=["one-step", "three-step"])
@pytest.mark.parametrize("asymmetric", [False, True], ids=["scalar", "asymmetric"])
def test_approved_proposals_match_independent_rational_forward_sensitivities(timesteps, asymmetric):
    if asymmetric:
        network = TwoLayerNetwork(
            _layer([[1, F(1, 2)], [F(-1, 2), F(5, 4)]]),
            _layer([[F(1, 2), F(-1, 4)], [F(5, 4), F(3, 4)]]),
        )
        inputs = np.array([[True, True], [True, False], [False, True]][:timesteps])
        targets, eta = [1, F(1, 4)], 2.5
    else:
        network = _scalar_network(1, F(1, 2)) if timesteps == 1 else _scalar_network()
        inputs = np.ones((timesteps, 1), dtype=np.bool_)
        targets, eta = [1], 1.5 if timesteps == 1 else 0.5
    proposal = propose_sgd(
        inputs, network, target_rates=np.asarray(targets, dtype=float), learning_rate=eta
    )
    diagnostics = _assert_proposal(proposal, _parameters(network), inputs, targets)
    if timesteps == 3:
        for layer in (proposal.hidden, proposal.output):
            assert np.any(layer.temporal_contribution[:-1] != 0)
            np.testing.assert_array_equal(layer.temporal_adjoint[-1], 0)
    if not asymmetric:
        expected = (
            (F(-2, 9), F(-4, 9)) if timesteps == 1 else (F(-195594185, 541956096), F(-3475, 13824))
        )
        assert tuple(layer["weight_gradient"][0][0] for layer in diagnostics) == expected


def test_rate_loss_normalizes_over_time_and_outputs_and_owns_targets():
    spikes = np.array([[True, False], [False, True], [True, True]])
    targets = np.array([1.0, 0.25])
    before = spikes.copy()
    result = rate_loss(spikes, targets)
    _assert_float_array(result.output_rate, [F(2, 3), F(2, 3)])
    _assert_float_array(result.target_rates, [1, F(1, 4)])
    assert type(result.loss) is float
    np.testing.assert_allclose(result.loss, float(F(41, 576)), rtol=1e-12, atol=1e-14)
    np.testing.assert_array_equal(spikes, before)
    np.testing.assert_array_equal(targets, [1.0, 0.25])
    targets[:] = 0
    np.testing.assert_array_equal(result.target_rates, [1.0, 0.25])


@pytest.mark.parametrize("targets", [[0, 1], [0.0, 1.0]])
def test_rate_loss_accepts_integer_and_real_target_boundaries(targets):
    result = rate_loss([[False, True]], targets)
    assert result.loss == 0.0
    _assert_float_array(result.target_rates, [0, 1])


@pytest.mark.parametrize(
    ("target", "exception"),
    [
        (1.0, ShapeError),
        ([[1.0]], ShapeError),
        ([1.0, 0.0], ShapeError),
        ([], ShapeError),
        ([True], ConfigurationError),
        (["1"], ConfigurationError),
        ([1 + 0j], ConfigurationError),
        (np.array([1], dtype=object), ConfigurationError),
        ([np.nan], ConfigurationError),
        ([np.inf], ConfigurationError),
        ([-np.inf], ConfigurationError),
        ([-0.01], ConfigurationError),
        ([1.01], ConfigurationError),
    ],
    ids=[
        "scalar",
        "matrix",
        "wrong-width",
        "empty",
        "bool",
        "string",
        "complex",
        "object",
        "nan",
        "infinity",
        "negative-infinity",
        "negative",
        "above-one",
    ],
)
@pytest.mark.parametrize("operation", ["loss", "proposal"])
def test_training_rejects_invalid_targets(target, exception, operation):
    inputs = np.ones((1, 1), dtype=np.bool_)
    network = _scalar_network()
    with pytest.raises(exception, match="target"):
        if operation == "loss":
            rate_loss(inputs, target)
        else:
            propose_sgd(inputs, network, target_rates=target, learning_rate=0.5)
    np.testing.assert_array_equal(inputs, [[True]])
    np.testing.assert_array_equal(network.hidden.weights, [[0.8]])
    np.testing.assert_array_equal(network.output.weights, [[0.8]])


@pytest.mark.parametrize(
    "rate", [True, np.bool_(False), "0.5", 1j, [0.5], 0, -1, np.nan, np.inf, -np.inf]
)
def test_propose_rejects_invalid_learning_rate(rate):
    with pytest.raises(ConfigurationError, match="learning_rate"):
        propose_sgd([[True]], _scalar_network(), target_rates=[1], learning_rate=rate)


@pytest.mark.parametrize(
    ("spikes", "exception"),
    [
        ([True], ShapeError),
        ([[1]], ConfigurationError),
        ([[0.0]], ConfigurationError),
        (np.empty((0, 1), dtype=bool), ConfigurationError),
        (np.empty((1, 0), dtype=bool), ShapeError),
        ([[True], [True, False]], ConfigurationError),
    ],
)
def test_rate_loss_rejects_invalid_spike_shape_or_dtype(spikes, exception):
    with pytest.raises(exception):
        rate_loss(spikes, [1])


@pytest.mark.parametrize(
    ("spikes", "exception"),
    [
        ([True], ShapeError),
        ([[1]], ConfigurationError),
        ([[True, False]], ShapeError),
        (np.empty((0, 1), dtype=bool), ConfigurationError),
    ],
)
def test_propose_rejects_invalid_input_spikes(spikes, exception):
    with pytest.raises(exception):
        propose_sgd(spikes, _scalar_network(), target_rates=[1], learning_rate=0.5)


@pytest.mark.parametrize("beta", [0, 1])
def test_decay_boundaries_keep_the_complete_backward_contract(beta):
    network = _scalar_network(beta=beta)
    inputs = np.ones((3, 1), dtype=bool)
    proposal = propose_sgd(inputs, network, target_rates=[1], learning_rate=0.5)
    _assert_proposal(proposal, _parameters(network), inputs, [1])
    if beta == 0:
        for layer in (proposal.hidden, proposal.output):
            np.testing.assert_array_equal(layer.temporal_adjoint, np.zeros((3, 1)))
            np.testing.assert_array_equal(layer.temporal_contribution, np.zeros((3, 1)))


def test_negative_reset_derivative_is_not_clamped_or_detached():
    network = _scalar_network(2, 2, threshold=2, beta=0.5)
    inputs = np.ones((2, 1), dtype=bool)
    proposal = propose_sgd(inputs, network, target_rates=[0], learning_rate=0.1)
    _assert_proposal(proposal, _parameters(network), inputs, [0])
    for layer in (proposal.hidden, proposal.output):
        np.testing.assert_array_equal(layer.reset_derivative, [[-1], [-1]])
        assert layer.temporal_contribution[0, 0] < 0


def test_silent_input_with_nonzero_fixed_state_can_train_only_output_weights():
    from spikelab_snn.training import apply_sgd

    network = TwoLayerNetwork(
        _layer([[0.8]], initial_membrane=3, beta=0.5),
        _layer([[0.5]], initial_membrane=0.25, beta=0.5),
    )
    inputs = np.zeros((3, 1), dtype=bool)
    proposal = propose_sgd(inputs, network, target_rates=[1], learning_rate=0.5)
    _assert_proposal(proposal, _parameters(network), inputs, [1])
    np.testing.assert_array_equal(proposal.hidden.weight_gradient, [[0]])
    assert proposal.output.weight_gradient[0, 0] != 0
    assert np.any(proposal.hidden.membrane_adjoint != 0)
    applied = apply_sgd(proposal)
    for name in ("hidden", "output"):
        for field in ("threshold", "beta", "initial_membrane"):
            np.testing.assert_array_equal(
                getattr(getattr(applied, name), field), getattr(getattr(network, name), field)
            )


def test_proposal_is_deterministic_and_application_is_pure_and_separately_owned():
    from spikelab_snn.training import apply_sgd

    network = _scalar_network(1, F(1, 2))
    inputs, targets = np.array([[True]]), np.array([1.0])
    first = propose_sgd(inputs, network, target_rates=targets, learning_rate=1.5)
    second = propose_sgd(inputs, network, target_rates=targets, learning_rate=1.5)
    for name in ("hidden", "output"):
        for field in GRADIENT_FIELDS:
            np.testing.assert_array_equal(
                getattr(getattr(first, name), field), getattr(getattr(second, name), field)
            )
    applied, repeated = apply_sgd(first), apply_sgd(first)
    assert applied is not repeated
    assert first.applied is False
    for name, original, expected in (("hidden", 1, F(4, 3)), ("output", F(1, 2), F(7, 6))):
        _assert_float_array(getattr(applied, name).weights, [[expected]])
        arrays = [
            getattr(n, name).weights
            for n in (network, first.network, first.proposed_network, applied, repeated)
        ]
        for index, array in enumerate(arrays):
            for other in arrays[index + 1 :]:
                assert not np.shares_memory(array, other)
        np.testing.assert_array_equal(getattr(network, name).weights, [[float(original)]])
        np.testing.assert_array_equal(getattr(first.network, name).weights, [[float(original)]])
        np.testing.assert_array_equal(
            getattr(applied, name).weights, getattr(repeated, name).weights
        )
        for field in ("threshold", "beta", "initial_membrane"):
            for result in (first.network, first.proposed_network, applied, repeated):
                stored = getattr(getattr(result, name), field)
                source = getattr(getattr(network, name), field)
                np.testing.assert_array_equal(stored, source)
                assert not np.shares_memory(stored, source)
        assert getattr(applied, name).reset_mode is ResetMode.SOFT
    np.testing.assert_array_equal(inputs, [[True]])
    np.testing.assert_array_equal(targets, [1])
    inputs[:] = False
    targets[:] = 0
    np.testing.assert_array_equal(first.forward.hidden.input_spikes, [[True]])
    np.testing.assert_array_equal(first.objective.target_rates, [1])
    np.testing.assert_array_equal(first.forward.output.output_spikes, [[False]])
    np.testing.assert_array_equal(
        simulate_two_layer([[True]], applied).output.output_spikes, [[True]]
    )


def test_two_explicit_updates_reinitialize_states_and_reach_declared_last_iterate():
    from spikelab_snn.training import apply_sgd

    network = _scalar_network()
    parameters = _parameters(network)
    inputs = np.ones((3, 1), dtype=bool)
    expected_losses = [F(1, 2), F(2, 9), F(0)]
    expected_spikes = [
        [[False], [False], [False]],
        [[False], [False], [True]],
        [[True], [True], [True]],
    ]
    for step in range(3):
        forward = simulate_two_layer(inputs, network)
        np.testing.assert_array_equal(forward.output.output_spikes, expected_spikes[step])
        objective = rate_loss(forward.output.output_spikes, [1])
        np.testing.assert_allclose(
            objective.loss, float(expected_losses[step]), rtol=1e-12, atol=1e-14
        )
        if step == 2:
            break
        proposal = propose_sgd(inputs, network, target_rates=[1], learning_rate=0.5)
        diagnostics = _assert_proposal(proposal, parameters, inputs, [1])
        old_network = network
        network = apply_sgd(proposal)
        for index, name in enumerate(("hidden", "output")):
            parameters[index]["weights"] = [
                [w - F(1, 2) * g for w, g in zip(row, gradient, strict=True)]
                for row, gradient in zip(
                    parameters[index]["weights"], diagnostics[index]["weight_gradient"], strict=True
                )
            ]
            _assert_float_array(getattr(network, name).weights, parameters[index]["weights"])
            np.testing.assert_array_equal(getattr(network, name).initial_membrane, [0])
            np.testing.assert_array_equal(
                getattr(old_network, name).weights, getattr(proposal.network, name).weights
            )


@pytest.mark.parametrize("invalid", [None, object(), {}, 1])
def test_application_rejects_nonproposal_objects(invalid):
    from spikelab_snn.training import apply_sgd

    with pytest.raises(ConfigurationError, match=r"proposal|SGDProposal"):
        apply_sgd(invalid)


@pytest.mark.parametrize("stage", ["forward", "backward", "proposed-weights"])
def test_nonfinite_calculations_reject_without_mutating_parameters(stage):
    maximum = np.finfo(np.float64).max
    if stage == "forward":
        network = TwoLayerNetwork(_layer([[maximum, maximum]]), _layer([[0.5]]))
        inputs, eta = [[True, True]], 0.5
    elif stage == "backward":
        # Finite cancelling projections keep the output forward trace small.
        # The hidden reset factor -99 amplifies a future adjoint past float64.
        network = TwoLayerNetwork(
            _layer([[100.0], [100.0]], threshold=100, beta=1),
            _layer(
                [[maximum, -maximum], [maximum, -maximum]],
                initial_membrane=1,
                beta=1,
            ),
        )
        inputs, eta = [[True], [True]], 0.5
    else:
        # g1=g2=1 and B2=1 give G1=2: eta*G1 overflows.
        network = TwoLayerNetwork(_layer([[1.0]]), _layer([[2.0]], threshold=2))
        inputs, eta = [[True]], maximum
    target = [0, 0] if stage == "backward" else ([0] if stage == "proposed-weights" else [1])
    before = [layer.weights.copy() for layer in (network.hidden, network.output)]
    with pytest.raises(SimulationError, match=r"finite|overflow"):
        propose_sgd(inputs, network, target_rates=target, learning_rate=eta)
    for layer, original in zip((network.hidden, network.output), before, strict=True):
        np.testing.assert_array_equal(layer.weights, original)


def test_explicit_training_and_inference_require_no_randomness(monkeypatch):
    from spikelab_snn.training import apply_sgd

    def forbidden_randomness(*args, **kwargs):
        raise AssertionError("explicit-input training must not request randomness")

    # Catch global draws/reseeding and hidden generator construction without
    # reading or changing global RNG state.
    for name in (
        "seed",
        "random",
        "random_sample",
        "rand",
        "randn",
        "randint",
        "normal",
        "uniform",
        "choice",
        "default_rng",
        "RandomState",
    ):
        monkeypatch.setattr(np.random, name, forbidden_randomness)
    network = _scalar_network()
    inputs = np.ones((3, 1), dtype=bool)
    for expected_loss in (1 / 2, 2 / 9):
        proposal = propose_sgd(inputs, network, target_rates=[1], learning_rate=0.5)
        np.testing.assert_allclose(proposal.objective.loss, expected_loss, rtol=1e-12, atol=1e-14)
        network = apply_sgd(proposal)
    forward = simulate_two_layer(inputs, network)
    np.testing.assert_array_equal(forward.output.output_spikes, [[True]] * 3)
    np.testing.assert_allclose(
        [network.hidden.weights[0, 0], network.output.weights[0, 0]],
        [1.128264184457218, 1.0834365477652739],
        rtol=1e-12,
        atol=1e-14,
    )
