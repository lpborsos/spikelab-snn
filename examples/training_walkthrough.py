"""Run the approved scalar teaching fixtures using an installed spikelab_snn.

Usage: python examples/training_walkthrough.py [--output MODEL_DIRECTORY]
Without --output, the saved-model round trip uses a temporary directory.
References: docs/worked-examples-0.3.0.md sections 1-4 and docs/math-spec.md.
This is a bounded example, not a trainer or an independent backward oracle.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from spikelab_snn.network import DenseLIFNetwork, TwoLayerNetwork
from spikelab_snn.serialization import save_model
from spikelab_snn.simulation import simulate_two_layer
from spikelab_snn.training import apply_sgd, propose_sgd, rate_loss
from spikelab_snn.types import ResetMode

LAYERS = ("hidden", "output")
FORWARD_FIELDS = (
    "input_spikes",
    "synaptic_current",
    "membrane_pre_reset",
    "output_spikes",
    "membrane_post_reset",
)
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
PARAMETER_FIELDS = ("weights", "threshold", "beta", "initial_membrane")
FIRST_WEIGHTS = (5313619693 / 5419560960, 127967 / 138240)
# Exact rational final weights from section 4, rounded once for comparison only.
FINAL_FRACTIONS = (
    Fraction(
        10334569843775451981268567097638989375421462107628967587182878828918569275853255129259,
        9159707439217505393511306242027037168042022256449874782311287545203724401861437460480,
    ),
    Fraction(54095622924993544693623647, 49929664119761021327907840),
)
FINAL_WEIGHTS = tuple(float(value) for value in FINAL_FRACTIONS)
SECOND_GRADIENTS = (
    float(2 * (Fraction(5313619693, 5419560960) - FINAL_FRACTIONS[0])),
    float(2 * (Fraction(127967, 138240) - FINAL_FRACTIONS[1])),
)

# Transcriptions of the approved twelve-place tables, in ascending time order.
# These check teaching display agreement ONLY, not the full-precision oracle.
# The summed gradients and weights are checked separately against exact fractions.
BPTT_DISPLAY = (
    (
        (
            [0.694444444444, 0.694444444444, 0.826446280992],
            [0.305555555556, 0.305555555556, 0.173553719008],
            [-0.142078993056, -0.201099537037, -0.104166666667],
            [-0.076402406589, -0.043044077135, 0],
            [-0.098665967400, -0.139652456276, -0.086088154270],
            [-0.023345179791, -0.013152356902, 0],
            [-0.122011147191, -0.152804813178, -0.086088154270],
            [-0.122011147191, -0.152804813178, -0.086088154270],
            [-0.360904114639],
        ),
        (
            [0.25, 0.694444444444, 0.390625],
            [0.75, 0.305555555556, 0.609375],
            [-0.333333333333, -0.333333333333, -0.333333333333],
            [-0.125687210648, -0.065104166667, 0],
            [-0.083333333333, -0.231481481481, -0.130208333333],
            [-0.094265407986, -0.019892939815, 0],
            [-0.177598741319, -0.251374421296, -0.130208333333],
            [0, -0.251374421296, 0],
            [-0.251374421296],
        ),
    ),
    (
        (
            [0.962021315370, 0.462343501317, 0.676522242886],
            [0.037978684630, 0.537656498683, 0.323477757114],
            [-0.120936659992, -0.185358913957, -0.106694173758],
            [-0.052551888117, -0.036090490867, 0],
            [-0.116343644722, -0.085699489279, -0.072180981734],
            [-0.001995851586, -0.019404286955, 0],
            [-0.118339496307, -0.105103776234, -0.072180981734],
            [-0.118339496307, -0.105103776234, -0.072180981734],
            [-0.295624254276],
        ),
        (
            [0.25, 0.866440028959, 0.518667403405],
            [0.75, 0.133559971041, 0.481332596595],
            [-0.222222222222, -0.222222222222, -0.222222222222],
            [-0.100119625628, -0.057629711489, 0],
            [-0.055555555556, -0.192542228658, -0.115259422979],
            [-0.075089719221, -0.007697022598, 0],
            [-0.130645274776, -0.200239251255, -0.115259422979],
            [0, -0.200239251255, -0.115259422979],
            [-0.315498674234],
        ),
    ),
)


def close(actual, expected) -> None:
    """The approved full-precision fixture bound, never a spike tolerance."""
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14, equal_nan=False)


def network(w1: float, w2: float) -> TwoLayerNetwork:
    def layer(weight):
        return DenseLIFNetwork(
            weights=np.array([[weight]], dtype=np.float64),
            threshold=np.array([1.0]),
            beta=np.array([0.5]),
            initial_membrane=np.array([0.0]),
            reset_mode=ResetMode.SOFT,
        )

    return TwoLayerNetwork(hidden=layer(w1), output=layer(w2))


def arrays(value, fields):
    return {
        f"{name}.{field}": getattr(getattr(value, name), field)
        for name in LAYERS
        for field in fields
    }


def show_arrays(label, values) -> None:
    for name, value in values.items():
        print(f"{label}.{name} shape={value.shape}: {value.tolist()}")


def check_forward(forward, expected) -> None:
    """Expected rows are input, current, pre-reset, spike, post-reset."""
    for name, rows in zip(LAYERS, expected, strict=True):
        for field, values in zip(FORWARD_FIELDS, rows, strict=True):
            actual = getattr(getattr(forward, name), field)
            boolean = field in ("input_spikes", "output_spikes")
            reference = np.asarray(values, dtype=np.bool_ if boolean else np.float64)[:, None]
            assert actual.shape == reference.shape
            assert actual.dtype == reference.dtype
            if boolean:
                np.testing.assert_array_equal(actual, reference)
            else:
                close(actual, reference)


def three_step_forward(stage):
    """Explicit approved forward substitutions; never continuation parameters."""
    if stage == 0:
        return (
            ([1, 1, 1], [0.8, 0.8, 0.8], [0.8, 1.2, 0.9], [0, 1, 0], [0.8, 0.2, 0.9]),
            ([0, 1, 0], [0, 0.8, 0], [0, 0.8, 0.4], [0, 0, 0], [0, 0.8, 0.4]),
        )
    if stage == 1:
        a, b = FIRST_WEIGHTS
        return (
            (
                [1, 1, 1],
                [a, a, a],
                [a, 1.5 * a, 1.75 * a - 0.5],
                [0, 1, 1],
                [a, 1.5 * a - 1, 1.75 * a - 1.5],
            ),
            ([0, 1, 1], [0, b, b], [0, b, 1.5 * b], [0, 0, 1], [0, b, 1.5 * b - 1]),
        )
    a, b = FINAL_WEIGHTS
    return tuple(
        (
            [1, 1, 1],
            [w, w, w],
            [w, 1.5 * w - 0.5, 1.75 * w - 0.75],
            [1, 1, 1],
            [w - 1, 1.5 * w - 1.5, 1.75 * w - 1.75],
        )
        for w in (a, b)
    )


def inspect_proposal(label, proposal, gradients, proposed_weights) -> None:
    print(f"\n{label}: proposed only; applied={proposal.applied}")
    print("Hard forward uses >=; surrogate g is a backward substitution, not its derivative.")
    print("Reverse sweep: output before hidden, t=T-1..0; terminal D1[T]=D2[T]=0.")
    print("g=surrogate, 1-theta*g=reset_derivative, B=spike_adjoint, Q=temporal_adjoint;")
    print("g*B=local_contribution, (1-theta*g)*Q=temporal_contribution, D=membrane_adjoint;")
    print("C=weight_contributions, G=sum_t C=weight_gradient (not another average).")
    show_arrays("original", arrays(proposal.network, PARAMETER_FIELDS))
    show_arrays("forward", arrays(proposal.forward, FORWARD_FIELDS))
    show_arrays("backward", arrays(proposal, GRADIENT_FIELDS))
    show_arrays("proposed", arrays(proposal.proposed_network, ("weights",)))
    print(f"rate={proposal.objective.output_rate.tolist()}, loss={proposal.objective.loss}")
    assert proposal.applied is False
    for name, gradient, weight in zip(LAYERS, gradients, proposed_weights, strict=True):
        close(getattr(proposal, name).weight_gradient, [[gradient]])
        close(getattr(proposal.proposed_network, name).weights, [[weight]])
        steps = proposal.forward.hidden.input_spikes.shape[0]
        for field in GRADIENT_FIELDS:
            value = getattr(getattr(proposal, name), field)
            shape = (
                (1, 1)
                if field == "weight_gradient"
                else ((steps, 1, 1) if field == "weight_contributions" else (steps, 1))
            )
            assert value.shape == shape and value.dtype == np.dtype(np.float64)


def check_display(proposal, iteration) -> None:
    for name, references in zip(LAYERS, BPTT_DISPLAY[iteration], strict=True):
        for field, reference in zip(GRADIENT_FIELDS, references, strict=True):
            np.testing.assert_allclose(
                getattr(getattr(proposal, name), field).ravel(),
                reference,
                rtol=0,
                atol=5.1e-13,
                equal_nan=False,
            )


def apply_explicitly(original, proposal, spikes, target):
    """Snapshot before application and show the separately returned parameters."""
    preserved = list(arrays(original, PARAMETER_FIELDS).values())
    preserved += list(arrays(proposal.network, PARAMETER_FIELDS).values())
    preserved += list(arrays(proposal.proposed_network, PARAMETER_FIELDS).values())
    preserved += list(arrays(proposal.forward, FORWARD_FIELDS).values())
    preserved += list(arrays(proposal, GRADIENT_FIELDS).values())
    preserved += [proposal.objective.output_rate, proposal.objective.target_rates]
    for value in preserved:
        assert value.flags.owndata and value.flags.c_contiguous and not value.flags.writeable
    snapshots = [value.tobytes() for value in (*preserved, spikes, target)]
    applied = apply_sgd(proposal)
    for value, before in zip((*preserved, spikes, target), snapshots, strict=True):
        assert value.tobytes() == before
    assert proposal.applied is False
    for name in LAYERS:
        old, new = getattr(original, name), getattr(applied, name)
        candidate = getattr(proposal.proposed_network, name)
        np.testing.assert_array_equal(new.weights, candidate.weights)
        assert not np.shares_memory(new.weights, old.weights)
        assert not np.shares_memory(new.weights, candidate.weights)
        for field in PARAMETER_FIELDS[1:]:
            np.testing.assert_array_equal(getattr(new, field), getattr(old, field))
        assert new.reset_mode == old.reset_mode == ResetMode.SOFT
    show_arrays("APPLIED (new network)", arrays(applied, ("weights",)))
    print("Original parameters, fixed settings, input, target and recorded diagnostics unchanged.")
    return applied


def frozen(label, spikes, model, target, expected, rate, loss):
    # Target is used only in the separate reporting operation, not inference.
    result = simulate_two_layer(spikes, model)
    check_forward(result, expected)
    objective = rate_loss(result.output.output_spikes, target)
    close(objective.output_rate, [rate])
    close(objective.loss, loss)
    show_arrays(label, arrays(result, FORWARD_FIELDS))
    print(
        f"{label}: rate={objective.output_rate.tolist()}, separately reported loss={objective.loss}"
    )
    return result


def one_step() -> None:
    print("\n=== Standalone scalar one-step chain rule and one explicit update ===")
    spikes, target = np.ones((1, 1), dtype=np.bool_), np.array([1.0])
    original = network(1.0, 0.5)
    before = (([1], [1], [1], [1], [0]), ([1], [0.5], [0.5], [0], [0.5]))
    after = (([1], [4 / 3], [4 / 3], [1], [1 / 3]), ([1], [7 / 6], [7 / 6], [1], [1 / 6]))
    frozen("before", spikes, original, target, before, 0, 0.5)
    proposal = propose_sgd(spikes, original, target_rates=target, learning_rate=1.5)
    inspect_proposal("one-step", proposal, (-2 / 9, -4 / 9), (4 / 3, 7 / 6))
    check_forward(proposal.forward, before)
    close(proposal.objective.output_rate, [0])
    close(proposal.objective.loss, 1 / 2)
    for name, expected in zip(
        LAYERS,
        (
            (1, 0, -2 / 9, 0, -2 / 9, 0, -2 / 9, -2 / 9, -2 / 9),
            (4 / 9, 5 / 9, -1, 0, -4 / 9, 0, -4 / 9, -4 / 9, -4 / 9),
        ),
        strict=True,
    ):
        for field, value in zip(GRADIENT_FIELDS, expected, strict=True):
            close(getattr(getattr(proposal, name), field), value)
    applied = apply_explicitly(original, proposal, spikes, target)
    frozen("after one-step application", spikes, applied, target, after, 1, 0)
    frozen("original still frozen", spikes, original, target, before, 0, 0.5)


def three_step():
    spikes, target = np.ones((3, 1), dtype=np.bool_), np.array([1.0])
    original = network(0.8, 0.8)
    print("\n=== Three-step BPTT walkthrough: zero applied updates ===")
    frozen("before training", spikes, original, target, three_step_forward(0), 0, 0.5)
    proposal = propose_sgd(spikes, original, target_rates=target, learning_rate=0.5)
    inspect_proposal(
        "three-step walkthrough", proposal, (-195594185 / 541956096, -3475 / 13824), FIRST_WEIGHTS
    )
    check_forward(proposal.forward, three_step_forward(0))
    check_display(proposal, 0)
    close(proposal.objective.output_rate, [0])
    close(proposal.objective.loss, 1 / 2)
    print("Proposal inspection alone has completed ZERO updates.")
    for name in LAYERS:
        np.testing.assert_array_equal(getattr(original, name).weights, [[0.8]])

    print("\n=== Separate one-update experiment (stop after exactly one application) ===")
    once = apply_explicitly(original, proposal, spikes, target)
    frozen("after exactly one update", spikes, once, target, three_step_forward(1), 1 / 3, 2 / 9)

    print("\n=== Separate exactly-two-update run, restarted at (4/5, 4/5) ===")
    current = original
    for iteration in range(2):
        proposal = propose_sgd(spikes, current, target_rates=target, learning_rate=0.5)
        inspect_proposal(
            f"two-update run: iteration {iteration}",
            proposal,
            (-195594185 / 541956096, -3475 / 13824) if iteration == 0 else SECOND_GRADIENTS,
            FIRST_WEIGHTS if iteration == 0 else FINAL_WEIGHTS,
        )
        check_forward(proposal.forward, three_step_forward(iteration))
        check_display(proposal, iteration)
        close(proposal.objective.output_rate, [0 if iteration == 0 else 1 / 3])
        close(proposal.objective.loss, 0.5 if iteration == 0 else 2 / 9)
        current = apply_explicitly(current, proposal, spikes, target)
        print(f"Completed updates: {iteration + 1}/2")
    final = frozen(
        "final frozen inference (NOT a third update)",
        spikes,
        current,
        target,
        three_step_forward(2),
        1,
        0,
    )
    frozen("original after all learning", spikes, original, target, three_step_forward(0), 0, 0.5)
    print("Approved loss history: 1/2 -> 2/9 -> 0; output spikes: 000 -> 001 -> 111.")
    print("This bounded fixture is not a convergence guarantee; the last iterate is retained.")
    return current, final


# Isolated child imports only inference/persistence public operations. There is no
# target, learning rate, training tape or backward operation in this process.
RELOAD_CODE = """
import sys
import numpy as np
from spikelab_snn.serialization import load_model
from spikelab_snn.simulation import simulate_two_layer
model = load_model(sys.argv[1])
result = simulate_two_layer(np.ones((3, 1), dtype=np.bool_), model)
values = {}
for name in ('hidden', 'output'):
    for field in ('input_spikes', 'synaptic_current', 'membrane_pre_reset',
                  'output_spikes', 'membrane_post_reset'):
        values[name + '.' + field] = getattr(getattr(result, name), field)
    for field in ('weights', 'threshold', 'beta', 'initial_membrane'):
        values['parameter.' + name + '.' + field] = getattr(getattr(model, name), field)
np.savez(sys.argv[2], **values)
"""


def round_trip(model, forward, directory: Path, scratch: Path) -> None:
    paths = save_model(model, directory)
    print(f"\nSaved actual computed parameters: {paths.metadata}, {paths.parameters}")
    replay = scratch / "replay.npz"
    subprocess.run(
        [sys.executable, "-I", "-c", RELOAD_CODE, str(directory.resolve()), str(replay)],
        cwd=scratch,
        check=True,
    )
    expected = arrays(forward, FORWARD_FIELDS)
    expected.update(
        {f"parameter.{key}": value for key, value in arrays(model, PARAMETER_FIELDS).items()}
    )
    with np.load(replay, allow_pickle=False) as loaded:
        assert set(loaded.files) == set(expected)
        for name, value in expected.items():
            actual = loaded[name]
            assert actual.shape == value.shape and actual.dtype == value.dtype
            assert actual.tobytes() == value.tobytes(), name
            print(f"Fresh-process exact replay: {name}")
    print("All TEN forward arrays and EIGHT parameter arrays match exactly in this environment.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, help="Save model here; existing model files are not overwritten"
    )
    args = parser.parse_args()
    print("Fixed: E=H=O=1, theta1=theta2=1, beta1=beta2=1/2, soft reset, initial states=0.")
    print("Learnable: W1 and W2 only. Mutable forward state: pre/post membranes, reset each run.")
    print(
        "Full-precision checks: rtol=1e-12, atol=1e-14; display-only checks: rtol=0, atol=5.1e-13."
    )
    one_step()
    model, forward = three_step()
    with TemporaryDirectory(prefix="spikelab-training-") as temporary:
        scratch = Path(temporary)
        directory = args.output if args.output is not None else scratch / "model"
        round_trip(model, forward, directory, scratch)
    print("All approved teaching comparisons passed.")
    if args.output is None:
        print("Temporary model removed; pass --output PATH to retain it.")


if __name__ == "__main__":
    main()
