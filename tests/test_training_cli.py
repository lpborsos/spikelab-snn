"""Real CLI boundaries for SPL03-003 and the approved three-step arithmetic."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from spikelab_snn import __version__
from spikelab_snn.network import DenseLIFNetwork, TwoLayerNetwork
from spikelab_snn.serialization import load_model, save_model
from spikelab_snn.simulation import simulate_two_layer
from spikelab_snn.training import apply_sgd, propose_sgd
from spikelab_snn.types import ResetMode

_ROOT = Path(__file__).resolve().parents[1]
_TRAINING = """[input]
spikes = [[true], [true], [true]]

[network.hidden]
weights = [[0.8]]
threshold = 1.0
beta = 0.5
reset_mode = "soft"

[network.output]
weights = [[0.8]]
threshold = 1.0
beta = 0.5
reset_mode = "soft"

[training]
mode = "apply"
target_rates = [1.0]
learning_rate = 0.5
updates = 2
"""
_INFERENCE = "[input]\nspikes = [[true], [true], [true]]\n"
_BASE = {"format", "schema_version", "package_version", "kind"}
_FIELDS = {
    "walkthrough": {"proposal", "updates_completed", "environment"},
    "update": {"iteration", "updates_completed", "proposal", "applied_network", "applied"},
    "complete": {
        "updates_completed",
        "initial_loss",
        "initial_output_rate",
        "final_network",
        "final_forward",
        "final_objective",
        "model_directory",
        "environment",
    },
    "inference": {"network", "forward", "updates_completed", "environment"},
}
_FORWARD = (
    "input_spikes",
    "synaptic_current",
    "membrane_pre_reset",
    "output_spikes",
    "membrane_post_reset",
)
_GRADIENT = (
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
_NETWORK = ("weights", "threshold", "beta", "initial_membrane", "reset_mode")


def _run(tmp_path: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(_ROOT / "src")
    return subprocess.run(
        [sys.executable, "-m", "spikelab_snn", *arguments],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )


def _config(tmp_path: Path, text: str = _TRAINING) -> Path:
    path = tmp_path / "config.toml"
    path.write_text(text, encoding="utf-8")
    return path


def _network() -> TwoLayerNetwork:
    return TwoLayerNetwork(
        *(
            DenseLIFNetwork(
                weights=[[0.8]],
                threshold=1.0,
                beta=0.5,
                reset_mode=ResetMode.SOFT,
                initial_membrane=0.0,
            )
            for _ in range(2)
        )
    )


def _reject_constant(token: str) -> None:
    pytest.fail(f"Nonfinite JSON token: {token}")


def _records(result: subprocess.CompletedProcess[str]) -> list[dict]:
    records = [
        json.loads(line, parse_constant=_reject_constant) for line in result.stdout.splitlines()
    ]
    for record in records:
        kind = record["kind"]
        assert kind in _FIELDS
        assert set(record) == _BASE | _FIELDS[kind]
        assert record["format"] == "spikelab-snn-training-report"
        assert type(record["schema_version"]) is int
        assert record["schema_version"] == 1
        assert record["package_version"] == __version__
        assert type(record["updates_completed"]) is int
        if "environment" in record:
            environment = record["environment"]
            assert set(environment) == {"python_version", "numpy_version", "platform"}
            assert all(isinstance(value, str) and value for value in environment.values())
    return records


def _array(actual: list, expected: np.ndarray) -> None:
    values = np.asarray(actual)
    assert values.shape == expected.shape
    if expected.dtype == np.bool_:
        assert values.dtype == np.bool_
        np.testing.assert_array_equal(values, expected)
    else:
        assert values.dtype.kind in "fi"
        assert np.isfinite(values).all()
        np.testing.assert_allclose(values, expected, rtol=1e-12, atol=1e-14)


def _assert_network(actual: dict, expected: TwoLayerNetwork) -> None:
    assert set(actual) == {"hidden", "output"}
    for name in ("hidden", "output"):
        layer = getattr(expected, name)
        assert set(actual[name]) == set(_NETWORK)
        assert actual[name]["reset_mode"] == "soft"
        for field in _NETWORK[:-1]:
            _array(actual[name][field], getattr(layer, field))


def _assert_forward(actual: dict, expected: object) -> None:
    assert set(actual) == {"hidden", "output"}
    for name in ("hidden", "output"):
        assert set(actual[name]) == set(_FORWARD)
        for field in _FORWARD:
            _array(actual[name][field], getattr(getattr(expected, name), field))


def _assert_objective(actual: dict, expected: object) -> None:
    assert set(actual) == {"target_rates", "output_rate", "loss"}
    _array(actual["target_rates"], expected.target_rates)
    _array(actual["output_rate"], expected.output_rate)
    assert actual["loss"] == pytest.approx(expected.loss, rel=1e-12, abs=1e-14)


def _assert_proposal(actual: dict, expected: object) -> None:
    assert set(actual) == {
        "network",
        "forward",
        "objective",
        "learning_rate",
        "hidden",
        "output",
        "proposed_network",
        "applied",
    }
    assert actual["applied"] is False
    assert actual["learning_rate"] == 0.5
    _assert_network(actual["network"], expected.network)
    _assert_network(actual["proposed_network"], expected.proposed_network)
    _assert_forward(actual["forward"], expected.forward)
    _assert_objective(actual["objective"], expected.objective)
    for name in ("hidden", "output"):
        assert set(actual[name]) == set(_GRADIENT)
        for field in _GRADIENT:
            _array(actual[name][field], getattr(getattr(expected, name), field))


def _no_artifacts(tmp_path: Path) -> None:
    for name in ("model.json", "parameters.npz", "training-evidence.json"):
        assert not list(tmp_path.rglob(name))


def _failure(result: subprocess.CompletedProcess[str], status: int) -> list[dict]:
    assert result.returncode == status, result.stderr
    assert result.stderr.strip()
    assert "traceback" not in result.stderr.lower()
    records = _records(result)
    assert all(record["kind"] != "complete" for record in records)
    return records


def test_walkthrough_reports_complete_unapplied_proposal_without_artifacts(tmp_path):
    config = _ROOT / "examples" / "training-bptt.toml"
    result = _run(tmp_path, "train", "--config", str(config), "--json")
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    records = _records(result)
    assert len(records) == 1
    record = records[0]
    assert record["kind"] == "walkthrough"
    assert record["updates_completed"] == 0
    proposal = propose_sgd([[True]] * 3, _network(), target_rates=[1.0], learning_rate=0.5)
    _assert_proposal(record["proposal"], proposal)
    actual = record["proposal"]
    assert actual["objective"]["loss"] == 0.5
    assert actual["forward"]["hidden"]["output_spikes"] == [[False], [True], [False]]
    assert actual["forward"]["output"]["output_spikes"] == [[False]] * 3
    np.testing.assert_allclose(
        actual["forward"]["hidden"]["membrane_pre_reset"],
        [[4 / 5], [6 / 5], [9 / 10]],
        rtol=1e-12,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        actual["forward"]["hidden"]["membrane_post_reset"],
        [[4 / 5], [1 / 5], [9 / 10]],
        rtol=1e-12,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        actual["forward"]["output"]["membrane_pre_reset"],
        [[0], [4 / 5], [2 / 5]],
        rtol=1e-12,
        atol=1e-14,
    )
    # Independently derived fractions in the approved worked example, not API output.
    np.testing.assert_allclose(
        [actual["hidden"]["weight_gradient"][0][0], actual["output"]["weight_gradient"][0][0]],
        [-195594185 / 541956096, -3475 / 13824],
        rtol=1e-12,
        atol=1e-14,
    )
    assert actual["network"] != actual["proposed_network"]
    assert list(tmp_path.iterdir()) == []
    _no_artifacts(tmp_path)


@pytest.mark.parametrize("save", [False, True], ids=["report-only", "save-and-infer"])
def test_apply_exactly_two_updates_and_fresh_process_frozen_inference(tmp_path, save):
    config = _ROOT / "examples" / "training-repeated.toml"
    arguments = ["train", "--config", str(config), "--json"]
    if save:
        arguments.extend(["--output", str(tmp_path / "trained")])
    result = _run(tmp_path, *arguments)
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    records = _records(result)
    assert [record["kind"] for record in records] == ["update", "update", "complete"]
    network = _network()
    for iteration, record in enumerate(records[:-1]):
        assert type(record["iteration"]) is int
        assert record["iteration"] == iteration
        assert record["updates_completed"] == iteration + 1
        assert record["applied"] is True
        proposal = propose_sgd([[True]] * 3, network, target_rates=[1.0], learning_rate=0.5)
        _assert_proposal(record["proposal"], proposal)
        network = apply_sgd(proposal)
        _assert_network(record["applied_network"], network)
        assert record["applied_network"] == record["proposal"]["proposed_network"]
        assert record["applied_network"] != record["proposal"]["network"]
    assert records[1]["proposal"]["network"] == records[0]["applied_network"]
    complete = records[-1]
    assert complete["updates_completed"] == 2
    assert complete["initial_loss"] == 0.5
    assert complete["initial_output_rate"] == [0.0]
    assert complete["final_objective"] == {"target_rates": [1.0], "output_rate": [1.0], "loss": 0.0}
    _assert_network(complete["final_network"], network)
    _assert_forward(complete["final_forward"], simulate_two_layer([[True]] * 3, network))
    np.testing.assert_allclose(
        [record["proposal"]["objective"]["loss"] for record in records[:-1]]
        + [complete["final_objective"]["loss"]],
        [1 / 2, 2 / 9, 0],
        rtol=1e-12,
        atol=1e-14,
    )
    forwards = [record["proposal"]["forward"] for record in records[:-1]]
    forwards.append(complete["final_forward"])
    assert [forward["output"]["output_spikes"] for forward in forwards] == [
        [[False], [False], [False]],
        [[False], [False], [True]],
        [[True]] * 3,
    ]
    np.testing.assert_allclose(
        [network.hidden.weights[0, 0], network.output.weights[0, 0]],
        [1.128264184457218, 1.0834365477652739],
        rtol=1e-12,
        atol=1e-14,
    )
    if not save:
        assert complete["model_directory"] is None
        _no_artifacts(tmp_path)
        return

    directory = Path(complete["model_directory"])
    assert directory.parent == tmp_path
    prefix, separator, name = directory.name.partition("-")
    assert prefix.isdecimal() and separator == "-" and name == "trained"
    assert not (tmp_path / "trained").exists()
    assert {path.name for path in directory.iterdir()} == {
        "model.json",
        "parameters.npz",
        "training-evidence.json",
    }
    loaded = load_model(directory)
    for layer in ("hidden", "output"):
        for field in _NETWORK[:-1]:
            np.testing.assert_array_equal(
                getattr(getattr(loaded, layer), field).view(np.uint64),
                getattr(getattr(network, layer), field).view(np.uint64),
            )
    evidence = json.loads((directory / "training-evidence.json").read_text())
    assert set(evidence) == {
        "format",
        "schema_version",
        "package_version",
        "environment",
        "configuration",
        "updates_completed",
        "initial_loss",
        "initial_output_rate",
        "final_loss",
        "final_output_rate",
    }
    assert evidence["format"] == "spikelab-snn-training-evidence"
    assert type(evidence["schema_version"]) is int and evidence["schema_version"] == 1
    assert evidence["package_version"] == __version__
    assert evidence["environment"] == complete["environment"]
    assert type(evidence["updates_completed"]) is int
    assert evidence["updates_completed"] == 2
    assert evidence["initial_loss"] == 0.5 and evidence["final_loss"] == 0.0
    assert evidence["initial_output_rate"] == [0.0]
    assert evidence["final_output_rate"] == [1.0]
    assert evidence["configuration"] == {
        "input": {"spikes": [[True]] * 3},
        "network": {
            layer: {
                "weights": [[0.8]],
                "threshold": [1.0],
                "beta": [0.5],
                "initial_membrane": [0.0],
                "reset_mode": "soft",
            }
            for layer in ("hidden", "output")
        },
        "training": {"mode": "apply", "target_rates": [1.0], "learning_rate": 0.5, "updates": 2},
    }
    # Provenance is not an inference dependency and must never trigger training.
    (directory / "training-evidence.json").write_text("not JSON", encoding="utf-8")
    config = _ROOT / "examples" / "trained-inference.toml"
    inference = _run(
        tmp_path, "infer", "--model", str(directory), "--config", str(config), "--json"
    )
    assert inference.returncode == 0, inference.stderr
    assert inference.stderr == ""
    inference_records = _records(inference)
    assert len(inference_records) == 1
    record = inference_records[0]
    assert record["kind"] == "inference"
    assert record["updates_completed"] == 0
    assert record["network"] == complete["final_network"]
    assert record["forward"] == complete["final_forward"]
    _assert_forward(record["forward"], simulate_two_layer([[True]] * 3, loaded))


@pytest.mark.parametrize(
    "text",
    [
        _TRAINING + "unknown = 1\n",
        _TRAINING + "\n[unexpected]\nvalue = 1\n",
        _TRAINING.replace('mode = "apply"', 'mode = "automatic"'),
        _TRAINING.replace("updates = 2", "updates = 0"),
        _TRAINING.replace("updates = 2", "updates = true"),
        _TRAINING.replace("updates = 2\n", ""),
        _TRAINING.replace('mode = "apply"', 'mode = "walkthrough"'),
        _TRAINING.replace('reset_mode = "soft"', 'reset_mode = "hard"'),
        _TRAINING.replace("spikes =", "spikes = [[true]]\nspikes =", 1),
    ],
    ids=[
        "unknown-field",
        "unknown-table",
        "mode",
        "zero-count",
        "boolean-count",
        "missing-count",
        "walkthrough-count",
        "hard-reset",
        "duplicate-key",
    ],
)
def test_invalid_training_configuration_has_no_complete_or_artifact(tmp_path, text):
    config = _config(tmp_path, text)
    result = _run(
        tmp_path, "train", "--config", str(config), "--output", str(tmp_path / "bad"), "--json"
    )
    assert _failure(result, 2) == []
    _no_artifacts(tmp_path)
    assert not any(path.is_dir() for path in tmp_path.iterdir())


def test_walkthrough_rejects_output_instead_of_applying_or_saving(tmp_path):
    config = _config(
        tmp_path,
        _TRAINING.replace('mode = "apply"', 'mode = "walkthrough"').replace("updates = 2\n", ""),
    )
    result = _run(
        tmp_path, "train", "--config", str(config), "--output", str(tmp_path / "bad"), "--json"
    )
    assert _failure(result, 2) == []
    _no_artifacts(tmp_path)


@pytest.mark.parametrize("missing", [False, True], ids=["malformed", "missing"])
def test_invalid_model_is_persistence_error(tmp_path, missing):
    config = _config(tmp_path, _INFERENCE)
    model = tmp_path / "model"
    if not missing:
        model.mkdir()
        (model / "model.json").write_text("{}", encoding="utf-8")
        (model / "parameters.npz").write_bytes(b"not an NPZ archive")
    result = _run(tmp_path, "infer", "--model", str(model), "--config", str(config), "--json")
    assert _failure(result, 4) == []


@pytest.mark.parametrize(
    "text, status",
    [
        ("[input]\nspikes = [[true, false]]\n", 3),
        (_INFERENCE + "extra = 1\n", 2),
        (_INFERENCE + "\n[training]\ntarget_rates = [1.0]\n", 2),
        (_INFERENCE + "\n[network.hidden]\nweights = [[0.8]]\n", 2),
    ],
    ids=["width-mismatch", "unknown-input-field", "targets", "network-override"],
)
def test_inference_rejects_width_or_training_configuration(tmp_path, text, status):
    model = tmp_path / "model"
    save_model(_network(), model)
    before = {path.name: path.read_bytes() for path in model.iterdir()}
    config = _config(tmp_path, text)
    result = _run(tmp_path, "infer", "--model", str(model), "--config", str(config), "--json")
    assert _failure(result, status) == []
    assert {path.name: path.read_bytes() for path in model.iterdir()} == before


def test_finite_config_with_numerical_overflow_never_allocates_output(tmp_path):
    config = _config(
        tmp_path,
        _TRAINING.replace("weights = [[0.8]]", "weights = [[1e308]]", 1).replace(
            "beta = 0.5", "beta = 1.0", 1
        ),
    )
    result = _run(
        tmp_path, "train", "--config", str(config), "--output", str(tmp_path / "bad"), "--json"
    )
    _failure(result, 3)
    _no_artifacts(tmp_path)
    assert not any(path.is_dir() for path in tmp_path.iterdir())


def test_output_allocation_io_failure_never_claims_complete(tmp_path):
    config = _config(tmp_path)
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("preserve this file", encoding="utf-8")
    result = _run(
        tmp_path, "train", "--config", str(config), "--output", str(blocker / "trained"), "--json"
    )
    records = _failure(result, 4)
    assert [record["kind"] for record in records] in ([], ["update", "update"])
    assert blocker.read_text(encoding="utf-8") == "preserve this file"
    _no_artifacts(tmp_path)


def test_non_utf8_configuration_is_a_handled_error_without_artifacts(tmp_path):
    config = tmp_path / "bad.toml"
    config.write_bytes(b"\xff")
    result = _run(
        tmp_path, "train", "--config", str(config), "--output", str(tmp_path / "bad"), "--json"
    )
    assert _failure(result, 2) == []
    _no_artifacts(tmp_path)


@pytest.mark.parametrize("applied", [False, True], ids=["proposal-only", "one-applied-update"])
def test_documented_one_step_chain_rule_and_explicit_application(tmp_path, applied):
    """The shipped scalar fixture preserves proposal/application and threshold semantics."""
    fixture = "training-one-update.toml" if applied else "training-one-step.toml"
    result = _run(tmp_path, "train", "--config", str(_ROOT / "examples" / fixture), "--json")
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    records = _records(result)
    assert [row["kind"] for row in records] == (
        ["update", "complete"] if applied else ["walkthrough"]
    )
    proposal = records[0]["proposal"]
    assert proposal["applied"] is False
    assert proposal["objective"] == {"target_rates": [1.0], "output_rate": [0.0], "loss": 0.5}
    for name, weight, gradient, slope, reset, candidate, spike in (
        ("hidden", 1, -2 / 9, 1, 0, 4 / 3, True),
        ("output", 1 / 2, -4 / 9, 4 / 9, 5 / 9, 7 / 6, False),
    ):
        assert proposal["network"][name]["weights"] == [[weight]]
        expected_forward = {
            "input_spikes": [[True]],
            "synaptic_current": [[weight]],
            "membrane_pre_reset": [[weight]],
            "output_spikes": [[spike]],
            "membrane_post_reset": [[weight - int(spike)]],
        }
        assert proposal["forward"][name] == expected_forward
        expected_backward = {
            "surrogate": [[slope]],
            "reset_derivative": [[reset]],
            "spike_adjoint": [[-2 / 9 if name == "hidden" else -1]],
            "temporal_adjoint": [[0]],
            "local_contribution": [[gradient]],
            "temporal_contribution": [[0]],
            "membrane_adjoint": [[gradient]],
            "weight_contributions": [[[gradient]]],
            "weight_gradient": [[gradient]],
        }
        for field, expected in expected_backward.items():
            np.testing.assert_allclose(proposal[name][field], expected, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(
            proposal["proposed_network"][name]["weights"], [[candidate]], rtol=1e-12, atol=1e-14
        )
        if applied:
            final = records[-1]
            assert final["updates_completed"] == 1
            assert final["final_objective"] == {
                "target_rates": [1.0],
                "output_rate": [1.0],
                "loss": 0.0,
            }
            assert final["final_network"] == records[0]["applied_network"]
            assert final["final_network"] == proposal["proposed_network"]
            for field in ("input_spikes", "output_spikes"):
                assert final["final_forward"][name][field] == [[True]]
            for field, value in (
                ("synaptic_current", candidate),
                ("membrane_pre_reset", candidate),
                ("membrane_post_reset", candidate - 1),
            ):
                np.testing.assert_allclose(
                    final["final_forward"][name][field], [[value]], rtol=1e-12, atol=1e-14
                )
        else:
            assert records[0]["updates_completed"] == 0
    assert list(tmp_path.iterdir()) == []
