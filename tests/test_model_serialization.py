"""SPL03-020 model precision, strict artifact validation, and process isolation."""

from __future__ import annotations

import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from spikelab_snn.exceptions import SerializationError
from spikelab_snn.network import DenseLIFNetwork, TwoLayerNetwork
from spikelab_snn.serialization import load_model, save_model
from spikelab_snn.simulation import simulate_two_layer
from spikelab_snn.training import apply_sgd, propose_sgd
from spikelab_snn.types import ResetMode


def _network() -> TwoLayerNetwork:
    return TwoLayerNetwork(
        DenseLIFNetwork(
            np.array([[0.8, -0.0], [0.3, -0.2]]),
            np.array([1.0, 0.7]),
            np.array([0.5, 1.0]),
            ResetMode.SOFT,
            np.array([-0.0, 0.1]),
        ),
        DenseLIFNetwork(
            np.array([[0.8, -0.4]]),
            np.array([1.0]),
            np.array([0.5]),
            ResetMode.SOFT,
            np.array([0.2]),
        ),
    )


def test_trained_model_bits_and_fresh_process_traces(tmp_path: Path) -> None:
    spikes = np.array([[True, False], [True, True], [False, True]])
    network = apply_sgd(propose_sgd(spikes, _network(), target_rates=[1.0], learning_rate=0.5))
    expected = simulate_two_layer(spikes, network)
    paths = save_model(network, tmp_path)
    # Provenance is deliberately unusable: inference must not depend on it.
    (tmp_path / "training-evidence.json").write_text("not JSON", encoding="utf-8")
    loaded = load_model(tmp_path)
    for name in ("hidden", "output"):
        for field in ("weights", "threshold", "beta", "initial_membrane"):
            original = getattr(getattr(network, name), field)
            actual = getattr(getattr(loaded, name), field)
            assert actual.tobytes() == original.tobytes()
            assert not actual.flags.writeable
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import json, sys
from spikelab_snn.serialization import load_model
from spikelab_snn.simulation import simulate_two_layer
r = simulate_two_layer([[True, False], [True, True], [False, True]], load_model(sys.argv[1]))
print(json.dumps({n: {f: getattr(getattr(r, n), f).tolist() for f in
('input_spikes', 'synaptic_current', 'membrane_pre_reset', 'output_spikes', 'membrane_post_reset')}
for n in ('hidden', 'output')}))
""",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    for layer, traces in json.loads(result.stdout).items():
        for field, values in traces.items():
            np.testing.assert_array_equal(values, getattr(getattr(expected, layer), field))
    assert paths.metadata == tmp_path / "model.json"
    assert paths.parameters == tmp_path / "parameters.npz"


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema_version", True),
        ("schema_version", 2),
        ("package_version", ""),
        ("dimensions", {"input": 2, "hidden": True, "output": 1}),
        ("dimensions", {"input": 3, "hidden": 2, "output": 1}),
        ("dimensions", {"input": 2, "hidden": 0, "output": 1}),
        ("reset_mode", "hard"),
        ("dtype", "float32"),
        ("layer_order", "output_then_hidden"),
        ("initial_state", "carry"),
        ("format", "simulation"),
        ("extra", 0),
    ],
)
def test_invalid_metadata_is_not_an_inference_model(
    tmp_path: Path, field: str, value: object
) -> None:
    paths = save_model(_network(), tmp_path)
    metadata = json.loads(paths.metadata.read_text(encoding="utf-8"))
    metadata[field] = value
    paths.metadata.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(SerializationError):
        load_model(tmp_path)


@pytest.mark.parametrize("text", ["[]", "{", '{"x":1,"x":2}', '{"x":NaN}', '{"x":Infinity}'])
def test_invalid_json_is_rejected(tmp_path: Path, text: str) -> None:
    paths = save_model(_network(), tmp_path)
    paths.metadata.write_text(text, encoding="utf-8")
    with pytest.raises(SerializationError):
        load_model(tmp_path)


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "extra",
        "duplicate",
        "float32",
        "integer",
        "object",
        "complex",
        "transpose",
        "nan",
        "threshold",
        "beta",
        "rank",
    ],
)
def test_malformed_arrays_are_rejected(tmp_path: Path, fault: str) -> None:
    paths = save_model(_network(), tmp_path)
    with np.load(paths.parameters, allow_pickle=False) as archive:
        arrays = dict(archive)
    if fault == "missing":
        del arrays["hidden_beta"]
    elif fault == "extra":
        arrays["extra"] = np.zeros(1)
    elif fault in {"float32", "integer", "object", "complex"}:
        dtype = {"float32": "f4", "integer": "i8", "object": "O", "complex": "c16"}[fault]
        arrays["hidden_weights"] = arrays["hidden_weights"].astype(dtype)
    elif fault == "transpose":
        arrays["output_weights"] = arrays["output_weights"].T
    elif fault == "nan":
        arrays["hidden_weights"][0, 0] = np.nan
    elif fault == "threshold":
        arrays["hidden_threshold"][0] = 0
    elif fault == "beta":
        arrays["output_beta"][0] = 1.1
    elif fault == "rank":
        arrays["output_beta"] = np.array(0.5)
    np.savez(paths.parameters, **arrays)
    if fault == "duplicate":
        with (
            zipfile.ZipFile(paths.parameters, "a") as archive,
            pytest.warns(UserWarning, match="Duplicate"),
        ):
            archive.writestr("hidden_beta.npy", archive.read("hidden_beta.npy"))
    with pytest.raises(SerializationError):
        load_model(tmp_path)


def test_overwrite_is_explicit_and_incomplete_models_fail(tmp_path: Path) -> None:
    paths = save_model(_network(), tmp_path)
    before = paths.parameters.read_bytes()
    paths.metadata.unlink()
    with pytest.raises(SerializationError):
        load_model(tmp_path)
    with pytest.raises(SerializationError, match="overwrite"):
        save_model(_network(), tmp_path)
    assert not paths.metadata.exists()
    assert paths.parameters.read_bytes() == before
    save_model(_network(), tmp_path, force=True)
    np.testing.assert_array_equal(load_model(tmp_path).hidden.weights, _network().hidden.weights)


@pytest.mark.parametrize("payload", [b"broken zip", b"PK\x03\x04bad"])
def test_corrupt_npz_has_serialization_error(tmp_path: Path, payload: bytes) -> None:
    paths = save_model(_network(), tmp_path)
    paths.parameters.write_bytes(payload)
    with pytest.raises(SerializationError):
        load_model(tmp_path)


def test_non_native_float64_preserves_values_and_signed_zero(tmp_path: Path) -> None:
    paths = save_model(_network(), tmp_path)
    with np.load(paths.parameters, allow_pickle=False) as archive:
        arrays = {key: archive[key].astype(">f8") for key in archive.files}
    np.savez(paths.parameters, **arrays)
    loaded = load_model(tmp_path)
    assert loaded.hidden.weights.tobytes() == _network().hidden.weights.tobytes()


def test_npz_member_must_be_an_array_not_raw_bytes(tmp_path: Path) -> None:
    paths = save_model(_network(), tmp_path)
    with zipfile.ZipFile(paths.parameters) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    members["hidden_beta.npy"] = b"not an array"
    with zipfile.ZipFile(paths.parameters, "w") as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    with pytest.raises(SerializationError, match="hidden_beta must be a NumPy array"):
        load_model(tmp_path)
