"""Strict training/inference configuration and owned normalized evidence."""

from copy import deepcopy
from dataclasses import FrozenInstanceError
from types import MappingProxyType

import numpy as np
import pytest

from spikelab_snn.config import (
    InferenceConfig,
    TrainingConfig,
    load_inference_config,
    load_training_config,
    parse_inference_config,
    parse_training_config,
)
from spikelab_snn.exceptions import ConfigurationError


def document():
    return {
        "input": {"spikes": [[True], [True], [True]]},
        "network": {
            name: {"weights": [[0.8]], "threshold": 1, "beta": 0.5, "reset_mode": "soft"}
            for name in ("hidden", "output")
        },
        "training": {"mode": "apply", "target_rates": [1], "learning_rate": 0.5, "updates": 2},
    }


def test_apply_normalizes_effective_mapping_without_changing_source():
    source = document()
    before = deepcopy(source)
    config = parse_training_config(MappingProxyType(source))
    expected = deepcopy(source)
    for layer in expected["network"].values():
        layer.update(threshold=[1.0], beta=[0.5], initial_membrane=[0.0])
    assert config.as_dict() == expected
    assert source == before
    assert config.mode == "apply"
    assert config.updates == 2
    assert type(config.learning_rate) is float
    assert config.target_rates.dtype == np.float64
    assert config.input_spikes.dtype == np.bool_
    assert parse_training_config(config.as_dict()).as_dict() == expected
    with pytest.raises(FrozenInstanceError):
        config.updates = 3


def test_walkthrough_omits_count_and_owns_input_and_targets():
    source = document()
    spikes = np.array([[True], [False]])
    targets = np.array([0.0])
    source["input"]["spikes"] = spikes
    source["training"].update(mode="walkthrough", target_rates=targets)
    del source["training"]["updates"]
    config = parse_training_config(source)
    spikes[:] = False
    targets[:] = 1
    np.testing.assert_array_equal(config.input_spikes, [[True], [False]])
    np.testing.assert_array_equal(config.target_rates, [0.0])
    assert config.updates is None
    assert "updates" not in config.as_dict()["training"]
    for array in (config.input_spikes, config.target_rates):
        assert array.flags.owndata and array.flags.c_contiguous
        assert not array.flags.writeable
    evidence = config.as_dict()
    evidence["network"]["hidden"]["weights"][0][0] = 9
    assert config.network.hidden.weights[0, 0] == 0.8


def test_asymmetric_dimensions_vectors_and_inclusive_rate_decay_boundaries():
    source = document()
    source["input"]["spikes"] = [[True, False, True]]
    source["network"]["hidden"].update(
        weights=[[1, -2, 0], [3, 4, 5]],
        threshold=[1, 2],
        beta=[0, 1],
        initial_membrane=[-1, 2],
    )
    source["network"]["output"].update(
        weights=[[6, 7], [8, 9], [10, 11]],
        threshold=2,
        beta=0,
        initial_membrane=[1, -2, 3],
    )
    source["training"]["target_rates"] = [0, 0.5, 1]
    config = parse_training_config(source)
    np.testing.assert_array_equal(config.network.hidden.weights, [[1, -2, 0], [3, 4, 5]])
    np.testing.assert_array_equal(config.network.output.weights, [[6, 7], [8, 9], [10, 11]])
    np.testing.assert_array_equal(config.network.output.threshold, [2, 2, 2])
    np.testing.assert_array_equal(config.network.hidden.initial_membrane, [-1, 2])
    np.testing.assert_array_equal(config.target_rates, [0, 0.5, 1])


def test_layer_arrays_are_owned_without_mutating_caller_storage():
    source = document()
    weights = np.array([[0.8]])
    initial = np.array([-0.25])
    source["network"]["hidden"].update(weights=weights, initial_membrane=initial)
    config = parse_training_config(source)
    np.testing.assert_array_equal(weights, [[0.8]])
    np.testing.assert_array_equal(initial, [-0.25])
    assert weights.flags.writeable and initial.flags.writeable
    weights[:] = 99
    initial[:] = 99
    np.testing.assert_array_equal(config.network.hidden.weights, [[0.8]])
    np.testing.assert_array_equal(config.network.hidden.initial_membrane, [-0.25])
    assert not config.network.hidden.weights.flags.writeable
    assert not config.network.hidden.initial_membrane.flags.writeable


@pytest.mark.parametrize(
    "field,value",
    [
        ("weights", [[True]]),
        ("weights", [[1, True]]),
        ("weights", [["1"]]),
        ("weights", [[1j]]),
        ("weights", np.array([[1]], dtype=object)),
        ("weights", [[np.inf]]),
        ("weights", [[1], [1, 2]]),
        ("weights", [1]),
        ("weights", [[]]),
        ("weights", []),
        ("threshold", True),
        ("threshold", 0),
        ("threshold", -1),
        ("threshold", [[1]]),
        ("threshold", [1, 2]),
        ("threshold", "1"),
        ("beta", True),
        ("beta", -0.1),
        ("beta", 1.1),
        ("beta", np.nan),
        ("beta", [0, 1]),
        ("initial_membrane", 0),
        ("initial_membrane", [True]),
        ("initial_membrane", [0, 1]),
        ("initial_membrane", [np.inf]),
        ("reset_mode", "hard"),
        ("reset_mode", 1),
    ],
)
@pytest.mark.parametrize("layer", ["hidden", "output"])
def test_invalid_layer_fields_rejected_with_context(layer, field, value):
    source = document()
    source["network"][layer][field] = value
    with pytest.raises(ConfigurationError, match=f"network.{layer}"):
        parse_training_config(source)


@pytest.mark.parametrize(
    "field,value",
    [
        ("target_rates", 1),
        ("target_rates", [[1]]),
        ("target_rates", []),
        ("target_rates", [0, 1]),
        ("target_rates", [True]),
        ("target_rates", ["1"]),
        ("target_rates", [1j]),
        ("target_rates", [np.nan]),
        ("target_rates", [-0.01]),
        ("target_rates", [1.01]),
        ("learning_rate", True),
        ("learning_rate", "1"),
        ("learning_rate", [1]),
        ("learning_rate", 0),
        ("learning_rate", -1),
        ("learning_rate", np.inf),
        ("learning_rate", 1j),
        ("updates", True),
        ("updates", np.bool_(True)),
        ("updates", 0),
        ("updates", -1),
        ("updates", 1.0),
        ("updates", "2"),
        ("mode", "train"),
        ("mode", False),
        ("mode", ["apply"]),
    ],
)
def test_invalid_training_settings(field, value):
    source = document()
    source["training"][field] = value
    with pytest.raises(ConfigurationError, match="training"):
        parse_training_config(source)


@pytest.mark.parametrize(
    "spikes",
    [
        [[1]],
        [[0.0]],
        [True],
        True,
        [[True], [True, False]],
        np.empty((0, 1), dtype=bool),
        np.empty((1, 0), dtype=bool),
    ],
)
def test_invalid_input_is_configuration_error_in_both_parsers(spikes):
    source = document()
    source["input"]["spikes"] = spikes
    for parser, data in (
        (parse_training_config, source),
        (parse_inference_config, {"input": source["input"]}),
    ):
        with pytest.raises(ConfigurationError, match="input"):
            parser(data)


@pytest.mark.parametrize(
    "path",
    [
        (),
        ("input",),
        ("network",),
        ("network", "hidden"),
        ("network", "output"),
        ("training",),
    ],
)
def test_unknown_fields_and_missing_required_fields(path):
    source = document()
    table = source
    for key in path:
        table = table[key]
    table["unexpected"] = 1
    with pytest.raises(ConfigurationError):
        parse_training_config(source)
    del table["unexpected"]
    for key in tuple(table):
        missing = deepcopy(source)
        nested = missing
        for part in path:
            nested = nested[part]
        del nested[key]
        with pytest.raises(ConfigurationError):
            parse_training_config(missing)


@pytest.mark.parametrize(
    "location,value", [("input", []), ("network", None), ("training", "apply")]
)
def test_non_table_sections(location, value):
    source = document()
    source[location] = value
    with pytest.raises(ConfigurationError):
        parse_training_config(source)


def test_width_mismatches_and_walkthrough_count_are_rejected():
    source = document()
    source["input"]["spikes"] = [[True, False]]
    with pytest.raises(ConfigurationError, match="input"):
        parse_training_config(source)
    source = document()
    source["network"]["output"]["weights"] = [[1, 2]]
    with pytest.raises(ConfigurationError, match="network"):
        parse_training_config(source)
    for count in (None, 0, 2):
        source = document()
        source["training"].update(mode="walkthrough", updates=count)
        with pytest.raises(ConfigurationError):
            parse_training_config(source)


def test_inference_accepts_arbitrary_width_and_owns_its_boolean_input():
    spikes = np.array([[True, False, True]])
    config = parse_inference_config({"input": MappingProxyType({"spikes": spikes})})
    spikes[:] = False
    np.testing.assert_array_equal(config.input_spikes, [[True, False, True]])
    assert not config.input_spikes.flags.writeable
    assert config.input_spikes.flags.owndata
    with pytest.raises(FrozenInstanceError):
        config.input_spikes = spikes
    with pytest.raises(ConfigurationError):
        parse_inference_config(document())
    with pytest.raises(ConfigurationError):
        parse_inference_config({"input": {"spikes": [[True]], "initial_membrane": [0]}})


def test_direct_config_construction_validates_and_owns_arrays():
    config = parse_training_config(document())
    spikes = np.array([[True]])
    target = np.array([0.5])
    direct = TrainingConfig(config.network, spikes, target, 1, "walkthrough", None)
    spikes[:] = False
    target[:] = 0
    np.testing.assert_array_equal(direct.input_spikes, [[True]])
    np.testing.assert_array_equal(direct.target_rates, [0.5])
    with pytest.raises(ConfigurationError):
        InferenceConfig(np.array([[1]]))
    with pytest.raises(ConfigurationError):
        TrainingConfig(config.network, [[True]], [1], 1, "apply", None)


TRAINING_TOML = """
[input]
spikes = [[true], [true], [true]]
[network.hidden]
weights = [[0.8]]
threshold = 1
beta = 0.5
reset_mode = "soft"
[network.output]
weights = [[0.8]]
threshold = 1
beta = 0.5
reset_mode = "soft"
[training]
mode = "apply"
target_rates = [1]
learning_rate = 0.5
updates = 2
"""


def test_loaders_read_real_toml(tmp_path):
    training = tmp_path / "training.toml"
    training.write_text(TRAINING_TOML)
    assert load_training_config(training).as_dict() == parse_training_config(document()).as_dict()
    inference = tmp_path / "inference.toml"
    inference.write_text("[input]\nspikes = [[true, false]]\n")
    np.testing.assert_array_equal(load_inference_config(inference).input_spikes, [[True, False]])


@pytest.mark.parametrize("loader", [load_training_config, load_inference_config])
@pytest.mark.parametrize(
    "text", ["[input", "[input]\nspikes = [[true]]\nspikes = [[false]]", "[input]\nspikes = [[1]]"]
)
def test_loader_reports_malformed_toml_and_validation_with_path(tmp_path, loader, text):
    path = tmp_path / "invalid.toml"
    path.write_text(text)
    with pytest.raises(ConfigurationError, match=r"invalid\.toml") as error:
        loader(path)
    assert error.value.__cause__ is not None


@pytest.mark.parametrize("loader", [load_training_config, load_inference_config])
def test_loader_missing_file_is_configuration_error(tmp_path, loader):
    with pytest.raises(ConfigurationError, match=r"missing\.toml"):
        loader(tmp_path / "missing.toml")
