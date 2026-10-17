"""Behavioral contracts for core types, validation, and exceptions."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from spikelab_snn.exceptions import (
    ConfigurationError,
    EncodingError,
    SerializationError,
    ShapeError,
    SimulationError,
    SpikeLabSNNError,
)
from spikelab_snn.network import DenseLIFNetwork
from spikelab_snn.types import ResetMode
from spikelab_snn.validation import (
    as_float_array,
    as_spike_array,
    normalize_float_vector,
    validate_finite,
    validate_shape,
    validate_timesteps,
)


def test_project_exceptions_share_public_base() -> None:
    for exception_type in (
        ConfigurationError,
        ShapeError,
        EncodingError,
        SimulationError,
        SerializationError,
    ):
        assert issubclass(exception_type, SpikeLabSNNError)


@pytest.mark.parametrize("timesteps", [1, np.int64(3)])
def test_validate_timesteps_accepts_positive_integral_values(timesteps: int) -> None:
    assert validate_timesteps(timesteps) == int(timesteps)


@pytest.mark.parametrize("timesteps", [0, -1, True, 1.5, "2"])
def test_validate_timesteps_rejects_non_positive_or_non_integral_values(
    timesteps: object,
) -> None:
    with pytest.raises(ConfigurationError, match="timesteps"):
        validate_timesteps(timesteps)  # type: ignore[arg-type]


def test_float_array_is_finite_float64_contiguous_owned_copy() -> None:
    source = np.array([[1, 2], [3, 4]], dtype=np.int16).T

    result = as_float_array(source, name="weights", ndim=2)
    source[0, 0] = 99

    assert result.dtype == np.float64
    assert result.flags.c_contiguous
    assert result[0, 0] == 1.0


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_float_array_rejects_non_finite_values(invalid: float) -> None:
    with pytest.raises(ConfigurationError, match=r"values.*finite.*\(1,\)"):
        as_float_array([0.0, invalid], name="values", ndim=1)


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_float_array_rejects_non_finite_scalar(invalid: float) -> None:
    with pytest.raises(ConfigurationError, match="finite"):
        as_float_array(invalid, name="value", ndim=0)


def test_float_array_wraps_conversion_error_with_cause() -> None:
    with pytest.raises(ConfigurationError, match=r"weights.*numeric") as error_info:
        as_float_array(["not-a-number"], name="weights")

    assert isinstance(error_info.value.__cause__, ValueError)


def test_validate_shape_reports_actual_and_expected_dimensions() -> None:
    with pytest.raises(
        ShapeError,
        match=r"input_spikes has shape \(2, 3\) \(2 dimensions\); expected \(2, 4\)",
    ):
        validate_shape(np.zeros((2, 3), dtype=np.bool_), (2, 4), name="input_spikes")


def test_validate_shape_accepts_wildcard_dimensions() -> None:
    validate_shape(np.zeros((2, 3), dtype=np.float64), (None, 3), name="values")


def test_validate_finite_accepts_empty_array() -> None:
    validate_finite(np.array([], dtype=np.float64), name="values")


def test_spike_array_requires_boolean_dtype_and_returns_owned_copy() -> None:
    source = np.array([[True, False]], dtype=np.bool_)

    result = as_spike_array(source, name="input_spikes")
    source[0, 0] = False

    assert result.dtype == np.bool_
    assert result.tolist() == [[True, False]]


@pytest.mark.parametrize("values", [[[0, 1]], [[0.0, 1.0]]])
def test_spike_array_rejects_numeric_dtype(values: list[list[object]]) -> None:
    with pytest.raises(ConfigurationError, match="input_spikes must have dtype bool"):
        as_spike_array(values, name="input_spikes")


def test_spike_array_rejects_wrong_rank() -> None:
    with pytest.raises(ShapeError, match=r"spikes has shape \(2,\).+expected \(\*, \*\)"):
        as_spike_array([True, False])


def test_normalize_vector_broadcasts_scalar_and_checks_length() -> None:
    vector = normalize_float_vector(0.5, length=3, name="beta")

    np.testing.assert_array_equal(vector, np.array([0.5, 0.5, 0.5]))
    with pytest.raises(ShapeError, match=r"threshold.*\(2,\).+expected \(3\,"):
        normalize_float_vector([1.0, 2.0], length=3, name="threshold")


@pytest.mark.parametrize(
    ("values", "kwargs", "message"),
    [
        ([0.0, 1.0], {"minimum": 0.0, "strict_minimum": True}, "greater than 0.0"),
        ([-0.1, 0.5], {"minimum": 0.0}, "greater than or equal to 0.0"),
        ([0.5, 1.1], {"maximum": 1.0}, "less than or equal to 1.0"),
    ],
)
def test_normalize_vector_enforces_ranges(
    values: list[float], kwargs: dict[str, float | bool], message: str
) -> None:
    with pytest.raises(ConfigurationError, match=message):
        normalize_float_vector(values, length=2, name="parameter", **kwargs)  # type: ignore[arg-type]


def test_normalize_vector_rejects_matrix_and_empty_target() -> None:
    with pytest.raises(ShapeError, match="expected a scalar or"):
        normalize_float_vector([[1.0]], length=1, name="threshold")
    with pytest.raises(ConfigurationError, match="target length"):
        normalize_float_vector(1.0, length=0, name="threshold")


def test_network_normalizes_parameters_and_owns_read_only_arrays() -> None:
    weights = np.array([[1.0, 2.0], [3.0, 4.0]])
    threshold = np.array([0.5, 1.5])
    network = DenseLIFNetwork(
        weights=weights,
        threshold=threshold,
        beta=0.5,  # type: ignore[arg-type]
        reset_mode="soft",  # type: ignore[arg-type]
        initial_membrane=0.0,  # type: ignore[arg-type]
    )
    weights[0, 0] = 99.0
    threshold[0] = 99.0

    assert network.reset_mode is ResetMode.SOFT
    assert network.weights[0, 0] == 1.0
    np.testing.assert_array_equal(network.threshold, [0.5, 1.5])
    np.testing.assert_array_equal(network.beta, [0.5, 0.5])
    np.testing.assert_array_equal(network.initial_membrane, [0.0, 0.0])
    for array in (
        network.weights,
        network.threshold,
        network.beta,
        network.initial_membrane,
    ):
        assert not array.flags.writeable
        with pytest.raises(ValueError, match="read-only"):
            array.flat[0] = 10.0

    with pytest.raises(FrozenInstanceError):
        network.reset_mode = ResetMode.HARD  # type: ignore[misc]


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("weights", np.empty((0, 2)), "non-zero output and input dimensions"),
        ("weights", np.empty((2, 0)), "non-zero output and input dimensions"),
        ("weights", np.ones(2), "weights has shape"),
        ("threshold", [1.0], "threshold has shape"),
        ("threshold", [1.0, 0.0], "threshold must be greater than"),
        ("beta", [0.5, 1.1], "beta must be less than or equal"),
        ("initial_membrane", [0.0, np.nan], "initial_membrane must contain only finite"),
        ("reset_mode", "invalid", "reset_mode must be one of hard, soft"),
    ],
)
def test_network_rejects_invalid_configuration(field: str, value: object, message: str) -> None:
    arguments: dict[str, object] = {
        "weights": np.ones((2, 3)),
        "threshold": [1.0, 1.0],
        "beta": [0.5, 0.5],
        "reset_mode": ResetMode.HARD,
        "initial_membrane": [0.0, 0.0],
    }
    arguments[field] = value

    with pytest.raises((ConfigurationError, ShapeError), match=message) as error_info:
        DenseLIFNetwork(**arguments)  # type: ignore[arg-type]

    if field == "reset_mode":
        assert isinstance(error_info.value.__cause__, ValueError)
