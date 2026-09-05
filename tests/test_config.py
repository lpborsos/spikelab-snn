"""TOML configuration loading contracts."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np
import pytest

from spikelab_snn.config import (
    EncoderType,
    LinearLatencyEncoderConfig,
    RateEncoderConfig,
    ReciprocalLatencyEncoderConfig,
    load_config,
)
from spikelab_snn.encoding.latency import NonPositivePolicy, OutOfRangePolicy, ZeroPolicy
from spikelab_snn.exceptions import ConfigurationError
from spikelab_snn.types import ResetMode


def test_handwritten_toml_loads_complete_validated_configuration() -> None:
    config = load_config(Path("examples/handwritten-reciprocal-latency.toml"))

    assert config.simulation.timesteps == 6
    np.testing.assert_array_equal(config.input.values, [2.0, 3.0])
    assert config.input.values.dtype == np.float64
    assert not config.input.values.flags.writeable

    assert isinstance(config.encoder, ReciprocalLatencyEncoderConfig)
    assert config.encoder.type is EncoderType.RECIPROCAL_LATENCY
    assert config.encoder.scale == 6.0
    assert config.encoder.out_of_range is OutOfRangePolicy.ERROR
    assert config.encoder.non_positive is NonPositivePolicy.NO_SPIKE

    np.testing.assert_array_equal(config.network.weights, [[0.5, 1.5], [-1.0, 2.0]])
    np.testing.assert_array_equal(config.network.threshold, [0.1, 0.5])
    np.testing.assert_array_equal(config.network.beta, [0.5, 0.5])
    assert config.network.reset_mode is ResetMode.HARD
    assert not config.network.weights.flags.writeable

    assert config.output.directory == Path("artifacts/handwritten-reciprocal-latency")
    assert config.output.save_json
    assert config.output.save_npz
    assert config.output.save_plots

    with pytest.raises(FrozenInstanceError):
        config.simulation.timesteps = 7  # type: ignore[misc]


@pytest.mark.parametrize(
    ("encoder_toml", "expected_type"),
    [
        (
            'type = "rate"\nseed = 19\nmax_expected_value = 5.0\nclip = true',
            RateEncoderConfig,
        ),
        ('type = "linear_latency"\nzero_policy = "last"', LinearLatencyEncoderConfig),
    ],
)
def test_loader_supports_each_encoder_schema(
    tmp_path: Path,
    encoder_toml: str,
    expected_type: type[RateEncoderConfig] | type[LinearLatencyEncoderConfig],
) -> None:
    path = _write_config(tmp_path, encoder_toml=encoder_toml)

    config = load_config(path)

    assert isinstance(config.encoder, expected_type)
    if isinstance(config.encoder, RateEncoderConfig):
        assert config.encoder.seed == 19
        assert config.encoder.max_expected_value == 5.0
        assert config.encoder.clip
    else:
        assert config.encoder.zero_policy is ZeroPolicy.LAST


@pytest.mark.parametrize(
    ("range_toml", "field"),
    [
        pytest.param("min_expected_value = nan", "min_expected_value", id="nan-minimum"),
        pytest.param("max_expected_value = inf", "max_expected_value", id="infinite-maximum"),
        pytest.param("min_expected_value = true", "min_expected_value", id="boolean-bound"),
        pytest.param('max_expected_value = "5"', "max_expected_value", id="non-real-bound"),
        pytest.param("min_expected_value = 1.0", "min_expected_value", id="equal-bounds"),
        pytest.param("max_expected_value = -1.0", "max_expected_value", id="reversed-bounds"),
        pytest.param(
            "min_expected_value = -1e308\nmax_expected_value = 1e308",
            "max_expected_value - min_expected_value",
            id="overflowing-width",
        ),
    ],
)
def test_loader_rejects_invalid_linear_latency_ranges_with_context(
    tmp_path: Path, range_toml: str, field: str
) -> None:
    path = _write_config(tmp_path, encoder_toml=f'type = "linear_latency"\n{range_toml}')

    with pytest.raises(ConfigurationError) as error_info:
        load_config(path)

    message = str(error_info.value)
    assert str(path) in message
    assert "field 'encoder'" in message
    assert field in message
    assert isinstance(error_info.value.__cause__, ConfigurationError)


def test_linear_latency_config_rejects_an_invalid_range_without_toml() -> None:
    with pytest.raises(ConfigurationError, match=r"min_expected_value.*max_expected_value"):
        LinearLatencyEncoderConfig(min_expected_value=5, max_expected_value=2)


@pytest.mark.parametrize(
    ("replacement", "field"),
    [
        ('type = "dynamic.import.Path"', "encoder.type"),
        ('type = "reciprocal_latency"\nscale = -1.0', "encoder"),
        ('type = "reciprocal_latency"\nscale = 6.0\nout_of_range = "wrap"', "encoder"),
    ],
)
def test_loader_rejects_invalid_encoder_values_with_file_and_field_context(
    tmp_path: Path,
    replacement: str,
    field: str,
) -> None:
    path = _write_config(tmp_path, encoder_toml=replacement)

    with pytest.raises(ConfigurationError) as error_info:
        load_config(path)

    message = str(error_info.value)
    assert str(path) in message
    assert f"field '{field}'" in message
    assert isinstance(error_info.value.__cause__, ConfigurationError)


def test_loader_rejects_unknown_fields_instead_of_ignoring_typos(tmp_path: Path) -> None:
    path = _write_config(
        tmp_path,
        encoder_toml=(
            'type = "reciprocal_latency"\nscale = 6.0\nclass = "package.ArbitraryEncoder"'
        ),
    )

    with pytest.raises(ConfigurationError, match=r"unknown field 'encoder.class'"):
        load_config(path)


def test_loader_reports_missing_required_field(tmp_path: Path) -> None:
    path = _write_config(
        tmp_path,
        network='threshold = 0.5\nbeta = 0.0\nreset_mode = "hard"\ninitial_membrane = 0.0',
    )

    with pytest.raises(ConfigurationError, match=r"missing required field 'network.weights'"):
        load_config(path)


def test_loader_rejects_input_network_dimension_mismatch(tmp_path: Path) -> None:
    path = _write_config(tmp_path, values="[1.0, 2.0, 3.0]")

    with pytest.raises(
        ConfigurationError,
        match=r"input.values.*network.weights input dimension.*3 and 2",
    ):
        load_config(path)


def test_loader_wraps_toml_syntax_errors_with_file_context(tmp_path: Path) -> None:
    path = tmp_path / "broken.toml"
    path.write_text("[simulation\ntimesteps = 6", encoding="utf-8")

    with pytest.raises(ConfigurationError) as error_info:
        load_config(path)

    assert f"{path}: invalid TOML" in str(error_info.value)
    assert error_info.value.__cause__ is not None


def test_loader_wraps_file_errors_with_path_context(tmp_path: Path) -> None:
    path = tmp_path / "missing.toml"

    with pytest.raises(ConfigurationError) as error_info:
        load_config(path)

    assert f"{path}: unable to read" in str(error_info.value)
    assert isinstance(error_info.value.__cause__, OSError)


def _write_config(
    tmp_path: Path,
    *,
    encoder_toml: str = 'type = "reciprocal_latency"\nscale = 6.0',
    values: str = "[2.0, 3.0]",
    network: str = """weights = [[0.5, 1.5], [-1.0, 2.0]]
threshold = [0.1, 0.5]
beta = [0.5, 0.5]
reset_mode = "hard"
initial_membrane = [0.0, 0.0]""",
) -> Path:
    path = tmp_path / "simulation.toml"
    path.write_text(
        f"""[simulation]
timesteps = 6

[input]
values = {values}

[encoder]
{encoder_toml}

[network]
{network}

[output]
directory = "artifacts/test"
save_json = true
save_npz = true
save_plots = false
""",
        encoding="utf-8",
    )
    return path
