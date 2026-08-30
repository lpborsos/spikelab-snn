"""Headless raster and membrane visualization contracts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from matplotlib.figure import Figure

from spikelab_snn.types import SimulationResult
from spikelab_snn.visualization import plot_membrane_traces, plot_spike_raster

_TRACE_NAMES = (
    "input_spikes",
    "synaptic_current",
    "membrane_pre_reset",
    "output_spikes",
    "membrane_post_reset",
)


@pytest.mark.parametrize(
    ("trace", "expected_spikes", "vertical_label"),
    [
        ("input", {(0, 0), (1, 1), (3, 0)}, "Input channel"),
        ("output", {(0, 1), (1, 0), (2, 2), (3, 1)}, "Output neuron"),
    ],
)
def test_spike_raster_renders_time_major_spikes_without_mutation(
    tmp_path: Path,
    trace: str,
    expected_spikes: set[tuple[int, int]],
    vertical_label: str,
) -> None:
    result = _result()
    originals = {name: getattr(result, name).copy() for name in _TRACE_NAMES}
    path = tmp_path / f"raster_{trace}.png"

    figure = plot_spike_raster(result, trace=trace, output_path=path)  # type: ignore[arg-type]
    figure.canvas.draw()

    assert isinstance(figure, Figure)
    axes = figure.axes[0]
    assert axes.get_xlabel() == "Timestep"
    assert axes.get_ylabel() == vertical_label
    offsets = axes.collections[0].get_offsets()
    assert {(int(x), int(y)) for x, y in offsets} == expected_spikes
    assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    for name, original in originals.items():
        np.testing.assert_array_equal(getattr(result, name), original)


def test_empty_spike_raster_renders_headlessly() -> None:
    result = SimulationResult(
        input_spikes=np.zeros((0, 2), dtype=np.bool_),
        synaptic_current=np.zeros((0, 1), dtype=np.float64),
        membrane_pre_reset=np.zeros((0, 1), dtype=np.float64),
        output_spikes=np.zeros((0, 1), dtype=np.bool_),
        membrane_post_reset=np.zeros((0, 1), dtype=np.float64),
        metadata={},
    )

    figure = plot_spike_raster(result)
    figure.canvas.draw()

    assert figure.axes[0].collections[0].get_offsets().shape == (0, 2)


def test_membrane_plot_labels_multiple_neurons_and_saves_png(tmp_path: Path) -> None:
    result = _result()
    originals = {name: getattr(result, name).copy() for name in _TRACE_NAMES}
    thresholds = np.array([1.0, 1.5, 2.0], dtype=np.float64)
    original_thresholds = thresholds.copy()
    path = tmp_path / "plots" / "membrane.png"

    figure = plot_membrane_traces(result, thresholds, output_path=path)
    figure.canvas.draw()

    axes = figure.axes[0]
    labels = {line.get_label() for line in axes.lines}
    assert labels == {
        *(f"Neuron {neuron} pre-reset" for neuron in range(3)),
        *(f"Neuron {neuron} post-reset" for neuron in range(3)),
        *(f"Neuron {neuron} threshold" for neuron in range(3)),
    }
    assert axes.get_xlabel() == "Timestep"
    assert axes.get_ylabel() == "Membrane potential (model units)"
    for neuron, threshold in enumerate(thresholds):
        line = next(line for line in axes.lines if line.get_label() == f"Neuron {neuron} threshold")
        np.testing.assert_array_equal(line.get_ydata(), [threshold, threshold])
    assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    np.testing.assert_array_equal(thresholds, original_thresholds)
    for name, original in originals.items():
        np.testing.assert_array_equal(getattr(result, name), original)


def test_membrane_plot_supports_scalar_threshold_and_trace_selection() -> None:
    figure = plot_membrane_traces(_result(), 1.0, trace="pre_reset")
    figure.canvas.draw()

    labels = {line.get_label() for line in figure.axes[0].lines}
    assert labels == {
        *(f"Neuron {neuron} pre-reset" for neuron in range(3)),
        *(f"Neuron {neuron} threshold" for neuron in range(3)),
    }


def test_visualization_rejects_invalid_trace_and_threshold_shape() -> None:
    result = _result()

    with pytest.raises(ValueError, match="trace must be 'input' or 'output'"):
        plot_spike_raster(result, trace="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"expected a scalar or \(3,\)"):
        plot_membrane_traces(result, [1.0, 2.0])


def _result() -> SimulationResult:
    return SimulationResult(
        input_spikes=np.array(
            [
                [True, False],
                [False, True],
                [False, False],
                [True, False],
            ],
            dtype=np.bool_,
        ),
        synaptic_current=np.array(
            [
                [0.2, 0.4, 0.6],
                [0.5, 0.7, 0.9],
                [0.8, 1.0, 1.2],
                [1.1, 1.3, 1.5],
            ],
            dtype=np.float64,
        ),
        membrane_pre_reset=np.array(
            [
                [0.2, 0.4, 0.6],
                [1.1, 0.9, 1.2],
                [0.4, 1.6, 1.8],
                [1.2, 0.7, 2.1],
            ],
            dtype=np.float64,
        ),
        output_spikes=np.array(
            [
                [False, True, False],
                [True, False, False],
                [False, False, True],
                [False, True, False],
            ],
            dtype=np.bool_,
        ),
        membrane_post_reset=np.array(
            [
                [0.2, 0.0, 0.6],
                [0.0, 0.9, 1.2],
                [0.4, 0.0, 0.0],
                [1.2, 0.0, 2.1],
            ],
            dtype=np.float64,
        ),
        metadata={},
    )
