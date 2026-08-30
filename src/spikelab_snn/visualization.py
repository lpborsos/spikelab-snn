"""Optional Matplotlib visualizations for completed simulation results."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from spikelab_snn.types import ArrayLike, NDArrayFloat, SimulationResult

RasterTrace = Literal["input", "output"]
MembraneTrace = Literal["pre_reset", "post_reset", "both"]


def plot_spike_raster(
    result: SimulationResult,
    *,
    trace: RasterTrace = "output",
    output_path: str | os.PathLike[str] | None = None,
) -> Figure:
    """Plot an input-channel or output-neuron spike raster."""
    if trace == "input":
        spikes = result.input_spikes
        vertical_label = "Input channel"
        title = "Input spike raster"
    elif trace == "output":
        spikes = result.output_spikes
        vertical_label = "Output neuron"
        title = "Output spike raster"
    else:
        raise ValueError(f"trace must be 'input' or 'output'; got {trace!r}")

    figure, axes = _figure_and_axes()
    timesteps, channels = np.nonzero(spikes)
    axes.scatter(
        timesteps,
        channels,
        color="black",
        linewidths=1.5,
        marker="|",
        s=100,
    )
    axes.set(
        title=title,
        xlabel="Timestep",
        ylabel=vertical_label,
        xlim=(-0.5, max(spikes.shape[0] - 0.5, 0.5)),
        ylim=(max(spikes.shape[1] - 0.5, 0.5), -0.5),
    )
    axes.set_yticks(np.arange(spikes.shape[1]))
    axes.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes.yaxis.set_major_locator(MaxNLocator(integer=True))
    axes.grid(axis="x", color="0.9", linewidth=0.8)

    _save(figure, output_path)
    return figure


def plot_membrane_traces(
    result: SimulationResult,
    threshold: ArrayLike,
    *,
    trace: MembraneTrace = "both",
    output_path: str | os.PathLike[str] | None = None,
) -> Figure:
    """Plot selected membrane traces and one threshold line per output neuron."""
    if trace not in ("pre_reset", "post_reset", "both"):
        raise ValueError(f"trace must be 'pre_reset', 'post_reset', or 'both'; got {trace!r}")

    neuron_count = result.membrane_pre_reset.shape[1]
    thresholds = _threshold_vector(threshold, neuron_count)
    figure, axes = _figure_and_axes()
    timesteps = np.arange(result.membrane_pre_reset.shape[0])

    for neuron in range(neuron_count):
        if trace in ("pre_reset", "both"):
            (line,) = axes.plot(
                timesteps,
                result.membrane_pre_reset[:, neuron],
                label=f"Neuron {neuron} pre-reset",
            )
        else:
            (line,) = axes.plot(
                timesteps,
                result.membrane_post_reset[:, neuron],
                linestyle="--",
                label=f"Neuron {neuron} post-reset",
            )
        color = line.get_color()
        if trace == "both":
            axes.plot(
                timesteps,
                result.membrane_post_reset[:, neuron],
                color=color,
                linestyle="--",
                label=f"Neuron {neuron} post-reset",
            )
        axes.axhline(
            thresholds[neuron],
            color=color,
            linestyle=":",
            linewidth=1.2,
            label=f"Neuron {neuron} threshold",
        )

    axes.set(
        title="Membrane traces",
        xlabel="Timestep",
        ylabel="Membrane potential (model units)",
        xlim=(-0.5, max(timesteps.size - 0.5, 0.5)),
    )
    axes.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes.grid(color="0.9", linewidth=0.8)
    if neuron_count:
        axes.legend()

    _save(figure, output_path)
    return figure


def _threshold_vector(threshold: ArrayLike, neuron_count: int) -> NDArrayFloat:
    values = np.asarray(threshold, dtype=np.float64)
    if values.ndim == 0:
        values = np.full(neuron_count, values.item(), dtype=np.float64)
    elif values.shape != (neuron_count,):
        raise ValueError(
            f"threshold has shape {values.shape}; expected a scalar or ({neuron_count},)"
        )
    if not np.all(np.isfinite(values)):
        raise ValueError("threshold must contain only finite values")
    return values


def _figure_and_axes() -> tuple[Figure, Axes]:
    figure = Figure(figsize=(8.0, 4.5), layout="constrained")
    FigureCanvasAgg(figure)
    return figure, figure.subplots()


def _save(figure: Figure, output_path: str | os.PathLike[str] | None) -> None:
    if output_path is None:
        return
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, format="png")


__all__ = [
    "MembraneTrace",
    "RasterTrace",
    "plot_membrane_traces",
    "plot_spike_raster",
]
