"""Vectorized discrete leaky integrate-and-fire state transition."""

from __future__ import annotations

from typing import NamedTuple, assert_never, cast

import numpy as np

from spikelab_snn.types import NDArrayFloat, ResetMode, SpikeArray


class LIFStep(NamedTuple):
    """Pre-reset membrane, emitted spikes, and post-reset membrane for one timestep."""

    membrane_pre_reset: NDArrayFloat
    output_spikes: SpikeArray
    membrane_post_reset: NDArrayFloat


def lif_step(
    synaptic_current: NDArrayFloat,
    previous_membrane: NDArrayFloat,
    beta: NDArrayFloat,
    threshold: NDArrayFloat,
    reset_mode: ResetMode,
) -> LIFStep:
    """Advance every neuron by one timestep without mutating the supplied arrays.

    Inputs are normalized, equally sized ``float64`` vectors validated by the network and
    simulation boundaries. Leak is applied before current integration. Threshold equality
    emits one boolean spike per neuron, followed by the selected reset operation.
    """
    membrane_pre_reset = beta * previous_membrane + synaptic_current
    output_spikes = membrane_pre_reset >= threshold

    if reset_mode is ResetMode.HARD:
        membrane_post_reset = np.where(output_spikes, 0.0, membrane_pre_reset)
    elif reset_mode is ResetMode.SOFT:
        membrane_post_reset = membrane_pre_reset - np.where(output_spikes, threshold, 0.0)
    else:
        assert_never(reset_mode)

    return LIFStep(
        membrane_pre_reset=cast(NDArrayFloat, membrane_pre_reset),
        output_spikes=output_spikes,
        membrane_post_reset=cast(NDArrayFloat, membrane_post_reset),
    )


__all__ = ["LIFStep", "lif_step"]
