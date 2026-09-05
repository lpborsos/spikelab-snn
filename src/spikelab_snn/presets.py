"""Installed, self-contained handwritten simulation configurations."""

from __future__ import annotations

from spikelab_snn.config import SimulationConfig, parse_config
from spikelab_snn.exceptions import ConfigurationError


def handwritten_config(
    encoder_mode: str,
    *,
    population_output: str = "linear_latency",
    direct_input: str = "events",
) -> SimulationConfig:
    """Select a complete teaching example without reading repository files."""
    aliases = {
        "linear": "linear_latency",
        "linear-latency": "linear_latency",
        "reciprocal": "reciprocal_latency",
        "reciprocal-latency": "reciprocal_latency",
        "temporal": "reciprocal_latency",
        "rank-order": "rank_order",
    }
    mode = aliases.get(encoder_mode, encoder_mode)
    simulation: dict[str, object] = {"timesteps": 6}
    encoder: dict[str, object] = {"type": mode}
    payload: dict[str, object] = {"values": [2.0, 3.0]}
    network: dict[str, object] = {
        "weights": [[0.5, 1.5], [-1.0, 2.0]],
        "threshold": [0.1, 0.5],
        "beta": [0.5, 0.5],
        "reset_mode": "hard",
        "initial_membrane": [0.0, 0.0],
    }
    if mode == "rate":
        payload = {"values": [0.4, 0.6]}
        encoder["seed"] = 7
    elif mode == "linear_latency":
        encoder.update(min_expected_value=0.0, max_expected_value=5.0, zero_policy="last")
    elif mode == "reciprocal_latency":
        encoder["scale"] = 6.0
    else:
        network = {
            "threshold": 0.5,
            "beta": 0.0,
            "reset_mode": "hard",
            "initial_membrane": 0.0,
        }
        if mode == "direct":
            if direct_input == "events":
                simulation.update(timesteps=5, timestep_ms=10.0)
                payload = {
                    "channel_count": 1,
                    "events": [
                        {"time_ms": 10.0, "channel": 0, "polarity": 1},
                        {"time_ms": 30.0, "channel": 0, "polarity": -1},
                    ],
                }
            elif direct_input == "spikes":
                simulation["timesteps"] = 5
                payload = {
                    "spikes": [
                        [False, False],
                        [True, False],
                        [False, False],
                        [False, True],
                        [False, False],
                    ]
                }
            else:
                raise ConfigurationError("direct_input must be events or spikes")
            network["weights"] = [[1.0, -1.0]]
        elif mode == "delta":
            simulation["timesteps"] = 5
            payload = {"samples": [[2.0], [2.1], [2.7], [1.9], [2.0], [2.7]]}
            encoder["delta_threshold"] = 0.5
            network["weights"] = [[1.0, -1.0]]
        elif mode == "poisson":
            simulation.update(timesteps=1000, timestep_ms=1.0)
            payload = {"values": [3.0]}
            encoder.update(seed=7, max_rate_hz=10.0, max_expected_value=5.0)
            network["weights"] = [[1.0]]
        elif mode == "population":
            output_mode = aliases.get(population_output, population_output)
            output: dict[str, object] = {"type": output_mode}
            if output_mode == "rate":
                output["seed"] = 7
            elif output_mode == "poisson":
                simulation.update(timesteps=1000, timestep_ms=1.0)
                output.update(seed=7, max_rate_hz=10.0)
            elif output_mode != "linear_latency":
                raise ConfigurationError(
                    "population_output must be linear_latency, rate, or poisson"
                )
            payload = {"values": [3.0]}
            encoder.update(centers=[1.0, 2.0, 3.0, 4.0, 5.0], sigma=1.0, output=output)
            network["weights"] = [[1.0, 1.0, 1.0, 1.0, 1.0]]
        elif mode == "rank_order":
            simulation["timesteps"] = 4
            payload = {"values": [0.2, 0.9, 0.6, 0.4]}
            network["weights"] = [[1.0, 1.0, 1.0, 1.0]]
        elif mode == "burst":
            simulation.update(timesteps=100, timestep_ms=1.0)
            payload = {"values": [3.0]}
            encoder.update(burst_spikes=4, isi_min_ms=10.0, isi_max_ms=50.0, max_expected_value=5.0)
            network["weights"] = [[1.0]]
        elif mode == "phase":
            simulation.update(timesteps=250, timestep_ms=1.0)
            payload = {"values": [3.0]}
            encoder.update(period_ms=100.0, max_expected_value=5.0, zero_policy="none")
            network["weights"] = [[1.0]]
        else:
            raise ConfigurationError(f"unknown handwritten encoder {encoder_mode!r}")
    return parse_config(
        {
            "simulation": simulation,
            "input": payload,
            "encoder": encoder,
            "network": network,
            "output": {
                "directory": ".",
                "save_json": False,
                "save_npz": False,
                "save_plots": False,
            },
        }
    )


__all__ = ["handwritten_config"]
