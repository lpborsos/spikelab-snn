"""Encode two normalized values with a reproducible Bernoulli spike train."""

from spikelab_snn.encoding import RateEncoder


def main() -> None:
    """Print a seeded time-major rate encoding of ``[0.4, 0.6]``."""
    spikes = RateEncoder(seed=7).encode([0.4, 0.6], timesteps=10)
    print(spikes.astype(int))


if __name__ == "__main__":
    main()
