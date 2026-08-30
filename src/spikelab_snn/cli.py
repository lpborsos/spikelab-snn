"""Command-line entry point for SpikeLab SNN."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from spikelab_snn import __version__


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level command-line parser."""
    parser = argparse.ArgumentParser(
        prog="spikelab-snn",
        description="Inspect and run SpikeLab SNN simulations.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line interface."""
    build_parser().parse_args(argv)
    return 0
