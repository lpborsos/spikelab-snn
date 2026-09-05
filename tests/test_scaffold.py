"""Scaffold-level installation and CLI contracts."""

from __future__ import annotations

import runpy
import subprocess
import sys

import pytest

import spikelab_snn
from spikelab_snn.cli import main


def test_package_exposes_version() -> None:
    assert spikelab_snn.__version__ == "0.2.0"


def test_cli_main_accepts_no_arguments() -> None:
    assert main([]) == 0


def test_module_help_succeeds() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "spikelab_snn", "--help"],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0
    assert "Inspect and run SpikeLab SNN simulations." in result.stdout


def test_module_entry_point_exits_successfully(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["python -m spikelab_snn"])

    with pytest.raises(SystemExit) as exit_info:
        runpy.run_module("spikelab_snn.__main__", run_name="__main__")

    assert exit_info.value.code == 0
