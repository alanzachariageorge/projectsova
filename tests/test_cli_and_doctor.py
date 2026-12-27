"""Tests for CLI subcommand stubs and `sova doctor`."""

from __future__ import annotations

import subprocess
import sys

import pytest

from sova import doctor
from sova.cli import STUB_COMMANDS, main


@pytest.mark.parametrize("cmd,day", sorted(STUB_COMMANDS.items()))
def test_stub_commands_print_day_and_exit_2(
    cmd: str, day: int, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = main([cmd])
    captured = capsys.readouterr()
    assert rc == 2
    assert captured.out.strip() == f"not implemented yet (Day {day})"


def test_implemented_commands_not_stubs() -> None:
    assert "record" not in STUB_COMMANDS
    assert "replay" not in STUB_COMMANDS
    assert "output-test" not in STUB_COMMANDS
    assert "m1-demo" not in STUB_COMMANDS
    assert "m1-run" not in STUB_COMMANDS
    assert "calibrate" not in STUB_COMMANDS
    assert "m3-demo" not in STUB_COMMANDS
    assert "sim-run" not in STUB_COMMANDS
    assert "run" not in STUB_COMMANDS
    assert "hw-test" not in STUB_COMMANDS


def test_doctor_runs_without_crashing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(doctor, "_probe_single_camera", lambda idx, timeout_s=2.0: ("WARN", "mock"))
    rc = main(["doctor"])
    assert rc == 0


def test_cli_subprocess_eval_stub() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "sova", "eval"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    assert proc.stdout.strip() == "not implemented yet (Day 16)"
