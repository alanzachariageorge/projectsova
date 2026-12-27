"""Day 14 tests: SerialTransport DTR/RTS non-reset open, boot grace, and hw-test."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

from sova.m5_output.esp32_sim import ESP32Sim
from sova.m5_output.hw_test import run_hw_checks
from sova.m5_output.transport import LoopbackTransport, SerialTransport, _default_serial_factory


class _FakePySerial:
    def __init__(self) -> None:
        self.events: list[str] = []
        self.port: str | None = None
        self.baudrate: int | None = None
        self.dtr: bool | None = None
        self.rts: bool | None = None
        self.is_open: bool = False

    def open(self) -> None:
        assert self.dtr is False, "dtr must be False before open() to avoid resetting ESP32"
        assert self.rts is False, "rts must be False before open() to avoid resetting ESP32"
        self.events.append("open")
        self.is_open = True


def test_default_serial_factory_disables_dtr_rts_before_open(monkeypatch) -> None:
    created: list[_FakePySerial] = []

    def _make_serial() -> _FakePySerial:
        inst = _FakePySerial()
        created.append(inst)
        return inst

    fake_mod = types.SimpleNamespace(
        Serial=_make_serial,
        EIGHTBITS=8,
        PARITY_NONE="N",
        STOPBITS_ONE=1,
    )
    monkeypatch.setitem(sys.modules, "serial", fake_mod)
    ser = _default_serial_factory("COM7", 115200, 0.05)
    assert ser is created[0]
    assert ser.port == "COM7"
    assert ser.baudrate == 115200
    assert ser.dtr is False
    assert ser.rts is False
    assert ser.is_open is True
    assert ser.events == ["open"]


def test_serial_transport_boot_grace_window() -> None:
    now = [10.0]

    class _DummyHandle:
        is_open = True

        def write(self, data: bytes) -> int:
            return len(data)

        def close(self) -> None:
            self.is_open = False

    tr = SerialTransport(
        port="COM9",
        boot_grace_s=0.5,
        clock=lambda: now[0],
        serial_factory=lambda _p, _b, _t: _DummyHandle(),
    )
    assert tr.in_boot_grace is False
    assert tr.write(b"$SOVA,0,W*7E\n") is True
    assert tr.in_boot_grace is True
    now[0] = 10.6
    assert tr.in_boot_grace is False
    tr.close()


def test_hw_checks_pass_against_loopback_simulator() -> None:
    sim = ESP32Sim(timeout_ms=500)
    tr = LoopbackTransport(sim=sim, timeout_ms=500)
    lines: list[str] = []
    ok, results = run_hw_checks(
        tr,
        esp32_timeout_ms=500,
        boot_wait_s=0.2,
        interactive_unplug=False,
        printer=lines.append,
    )
    assert ok is True
    assert dict((name, status) for name, status, _d in results) == {
        "connect": True,
        "sequence_acks": True,
        "invalid_frames": True,
        "timeout_pause": True,
    }
    tr.close()


def test_firmware_avoids_string_objects_and_uses_safe_defaults() -> None:
    import re

    ino = Path("firmware/sova_esp32/sova_esp32.ino").read_text(encoding="utf-8")
    code_only = re.sub(r"/\*.*?\*/", "", ino, flags=re.S)
    code_only = re.sub(r"//.*", "", code_only)
    assert "String " not in code_only
    assert "#define SOVA_SELFTEST 0" in ino
    assert "#define SOVA_OUTPUT_MODE 1" in ino
    assert "SOVA_MAX_LINE    32U" in ino
    assert "SOVA_TIMEOUT_MS  500UL" in ino
    assert "(uint32_t)(nowMs - g_lastValidMs) >= SOVA_TIMEOUT_MS" in ino
