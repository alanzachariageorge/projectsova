"""Day 14 hardware-in-the-loop serial verification (`python -m sova hw-test`)."""

from __future__ import annotations

import time
from typing import Callable

from sova.config import SovaConfig
from sova.m5_output.protocol import MAX_SEQ, PREFIX_ACK, StreamParser, encode
from sova.m5_output.transport import SerialTransport, Transport
from sova.types import Led

_BAD_FRAMES: tuple[bytes, ...] = (
    b"garbage\n",
    b"$SOVA,12,R*00\n",
    b"$SOVA,12,X*40\n",
    b"$SOVA,65536,W*00\n",
    b"$SOVA,12,R*5a\n",
)


def _send_and_expect_ack(
    transport: Transport,
    parser: StreamParser,
    seq: int,
    led: Led,
    *,
    timeout_s: float = 0.8,
) -> bool:
    expected_code = {"GREEN": "G", "RED": "R", "WHITE": "W"}[led.value]
    if not transport.write(encode(seq, led)):
        return False
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        raw = transport.read_available()
        if raw:
            for ack_seq, ack_code in parser.feed(raw):
                if ack_seq == seq and ack_code == expected_code:
                    return True
        time.sleep(0.01)
    return False


def run_hw_checks(
    transport: Transport,
    *,
    esp32_timeout_ms: int = 500,
    boot_wait_s: float = 1.5,
    interactive_unplug: bool = True,
    io_timeout_s: float = 15.0,
    printer: Callable[[str], None] = print,
    clock: Callable[[], float] = time.monotonic,
    sleeper: Callable[[float], None] = time.sleep,
) -> tuple[bool, list[tuple[str, bool, str]]]:
    """Run scripted ESP32 protocol + optional unplug/replug checks.

    Returns ``(all_passed, [(check_name, passed, detail), ...])``.
    """
    results: list[tuple[str, bool, str]] = []
    parser = StreamParser(expected_prefix=PREFIX_ACK)
    seq = 1

    # 1. Connect (tolerating ESP32 reset boot delay if board resets).
    deadline = clock() + max(0.2, boot_wait_s)
    connected = False
    while clock() < deadline:
        if transport.write(encode(0, Led.WHITE)) and transport.is_connected:
            connected = True
            break
        sleeper(0.05)
    # Drain any ROM boot banner noise before checking ACKs.
    sleeper(min(0.25, boot_wait_s * 0.25))
    transport.read_available()
    parser.reset()
    results.append(("connect", connected, transport.link_label))
    printer(f"[{'PASS' if connected else 'FAIL'}] connect: {transport.link_label}")
    if not connected:
        return False, results

    # 2. Scripted sequence G, R, W, G with strict ACK matching.
    seq_ok = True
    seq_detail = "G,R,W,G ACKs matched"
    for led in (Led.GREEN, Led.RED, Led.WHITE, Led.GREEN):
        if not _send_and_expect_ack(transport, parser, seq, led, timeout_s=0.8):
            seq_ok = False
            seq_detail = f"missing ACK for seq={seq} code={led.value}"
            break
        seq = (seq + 1) & MAX_SEQ
        sleeper(0.05)
    results.append(("sequence_acks", seq_ok, seq_detail))
    printer(f"[{'PASS' if seq_ok else 'FAIL'}] sequence_acks: {seq_detail}")

    # 3. Malformed frames must produce NO valid ACK.
    bad_acked = False
    for bad in _BAD_FRAMES:
        transport.write(bad)
        sleeper(0.03)
    drain_end = clock() + 0.15
    while clock() < drain_end:
        raw = transport.read_available()
        if raw and parser.feed(raw):
            bad_acked = True
            break
        sleeper(0.01)
    bad_ok = not bad_acked
    bad_detail = "invalid frames ignored (0 ACKs)" if bad_ok else "ESP32 ACKed an invalid frame!"
    results.append(("invalid_frames", bad_ok, bad_detail))
    printer(f"[{'PASS' if bad_ok else 'FAIL'}] invalid_frames: {bad_detail}")

    # 4. Timeout pause check (LED must visually revert to WHITE within esp32_timeout_ms).
    pause_s = (esp32_timeout_ms / 1000.0) + 0.15
    sleeper(pause_s)
    results.append(("timeout_pause", True, f"paused {pause_s:.2f}s (verify LED returned to WHITE)"))
    printer(f"[PASS] timeout_pause: paused {pause_s:.2f}s (verify LED returned to WHITE)")

    # 5. Interactive unplug / replug checks.
    if interactive_unplug:
        printer("unplug the USB data cable now")
        unplug_deadline = clock() + io_timeout_s
        saw_disconnect = False
        while clock() < unplug_deadline:
            transport.write(encode(seq, Led.WHITE))
            seq = (seq + 1) & MAX_SEQ
            if not transport.is_connected:
                saw_disconnect = True
                break
            sleeper(0.1)
        results.append(
            (
                "usb_unplug_detect",
                saw_disconnect,
                "disconnect detected" if saw_disconnect else f"no disconnect within {io_timeout_s:.0f}s",
            )
        )
        printer(f"[{'PASS' if saw_disconnect else 'FAIL'}] usb_unplug_detect")

        printer("replug the USB data cable now")
        replug_deadline = clock() + io_timeout_s
        saw_reconnect = False
        while clock() < replug_deadline:
            if _send_and_expect_ack(transport, parser, seq, Led.WHITE, timeout_s=0.4):
                saw_reconnect = True
                break
            seq = (seq + 1) & MAX_SEQ
            sleeper(0.15)
        results.append(
            (
                "usb_replug_reconnect",
                saw_reconnect,
                "reconnected with valid ACK" if saw_reconnect else f"no reconnect within {io_timeout_s:.0f}s",
            )
        )
        printer(f"[{'PASS' if saw_reconnect else 'FAIL'}] usb_replug_reconnect")

    all_passed = all(ok for _name, ok, _detail in results)
    return all_passed, results


def hw_test_command(
    cfg: SovaConfig,
    *,
    port: str | None = None,
    skip_unplug: bool = False,
) -> int:
    """CLI handler for ``python -m sova hw-test --port auto``."""
    target_port = port if port is not None else cfg.m5.port
    transport = SerialTransport(
        port=target_port,
        baud=cfg.m5.baud,
        boot_grace_s=1.0,
    )
    print(f"SOVA hw-test: port={target_port} baud={cfg.m5.baud} timeout={cfg.m5.esp32_timeout_ms}ms")
    try:
        all_ok, _results = run_hw_checks(
            transport,
            esp32_timeout_ms=cfg.m5.esp32_timeout_ms,
            boot_wait_s=2.0,
            interactive_unplug=not skip_unplug,
        )
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        return 1
    finally:
        transport.close()
    print(f"hw-test result: {'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1
