"""Tests for DriverOutput, VirtualLedDisplay, output-test CLI, and 10k-iteration fuzz test."""

from __future__ import annotations

import random
import time

import numpy as np

from sova.cli import main
from sova.config import load_config
from sova.m5_output.esp32_sim import ESP32Sim
from sova.m5_output.module import DriverOutput
from sova.m5_output.protocol import StreamParser, encode
from sova.m5_output.transport import LoopbackTransport, Transport
from sova.m5_output.virtual_led import VirtualLedDisplay
from sova.types import Decision, Led


class FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


class FaultyTransport(Transport):
    def __init__(self) -> None:
        self.raise_on_write = False
        self.rx_queue = bytearray()
        self.written: list[bytes] = []

    def write(self, data: bytes) -> bool:
        if self.raise_on_write:
            raise RuntimeError("boom")
        self.written.append(data)
        return True

    def read_available(self) -> bytes:
        out = bytes(self.rx_queue)
        self.rx_queue.clear()
        return out

    @property
    def is_connected(self) -> bool:
        return True

    def close(self) -> None:
        pass


def test_driver_output_stale_decision_switches_to_white() -> None:
    cfg = load_config(overrides=["m4.stale_s=0.3"])
    clk = FakeClock(50.0)
    tx = LoopbackTransport(timeout_ms=cfg.m5.esp32_timeout_ms, clock=clk)
    driver = DriverOutput(cfg, transport=tx, clock=clk, auto_start=False)

    # Startup is WHITE
    assert driver.step() == Led.WHITE
    assert tx.sim.current_led == Led.WHITE

    # Fresh SAFE decision -> GREEN
    assert driver.send_decision(Decision.SAFE, t=clk()) == Led.GREEN
    assert driver.step() == Led.GREEN
    assert tx.sim.current_led == Led.GREEN

    # Still fresh at +0.25s
    clk.advance(0.25)
    assert driver.step() == Led.GREEN

    # Stale at +0.35s -> heartbeat switches to WHITE automatically
    clk.advance(0.10)
    assert driver.step() == Led.WHITE
    assert tx.sim.current_led == Led.WHITE

    stats = driver.stats()
    assert stats.frames_sent == 4
    assert stats.acks_received == 4
    assert stats.invalid_replies == 0
    driver.close(send_white=False)


def test_driver_output_heartbeat_thread_sends_continuously() -> None:
    cfg = load_config(overrides=["m5.heartbeat_hz=50", "m4.stale_s=0.5"])
    tx = LoopbackTransport(timeout_ms=500)
    driver = DriverOutput(cfg, transport=tx, auto_start=True)
    try:
        driver.send_decision(Decision.UNSAFE)
        time.sleep(0.18)
        snap = driver.stats()
        assert snap.frames_sent >= 5
        assert snap.acks_received >= 4
        assert tx.sim.current_led == Led.RED
    finally:
        driver.close(send_white=False)


def test_driver_output_seq_wrap_and_invalid_replies_and_exceptions() -> None:
    cfg = load_config(overrides=["m4.stale_s=1.0"])
    clk = FakeClock(1.0)
    tx = FaultyTransport()
    driver = DriverOutput(cfg, transport=tx, clock=clk, auto_start=False)

    # Force sequence right before wrap boundary
    driver._seq = 65535
    driver.send_decision(Decision.SAFE, t=clk())
    driver.step()
    driver.step()
    assert tx.written[0].startswith(b"$SOVA,65535,G*")
    assert tx.written[1].startswith(b"$SOVA,0,G*")

    # Inject valid ACK for seq 65535 after 12 ms, plus corrupt reply and mismatched code
    clk.advance(0.012)
    tx.rx_queue.extend(b"$ACK,65535,G*12\n")  # wrong checksum -> invalid
    from sova.m5_output.protocol import encode_ack

    tx.rx_queue.extend(encode_ack(65535, Led.GREEN))
    tx.rx_queue.extend(encode_ack(0, Led.RED))  # code mismatch -> invalid
    tx.rx_queue.extend(encode_ack(999, Led.WHITE))  # unknown seq -> invalid
    driver._poll_acks()
    snap = driver.stats()
    assert snap.acks_received == 1
    assert snap.invalid_replies == 3
    assert abs(snap.ack_rtt_mean_ms - 12.0) < 0.01
    assert abs(snap.ack_rtt_min_ms - 12.0) < 0.01
    assert abs(snap.ack_rtt_p95_ms - 12.0) < 0.01

    # Invalid decision type / NaN timestamp forces WHITE
    assert driver.send_decision("SAFE", t=clk()) == Led.WHITE  # type: ignore[arg-type]
    assert driver.send_decision(Decision.SAFE, t=float("nan")) == Led.WHITE

    # Transport exception caught and forces WHITE
    driver.send_decision(Decision.SAFE, t=clk())
    tx.raise_on_write = True
    driver.step()
    snap = driver.stats()
    assert snap.errors >= 3
    assert driver.current_led == Led.WHITE


def test_virtual_led_render_headless() -> None:
    display = VirtualLedDisplay(headless=True)
    for led in (Led.GREEN, Led.RED, Led.WHITE):
        img = display.render(
            led,
            last_cmd_age_ms=42.5,
            link_status="LOOPBACK",
            frames_sent=10,
            acks_received=10,
        )
        assert isinstance(img, np.ndarray)
        assert img.shape == (420, 560, 3)
        assert img.dtype == np.uint8
    assert display.show(Led.WHITE, link_status="LOOPBACK") is True
    display.close()


def test_cli_output_test_loopback_and_none_headless(capsys) -> None:
    rc = main(
        [
            "output-test",
            "--transport",
            "loopback",
            "--sequence",
            "G,R,W",
            "--hold",
            "0.12",
            "--headless",
        ]
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert "sim_led=WHITE" in out
    assert "timed_out=True" in out

    rc_none = main(
        [
            "output-test",
            "--transport",
            "none",
            "--sequence",
            "G,W",
            "--hold",
            "0.05",
            "--headless",
        ]
    )
    assert rc_none == 0


def test_fuzz_10000_stream_parser_and_esp32_sim() -> None:
    """Fuzz StreamParser and ESP32Sim with 10,000 random and mutated frames.

    Safety invariants:
    - Never crashes or raises.
    - Simulator is NEVER GREEN unless a valid G frame arrived within the last 500 ms.
    """
    rng = random.Random(20261219)
    clk = FakeClock(0.0)
    parser = StreamParser()
    sim = ESP32Sim(timeout_ms=500, clock=clk)
    last_valid_green_t: float | None = None

    base_frames = [
        encode(0, Led.RED),
        encode(12, Led.WHITE),
        encode(65535, Led.RED),
        b"$SOVA,1,G*00\n",
        b"$SOVA,12,R*5a\n",
        b"$SOVA,1,X*62\n",
        b"$SOVA,65536,G*7F\n",
    ]

    for i in range(10_000):
        clk.advance(rng.uniform(0.0, 0.12))
        kind = i % 4
        if kind == 0:
            # Pure random bytes (length 0..48)
            chunk = rng.randbytes(rng.randint(0, 48))
        elif kind == 1:
            # Mutated valid/near-valid frame
            buf = bytearray(rng.choice(base_frames))
            if buf:
                for _ in range(rng.randint(1, 3)):
                    pos = rng.randrange(len(buf))
                    buf[pos] = rng.randrange(256)
            chunk = bytes(buf)
        elif kind == 2:
            # Deliberately crafted garbage with '$' and '*' and '\n'
            alphabet = b"$*,\n\r0123456789ABCDEFabcdefGRWX\x00\xff"
            chunk = bytes(rng.choice(alphabet) for _ in range(rng.randint(1, 45)))
        else:
            # Occasional valid R/W (and rarely G) to test timeout tracking under fuzz
            if i % 40 == 3:
                chunk = encode(i & 0xFFFF, Led.GREEN)
            else:
                chunk = encode(i & 0xFFFF, rng.choice((Led.RED, Led.WHITE)))

        # Verify parser accepts chunk safely and never emits invalid code
        parsed = parser.feed(chunk)
        for _seq, code in parsed:
            assert code in ("G", "R", "W")
            if code == "G":
                last_valid_green_t = clk()

        # Feed the exact same chunk into ESP32Sim
        sim.feed(chunk)
        led = sim.current_led
        if led == Led.GREEN:
            assert last_valid_green_t is not None, "Simulator went GREEN with no valid G frame!"
            assert (clk() - last_valid_green_t) * 1000.0 < 500.0, (
                "Simulator stayed GREEN past 500 ms without a valid G frame!"
            )
