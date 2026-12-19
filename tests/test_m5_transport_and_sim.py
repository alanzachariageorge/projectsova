"""Tests for M5 transports (Null, Loopback, Serial) and ESP32Sim."""

from __future__ import annotations

from dataclasses import dataclass

from sova.m5_output.esp32_sim import ESP32Sim
from sova.m5_output.protocol import decode_ack, encode
from sova.m5_output.transport import (
    LoopbackTransport,
    NullTransport,
    SerialTransport,
    detect_serial_port,
)
from sova.types import Led


class FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


@dataclass
class FakePortInfo:
    device: str
    description: str = ""
    manufacturer: str = ""
    product: str = ""
    hwid: str = ""


class FakeSerial:
    def __init__(self, port: str, baud: int, write_timeout: float) -> None:
        self.port = port
        self.baud = baud
        self.write_timeout = write_timeout
        self.is_open = True
        self.written = bytearray()
        self.rx_buf = bytearray()
        self.fail_next_write = False
        self.closed = False

    def write(self, data: bytes) -> int:
        if self.fail_next_write:
            raise OSError("USB disconnected")
        self.written.extend(data)
        return len(data)

    @property
    def in_waiting(self) -> int:
        return len(self.rx_buf)

    def read(self, n: int) -> bytes:
        out = bytes(self.rx_buf[:n])
        del self.rx_buf[:n]
        return out

    def close(self) -> None:
        self.is_open = False
        self.closed = True


def test_null_transport_behaviour() -> None:
    tx = NullTransport()
    assert not tx.is_connected
    assert tx.link_label == "NONE"
    assert tx.write(encode(1, Led.GREEN)) is True
    assert tx.read_available() == b""
    assert tx.bytes_written > 0
    tx.close()
    assert tx.write(encode(2, Led.RED)) is False


def test_esp32_sim_startup_ack_invalid_and_timeout() -> None:
    clk = FakeClock(10.0)
    sim = ESP32Sim(timeout_ms=500, clock=clk)

    # Startup state is always WHITE
    assert sim.current_led == Led.WHITE
    assert sim.timed_out is True

    # Valid G sets GREEN and returns exact ACK
    ack = sim.feed(encode(0, Led.GREEN))
    assert decode_ack(ack) == (0, "G")
    assert sim.current_led == Led.GREEN
    assert sim.valid_frames == 1

    # Advance 300 ms, send garbage & bad checksum: must NOT refresh timer
    clk.advance(0.300)
    assert sim.feed(b"$SOVA,1,R*00\nGARBAGE\x00\xff") == b""
    assert sim.current_led == Led.GREEN
    assert sim.invalid_frames >= 1

    # Advance another 199 ms (499 ms total): still GREEN
    clk.advance(0.199)
    assert sim.current_led == Led.GREEN

    # Advance 2 ms (501 ms total): timeout -> WHITE
    clk.advance(0.002)
    assert sim.current_led == Led.WHITE
    assert sim.timed_out is True

    # Clock jump backwards fails safe to WHITE
    sim.feed(encode(1, Led.GREEN))
    assert sim.current_led == Led.GREEN
    clk.advance(-0.5)
    assert sim.current_led == Led.WHITE


def test_esp32_sim_exact_500ms_boundary() -> None:
    clk = FakeClock(0.0)
    sim = ESP32Sim(timeout_ms=500, clock=clk)
    sim.feed(encode(5, Led.RED))
    assert sim.current_led == Led.RED
    clk.advance(0.500)
    assert sim.current_led == Led.WHITE


def test_loopback_transport_roundtrip() -> None:
    clk = FakeClock(5.0)
    tx = LoopbackTransport(timeout_ms=500, clock=clk)
    assert tx.is_connected
    assert tx.write(encode(12, Led.RED)) is True
    assert tx.sim.current_led == Led.RED
    assert decode_ack(tx.read_available()) == (12, "R")
    assert tx.read_available() == b""
    tx.close()
    assert not tx.is_connected
    assert tx.write(encode(13, Led.GREEN)) is False


def test_detect_serial_port_auto_matching() -> None:
    ports = [
        FakePortInfo(device="COM1", description="Communications Port"),
        FakePortInfo(device="COM7", description="Silicon Labs CP210x USB to UART Bridge"),
    ]
    assert detect_serial_port("auto", list_ports_fn=lambda: ports) == "COM7"
    assert detect_serial_port("COM3", list_ports_fn=lambda: ports) == "COM3"

    ch340_ports = [FakePortInfo(device="/dev/ttyUSB0", description="USB-SERIAL CH340")]
    assert detect_serial_port("auto", list_ports_fn=lambda: ch340_ports) == "/dev/ttyUSB0"
    assert detect_serial_port("auto", list_ports_fn=lambda: []) is None


def test_serial_transport_reconnect_with_exponential_backoff() -> None:
    clk = FakeClock(1.0)
    handles: list[FakeSerial] = []
    should_fail_open = True

    def factory(port: str, baud: int, write_timeout: float) -> FakeSerial:
        if should_fail_open:
            raise OSError("Port busy")
        ser = FakeSerial(port, baud, write_timeout)
        handles.append(ser)
        return ser

    ports = [FakePortInfo(device="COM9", description="CP2102 USB to UART")]
    tx = SerialTransport(
        port="auto",
        baud=115200,
        write_timeout_s=0.05,
        initial_backoff_s=0.25,
        max_backoff_s=2.0,
        clock=clk,
        serial_factory=factory,
        list_ports_fn=lambda: ports,
    )

    # First attempt fails; next retry scheduled at t + 0.25
    assert tx.write(encode(0, Led.WHITE)) is False
    assert tx.reconnect_attempts == 1
    assert not tx.is_connected

    # Before backoff elapses, must NOT retry (non-blocking)
    clk.advance(0.10)
    assert tx.write(encode(1, Led.WHITE)) is False
    assert tx.reconnect_attempts == 1

    # After 0.25s, second attempt fails; backoff doubles to 0.50s
    clk.advance(0.20)
    assert tx.write(encode(2, Led.WHITE)) is False
    assert tx.reconnect_attempts == 2

    # Allow connect after 0.50s
    should_fail_open = False
    clk.advance(0.55)
    assert tx.write(encode(3, Led.GREEN)) is True
    assert tx.is_connected
    assert tx.active_port == "COM9"
    assert handles[0].written == encode(3, Led.GREEN)

    # Simulate USB reply
    handles[0].rx_buf.extend(b"$ACK,3,G*39\n")
    assert tx.read_available() == b"$ACK,3,G*39\n"

    # Simulate write disconnect -> closes and reconnects on next retry
    handles[0].fail_next_write = True
    assert tx.write(encode(4, Led.RED)) is False
    assert not tx.is_connected
    assert handles[0].closed is True

    clk.advance(0.30)
    assert tx.write(encode(5, Led.WHITE)) is True
    assert tx.is_connected
    tx.close()
