"""Transport abstractions for M5 driver output.

Implements:
- Transport (ABC)
- SerialTransport (pyserial, auto-port detection, non-blocking write, exponential backoff)
- LoopbackTransport (in-memory wired to ESP32Sim)
- NullTransport (no-op sink)
"""

from __future__ import annotations

import logging
import threading
import time
from abc import ABC, abstractmethod
from typing import Any, Callable

from sova.m5_output.esp32_sim import ESP32Sim

logger = logging.getLogger(__name__)

_AUTO_PORT_KEYWORDS: tuple[str, ...] = (
    "cp210x",
    "cp210",
    "ch340",
    "ch341",
    "ch9102",
    "silicon labs",
    "usb-serial",
    "usb serial",
    "uart",
    "esp32",
    "ftdi",
)


class Transport(ABC):
    """Abstract bidirectional byte transport to the ESP32 indicator."""

    @abstractmethod
    def write(self, data: bytes) -> bool:
        """Write bytes without blocking the caller. Returns True on success."""

    @abstractmethod
    def read_available(self) -> bytes:
        """Return all immediately available reply bytes without blocking."""

    @property
    @abstractmethod
    def is_connected(self) -> bool:
        """Whether the underlying link is currently open/connected."""

    @property
    def link_label(self) -> str:
        """Short human-readable status label for HUD/logging."""
        return "CONNECTED" if self.is_connected else "DISCONNECTED"

    @abstractmethod
    def close(self) -> None:
        """Release underlying resources."""


class NullTransport(Transport):
    """No-op transport used with `--transport none`."""

    def __init__(self) -> None:
        self.bytes_written: int = 0
        self._closed: bool = False

    def write(self, data: bytes) -> bool:
        if self._closed:
            return False
        self.bytes_written += len(data)
        return True

    def read_available(self) -> bytes:
        return b""

    @property
    def is_connected(self) -> bool:
        return False

    @property
    def link_label(self) -> str:
        return "NONE"

    def close(self) -> None:
        self._closed = True


class LoopbackTransport(Transport):
    """In-memory transport directly wired to an ESP32Sim instance."""

    def __init__(
        self,
        sim: ESP32Sim | None = None,
        *,
        timeout_ms: int = 500,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.sim = sim if sim is not None else ESP32Sim(timeout_ms=timeout_ms, clock=clock)
        self._rx_buf = bytearray()
        self._lock = threading.Lock()
        self._closed = False

    def write(self, data: bytes) -> bool:
        if self._closed:
            return False
        reply = self.sim.feed(data)
        if reply:
            with self._lock:
                self._rx_buf.extend(reply)
        return True

    def read_available(self) -> bytes:
        with self._lock:
            if not self._rx_buf:
                return b""
            out = bytes(self._rx_buf)
            self._rx_buf.clear()
            return out

    @property
    def is_connected(self) -> bool:
        return not self._closed

    @property
    def link_label(self) -> str:
        return "LOOPBACK" if not self._closed else "DISCONNECTED"

    def close(self) -> None:
        with self._lock:
            self._closed = True


def _port_matches_esp32(port_info: Any) -> bool:
    parts = (
        getattr(port_info, "description", "") or "",
        getattr(port_info, "manufacturer", "") or "",
        getattr(port_info, "product", "") or "",
        getattr(port_info, "hwid", "") or "",
    )
    haystack = " ".join(str(p) for p in parts).lower()
    return any(keyword in haystack for keyword in _AUTO_PORT_KEYWORDS)


def detect_serial_port(
    port_spec: str = "auto",
    *,
    list_ports_fn: Callable[[], list[Any]] | None = None,
) -> str | None:
    """Resolve 'auto' to a matching USB-UART port device path, or return port_spec."""
    if port_spec != "auto":
        return port_spec
    if list_ports_fn is None:
        try:
            from serial.tools import list_ports

            list_ports_fn = list_ports.comports
        except Exception as exc:
            logger.debug("Could not import serial.tools.list_ports: %s", exc)
            return None

    try:
        ports = list(list_ports_fn())
    except Exception as exc:
        logger.debug("Failed to enumerate serial ports: %s", exc)
        return None

    for info in ports:
        if _port_matches_esp32(info):
            return str(getattr(info, "device", "")) or None
    return None


def _default_serial_factory(port: str, baud: int, write_timeout_s: float) -> Any:
    import serial

    # Construct closed and de-assert DTR/RTS BEFORE open() so ESP32 DevKit
    # auto-reset circuits are not triggered when Python attaches to the port.
    ser = serial.Serial()
    ser.port = port
    ser.baudrate = baud
    ser.bytesize = serial.EIGHTBITS
    ser.parity = serial.PARITY_NONE
    ser.stopbits = serial.STOPBITS_ONE
    ser.timeout = 0.0
    ser.write_timeout = write_timeout_s
    ser.dtr = False
    ser.rts = False
    ser.open()
    return ser


class SerialTransport(Transport):
    """Non-blocking pyserial transport with automatic exponential-backoff reconnect."""

    def __init__(
        self,
        port: str = "auto",
        baud: int = 115200,
        *,
        write_timeout_s: float = 0.05,
        initial_backoff_s: float = 0.25,
        max_backoff_s: float = 5.0,
        boot_grace_s: float = 0.5,
        clock: Callable[[], float] = time.monotonic,
        serial_factory: Callable[[str, int, float], Any] | None = None,
        list_ports_fn: Callable[[], list[Any]] | None = None,
    ) -> None:
        if baud < 1:
            raise ValueError(f"baud must be >= 1, got {baud}")
        if write_timeout_s < 0.0:
            raise ValueError(f"write_timeout_s must be >= 0, got {write_timeout_s}")
        if initial_backoff_s <= 0.0 or max_backoff_s < initial_backoff_s:
            raise ValueError("Invalid reconnect backoff bounds")
        if boot_grace_s < 0.0:
            raise ValueError(f"boot_grace_s must be >= 0, got {boot_grace_s}")

        self.port_spec = port
        self.baud = int(baud)
        self.write_timeout_s = float(write_timeout_s)
        self.initial_backoff_s = float(initial_backoff_s)
        self.max_backoff_s = float(max_backoff_s)
        self.boot_grace_s = float(boot_grace_s)
        self._clock = clock
        self._serial_factory = serial_factory or _default_serial_factory
        self._list_ports_fn = list_ports_fn

        self._lock = threading.Lock()
        self._ser: Any | None = None
        self._active_port: str | None = None
        self._connected_at_t: float | None = None
        self._closed: bool = False
        self._backoff_s: float = self.initial_backoff_s
        self._next_retry_t: float = 0.0
        self.reconnect_attempts: int = 0

    def _close_handle_locked(self) -> None:
        ser = self._ser
        self._ser = None
        self._active_port = None
        self._connected_at_t = None
        if ser is not None:
            try:
                ser.close()
            except Exception as exc:
                logger.debug("Ignoring error closing serial port: %s", exc)

    def _schedule_retry_locked(self, now: float) -> None:
        self._next_retry_t = now + self._backoff_s
        self._backoff_s = min(self.max_backoff_s, self._backoff_s * 2.0)

    def _ensure_connected_locked(self) -> bool:
        if self._closed:
            return False
        if self._ser is not None:
            if getattr(self._ser, "is_open", True):
                return True
            self._close_handle_locked()

        now = float(self._clock())
        if now < self._next_retry_t:
            return False

        self.reconnect_attempts += 1
        target_port = detect_serial_port(self.port_spec, list_ports_fn=self._list_ports_fn)
        if not target_port:
            logger.debug(
                "No matching serial port found for %r; retry in %.2fs",
                self.port_spec,
                self._backoff_s,
            )
            self._schedule_retry_locked(now)
            return False

        try:
            self._ser = self._serial_factory(target_port, self.baud, self.write_timeout_s)
            self._active_port = target_port
            self._connected_at_t = now
            self._backoff_s = self.initial_backoff_s
            self._next_retry_t = 0.0
            logger.info("SerialTransport connected to %s @ %d baud", target_port, self.baud)
            return True
        except Exception as exc:
            logger.warning(
                "SerialTransport failed to open %s (%s); retry in %.2fs",
                target_port,
                exc,
                self._backoff_s,
            )
            self._close_handle_locked()
            self._schedule_retry_locked(now)
            return False

    def write(self, data: bytes) -> bool:
        with self._lock:
            if not self._ensure_connected_locked():
                return False
            try:
                written = self._ser.write(data)
                if written is not None and written < len(data):
                    logger.warning("Short serial write: %d/%d bytes", written, len(data))
                    return False
                return True
            except Exception as exc:
                logger.warning("SerialTransport write failed on %s: %s", self._active_port, exc)
                self._close_handle_locked()
                self._schedule_retry_locked(float(self._clock()))
                return False

    def read_available(self) -> bytes:
        with self._lock:
            if self._closed or self._ser is None:
                return b""
            try:
                waiting = int(getattr(self._ser, "in_waiting", 0))
                if waiting <= 0:
                    return b""
                data = self._ser.read(waiting)
                return bytes(data) if data else b""
            except Exception as exc:
                logger.warning("SerialTransport read failed on %s: %s", self._active_port, exc)
                self._close_handle_locked()
                self._schedule_retry_locked(float(self._clock()))
                return b""

    @property
    def is_connected(self) -> bool:
        with self._lock:
            return (
                not self._closed
                and self._ser is not None
                and bool(getattr(self._ser, "is_open", True))
            )

    @property
    def active_port(self) -> str | None:
        with self._lock:
            return self._active_port

    @property
    def in_boot_grace(self) -> bool:
        """True while inside ``boot_grace_s`` after opening the serial port."""
        with self._lock:
            if self._connected_at_t is None or self.boot_grace_s <= 0.0:
                return False
            return (float(self._clock()) - self._connected_at_t) < self.boot_grace_s

    @property
    def link_label(self) -> str:
        with self._lock:
            if self._closed or self._ser is None or not getattr(self._ser, "is_open", True):
                return "DISCONNECTED"
            return f"SERIAL ({self._active_port})"

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._close_handle_locked()
