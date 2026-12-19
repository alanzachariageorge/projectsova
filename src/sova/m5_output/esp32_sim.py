"""Python reference model of the ESP32 LED controller firmware.

Matches docs/INTERFACES.md section 4:
- Starts in WHITE.
- Valid $SOVA,<seq>,<code>*<CS>\\n updates the LED, refreshes timeout timer,
  and emits $ACK,<seq>,<code>*<CS>\\n.
- Invalid frames are ignored and do NOT refresh the timeout timer.
- After timeout_ms (default 500 ms) without a valid frame, reverts to WHITE.
"""

from __future__ import annotations

import threading
import time
from typing import Callable

from sova.m5_output.protocol import MAX_LINE_LEN, PREFIX_SOVA, StreamParser, encode_ack
from sova.types import CODE_TO_LED, Led


class ESP32Sim:
    """Thread-safe simulated ESP32 receiver with injectable monotonic clock."""

    def __init__(
        self,
        *,
        timeout_ms: int = 500,
        clock: Callable[[], float] = time.monotonic,
        max_line_len: int = MAX_LINE_LEN,
    ) -> None:
        if timeout_ms < 1:
            raise ValueError(f"timeout_ms must be >= 1, got {timeout_ms}")
        self.timeout_ms = int(timeout_ms)
        self._clock = clock
        self._parser = StreamParser(expected_prefix=PREFIX_SOVA, max_line_len=max_line_len)
        self._lock = threading.Lock()

        self._state: Led = Led.WHITE
        self._last_valid_t: float | None = None
        self._last_seq: int | None = None
        self._timed_out: bool = True
        self.valid_frames: int = 0
        self.acks_sent: int = 0

    def _apply_timeout_locked(self, now: float) -> None:
        if self._last_valid_t is None:
            self._state = Led.WHITE
            self._timed_out = True
            return
        elapsed_ms = (now - self._last_valid_t) * 1000.0
        if elapsed_ms >= self.timeout_ms or elapsed_ms < 0.0:
            self._state = Led.WHITE
            self._timed_out = True

    def feed(self, data: bytes | bytearray | memoryview) -> bytes:
        """Feed raw serial bytes and return concatenated ACK response bytes."""
        replies = bytearray()
        with self._lock:
            now = float(self._clock())
            frames = self._parser.feed(data)
            for seq, code in frames:
                self._state = CODE_TO_LED[code]
                self._last_valid_t = now
                self._last_seq = seq
                self._timed_out = False
                self.valid_frames += 1
                replies.extend(encode_ack(seq, code))
                self.acks_sent += 1
            self._apply_timeout_locked(now)
        return bytes(replies)

    def tick(self) -> Led:
        """Evaluate the timeout timer against the current clock and return LED state."""
        with self._lock:
            self._apply_timeout_locked(float(self._clock()))
            return self._state

    @property
    def current_led(self) -> Led:
        return self.tick()

    @property
    def timed_out(self) -> bool:
        with self._lock:
            self._apply_timeout_locked(float(self._clock()))
            return self._timed_out

    @property
    def last_valid_age_ms(self) -> float | None:
        with self._lock:
            if self._last_valid_t is None:
                return None
            return max(0.0, (float(self._clock()) - self._last_valid_t) * 1000.0)

    @property
    def last_seq(self) -> int | None:
        with self._lock:
            return self._last_seq

    @property
    def invalid_frames(self) -> int:
        with self._lock:
            return self._parser.invalid_count

    @property
    def resync_count(self) -> int:
        with self._lock:
            return self._parser.resync_count

    @property
    def overflow_count(self) -> int:
        with self._lock:
            return self._parser.overflow_count

    def reset(self) -> None:
        """Reset simulator to power-up WHITE state."""
        with self._lock:
            self._parser.reset()
            self._state = Led.WHITE
            self._last_valid_t = None
            self._last_seq = None
            self._timed_out = True
            self.valid_frames = 0
            self.acks_sent = 0
