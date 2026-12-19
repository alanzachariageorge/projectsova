"""Public M5 Driver Output entry point: DriverOutput and `sova output-test`."""

from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass
from typing import Callable

from sova.config import SovaConfig
from sova.m5_output.esp32_sim import ESP32Sim
from sova.m5_output.protocol import MAX_SEQ, PREFIX_ACK, StreamParser, encode
from sova.m5_output.transport import (
    LoopbackTransport,
    NullTransport,
    SerialTransport,
    Transport,
)
from sova.m5_output.virtual_led import VirtualLedDisplay
from sova.timing import RollingStats
from sova.types import CODE_TO_LED, DECISION_TO_LED, LED_TO_CODE, Decision, Led

logger = logging.getLogger(__name__)

_MAX_PENDING_ACKS = 128


@dataclass(frozen=True)
class DriverOutputStats:
    """Snapshot of M5 transmission and ACK health counters."""

    frames_sent: int
    acks_received: int
    ack_rtt_min_ms: float
    ack_rtt_mean_ms: float
    ack_rtt_p95_ms: float
    invalid_replies: int
    send_failures: int
    errors: int
    current_led: Led
    seq: int
    is_connected: bool
    link_label: str
    last_decision_age_ms: float | None


def create_transport(
    transport_kind: str,
    *,
    port: str = "auto",
    baud: int = 115200,
    esp32_timeout_ms: int = 500,
    clock: Callable[[], float] = time.monotonic,
) -> Transport:
    """Construct a Transport instance for 'serial', 'loopback', or 'none'."""
    kind = transport_kind.strip().lower()
    if kind == "serial":
        return SerialTransport(port=port, baud=baud, clock=clock)
    if kind == "loopback":
        sim = ESP32Sim(timeout_ms=esp32_timeout_ms, clock=clock)
        return LoopbackTransport(sim=sim, timeout_ms=esp32_timeout_ms, clock=clock)
    if kind == "none":
        return NullTransport()
    raise ValueError(f"Unsupported transport {transport_kind!r} (expected serial, loopback, none)")


class DriverOutput:
    """Manages decision-to-LED mapping, 10 Hz heartbeat, stale fail-safe, and ACK tracking.

    Safety invariants:
    - Startup state is WHITE.
    - Missing, invalid, or stale decision (> config.m4.stale_s) automatically
      reverts heartbeat output to WHITE.
    - Any internal exception is caught, logged, and forces WHITE.
    """

    def __init__(
        self,
        cfg: SovaConfig,
        *,
        transport: Transport | None = None,
        clock: Callable[[], float] = time.monotonic,
        auto_start: bool = True,
        rtt_window: int = 120,
    ) -> None:
        self.cfg = cfg
        self._clock = clock
        self._heartbeat_period_s = 1.0 / float(cfg.m5.heartbeat_hz)
        self._stale_s = float(cfg.m4.stale_s)
        self._pending_ttl_s = max(2.0, (cfg.m5.esp32_timeout_ms / 1000.0) * 4.0)

        self._owns_transport = transport is None
        self.transport: Transport = (
            transport
            if transport is not None
            else create_transport(
                cfg.m5.transport,
                port=cfg.m5.port,
                baud=cfg.m5.baud,
                esp32_timeout_ms=cfg.m5.esp32_timeout_ms,
                clock=clock,
            )
        )

        self._lock = threading.Lock()
        self._desired_led: Led = Led.WHITE
        self._current_led: Led = Led.WHITE
        self._last_decision_t: float | None = None
        self._seq: int = 0

        self._ack_parser = StreamParser(expected_prefix=PREFIX_ACK)
        self._last_parser_invalid: int = 0
        self._pending: dict[int, tuple[float, str]] = {}
        self._rtt_stats = RollingStats(window_size=rtt_window)

        self._frames_sent: int = 0
        self._acks_received: int = 0
        self._invalid_replies: int = 0
        self._send_failures: int = 0
        self._errors: int = 0

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._started: bool = False
        if auto_start:
            self.start()

    def start(self) -> None:
        """Start the background heartbeat thread (idempotent)."""
        with self._lock:
            if self._started:
                return
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._heartbeat_loop,
                name="sova-m5-heartbeat",
                daemon=True,
            )
            self._started = True
            self._thread.start()

    def stop(self, *, send_white: bool = False) -> None:
        """Stop the background heartbeat thread.

        If send_white is True, transmits one final fail-safe WHITE frame.
        """
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=max(1.0, self._heartbeat_period_s * 5.0))
        with self._lock:
            self._thread = None
            self._started = False
        if send_white:
            try:
                self.send_decision(Decision.UNCERTAIN)
                self._send_frame(Led.WHITE)
            except Exception as exc:
                self._record_error("Failed sending final WHITE frame", exc)

    def close(self, *, send_white: bool = True) -> None:
        """Stop heartbeat, optionally send final WHITE, and close owned transport."""
        self.stop(send_white=send_white)
        if self._owns_transport:
            try:
                self.transport.close()
            except Exception as exc:
                self._record_error("Error closing transport", exc)

    def __enter__(self) -> DriverOutput:
        self.start()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def _record_error(self, msg: str, exc: Exception) -> None:
        logger.error("DriverOutput: %s: %s", msg, exc)
        with self._lock:
            self._errors += 1
            self._desired_led = Led.WHITE
            self._current_led = Led.WHITE

    def _compute_effective_led_locked(self, now: float) -> Led:
        if self._last_decision_t is None:
            return Led.WHITE
        age_s = now - self._last_decision_t
        if not math.isfinite(age_s) or age_s > self._stale_s or age_s < -self._stale_s:
            return Led.WHITE
        return self._desired_led

    def send_decision(self, decision: Decision, t: float | None = None) -> Led:
        """Record the latest M4 decision and return the mapped Led.

        Any invalid decision, invalid timestamp, or exception forces Led.WHITE.
        """
        try:
            if not isinstance(decision, Decision):
                raise TypeError(f"Expected Decision, got {type(decision).__name__}")
            now = float(self._clock()) if t is None else float(t)
            if not math.isfinite(now):
                raise ValueError(f"Non-finite decision timestamp: {t!r}")
            led = DECISION_TO_LED[decision]
            with self._lock:
                self._desired_led = led
                self._last_decision_t = now
                self._current_led = self._compute_effective_led_locked(float(self._clock()))
                return self._current_led
        except Exception as exc:
            self._record_error("Invalid decision; forcing WHITE", exc)
            return Led.WHITE

    def _prune_pending_locked(self, now: float) -> None:
        expired = [k for k, (ts, _c) in self._pending.items() if now - ts > self._pending_ttl_s]
        for k in expired:
            self._pending.pop(k, None)
        while len(self._pending) > _MAX_PENDING_ACKS:
            oldest_key = next(iter(self._pending))
            self._pending.pop(oldest_key, None)

    def _send_frame(self, led: Led) -> bool:
        try:
            with self._lock:
                seq = self._seq
                self._seq = (self._seq + 1) & MAX_SEQ
                code = LED_TO_CODE[led]
                sent_t = float(self._clock())
                self._current_led = led
                frame = encode(seq, led)

            ok = bool(self.transport.write(frame))
            with self._lock:
                if ok:
                    self._frames_sent += 1
                    self._pending[seq] = (sent_t, code)
                    self._prune_pending_locked(sent_t)
                else:
                    self._send_failures += 1
            return ok
        except Exception as exc:
            self._record_error("Failed encoding/sending frame; forcing WHITE", exc)
            return False

    def _poll_acks(self) -> None:
        try:
            raw = self.transport.read_available()
            if not raw:
                return
            now = float(self._clock())
            with self._lock:
                frames = self._ack_parser.feed(raw)
                delta_invalid = self._ack_parser.invalid_count - self._last_parser_invalid
                if delta_invalid > 0:
                    self._invalid_replies += delta_invalid
                    self._last_parser_invalid = self._ack_parser.invalid_count

                for ack_seq, ack_code in frames:
                    pending = self._pending.pop(ack_seq, None)
                    if pending is None or pending[1] != ack_code:
                        self._invalid_replies += 1
                        continue
                    sent_t, _expected_code = pending
                    rtt_ms = (now - sent_t) * 1000.0
                    if math.isfinite(rtt_ms) and rtt_ms >= 0.0:
                        self._rtt_stats.add(rtt_ms)
                    self._acks_received += 1
        except Exception as exc:
            self._record_error("Error polling/parsing ACK replies", exc)

    def step(self) -> Led:
        """Execute one heartbeat cycle (stale check -> transmit -> poll ACKs).

        Safe to call directly in deterministic tests with a fake clock.
        """
        try:
            with self._lock:
                now = float(self._clock())
                led = self._compute_effective_led_locked(now)
                if led == Led.WHITE and self._desired_led != Led.WHITE:
                    self._desired_led = Led.WHITE
                self._current_led = led
            self._send_frame(led)
            self._poll_acks()
            return led
        except Exception as exc:
            self._record_error("Heartbeat step failed; forcing WHITE", exc)
            return Led.WHITE

    def _heartbeat_loop(self) -> None:
        next_tick = float(self._clock())
        while not self._stop_event.is_set():
            self.step()
            next_tick += self._heartbeat_period_s
            now = float(self._clock())
            sleep_s = next_tick - now
            if sleep_s <= 0.0:
                next_tick = now
                sleep_s = 0.0
            if sleep_s > 0.0:
                self._stop_event.wait(timeout=sleep_s)

    @property
    def current_led(self) -> Led:
        with self._lock:
            return self._compute_effective_led_locked(float(self._clock()))

    def stats(self) -> DriverOutputStats:
        """Return a thread-safe snapshot of counters and RTT stats."""
        with self._lock:
            now = float(self._clock())
            rtt = self._rtt_stats.stats()
            age_ms = (
                None
                if self._last_decision_t is None
                else max(0.0, (now - self._last_decision_t) * 1000.0)
            )
            current = self._compute_effective_led_locked(now)
            return DriverOutputStats(
                frames_sent=self._frames_sent,
                acks_received=self._acks_received,
                ack_rtt_min_ms=rtt.min_ms,
                ack_rtt_mean_ms=rtt.mean_ms,
                ack_rtt_p95_ms=rtt.p95_ms,
                invalid_replies=self._invalid_replies,
                send_failures=self._send_failures,
                errors=self._errors,
                current_led=current,
                seq=self._seq,
                is_connected=bool(self.transport.is_connected),
                link_label=self.transport.link_label,
                last_decision_age_ms=age_ms,
            )


def _code_to_decision(code: str) -> Decision:
    cleaned = code.strip().upper()
    mapping = {
        "G": Decision.SAFE,
        "GREEN": Decision.SAFE,
        "SAFE": Decision.SAFE,
        "R": Decision.UNSAFE,
        "RED": Decision.UNSAFE,
        "UNSAFE": Decision.UNSAFE,
        "W": Decision.UNCERTAIN,
        "WHITE": Decision.UNCERTAIN,
        "UNCERTAIN": Decision.UNCERTAIN,
    }
    if cleaned not in mapping:
        if cleaned in CODE_TO_LED:
            led = CODE_TO_LED[cleaned]
            return {Led.GREEN: Decision.SAFE, Led.RED: Decision.UNSAFE, Led.WHITE: Decision.UNCERTAIN}[led]
        raise ValueError(f"Unknown sequence token {code!r} (expected G, R, or W)")
    return mapping[cleaned]


def output_test_command(
    *,
    cfg: SovaConfig,
    transport_kind: str = "loopback",
    sequence: str = "G,R,W,G",
    hold_s: float = 2.0,
    port: str | None = None,
    headless: bool = False,
) -> int:
    """Run the `python -m sova output-test` CLI command."""
    if hold_s <= 0.0:
        logger.error("--hold must be > 0, got %s", hold_s)
        return 2
    tokens = [tok.strip() for tok in sequence.split(",") if tok.strip()]
    if not tokens:
        logger.error("--sequence must contain at least one token (G, R, or W)")
        return 2
    try:
        decisions = [_code_to_decision(tok) for tok in tokens]
    except ValueError as exc:
        logger.error("%s", exc)
        return 2

    target_port = port if port is not None else cfg.m5.port
    transport = create_transport(
        transport_kind,
        port=target_port,
        baud=cfg.m5.baud,
        esp32_timeout_ms=cfg.m5.esp32_timeout_ms,
    )
    sim = transport.sim if isinstance(transport, LoopbackTransport) else None
    display = VirtualLedDisplay(headless=headless)
    driver = DriverOutput(cfg, transport=transport, auto_start=True)

    # Refresh decisions faster than m4.stale_s so intended test states stay active.
    refresh_s = min(0.05, max(0.01, cfg.m4.stale_s * 0.25))
    aborted = False

    try:
        print(
            f"SOVA M5 output-test: transport={transport_kind} sequence={','.join(tokens)} "
            f"hold={hold_s:.2f}s heartbeat={cfg.m5.heartbeat_hz}Hz timeout={cfg.m5.esp32_timeout_ms}ms"
        )
        for idx, decision in enumerate(decisions, start=1):
            label = DECISION_TO_LED[decision].value
            print(f"[{idx}/{len(decisions)}] Command -> {label} ({decision.value}) for {hold_s:.2f}s")
            end_t = time.monotonic() + hold_s
            while time.monotonic() < end_t:
                driver.send_decision(decision)
                snap = driver.stats()
                shown_led = sim.current_led if sim is not None else snap.current_led
                age_ms = sim.last_valid_age_ms if sim is not None else snap.last_decision_age_ms
                keep_going = display.show(
                    shown_led,
                    last_cmd_age_ms=age_ms,
                    link_status=snap.link_label,
                    frames_sent=snap.frames_sent,
                    acks_received=snap.acks_received,
                    note=f"Step {idx}/{len(decisions)} (q to quit)",
                    wait_ms=max(1, int(refresh_s * 1000)),
                )
                if not keep_going:
                    aborted = True
                    break
                if headless:
                    time.sleep(refresh_s)
            if aborted:
                break

        # Stop sending WITHOUT transmitting a final W so timeout-to-WHITE is genuinely exercised.
        driver.stop(send_white=False)
        snap = driver.stats()
        if sim is not None and not aborted:
            wait_s = (cfg.m5.esp32_timeout_ms / 1000.0) + 0.08
            timeout_start = time.monotonic()
            reverted_at_ms: float | None = None
            while time.monotonic() - timeout_start < wait_s:
                shown_led = sim.current_led
                elapsed_ms = (time.monotonic() - timeout_start) * 1000.0
                if shown_led == Led.WHITE and reverted_at_ms is None:
                    reverted_at_ms = elapsed_ms
                display.show(
                    shown_led,
                    last_cmd_age_ms=sim.last_valid_age_ms,
                    link_status=snap.link_label,
                    frames_sent=snap.frames_sent,
                    acks_received=snap.acks_received,
                    note="Timeout check (sending stopped)",
                    wait_ms=20,
                )
                if headless:
                    time.sleep(0.02)
            print(
                f"Timeout check: sim_led={sim.current_led.value} "
                f"timed_out={sim.timed_out} "
                f"reverted_at_ms={reverted_at_ms if reverted_at_ms is not None else 'N/A'}"
            )

        print(
            f"Summary: sent={snap.frames_sent} acks={snap.acks_received} "
            f"invalid_replies={snap.invalid_replies} send_failures={snap.send_failures} "
            f"errors={snap.errors} rtt_ms(min/mean/p95)="
            f"{snap.ack_rtt_min_ms:.2f}/{snap.ack_rtt_mean_ms:.2f}/{snap.ack_rtt_p95_ms:.2f}"
        )
        return 0
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        return 0
    finally:
        driver.stop(send_white=False)
        display.close()
        transport.close()
