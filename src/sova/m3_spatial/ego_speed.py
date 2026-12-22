"""Ego-vehicle speed providers: manual, CSV file, optional NMEA GPS, and null.

All providers return ``sova.types.EgoSpeed(mps, t, source, valid)`` and mark
``valid=False`` whenever the measurement is missing or older than
``config.m3.ego_speed.stale_s``. Hardware/serial failures never raise.
"""

from __future__ import annotations

import csv
import logging
import math
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from sova.config import EgoSpeedConfig
from sova.types import EgoSpeed

logger = logging.getLogger(__name__)

_KNOTS_TO_MPS = 0.514444
_KMH_TO_MPS = 1.0 / 3.6


def verify_nmea_checksum(sentence: str) -> bool:
    """Return True if an NMEA sentence has a valid XOR checksum after ``'*'``."""
    s = sentence.strip()
    if not s.startswith("$") or "*" not in s:
        return False
    body, _, tail = s[1:].partition("*")
    if len(tail) < 2:
        return False
    try:
        expected = int(tail[:2], 16)
    except ValueError:
        return False
    calc = 0
    for ch in body:
        calc ^= ord(ch)
    return calc == expected


def parse_nmea_speed_mps(sentence: str) -> float | None:
    """Parse speed (m/s) from ``$GPRMC``/``$GNRMC`` or ``$GPVTG``/``$GNVTG``.

    Returns ``None`` on invalid checksum, void fix, or unrecognized sentence.
    """
    s = sentence.strip()
    if not verify_nmea_checksum(s):
        return None
    body = s[1:].split("*", 1)[0]
    parts = body.split(",")
    if not parts:
        return None
    talker_type = parts[0].upper()

    try:
        if talker_type in ("GPRMC", "GNRMC"):
            # $GPRMC,time,status(A/V),lat,N/S,lon,E/W,speed_knots,...
            if len(parts) < 8 or parts[2].upper() != "A" or not parts[7]:
                return None
            knots = float(parts[7])
            if not math.isfinite(knots) or knots < 0.0:
                return None
            return knots * _KNOTS_TO_MPS

        if talker_type in ("GPVTG", "GNVTG"):
            # $GPVTG,cog,T,mag,M,knots,N,kmh,K,...
            if len(parts) >= 8 and parts[7]:
                kmh = float(parts[7])
                if math.isfinite(kmh) and kmh >= 0.0:
                    return kmh * _KMH_TO_MPS
            if len(parts) >= 6 and parts[5]:
                knots = float(parts[5])
                if math.isfinite(knots) and knots >= 0.0:
                    return knots * _KNOTS_TO_MPS
            return None
    except ValueError:
        return None

    return None


class EgoSpeedProvider(ABC):
    """Abstract interface for ego-vehicle speed sources."""

    @abstractmethod
    def get(self, t: float) -> EgoSpeed:
        """Return the current :class:`EgoSpeed` at monotonic time ``t``."""

    def close(self) -> None:
        """Release any external resources (e.g. serial port)."""


class NullEgoSpeed(EgoSpeedProvider):
    """Returns invalid ego speed (safe fallback when speed is unknown)."""

    def get(self, t: float) -> EgoSpeed:
        return EgoSpeed(mps=None, t=float(t), source="none", valid=False)


class ManualEgoSpeed(EgoSpeedProvider):
    """Fixed or manually updated ego speed from config/operator."""

    def __init__(
        self,
        kmh: float,
        *,
        stale_s: float = 2.0,
        set_at_t: float | None = None,
        auto_refresh: bool = True,
    ) -> None:
        if not math.isfinite(kmh) or kmh < 0.0:
            raise ValueError(f"kmh must be finite and >= 0, got {kmh}")
        self._mps = float(kmh) * _KMH_TO_MPS
        self._stale_s = max(0.0, float(stale_s))
        self._last_t: float | None = set_at_t
        self._auto_refresh = bool(auto_refresh)

    def update(self, kmh: float, t: float) -> None:
        """Update the manual speed reading and refresh its timestamp."""
        if not math.isfinite(kmh) or kmh < 0.0:
            raise ValueError(f"kmh must be finite and >= 0, got {kmh}")
        self._mps = float(kmh) * _KMH_TO_MPS
        self._last_t = float(t)

    def get(self, t: float) -> EgoSpeed:
        now = float(t)
        if self._auto_refresh:
            self._last_t = now
            return EgoSpeed(mps=self._mps, t=now, source="manual", valid=True)
        if self._last_t is None:
            return EgoSpeed(mps=self._mps, t=now, source="manual", valid=False)
        age = now - self._last_t
        valid = 0.0 <= age <= self._stale_s
        return EgoSpeed(mps=self._mps, t=self._last_t, source="manual", valid=valid)


class FileEgoSpeed(EgoSpeedProvider):
    """Replays ego speed samples from a CSV file of ``(t, speed)``."""

    def __init__(self, csv_path: str | Path, *, stale_s: float = 2.0) -> None:
        self._path = Path(csv_path)
        self._stale_s = max(0.0, float(stale_s))
        self._samples: list[tuple[float, float]] = self._load_csv(self._path)

    @staticmethod
    def _load_csv(path: Path) -> list[tuple[float, float]]:
        if not path.is_file():
            logger.warning("Ego speed CSV not found: %s", path)
            return []
        samples: list[tuple[float, float]] = []
        with path.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.reader(fh))
        if not rows:
            return []

        header = [c.strip().lower() for c in rows[0]]
        has_header = False
        scale = 1.0
        t_idx, s_idx = 0, 1
        try:
            float(header[0])
            float(header[1])
        except (ValueError, IndexError):
            has_header = True
            for i, col in enumerate(header):
                if col in ("t", "time", "time_s", "timestamp"):
                    t_idx = i
                elif col in ("speed_kmh", "kmh"):
                    s_idx = i
                    scale = _KMH_TO_MPS
                elif col in ("speed_mps", "mps", "speed"):
                    s_idx = i
                    scale = 1.0

        data_rows = rows[1:] if has_header else rows
        for row in data_rows:
            if len(row) <= max(t_idx, s_idx):
                continue
            try:
                ts = float(row[t_idx].strip())
                sp = float(row[s_idx].strip()) * scale
            except ValueError:
                continue
            if math.isfinite(ts) and math.isfinite(sp) and sp >= 0.0:
                samples.append((ts, sp))
        samples.sort(key=lambda item: item[0])
        return samples

    def get(self, t: float) -> EgoSpeed:
        now = float(t)
        if not self._samples:
            return EgoSpeed(mps=None, t=now, source="file", valid=False)

        best: tuple[float, float] | None = None
        for ts, sp in self._samples:
            if ts <= now:
                best = (ts, sp)
            else:
                break
        if best is None:
            return EgoSpeed(mps=None, t=now, source="file", valid=False)

        sample_t, speed_mps = best
        valid = 0.0 <= (now - sample_t) <= self._stale_s
        return EgoSpeed(mps=speed_mps, t=sample_t, source="file", valid=valid)


class NMEAEgoSpeed(EgoSpeedProvider):
    """Optional serial GPS provider parsing ``$GPRMC``/``$GPVTG`` sentences.

    Gracefully returns ``valid=False`` if pyserial or the GPS port is absent.
    """

    def __init__(
        self,
        port: str,
        *,
        baud: int = 9600,
        stale_s: float = 2.0,
        timeout_s: float = 0.05,
        serial_obj: Any = None,
    ) -> None:
        self._port = str(port)
        self._baud = int(baud)
        self._stale_s = max(0.0, float(stale_s))
        self._timeout_s = float(timeout_s)
        self._ser: Any = serial_obj
        self._last_mps: float | None = None
        self._last_t: float | None = None
        self._open_attempted = serial_obj is not None

    def _ensure_open(self) -> bool:
        if self._ser is not None:
            return True
        if self._open_attempted:
            return False
        self._open_attempted = True
        if not self._port or self._port.lower() == "none":
            return False
        try:
            import serial  # type: ignore[import-untyped]

            if self._port.lower() == "auto":
                logger.info("NMEAEgoSpeed port='auto' skipped; specify explicit GPS serial port.")
                return False
            self._ser = serial.Serial(
                port=self._port,
                baudrate=self._baud,
                timeout=self._timeout_s,
            )
            return True
        except Exception as exc:
            logger.warning("GPS serial port %s unavailable: %s", self._port, exc)
            self._ser = None
            return False

    def ingest_line(self, line: str, t: float) -> bool:
        """Parse one NMEA sentence and update internal speed if valid."""
        speed_mps = parse_nmea_speed_mps(line)
        if speed_mps is None:
            return False
        self._last_mps = speed_mps
        self._last_t = float(t)
        return True

    def _poll_serial(self, t: float) -> None:
        if not self._ensure_open() or self._ser is None:
            return
        try:
            waiting = getattr(self._ser, "in_waiting", 0)
            max_reads = 8 if waiting == 0 else min(32, max(1, int(waiting)))
            for _ in range(max_reads):
                if getattr(self._ser, "in_waiting", 1) <= 0:
                    break
                raw = self._ser.readline()
                if not raw:
                    break
                line = raw.decode("ascii", errors="ignore").strip()
                if line:
                    self.ingest_line(line, t)
        except Exception as exc:
            logger.warning("Error reading GPS serial port %s: %s", self._port, exc)
            self.close()

    def get(self, t: float) -> EgoSpeed:
        now = float(t)
        self._poll_serial(now)
        if self._last_mps is None or self._last_t is None:
            return EgoSpeed(mps=None, t=now, source="gps", valid=False)
        age = now - self._last_t
        valid = 0.0 <= age <= self._stale_s
        return EgoSpeed(mps=self._last_mps, t=self._last_t, source="gps", valid=valid)

    def close(self) -> None:
        if self._ser is not None:
            try:
                self._ser.close()
            except Exception:
                pass
            self._ser = None


def create_ego_speed_provider(
    ego_cfg: EgoSpeedConfig,
    *,
    gps_port_override: str | None = None,
    file_path_override: str | None = None,
    manual_kmh_override: float | None = None,
) -> EgoSpeedProvider:
    """Construct the configured :class:`EgoSpeedProvider`."""
    mode = ego_cfg.mode.lower()
    if mode == "manual":
        kmh = ego_cfg.manual_kmh if manual_kmh_override is None else float(manual_kmh_override)
        return ManualEgoSpeed(kmh, stale_s=ego_cfg.stale_s, auto_refresh=True)
    if mode == "file":
        path = file_path_override if file_path_override is not None else ego_cfg.file_path
        return FileEgoSpeed(path, stale_s=ego_cfg.stale_s)
    if mode == "gps":
        port = gps_port_override if gps_port_override is not None else ego_cfg.serial_port
        return NMEAEgoSpeed(port, baud=ego_cfg.serial_baud, stale_s=ego_cfg.stale_s)
    return NullEgoSpeed()
