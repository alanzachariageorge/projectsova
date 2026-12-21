"""Unified frame input sources for live cameras, IP streams, and recorded files."""

from __future__ import annotations

import logging
import math
import sys
import threading
import time
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from sova.config import SourceConfig, SovaConfig
from sova.types import FramePacket

logger = logging.getLogger("sova.io.sources")

_STREAM_SCHEMES = ("rtsp://", "rtsps://", "http://", "https://")


@dataclass(frozen=True)
class SourceProperties:
    """Actual properties reported by an opened FrameSource."""

    width: int
    height: int
    fps: float
    frame_count: int | None
    is_live: bool
    source_id: str
    backend: str


class LatestFrameBuffer:
    """Thread-safe bounded queue keeping the latest frames (drop-oldest policy)."""

    def __init__(self, maxlen: int = 2) -> None:
        if maxlen < 1:
            raise ValueError(f"maxlen must be >= 1, got {maxlen}")
        self.maxlen = maxlen
        self._buf: deque[FramePacket] = deque()
        self._cond = threading.Condition()
        self._closed = False
        self.dropped_count: int = 0

    def put(self, packet: FramePacket) -> bool:
        """Enqueue packet, dropping the oldest entry if full. Returns False if closed."""
        with self._cond:
            if self._closed:
                return False
            while len(self._buf) >= self.maxlen:
                self._buf.popleft()
                self.dropped_count += 1
            self._buf.append(packet)
            self._cond.notify()
            return True

    def get(self, timeout: float | None = 1.0) -> FramePacket | None:
        """Pop the oldest retained packet, waiting up to timeout seconds."""
        with self._cond:
            if not self._buf and not self._closed:
                self._cond.wait(timeout=timeout)
            if self._buf:
                return self._buf.popleft()
            return None

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    def clear(self) -> None:
        with self._cond:
            self._buf.clear()

    def qsize(self) -> int:
        with self._cond:
            return len(self._buf)

    @property
    def is_closed(self) -> bool:
        with self._cond:
            return self._closed


def _sanitize_fps(raw_fps: float, fallback: float = 30.0) -> float:
    if not math.isfinite(raw_fps) or raw_fps <= 0.0:
        return float(fallback)
    return float(raw_fps)


class FrameSource(ABC):
    """Common interface for cameras, network streams, and recorded video files."""

    @abstractmethod
    def open(self) -> None:
        """Open the underlying video source."""

    @abstractmethod
    def read(self) -> FramePacket | None:
        """Return the next FramePacket, or None on EOF/stop/disconnect."""

    @abstractmethod
    def close(self) -> None:
        """Release all resources and stop any background threads."""

    @abstractmethod
    def properties(self) -> SourceProperties:
        """Return actual source properties."""

    @property
    def dropped_frames(self) -> int:
        return 0

    def __enter__(self) -> FrameSource:
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class FileSource(FrameSource):
    """Video file source with 'realtime' and 'deterministic' playback modes."""

    def __init__(
        self,
        path: str | Path,
        *,
        mode: str = "realtime",
        speed: float = 1.0,
        fallback_fps: float = 30.0,
        source_id: str | None = None,
        clock: Any = time.monotonic,
        sleeper: Any = time.sleep,
    ) -> None:
        if mode not in {"realtime", "deterministic"}:
            raise ValueError(f"mode must be 'realtime' or 'deterministic', got {mode!r}")
        if not math.isfinite(speed) or speed <= 0.0:
            raise ValueError(f"speed must be > 0, got {speed!r}")
        self.path = Path(path)
        self.mode = mode
        self.speed = float(speed)
        self.fallback_fps = float(fallback_fps)
        self.source_id = source_id or str(self.path)
        self._clock = clock
        self._sleeper = sleeper

        self._cap: cv2.VideoCapture | None = None
        self._props: SourceProperties | None = None
        self._frame_idx: int = 0
        self._start_wall: float | None = None

    def open(self) -> None:
        if not self.path.is_file():
            raise FileNotFoundError(f"Video file not found: {self.path}")
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Failed to open video file: {self.path}")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
        fps = _sanitize_fps(raw_fps, fallback=self.fallback_fps)
        raw_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_count = raw_count if raw_count > 0 else None

        self._cap = cap
        self._frame_idx = 0
        self._start_wall = None
        self._props = SourceProperties(
            width=width,
            height=height,
            fps=fps,
            frame_count=frame_count,
            is_live=False,
            source_id=self.source_id,
            backend="file",
        )
        logger.info(
            "Opened FileSource %s (%dx%d @ %.2f fps, frames=%s, mode=%s, speed=%.2fx)",
            self.path,
            width,
            height,
            fps,
            frame_count,
            self.mode,
            self.speed,
        )

    def read(self) -> FramePacket | None:
        if self._cap is None or self._props is None:
            raise RuntimeError("FileSource is not open")

        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None

        idx = self._frame_idx
        self._frame_idx += 1
        t_video = idx / self._props.fps

        if self.mode == "realtime":
            if self._start_wall is None:
                self._start_wall = self._clock()
            else:
                target_wall = self._start_wall + (t_video / self.speed)
                delay = target_wall - self._clock()
                if delay > 0.0:
                    self._sleeper(delay)

        return FramePacket(
            frame_id=idx,
            t=t_video,
            image=frame,
            source_id=self.source_id,
        )

    def skip_to_frame(self, target_idx: int) -> None:
        """Advance video position to ``target_idx`` to preserve 1x wall-clock playback."""
        if self._cap is None or self._props is None:
            raise RuntimeError("FileSource is not open")
        target = int(target_idx)
        if target <= self._frame_idx:
            return
        if self._props.frame_count is not None:
            target = min(target, self._props.frame_count)
        gap = target - self._frame_idx
        if gap <= 60:
            for _ in range(gap):
                if not self._cap.grab():
                    break
                self._frame_idx += 1
        else:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, float(target))
            self._frame_idx = target

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def properties(self) -> SourceProperties:
        if self._props is None:
            raise RuntimeError("FileSource is not open")
        return self._props


class _ThreadedLiveSource(FrameSource):
    """Base class for live video sources backed by a drop-oldest reader thread."""

    def __init__(
        self,
        *,
        queue_size: int = 2,
        read_timeout_s: float = 2.0,
        max_consecutive_failures: int = 10,
        source_id: str = "live",
        clock: Any = time.monotonic,
    ) -> None:
        self._buffer = LatestFrameBuffer(maxlen=queue_size)
        self._read_timeout_s = float(read_timeout_s)
        self._max_consecutive_failures = int(max_consecutive_failures)
        self.source_id = source_id
        self._clock = clock

        self._cap: cv2.VideoCapture | None = None
        self._props: SourceProperties | None = None
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._disconnected = threading.Event()
        self._frame_id: int = 0

    @abstractmethod
    def _open_capture(self) -> tuple[cv2.VideoCapture, str]:
        """Return an opened VideoCapture and backend name."""

    def _configure_capture(self, cap: cv2.VideoCapture) -> None:
        """Hook for subclasses to apply requested capture properties."""

    def open(self) -> None:
        cap, backend = self._open_capture()
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Failed to open live source {self.source_id} ({backend})")
        self._configure_capture(cap)

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = _sanitize_fps(float(cap.get(cv2.CAP_PROP_FPS)), fallback=30.0)

        self._cap = cap
        self._props = SourceProperties(
            width=width,
            height=height,
            fps=fps,
            frame_count=None,
            is_live=True,
            source_id=self.source_id,
            backend=backend,
        )
        self._frame_id = 0
        self._stop_event.clear()
        self._disconnected.clear()
        self._buffer = LatestFrameBuffer(maxlen=self._buffer.maxlen)

        self._thread = threading.Thread(
            target=self._reader_loop,
            name=f"sova-reader-{self.source_id}",
            daemon=True,
        )
        self._thread.start()

    def _reader_loop(self) -> None:
        failures = 0
        while not self._stop_event.is_set():
            cap = self._cap
            if cap is None:
                break
            try:
                ok, frame = cap.read()
            except Exception as exc:
                logger.warning("Capture read error on %s: %s", self.source_id, exc)
                ok, frame = False, None

            if not ok or frame is None:
                failures += 1
                if failures >= self._max_consecutive_failures:
                    logger.warning(
                        "Live source %s disconnected after %d consecutive failed reads",
                        self.source_id,
                        failures,
                    )
                    self._disconnected.set()
                    self._buffer.close()
                    break
                time.sleep(0.02)
                continue

            failures = 0
            t_capture = float(self._clock())
            packet = FramePacket(
                frame_id=self._frame_id,
                t=t_capture,
                image=frame,
                source_id=self.source_id,
            )
            self._frame_id += 1
            if not self._buffer.put(packet):
                break

    def read(self) -> FramePacket | None:
        if self._props is None:
            raise RuntimeError(f"Live source {self.source_id} is not open")
        pkt = self._buffer.get(timeout=self._read_timeout_s)
        if pkt is None and (self._disconnected.is_set() or self._stop_event.is_set()):
            return None
        return pkt

    @property
    def dropped_frames(self) -> int:
        return self._buffer.dropped_count

    @property
    def disconnected(self) -> bool:
        return self._disconnected.is_set()

    def close(self) -> None:
        self._stop_event.set()
        self._buffer.close()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

    def properties(self) -> SourceProperties:
        if self._props is None:
            raise RuntimeError(f"Live source {self.source_id} is not open")
        return self._props


def _windows_camera_backends() -> list[tuple[int, str]]:
    backends: list[tuple[int, str]] = []
    if hasattr(cv2, "CAP_DSHOW"):
        backends.append((int(cv2.CAP_DSHOW), "CAP_DSHOW"))
    if hasattr(cv2, "CAP_MSMF"):
        backends.append((int(cv2.CAP_MSMF), "CAP_MSMF"))
    backends.append((int(cv2.CAP_ANY), "CAP_ANY"))
    return backends


class CameraSource(_ThreadedLiveSource):
    """Local USB/UVC camera source using a background drop-oldest thread."""

    def __init__(
        self,
        index: int = 0,
        *,
        source_config: SourceConfig | None = None,
        queue_size: int = 2,
        read_timeout_s: float = 2.0,
        max_consecutive_failures: int = 10,
        source_id: str | None = None,
        clock: Any = time.monotonic,
    ) -> None:
        self.index = int(index)
        self.source_config = source_config
        super().__init__(
            queue_size=queue_size,
            read_timeout_s=read_timeout_s,
            max_consecutive_failures=max_consecutive_failures,
            source_id=source_id or f"camera:{self.index}",
            clock=clock,
        )

    def _open_capture(self) -> tuple[cv2.VideoCapture, str]:
        if sys.platform == "win32":
            attempts = _windows_camera_backends()
        else:
            attempts = [(int(cv2.CAP_ANY), "CAP_ANY")]

        last_err: str = "no backend opened"
        for api_pref, name in attempts:
            cap = cv2.VideoCapture(self.index, api_pref)
            if cap.isOpened():
                logger.info("Opened camera %d with backend %s", self.index, name)
                return cap, name
            cap.release()
            last_err = f"backend {name} failed"
            logger.debug("Camera %d: %s", self.index, last_err)

        raise RuntimeError(f"Could not open camera index {self.index} ({last_err})")

    def _configure_capture(self, cap: cv2.VideoCapture) -> None:
        if self.source_config is None:
            return
        req_w = int(self.source_config.width)
        req_h = int(self.source_config.height)
        req_fps = float(self.source_config.fps)

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, req_w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, req_h)
        cap.set(cv2.CAP_PROP_FPS, req_fps)
        if hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        got_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        got_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        got_fps = float(cap.get(cv2.CAP_PROP_FPS))
        logger.info(
            "Camera %d requested %dx%d @ %.1f fps, obtained %dx%d @ %.1f fps",
            self.index,
            req_w,
            req_h,
            req_fps,
            got_w,
            got_h,
            got_fps,
        )


class StreamSource(_ThreadedLiveSource):
    """Network stream source (RTSP/HTTP) for IP-camera phone apps."""

    def __init__(
        self,
        url: str,
        *,
        queue_size: int = 2,
        read_timeout_s: float = 3.0,
        max_consecutive_failures: int = 15,
        source_id: str | None = None,
        clock: Any = time.monotonic,
    ) -> None:
        self.url = url
        super().__init__(
            queue_size=queue_size,
            read_timeout_s=read_timeout_s,
            max_consecutive_failures=max_consecutive_failures,
            source_id=source_id or url,
            clock=clock,
        )

    def _open_capture(self) -> tuple[cv2.VideoCapture, str]:
        if hasattr(cv2, "CAP_FFMPEG"):
            cap = cv2.VideoCapture(self.url, int(cv2.CAP_FFMPEG))
            if cap.isOpened():
                return cap, "CAP_FFMPEG"
            cap.release()
        cap = cv2.VideoCapture(self.url)
        if cap.isOpened():
            return cap, "CAP_ANY"
        cap.release()
        raise RuntimeError(f"Could not open stream URL: {self.url}")

    def _configure_capture(self, cap: cv2.VideoCapture) -> None:
        if hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        got_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        got_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        got_fps = float(cap.get(cv2.CAP_PROP_FPS))
        logger.info("Opened StreamSource %s (%dx%d @ %.1f fps)", self.url, got_w, got_h, got_fps)


def is_stream_url(source: str) -> bool:
    return source.lower().startswith(_STREAM_SCHEMES)


def create_source(
    source: str | int,
    cfg: SovaConfig,
    *,
    mode: str = "realtime",
    speed: float = 1.0,
) -> FrameSource:
    """Resolve an index, stream URL, or file path into the matching FrameSource."""
    if isinstance(source, int):
        return CameraSource(
            index=source,
            source_config=cfg.source,
            queue_size=cfg.pipeline.queue_size,
        )

    text = str(source).strip()
    if text.isdigit():
        return CameraSource(
            index=int(text),
            source_config=cfg.source,
            queue_size=cfg.pipeline.queue_size,
        )
    if is_stream_url(text):
        return StreamSource(
            url=text,
            queue_size=cfg.pipeline.queue_size,
        )
    return FileSource(
        path=text,
        mode=mode,
        speed=speed,
        fallback_fps=float(cfg.source.fps),
    )
