"""Tests for FrameSource implementations, FileSource modes, and drop-oldest buffering."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from sova.config import load_config
from sova.io.sources import (
    CameraSource,
    FileSource,
    LatestFrameBuffer,
    StreamSource,
    _ThreadedLiveSource,
    create_source,
)
from sova.types import FramePacket


def make_synthetic_video(
    path: Path,
    *,
    width: int = 320,
    height: int = 240,
    fps: float = 20.0,
    n_frames: int = 12,
) -> Path:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    assert writer.isOpened()
    try:
        for i in range(n_frames):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            frame[:, :, 0] = (i * 20) % 256
            cv2.rectangle(frame, (10 + i * 10, 40), (50 + i * 10, 100), (0, 255, 0), -1)
            writer.write(frame)
    finally:
        writer.release()
    return path


def test_file_source_deterministic_mode_and_frame_id_continuity(tmp_path: Path) -> None:
    video = make_synthetic_video(tmp_path / "syn.mp4", fps=25.0, n_frames=10)
    sleeps: list[float] = []
    with FileSource(video, mode="deterministic", sleeper=sleeps.append) as src:
        props = src.properties()
        assert props.width == 320
        assert props.height == 240
        assert props.fps == pytest.approx(25.0)
        assert props.is_live is False

        packets = []
        while (pkt := src.read()) is not None:
            packets.append(pkt)

    assert len(packets) == 10
    assert [p.frame_id for p in packets] == list(range(10))
    for i, pkt in enumerate(packets):
        assert pkt.t == pytest.approx(i / 25.0)
        assert pkt.image.shape == (240, 320, 3)
        assert pkt.image.dtype == np.uint8
    assert sleeps == []


def test_file_source_realtime_mode_pacing_with_speed(tmp_path: Path) -> None:
    video = make_synthetic_video(tmp_path / "rt.mp4", fps=10.0, n_frames=4)
    now = [100.0]
    sleeps: list[float] = []

    def fake_clock() -> float:
        return now[0]

    def fake_sleep(dt: float) -> None:
        sleeps.append(dt)
        now[0] += dt

    with FileSource(video, mode="realtime", speed=2.0, clock=fake_clock, sleeper=fake_sleep) as src:
        packets = []
        while (pkt := src.read()) is not None:
            packets.append(pkt)

    assert [p.frame_id for p in packets] == [0, 1, 2, 3]
    # At 10 fps and 2.0x speed, inter-frame delay should be 0.05 s for frames 1, 2, 3.
    assert len(sleeps) == 3
    for dt in sleeps:
        assert dt == pytest.approx(0.05)


def test_file_source_missing_raises(tmp_path: Path) -> None:
    src = FileSource(tmp_path / "does_not_exist.mp4")
    with pytest.raises(FileNotFoundError):
        src.open()


def test_latest_frame_buffer_drop_oldest() -> None:
    buf = LatestFrameBuffer(maxlen=2)
    img = np.zeros((16, 16, 3), dtype=np.uint8)
    for fid in range(5):
        assert buf.put(FramePacket(frame_id=fid, t=float(fid), image=img, source_id="fake"))

    assert buf.dropped_count == 3
    assert buf.qsize() == 2
    p1 = buf.get(timeout=0.1)
    p2 = buf.get(timeout=0.1)
    assert p1 is not None and p1.frame_id == 3
    assert p2 is not None and p2.frame_id == 4


class _FakeCapture:
    def __init__(self, total_frames: int = 8, delay_s: float = 0.005) -> None:
        self._total = total_frames
        self._idx = 0
        self._delay_s = delay_s
        self.released = False

    def isOpened(self) -> bool:
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._idx >= self._total:
            return False, None
        img = np.full((32, 48, 3), self._idx, dtype=np.uint8)
        self._idx += 1
        time.sleep(self._delay_s)
        return True, img

    def get(self, prop: int) -> float:
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return 48.0
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return 32.0
        if prop == cv2.CAP_PROP_FPS:
            return 30.0
        return 0.0

    def release(self) -> None:
        self.released = True


class _FakeLiveSource(_ThreadedLiveSource):
    def __init__(self, cap: _FakeCapture, queue_size: int = 2) -> None:
        self._fake_cap = cap
        super().__init__(
            queue_size=queue_size,
            read_timeout_s=0.5,
            max_consecutive_failures=2,
            source_id="fake-live",
        )

    def _open_capture(self) -> tuple[_FakeCapture, str]:  # type: ignore[override]
        return self._fake_cap, "FAKE"


def test_threaded_live_source_drop_oldest_with_slow_consumer() -> None:
    cap = _FakeCapture(total_frames=20, delay_s=0.002)
    with _FakeLiveSource(cap, queue_size=2) as src:
        # Simulate a slow consumer so the reader thread outruns it and drops old frames.
        time.sleep(0.08)
        first = src.read()
        assert first is not None
        assert src.dropped_frames > 0
        assert first.frame_id > 0

        # Drain until disconnect returns None cleanly.
        prev_id = first.frame_id
        prev_t = first.t
        while (pkt := src.read()) is not None:
            assert pkt.frame_id > prev_id
            assert pkt.t >= prev_t
            prev_id = pkt.frame_id
            prev_t = pkt.t

    assert cap.released is True


def test_create_source_dispatch() -> None:
    cfg = load_config()
    assert isinstance(create_source(0, cfg), CameraSource)
    assert isinstance(create_source("1", cfg), CameraSource)
    assert isinstance(create_source("rtsp://example/stream", cfg), StreamSource)
    assert isinstance(create_source("http://192.168.1.2:8080/video", cfg), StreamSource)
    assert isinstance(create_source("data/raw/sample.mp4", cfg, mode="deterministic"), FileSource)
