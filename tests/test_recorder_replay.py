"""Tests for Recorder round trip, error handling, and replay CLI."""

from __future__ import annotations

import errno
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from sova.cli import main
from sova.io.recorder import Recorder, record_stream
from sova.io.sources import FileSource, FrameSource, SourceProperties
from sova.types import FramePacket


def _write_synthetic(path: Path, n_frames: int = 8, fps: float = 20.0) -> Path:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (320, 240))
    assert writer.isOpened()
    try:
        for i in range(n_frames):
            img = np.full((240, 320, 3), (i * 25) % 256, dtype=np.uint8)
            cv2.putText(img, str(i), (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 2)
            writer.write(img)
    finally:
        writer.release()
    return path


def test_recorder_round_trip(tmp_path: Path) -> None:
    input_video = _write_synthetic(tmp_path / "in.mp4", n_frames=10, fps=20.0)
    out_prefix = tmp_path / "out_clip"

    with FileSource(input_video, mode="deterministic") as src:
        res = record_stream(src, out_prefix, show=False)

    assert res.stopped_reason == "eof_or_disconnect"
    assert res.frames_written == 10
    assert res.video_path == tmp_path / "out_clip.mp4"
    assert res.frames_path == tmp_path / "out_clip.frames.jsonl"
    assert res.video_path.is_file()
    assert res.frames_path.is_file()

    lines = [
        json.loads(ln)
        for ln in res.frames_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(lines) == 10
    assert [row["frame_id"] for row in lines] == list(range(10))
    assert all(lines[i]["t"] == pytest.approx(i / 20.0) for i in range(10))

    # Verify the written mp4 opens and yields the same frame count via FileSource.
    with FileSource(res.video_path, mode="deterministic") as replay_src:
        count = 0
        while replay_src.read() is not None:
            count += 1
    assert count == 10


def test_recorder_handles_disk_full_without_corrupting(tmp_path: Path) -> None:
    input_video = _write_synthetic(tmp_path / "in.mp4", n_frames=40, fps=20.0)
    calls = [0]

    def fake_free_bytes(_dir: Path) -> int:
        calls[0] += 1
        # Enough space on open (call 1) and frame 0 (call 2), then simulate disk full on frame 30 (call 3).
        return 200 * 1024 * 1024 if calls[0] <= 2 else 1024

    with FileSource(input_video, mode="deterministic") as src:
        res = record_stream(
            src,
            tmp_path / "low_disk",
            show=False,
            min_free_bytes=50 * 1024 * 1024,
            disk_usage_fn=fake_free_bytes,
        )

    assert res.stopped_reason == "disk_full"
    assert res.frames_written == 30
    assert res.video_path.is_file()
    # Finalized mp4 must still be readable.
    with FileSource(res.video_path, mode="deterministic") as check_src:
        assert check_src.read() is not None


class _DisconnectingSource(FrameSource):
    def __init__(self, n_frames: int = 5) -> None:
        self._n = n_frames
        self._i = 0

    def open(self) -> None:
        pass

    def read(self) -> FramePacket | None:
        if self._i >= self._n:
            return None
        img = np.zeros((120, 160, 3), dtype=np.uint8)
        pkt = FramePacket(frame_id=self._i, t=self._i / 10.0, image=img, source_id="disc")
        self._i += 1
        return pkt

    def close(self) -> None:
        pass

    def properties(self) -> SourceProperties:
        return SourceProperties(160, 120, 10.0, None, True, "disc", "FAKE")


def test_recorder_handles_camera_disconnect(tmp_path: Path) -> None:
    res = record_stream(_DisconnectingSource(n_frames=5), tmp_path / "disc", show=False)
    assert res.stopped_reason == "eof_or_disconnect"
    assert res.frames_written == 5
    lines = res.frames_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 5
    with FileSource(res.video_path, mode="deterministic") as check_src:
        read_back = 0
        while check_src.read() is not None:
            read_back += 1
    assert read_back == 5


def test_recorder_write_enospc(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rec = Recorder(tmp_path / "enospc", fps=10.0, frame_size=(64, 64), min_free_bytes=0)
    rec.open()
    pkt = FramePacket(
        frame_id=0,
        t=0.0,
        image=np.zeros((64, 64, 3), dtype=np.uint8),
        source_id="fake",
    )

    def fail_write(_line: str) -> int:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(rec._fh, "write", fail_write)
    with pytest.raises(OSError):
        rec.write(pkt)
    rec.close()


def test_cli_record_and_replay_headless(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src_video = _write_synthetic(tmp_path / "src.mp4", n_frames=6, fps=15.0)
    out_prefix = tmp_path / "cli_rec"

    rc_rec = main(["record", "--source", str(src_video), "--out", str(out_prefix), "--no-show"])
    assert rc_rec == 0
    assert (tmp_path / "cli_rec.mp4").is_file()
    assert (tmp_path / "cli_rec.frames.jsonl").is_file()

    rc_rep = main(["replay", str(tmp_path / "cli_rec.mp4"), "--deterministic"])
    out = capsys.readouterr().out
    assert rc_rep == 0
    assert "Replayed 6 frames" in out
