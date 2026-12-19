"""Video + frame-timestamp recorder (`<name>.mp4` + `<name>.frames.jsonl`)."""

from __future__ import annotations

import errno
import json
import logging
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import cv2

from sova.config import SovaConfig
from sova.io.sources import FrameSource, create_source
from sova.pipeline.hud import ACTION_QUIT, draw_fps_latency, draw_recording_indicator, handle_hud_key
from sova.timing import FpsMeter
from sova.types import FramePacket

logger = logging.getLogger("sova.io.recorder")

_DEFAULT_MIN_FREE_BYTES = 50 * 1024 * 1024  # 50 MiB safety floor
_DISK_CHECK_EVERY_N_FRAMES = 30


class DiskFullError(OSError):
    """Raised when free disk space drops below the configured safety threshold."""


@dataclass(frozen=True)
class RecordResult:
    video_path: Path
    frames_path: Path
    frames_written: int
    elapsed_s: float
    stopped_reason: str  # user_quit | interrupt | eof_or_disconnect | disk_full | max_frames | max_seconds | write_error


def normalize_output_prefix(out: str | Path) -> Path:
    """Strip a trailing video suffix (e.g. .mp4) so <prefix>.mp4 and <prefix>.frames.jsonl match."""
    path = Path(out)
    if path.suffix.lower() in {".mp4", ".avi", ".mkv"}:
        return path.with_suffix("")
    return path


def _free_bytes(directory: Path) -> int:
    target = directory if directory.exists() else directory.parent
    return shutil.disk_usage(target).free


class Recorder:
    """Writes FramePackets to `<prefix>.mp4` and `<prefix>.frames.jsonl`."""

    def __init__(
        self,
        out_prefix: str | Path,
        *,
        fps: float,
        frame_size: tuple[int, int],
        codec: str = "mp4v",
        min_free_bytes: int = _DEFAULT_MIN_FREE_BYTES,
        disk_usage_fn: Callable[[Path], int] | None = None,
    ) -> None:
        self.prefix = normalize_output_prefix(out_prefix)
        self.video_path = Path(f"{self.prefix}.mp4")
        self.frames_path = Path(f"{self.prefix}.frames.jsonl")
        self.fps = float(fps) if fps > 0.0 else 30.0
        self.frame_size = (int(frame_size[0]), int(frame_size[1]))
        self.codec = codec
        self.min_free_bytes = int(min_free_bytes)
        self._disk_usage_fn = disk_usage_fn or _free_bytes

        self._writer: cv2.VideoWriter | None = None
        self._fh: Any = None
        self._frames_written: int = 0
        self._closed: bool = False

    def open(self) -> None:
        self.video_path.parent.mkdir(parents=True, exist_ok=True)
        self._check_disk_space()

        fourcc = cv2.VideoWriter_fourcc(*self.codec)
        writer = cv2.VideoWriter(str(self.video_path), fourcc, self.fps, self.frame_size)
        if not writer.isOpened():
            writer.release()
            raise RuntimeError(
                f"Failed to open VideoWriter for {self.video_path} "
                f"(codec={self.codec}, fps={self.fps}, size={self.frame_size})"
            )
        self._writer = writer
        self._fh = self.frames_path.open("w", encoding="utf-8")
        self._frames_written = 0
        self._closed = False

    def _check_disk_space(self) -> None:
        if self.min_free_bytes <= 0:
            return
        free = self._disk_usage_fn(self.video_path.parent)
        if free < self.min_free_bytes:
            raise DiskFullError(
                errno.ENOSPC,
                f"Low disk space ({free / (1024**2):.1f} MiB free < "
                f"{self.min_free_bytes / (1024**2):.1f} MiB minimum)",
            )

    def write(self, packet: FramePacket) -> None:
        if self._closed or self._writer is None or self._fh is None:
            raise RuntimeError("Recorder is not open")

        if self._frames_written % _DISK_CHECK_EVERY_N_FRAMES == 0:
            self._check_disk_space()

        frame = packet.image
        h, w = frame.shape[:2]
        if (w, h) != self.frame_size:
            frame = cv2.resize(frame, self.frame_size)

        self._writer.write(frame)
        rec = {"frame_id": int(packet.frame_id), "t": float(packet.t)}
        self._fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
        self._frames_written += 1

    @property
    def frames_written(self) -> int:
        return self._frames_written

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._writer is not None:
            try:
                self._writer.release()
            except Exception as exc:
                logger.warning("Error releasing VideoWriter: %s", exc)
            self._writer = None
        if self._fh is not None:
            try:
                self._fh.flush()
                os.fsync(self._fh.fileno())
            except Exception:
                pass
            try:
                self._fh.close()
            except Exception as exc:
                logger.warning("Error closing frames JSONL: %s", exc)
            self._fh = None

    def __enter__(self) -> Recorder:
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def record_stream(
    source: FrameSource,
    out_prefix: str | Path,
    *,
    show: bool = True,
    window_name: str = "SOVA Record",
    max_frames: int | None = None,
    max_seconds: float | None = None,
    min_free_bytes: int = _DEFAULT_MIN_FREE_BYTES,
    disk_usage_fn: Callable[[Path], int] | None = None,
) -> RecordResult:
    """Record frames from an opened or unopened FrameSource cleanly."""
    owns_open = False
    try:
        props = source.properties()
    except RuntimeError:
        source.open()
        owns_open = True
        props = source.properties()

    prefix = normalize_output_prefix(out_prefix)
    video_path = Path(f"{prefix}.mp4")
    frames_path = Path(f"{prefix}.frames.jsonl")
    recorder: Recorder | None = None
    fps_meter = FpsMeter(window_size=60)
    start_t = time.monotonic()
    stopped_reason = "eof_or_disconnect"

    try:
        while True:
            if max_frames is not None and (recorder.frames_written if recorder else 0) >= max_frames:
                stopped_reason = "max_frames"
                break
            elapsed = time.monotonic() - start_t
            if max_seconds is not None and elapsed >= max_seconds:
                stopped_reason = "max_seconds"
                break

            packet = source.read()
            if packet is None:
                stopped_reason = "eof_or_disconnect"
                logger.warning("Source returned no frame; stopping recording safely.")
                break

            if recorder is None:
                h, w = packet.image.shape[:2]
                recorder = Recorder(
                    prefix,
                    fps=props.fps,
                    frame_size=(w, h),
                    min_free_bytes=min_free_bytes,
                    disk_usage_fn=disk_usage_fn,
                )
                recorder.open()

            try:
                recorder.write(packet)
            except DiskFullError as exc:
                logger.error("Stopping recording due to low disk space: %s", exc)
                stopped_reason = "disk_full"
                break
            except OSError as exc:
                if exc.errno == errno.ENOSPC:
                    logger.error("Disk full while writing recording: %s", exc)
                    stopped_reason = "disk_full"
                else:
                    logger.error("I/O error while writing recording: %s", exc)
                    stopped_reason = "write_error"
                break

            fps = fps_meter.tick()
            if show:
                canvas = packet.image.copy()
                draw_fps_latency(
                    canvas,
                    fps,
                    extra_lines=[
                        f"Source: {props.source_id}",
                        f"File: {recorder.video_path.name}",
                        f"Drops: {source.dropped_frames}",
                        "Keys: q=stop  s=snapshot",
                    ],
                )
                blink_on = int((time.monotonic() - start_t) * 2.0) % 2 == 0
                draw_recording_indicator(
                    canvas,
                    elapsed_s=time.monotonic() - start_t,
                    frames=recorder.frames_written,
                    blink_on=blink_on,
                )
                cv2.imshow(window_name, canvas)
                action, saved = handle_hud_key(
                    cv2.waitKey(1),
                    frame=canvas,
                    prefix="record",
                )
                if saved is not None:
                    logger.info("Saved snapshot: %s", saved)
                if action == ACTION_QUIT:
                    stopped_reason = "user_quit"
                    break
    except KeyboardInterrupt:
        logger.info("Recording interrupted by user (Ctrl+C); finalizing files.")
        stopped_reason = "interrupt"
    finally:
        if recorder is not None:
            recorder.close()
        if show:
            try:
                cv2.destroyWindow(window_name)
            except cv2.error:
                pass
        if owns_open:
            source.close()

    frames_written = recorder.frames_written if recorder is not None else 0
    return RecordResult(
        video_path=video_path,
        frames_path=frames_path,
        frames_written=frames_written,
        elapsed_s=max(0.0, time.monotonic() - start_t),
        stopped_reason=stopped_reason,
    )


def record_command(
    source_spec: str,
    out_prefix: str,
    cfg: SovaConfig,
    *,
    show: bool = True,
    max_frames: int | None = None,
    max_seconds: float | None = None,
    min_free_mb: float = 50.0,
) -> int:
    """CLI handler for `python -m sova record`."""
    try:
        src = create_source(source_spec, cfg, mode="realtime")
        with src:
            result = record_stream(
                src,
                out_prefix,
                show=show,
                max_frames=max_frames,
                max_seconds=max_seconds,
                min_free_bytes=int(max(0.0, min_free_mb) * 1024 * 1024),
            )
    except DiskFullError as exc:
        logger.error("Cannot start recording: %s", exc)
        return 1
    except Exception as exc:
        logger.error("Recording failed: %s", exc)
        return 1

    print(
        f"Recorded {result.frames_written} frames in {result.elapsed_s:.2f}s "
        f"(reason={result.stopped_reason})\n"
        f"  video:  {result.video_path}\n"
        f"  frames: {result.frames_path}"
    )
    if result.stopped_reason in {"disk_full", "write_error"}:
        return 1
    return 0
