"""Video replay tool using the exact same FrameSource interface as live mode."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Mapping

import cv2

from sova.config import SovaConfig
from sova.io.sources import FrameSource, create_source
from sova.pipeline.hud import (
    ACTION_PAUSE,
    ACTION_QUIT,
    ACTION_STEP,
    COLOR_WHITE,
    draw_fps_latency,
    draw_state_banner,
    handle_hud_key,
)
from sova.timing import FpsMeter, StageTimers, TimingStats
from sova.types import FramePacket

logger = logging.getLogger("sova.io.replay")


@dataclass(frozen=True)
class ReplaySummary:
    frames: int
    fps: float
    stage_stats: Mapping[str, TimingStats]


def _render_frame(
    packet: FramePacket,
    *,
    fps: float,
    latency_ms: float,
    stage_stats: Mapping[str, TimingStats],
    mode_label: str,
    paused: bool,
) -> "cv2.typing.MatLike":
    canvas = packet.image.copy()
    status = "PAUSED" if paused else "PLAYING"
    draw_fps_latency(
        canvas,
        fps,
        latency_ms=latency_ms,
        stage_stats=stage_stats,
        extra_lines=[
            f"Frame: {packet.frame_id}  t={packet.t:.3f}s  [{status}]",
            f"Mode: {mode_label}",
            "Keys: q=quit  space=pause  .=step  s=snapshot",
        ],
    )
    draw_state_banner(
        canvas,
        label="UNCERTAIN",
        color=COLOR_WHITE,
        subtitle="REPLAY PREVIEW - DECISION MODULE NOT ACTIVE",
    )
    return canvas


def replay_source(
    source: FrameSource,
    *,
    show: bool = False,
    window_name: str = "SOVA Replay",
    max_frames: int | None = None,
    mode_label: str = "realtime",
) -> ReplaySummary:
    """Iterate through a FrameSource with optional OpenCV HUD and controls."""
    owns_open = False
    try:
        source.properties()
    except RuntimeError:
        source.open()
        owns_open = True

    timers = StageTimers(window_size=120)
    fps_meter = FpsMeter(window_size=60)
    frames = 0
    paused = False
    last_packet: FramePacket | None = None
    last_canvas = None
    last_read_ms = 0.0

    try:
        while True:
            if not paused or last_packet is None:
                if max_frames is not None and frames >= max_frames:
                    break
                with timers.time("read") as t_read:
                    packet = source.read()
                if packet is None:
                    break
                last_read_ms = t_read.elapsed_ms
                last_packet = packet
                frames += 1
                fps_meter.tick()

            if show and last_packet is not None:
                with timers.time("hud"):
                    last_canvas = _render_frame(
                        last_packet,
                        fps=fps_meter.fps,
                        latency_ms=last_read_ms,
                        stage_stats=timers.summary(),
                        mode_label=mode_label,
                        paused=paused,
                    )
                    cv2.imshow(window_name, last_canvas)

                wait_ms = 30 if paused else 1
                action, saved = handle_hud_key(
                    cv2.waitKey(wait_ms),
                    frame=last_canvas,
                    prefix="replay",
                )
                if saved is not None:
                    logger.info("Saved snapshot: %s", saved)
                if action == ACTION_QUIT:
                    break
                if action == ACTION_PAUSE:
                    paused = not paused
                elif action == ACTION_STEP:
                    paused = True
                    if max_frames is not None and frames >= max_frames:
                        break
                    with timers.time("read") as t_read:
                        step_pkt = source.read()
                    if step_pkt is None:
                        break
                    last_read_ms = t_read.elapsed_ms
                    last_packet = step_pkt
                    frames += 1
                    fps_meter.tick()
    except KeyboardInterrupt:
        logger.info("Replay interrupted by user.")
    finally:
        if show:
            try:
                cv2.destroyWindow(window_name)
            except cv2.error:
                pass
        if owns_open:
            source.close()

    return ReplaySummary(frames=frames, fps=fps_meter.fps, stage_stats=timers.summary())


def replay_command(
    video: str,
    cfg: SovaConfig,
    *,
    show: bool = False,
    deterministic: bool = False,
    speed: float = 1.0,
    max_frames: int | None = None,
) -> int:
    """CLI handler for `python -m sova replay`."""
    mode = "deterministic" if deterministic else "realtime"
    mode_label = mode if deterministic else f"{mode} ({speed:.2f}x)"
    try:
        src = create_source(video, cfg, mode=mode, speed=speed)
        with src:
            summary = replay_source(
                src,
                show=show,
                mode_label=mode_label,
                max_frames=max_frames,
            )
    except Exception as exc:
        logger.error("Replay failed: %s", exc)
        return 1

    print(f"Replayed {summary.frames} frames ({mode_label}), avg FPS={summary.fps:.1f}")
    for name, st in summary.stage_stats.items():
        print(
            f"  {name}: mean={st.mean_ms:.2f} ms, p50={st.p50_ms:.2f} ms, "
            f"p95={st.p95_ms:.2f} ms (n={st.count})"
        )
    return 0
