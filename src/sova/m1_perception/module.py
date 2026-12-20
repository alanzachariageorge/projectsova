"""Public M1 entry point combining VehicleDetector and VehicleTracker."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from sova.config import SovaConfig
from sova.io.sources import create_source
from sova.logging_utils import EventLogger
from sova.m1_perception.detector import VehicleDetector
from sova.m1_perception.tracker import VehicleTracker
from sova.pipeline.hud import (
    ACTION_PAUSE,
    ACTION_QUIT,
    ACTION_STEP,
    COLOR_BLACK,
    COLOR_WHITE,
    draw_fps_latency,
    draw_state_banner,
    handle_hud_key,
)
from sova.timing import FpsMeter, RollingStats, StageTimers, TimingStats
from sova.types import FramePacket, M1Output, Track, TrackState

logger = logging.getLogger("sova.m1_perception.module")

_FONT = cv2.FONT_HERSHEY_SIMPLEX
_STATE_COLORS: dict[TrackState, tuple[int, int, int]] = {
    TrackState.confirmed: (80, 220, 80),
    TrackState.tentative: (0, 215, 255),
    TrackState.lost: (140, 140, 140),
}
_TRAIL_MAX_POINTS = 25


class VehiclePerception:
    """M1 Vehicle Perception and Tracking module (never raises from process())."""

    def __init__(
        self,
        cfg: SovaConfig,
        *,
        detector: VehicleDetector | None = None,
        tracker: VehicleTracker | None = None,
        timers: StageTimers | None = None,
        warmup: bool = True,
        auto_download: bool = True,
        bytetrack_yaml: str | Path | None = None,
    ) -> None:
        self.cfg = cfg
        self.timers = timers if timers is not None else StageTimers(window_size=120)
        self._m1_stats: RollingStats = self.timers.get("m1_total")

        self.detector = (
            detector
            if detector is not None
            else VehicleDetector(
                cfg.m1,
                timers=self.timers,
                warmup=warmup,
                auto_download=auto_download,
            )
        )
        self.tracker = (
            tracker
            if tracker is not None
            else VehicleTracker(
                cfg.m1,
                recent_lost_window_s=cfg.m3.recent_lost_window_s,
                min_track_hits=cfg.m3.min_track_hits,
                bytetrack_yaml=bytetrack_yaml,
                class_id_to_name=getattr(self.detector, "class_id_to_name", None),
            )
        )
        self.last_far_roi_rect: tuple[int, int, int, int] | None = None

    @property
    def latency_stats(self) -> TimingStats:
        return self._m1_stats.stats()

    def reset(self) -> None:
        """Reset tracker state for a new clip or session."""
        self.tracker.reset()
        self.last_far_roi_rect = None

    def process(self, packet: FramePacket) -> M1Output:
        """Detect and track vehicles in packet. Never raises; returns ok=False on failure."""
        t0 = time.perf_counter()
        try:
            conf_override: float | None = None
            if self.tracker.use_low_conf:
                conf_override = min(self.tracker.track_low_thresh, self.cfg.m1.conf)

            detections = self.detector.detect(packet.image, conf_override=conf_override)
            self.last_far_roi_rect = getattr(self.detector, "last_far_roi_rect", None)

            t_trk = time.perf_counter()
            tracks = self.tracker.update(detections, packet)
            trk_ms = (time.perf_counter() - t_trk) * 1000.0
            self.timers.get("m1_track").add(trk_ms)

            total_ms = (time.perf_counter() - t0) * 1000.0
            self._m1_stats.add(total_ms)
            return M1Output(
                frame_id=packet.frame_id,
                t=packet.t,
                tracks=tracks,
                n_detections=len(detections),
                latency_ms=total_ms,
                ok=True,
            )
        except Exception:
            total_ms = (time.perf_counter() - t0) * 1000.0
            self._m1_stats.add(total_ms)
            logger.exception("M1 VehiclePerception failed on frame_id=%s", getattr(packet, "frame_id", "?"))
            return M1Output(
                frame_id=packet.frame_id,
                t=packet.t,
                tracks=[],
                n_detections=0,
                latency_ms=total_ms,
                ok=False,
            )


def _track_color(track: Track) -> tuple[int, int, int]:
    if track.state == TrackState.lost:
        return _STATE_COLORS[TrackState.lost]
    # Deterministic bright BGR tint per track_id for active tracks.
    hue = (int(track.track_id) * 37) % 180
    hsv = np.uint8([[[hue, 220, 240]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return (int(bgr[0]), int(bgr[1]), int(bgr[2]))


def draw_tracks(
    frame: np.ndarray,
    tracks: Sequence[Track],
    *,
    far_roi_rect: tuple[int, int, int, int] | None = None,
    trail_len: int = _TRAIL_MAX_POINTS,
    thickness: int = 2,
    font_scale: float = 0.52,
) -> np.ndarray:
    """Draw tracked boxes, persistent IDs, states, and short bottom-center trails."""
    h, w = frame.shape[:2]
    if far_roi_rect is not None:
        rx1, ry1, rx2, ry2 = far_roi_rect
        cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (255, 255, 0), 1, cv2.LINE_AA)

    for tr in tracks:
        color = _track_color(tr)
        # Draw bottom-center motion trail from observed history.
        if trail_len > 1 and len(tr.history) >= 2:
            pts = np.asarray(
                [[int(round(x)), int(round(y))] for _, x, y in tr.history[-trail_len:]],
                dtype=np.int32,
            )
            cv2.polylines(frame, [pts], isClosed=False, color=color, thickness=2, lineType=cv2.LINE_AA)

        x1, y1, x2, y2 = (int(round(v)) for v in tr.xyxy)
        x1 = max(0, min(w - 1, x1))
        y1 = max(0, min(h - 1, y1))
        x2 = max(0, min(w - 1, x2))
        y2 = max(0, min(h - 1, y2))

        box_thick = 1 if tr.state == TrackState.lost else thickness
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, box_thick, cv2.LINE_AA)

        # Draw bottom-center marker.
        bcx = max(0, min(w - 1, int(round(tr.bottom_center[0]))))
        bcy = max(0, min(h - 1, int(round(tr.bottom_center[1]))))
        cv2.circle(frame, (bcx, bcy), 3, color, -1, cv2.LINE_AA)

        suffix = " LOST" if tr.state == TrackState.lost else (" ?" if tr.state == TrackState.tentative else "")
        label = f"#{tr.track_id} {tr.cls_name} {tr.conf:.2f}{suffix}"
        (tw, th), baseline = cv2.getTextSize(label, _FONT, font_scale, 1)
        pad = 3
        ly2 = y1 if y1 - (th + baseline + 2 * pad) >= 0 else min(h, y1 + th + baseline + 2 * pad)
        ly1 = max(0, ly2 - (th + baseline + 2 * pad))
        lx2 = min(w, x1 + tw + 2 * pad)
        cv2.rectangle(frame, (x1, ly1), (lx2, ly2), color, -1)
        cv2.putText(
            frame,
            label,
            (x1 + pad, ly2 - baseline - pad),
            _FONT,
            font_scale,
            COLOR_BLACK,
            1,
            cv2.LINE_AA,
        )

    return frame


def m1_run_command(
    video: str,
    out_path: str | Path,
    cfg: SovaConfig,
    *,
    show: bool = False,
    deterministic: bool = False,
    max_frames: int | None = None,
    window_name: str = "SOVA M1 Tracking",
) -> int:
    """CLI handler for `python -m sova m1-run <video> --out <jsonl>`."""
    timers = StageTimers(window_size=120)
    fps_meter = FpsMeter(window_size=60)
    try:
        m1 = VehiclePerception(cfg, timers=timers, warmup=True)
    except Exception as exc:
        logger.error("Failed to initialise M1 VehiclePerception: %s", exc)
        return 1

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    if out_file.exists():
        out_file.unlink()

    mode = "deterministic" if deterministic else "realtime"
    frames = 0
    total_dets = 0
    seen_ids: set[int] = set()
    paused = False
    last_packet: FramePacket | None = None
    last_out: M1Output | None = None

    try:
        src = create_source(video, cfg, mode=mode)
        with src, EventLogger(out_file) as elog:
            while True:
                if not paused or last_packet is None:
                    if max_frames is not None and frames >= max_frames:
                        break
                    with timers.time("read"):
                        packet = src.read()
                    if packet is None:
                        break
                    last_out = m1.process(packet)
                    last_packet = packet
                    elog.write(last_out)
                    frames += 1
                    total_dets += last_out.n_detections
                    for tr in last_out.tracks:
                        seen_ids.add(tr.track_id)
                    fps_meter.tick()

                if show and last_packet is not None and last_out is not None:
                    canvas = last_packet.image.copy()
                    draw_tracks(canvas, last_out.tracks, far_roi_rect=m1.last_far_roi_rect)
                    n_active = sum(1 for tr in last_out.tracks if tr.state != TrackState.lost)
                    n_lost = len(last_out.tracks) - n_active
                    status = "PAUSED" if paused else "LIVE"
                    draw_fps_latency(
                        canvas,
                        fps_meter.fps,
                        latency_ms=last_out.latency_ms,
                        stage_stats=timers.summary(),
                        extra_lines=[
                            f"Frame: {last_packet.frame_id}  Tracks: {n_active} active, {n_lost} lost  [{status}]",
                            f"use_low_conf={cfg.m1.tracker.use_low_conf}  buf={cfg.m1.tracker.track_buffer}  match={cfg.m1.tracker.match_thresh}",
                            "Keys: q=quit  space=pause  .=step  s=snapshot",
                        ],
                    )
                    draw_state_banner(
                        canvas,
                        label="UNCERTAIN",
                        color=COLOR_WHITE,
                        subtitle="M1 TRACKING ONLY - DECISION MODULE NOT ACTIVE",
                    )
                    cv2.imshow(window_name, canvas)
                    wait_ms = 30 if paused else 1
                    action, saved = handle_hud_key(
                        cv2.waitKey(wait_ms),
                        frame=canvas,
                        prefix="m1_run",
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
                        with timers.time("read"):
                            step_pkt = src.read()
                        if step_pkt is None:
                            break
                        last_out = m1.process(step_pkt)
                        last_packet = step_pkt
                        elog.write(last_out)
                        frames += 1
                        total_dets += last_out.n_detections
                        for tr in last_out.tracks:
                            seen_ids.add(tr.track_id)
                        fps_meter.tick()
            elog.flush()
    except KeyboardInterrupt:
        logger.info("M1 run interrupted by user.")
    except Exception as exc:
        logger.error("M1 run failed: %s", exc)
        return 1
    finally:
        if show:
            try:
                cv2.destroyWindow(window_name)
            except cv2.error:
                pass

    st = m1.latency_stats
    avg_dets = (total_dets / frames) if frames > 0 else 0.0
    print(
        f"M1 run complete: frames={frames}, unique_tracks={len(seen_ids)}, "
        f"avg_fps={fps_meter.fps:.2f}, dets_per_frame={avg_dets:.2f}, out={out_file}"
    )
    print(
        f"  m1_total: mean={st.mean_ms:.2f} ms, p50={st.p50_ms:.2f} ms, "
        f"p95={st.p95_ms:.2f} ms (n={st.count})"
    )
    return 0
