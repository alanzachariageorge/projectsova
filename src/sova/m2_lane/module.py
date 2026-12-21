"""M2 public module entry: LaneUnderstanding (UFLD-v2 + classical fallback).

Supports ``config.m2.backend = ufld | classical | auto``:
- ``ufld``: uses UFLD-v2 only; init/runtime failure yields ``ok=False``.
- ``classical``: uses ``ClassicalLaneBackend`` only.
- ``auto``: uses UFLD-v2 if weights load; falls back to classical if loading
  fails or if UFLD-v2 raises at runtime (switching permanently for the session).
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from sova.config import SovaConfig
from sova.io.sources import FileSource, create_source
from sova.m2_lane.classical_backend import ClassicalLaneBackend
from sova.m2_lane.geometry import LaneStructureEstimator
from sova.m2_lane.ufld_backend import RawLanes, UFLDv2Backend
from sova.pipeline.hud import (
    ACTION_PAUSE,
    ACTION_QUIT,
    ACTION_STEP,
    COLOR_WHITE,
    draw_fps_latency,
    draw_state_banner,
    handle_hud_key,
)
from sova.timing import FpsMeter, StageTimers
from sova.types import FramePacket, M2Output

logger = logging.getLogger("sova.m2_lane.module")

_FONT = cv2.FONT_HERSHEY_SIMPLEX

# Translucent region colours (BGR) keyed by LaneRegion.role.
_ROLE_COLORS: dict[str, tuple[int, int, int]] = {
    "EGO": (60, 200, 60),           # green
    "OPPOSITE": (40, 80, 230),      # red-orange
    "ADJACENT_SAME": (220, 150, 40),  # blue
    "UNKNOWN": (140, 140, 140),     # grey
}
_SYNTHETIC_COLOR: tuple[int, int, int] = (0, 190, 230)  # amber/yellow


def _failed_output(
    packet: FramePacket,
    *,
    backend: str,
    ego_ref_x_bottom: float,
    latency_ms: float = 0.0,
) -> M2Output:
    return M2Output(
        frame_id=packet.frame_id,
        t=packet.t,
        boundaries=[],
        regions=[],
        ego_region_id=None,
        lane_conf=0.0,
        ego_ref_x_bottom=float(ego_ref_x_bottom),
        synthetic=True,
        backend=backend,
        age_frames=0,
        latency_ms=max(0.0, float(latency_ms)),
        ok=False,
    )


class LaneUnderstanding:
    """Public M2 entry point producing :class:`M2Output` for every frame."""

    def __init__(
        self,
        cfg: SovaConfig,
        *,
        backend_override: str | None = None,
        ufld_backend: Any | None = None,
        classical_backend: Any | None = None,
    ) -> None:
        self.cfg = cfg
        self.requested_backend = (backend_override or cfg.m2.backend).strip().lower()
        if self.requested_backend not in ("ufld", "classical", "auto"):
            raise ValueError(f"Unsupported M2 backend: {self.requested_backend!r}")

        self.timers = StageTimers()
        self.estimator = LaneStructureEstimator(cfg.m2, traffic_side=cfg.traffic_side)

        self._ufld_backend: Any | None = ufld_backend
        self._classical_backend: Any | None = classical_backend
        self._active_mode: str = "none"
        self._active_backend: Any | None = None
        self._fell_back: bool = False
        self._init_error: str | None = None
        self._call_count: int = 0
        self._last_output: M2Output | None = None

        self._init_backends()

    @property
    def active_backend_name(self) -> str:
        if self._active_backend is None:
            return self.requested_backend
        return str(getattr(self._active_backend, "backend_name", self._active_mode))

    @property
    def fell_back_to_classical(self) -> bool:
        return self._fell_back

    def _get_or_create_classical(self) -> Any:
        if self._classical_backend is None:
            self._classical_backend = ClassicalLaneBackend(self.cfg.m2.classical)
        return self._classical_backend

    def _init_backends(self) -> None:
        if self.requested_backend == "classical":
            self._active_backend = self._get_or_create_classical()
            self._active_mode = "classical"
            return

        # ufld or auto
        if self._ufld_backend is not None:
            self._active_backend = self._ufld_backend
            self._active_mode = "ufld"
            return

        try:
            self._ufld_backend = UFLDv2Backend(self.cfg.m2.weights, device="auto")
            self._active_backend = self._ufld_backend
            self._active_mode = "ufld"
        except Exception as exc:
            if self.requested_backend == "ufld":
                self._init_error = str(exc)
                self._active_backend = None
                self._active_mode = "none"
                logger.error("M2 UFLD-v2 backend failed to initialize: %s", exc)
            else:
                logger.warning(
                    "M2 auto mode: UFLD-v2 unavailable (%s); using classical fallback.",
                    exc,
                )
                self._active_backend = self._get_or_create_classical()
                self._active_mode = "classical"
                self._fell_back = True

    def reset(self) -> None:
        """Reset temporal smoothing and run_every_n cache."""
        self.estimator.reset()
        self._call_count = 0
        self._last_output = None

    def _detect_with_fallback(self, image_bgr: np.ndarray) -> RawLanes:
        if self._active_backend is None:
            raise RuntimeError(self._init_error or "No active M2 backend initialized.")

        if self._active_mode == "ufld" and self.requested_backend == "auto":
            try:
                return self._active_backend.detect(image_bgr)
            except Exception as exc:
                logger.warning(
                    "M2 UFLD-v2 raised at runtime (%s); switching to classical fallback for this session.",
                    exc,
                )
                self._active_backend = self._get_or_create_classical()
                self._active_mode = "classical"
                self._fell_back = True
                return self._active_backend.detect(image_bgr)

        return self._active_backend.detect(image_bgr)

    def process(
        self,
        packet: FramePacket,
        *,
        ego_ref_x_bottom: float | None = None,
    ) -> M2Output:
        """Process one frame packet and return :class:`M2Output` (never raises)."""
        h, w = packet.image.shape[:2]
        ego_x = float((w - 1) / 2.0) if ego_ref_x_bottom is None else float(ego_ref_x_bottom)

        try:
            run_every = int(self.cfg.m2.run_every_n)
            if (
                run_every > 1
                and self._last_output is not None
                and self._last_output.ok
                and (self._call_count % run_every) != 0
            ):
                self._call_count += 1
                cached = M2Output(
                    frame_id=packet.frame_id,
                    t=packet.t,
                    boundaries=list(self._last_output.boundaries),
                    regions=list(self._last_output.regions),
                    ego_region_id=self._last_output.ego_region_id,
                    lane_conf=self._last_output.lane_conf,
                    ego_ref_x_bottom=ego_x,
                    synthetic=self._last_output.synthetic,
                    backend=self._last_output.backend,
                    age_frames=self._last_output.age_frames + 1,
                    latency_ms=0.0,
                    ok=True,
                )
                self._last_output = cached
                return cached

            with self.timers.time("m2_total") as total_timer:
                raw = self._detect_with_fallback(packet.image)
                out = self.estimator.update(
                    raw,
                    frame_id=packet.frame_id,
                    t=packet.t,
                    img_width=w,
                    img_height=h,
                    ego_ref_x_bottom=ego_x,
                    latency_ms=0.0,
                )

            final_out = M2Output(
                frame_id=out.frame_id,
                t=out.t,
                boundaries=out.boundaries,
                regions=out.regions,
                ego_region_id=out.ego_region_id,
                lane_conf=out.lane_conf,
                ego_ref_x_bottom=out.ego_ref_x_bottom,
                synthetic=out.synthetic,
                backend=out.backend,
                age_frames=out.age_frames,
                latency_ms=max(0.0, float(total_timer.elapsed_ms)),
                ok=out.ok,
            )
            self._call_count += 1
            self._last_output = final_out
            return final_out
        except Exception:
            logger.exception("M2 LaneUnderstanding.process failed on frame %d", packet.frame_id)
            return _failed_output(
                packet,
                backend=self.active_backend_name,
                ego_ref_x_bottom=ego_x,
                latency_ms=0.0,
            )


# ---------------------------------------------------------------------------
# Overlay helper and CLI command
# ---------------------------------------------------------------------------


def draw_m2_output(
    frame: np.ndarray,
    m2_out: M2Output,
    *,
    region_alpha: float = 0.24,
) -> np.ndarray:
    """Draw lane regions, boundaries, ego marker, confidence, and backend name."""
    h, w = frame.shape[:2]
    alpha = float(np.clip(region_alpha if not m2_out.synthetic else region_alpha * 0.65, 0.0, 1.0))

    if m2_out.regions:
        overlay = frame.copy()
        for reg in m2_out.regions:
            if reg.polygon.shape[0] < 3:
                continue
            pts_i32 = np.round(reg.polygon).astype(np.int32)
            color = _SYNTHETIC_COLOR if m2_out.synthetic else _ROLE_COLORS.get(reg.role, _ROLE_COLORS["UNKNOWN"])
            cv2.fillPoly(overlay, [pts_i32], color)
        cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0.0, dst=frame)

        # Role labels near each region centroid.
        for reg in m2_out.regions:
            if reg.polygon.shape[0] < 3:
                continue
            cx = int(np.clip(np.mean(reg.polygon[:, 0]), 20, max(20, w - 100)))
            cy = int(np.clip(np.mean(reg.polygon[:, 1]), 20, max(20, h - 70)))
            text = f"{reg.role} (SYN)" if m2_out.synthetic else reg.role
            cv2.putText(frame, text, (cx - 28, cy), _FONT, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(frame, text, (cx - 28, cy), _FONT, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    for b in m2_out.boundaries:
        if b.points.shape[0] < 2:
            continue
        pts_i32 = np.round(b.points).astype(np.int32)
        color = _SYNTHETIC_COLOR if b.synthetic else (0, 255, 255)
        thickness = 2 if b.synthetic else 3
        cv2.polylines(frame, [pts_i32], isClosed=False, color=color, thickness=thickness, lineType=cv2.LINE_AA)
        anchor = pts_i32[-1]
        cv2.putText(
            frame,
            f"B{b.idx} {b.conf:.2f}",
            (int(np.clip(anchor[0] + 4, 4, max(4, w - 80))), int(np.clip(anchor[1] - 8, 18, h - 62))),
            _FONT,
            0.48,
            color,
            1,
            cv2.LINE_AA,
        )

    # Ego reference marker at bottom row.
    ego_x = int(np.clip(round(m2_out.ego_ref_x_bottom), 0, w - 1))
    marker_base_y = max(12, h - 62)
    tri = np.array(
        [[ego_x, marker_base_y - 14], [ego_x - 9, marker_base_y], [ego_x + 9, marker_base_y]],
        dtype=np.int32,
    )
    cv2.fillPoly(frame, [tri], (255, 255, 255))
    cv2.polylines(frame, [tri], isClosed=True, color=(0, 0, 0), thickness=1, lineType=cv2.LINE_AA)
    cv2.line(frame, (ego_x, marker_base_y), (ego_x, h - 56), (255, 255, 255), 2, cv2.LINE_AA)

    badge = (
        f"M2 {m2_out.backend} | conf={m2_out.lane_conf:.2f}"
        f" | {'SYNTH' if m2_out.synthetic else 'REAL'} | age={m2_out.age_frames}"
    )
    (bw, bh), _ = cv2.getTextSize(badge, _FONT, 0.55, 1)
    bx = max(12, w - bw - 14)
    by = 28
    cv2.putText(frame, badge, (bx, by), _FONT, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, badge, (bx, by), _FONT, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


def m2_demo_command(
    source_spec: str,
    cfg: SovaConfig,
    *,
    backend: str = "auto",
    show: bool = False,
    deterministic: bool = False,
    speed: float = 1.0,
    max_frames: int | None = None,
    save_screenshots: str | None = None,
    screenshot_count: int = 3,
) -> int:
    """Run ``python -m sova m2-demo`` rendering lane boundaries, regions, roles, and conf.

    When playing a video file with ``deterministic=False``, uses wall-clock
    frame-skipping via :meth:`FileSource.skip_to_frame` so playback stays at
    true ``speed`` (default ``1.0x``) even if CPU inference is slower than the
    clip's native FPS.
    """
    if speed <= 0.0:
        print(f"Invalid --speed {speed}: must be > 0", file=sys.stderr)
        return 2

    m2 = LaneUnderstanding(cfg, backend_override=backend)
    if backend == "ufld" and m2._active_backend is None:
        print(f"M2 UFLD-v2 init failed: {m2._init_error}", file=sys.stderr)
        return 2

    # In non-deterministic file playback we drive 1x pacing manually so we can skip ahead
    # whenever inference takes longer than 1 / video_fps (e.g. 60 FPS clips on CPU).
    src = create_source(
        source_spec,
        cfg,
        mode="deterministic",
    )
    src.open()
    props = src.properties()
    use_wall_pacing = (not deterministic) and (not props.is_live) and isinstance(src, FileSource)

    out_dir: Path | None = None
    screenshot_targets: set[int] = set()
    if save_screenshots:
        out_dir = Path(save_screenshots)
        out_dir.mkdir(parents=True, exist_ok=True)
        src_count = props.frame_count or 0
        total = max_frames if max_frames is not None else int(src_count)
        if total > 0 and screenshot_count > 0:
            idxs = np.linspace(0, max(0, total - 1), screenshot_count, dtype=int)
            screenshot_targets = {int(i) for i in idxs}
        else:
            screenshot_targets = {0, 30, 60}

    fps_meter = FpsMeter()
    window_name = "SOVA M2 Lane Understanding Demo"
    paused = False
    last_vis: np.ndarray | None = None
    processed = 0
    real_frames = 0
    conf_sum = 0.0
    stem = Path(source_spec).stem if Path(source_spec).exists() else "stream"
    start_wall: float | None = None
    pause_started: float | None = None
    last_video_t: float = 0.0

    try:
        while True:
            if max_frames is not None and processed >= max_frames:
                break
            if not paused:
                if use_wall_pacing and start_wall is not None and props.fps > 0.0:
                    elapsed_wall = time.monotonic() - start_wall
                    target_idx = int(elapsed_wall * float(speed) * props.fps)
                    if target_idx > src._frame_idx:
                        src.skip_to_frame(target_idx)

                packet = src.read()
                if packet is None:
                    break
                if use_wall_pacing and start_wall is None:
                    start_wall = time.monotonic() - (packet.t / float(speed))
                last_video_t = packet.t

                out = m2.process(packet)
                if not out.synthetic and out.ok:
                    real_frames += 1
                conf_sum += out.lane_conf
                fps = fps_meter.tick()

                actual_speed = 0.0
                if start_wall is not None:
                    wall_dt = max(1e-6, time.monotonic() - start_wall)
                    actual_speed = packet.t / wall_dt

                if show or (out_dir is not None and processed in screenshot_targets):
                    vis = packet.image.copy()
                    draw_m2_output(vis, out)
                    speed_line = (
                        f"Speed: {actual_speed:.2f}x (target {speed:.2f}x, f={packet.frame_id})"
                        if use_wall_pacing
                        else f"Mode: deterministic (f={packet.frame_id})"
                    )
                    draw_fps_latency(
                        vis,
                        fps,
                        latency_ms=out.latency_ms,
                        stage_stats=m2.timers.summary(),
                        extra_lines=[
                            f"Backend: {out.backend} (req={backend}, side={cfg.traffic_side})",
                            f"Conf: {out.lane_conf:.2f}  Synth: {out.synthetic}  Age: {out.age_frames}",
                            f"Bounds: {len(out.boundaries)}  Regions: {len(out.regions)}  EGO: {out.ego_region_id}",
                            speed_line,
                        ],
                    )
                    banner_label = "M2 SYNTHETIC FALLBACK" if out.synthetic else "M2 LANE STRUCTURE"
                    draw_state_banner(
                        vis,
                        banner_label,
                        color=COLOR_WHITE,
                        subtitle="NO DECISION LOGIC - DIAGNOSTIC DEMO ONLY",
                    )
                    last_vis = vis

                    if out_dir is not None and processed in screenshot_targets:
                        shot_path = out_dir / f"{stem}_f{packet.frame_id:05d}.png"
                        cv2.imwrite(str(shot_path), vis)
                processed += 1

                # Sleep remaining budget if processing finished ahead of 1x target time.
                wait_ms = 1
                if use_wall_pacing and start_wall is not None and props.fps > 0.0:
                    next_t = (packet.frame_id + 1) / props.fps
                    delay_s = (start_wall + next_t / float(speed)) - time.monotonic()
                    if delay_s > 0.002:
                        wait_ms = max(1, int(delay_s * 1000.0))
                if show and last_vis is not None:
                    cv2.imshow(window_name, last_vis)
                    action, _ = handle_hud_key(
                        cv2.waitKey(wait_ms),
                        frame=last_vis,
                        prefix="m2_demo",
                    )
                    if action == ACTION_QUIT:
                        break
                    if action == ACTION_PAUSE:
                        paused = True
                        pause_started = time.monotonic()
                    elif action == ACTION_STEP:
                        paused = True
                        pause_started = time.monotonic()
                elif use_wall_pacing and start_wall is not None and props.fps > 0.0:
                    next_t = (packet.frame_id + 1) / props.fps
                    delay_s = (start_wall + next_t / float(speed)) - time.monotonic()
                    if delay_s > 0.0:
                        time.sleep(delay_s)
            elif show and last_vis is not None:
                cv2.imshow(window_name, last_vis)
                action, _ = handle_hud_key(
                    cv2.waitKey(30),
                    frame=last_vis,
                    prefix="m2_demo",
                )
                if action == ACTION_QUIT:
                    break
                if action == ACTION_PAUSE:
                    paused = False
                    if start_wall is not None and pause_started is not None:
                        start_wall += time.monotonic() - pause_started
                    pause_started = None
                elif action == ACTION_STEP:
                    packet = src.read()
                    if packet is None:
                        break
                    last_video_t = packet.t
                    out = m2.process(packet)
                    vis = packet.image.copy()
                    draw_m2_output(vis, out)
                    draw_fps_latency(
                        vis,
                        fps_meter.tick(),
                        latency_ms=out.latency_ms,
                        stage_stats=m2.timers.summary(),
                        extra_lines=[
                            f"Backend: {out.backend} (req={backend}, side={cfg.traffic_side})",
                            f"Conf: {out.lane_conf:.2f}  Synth: {out.synthetic}  Age: {out.age_frames}",
                        ],
                    )
                    draw_state_banner(
                        vis,
                        "M2 SYNTHETIC FALLBACK" if out.synthetic else "M2 LANE STRUCTURE",
                        color=COLOR_WHITE,
                        subtitle="NO DECISION LOGIC - DIAGNOSTIC DEMO ONLY",
                    )
                    last_vis = vis
                    processed += 1
    finally:
        src.close()
        if show:
            cv2.destroyAllWindows()

    summary = m2.timers.summary()
    total_st = summary.get("m2_total")
    avg_fps = (1000.0 / total_st.mean_ms) if total_st and total_st.mean_ms > 0 else 0.0
    avg_conf = (conf_sum / processed) if processed else 0.0
    pct_real = (100.0 * real_frames / processed) if processed else 0.0
    speed_note = ""
    if use_wall_pacing and start_wall is not None:
        wall_total = max(1e-6, time.monotonic() - start_wall)
        speed_note = f" playback={last_video_t / wall_total:.2f}x"
    print(
        f"m2-demo done: frames={processed} backend={m2.active_backend_name} "
        f"fallback={m2.fell_back_to_classical} avg_fps={avg_fps:.2f}{speed_note} "
        f"real_lanes={pct_real:.1f}% mean_conf={avg_conf:.3f}"
    )
    if total_st:
        print(
            f"  m2_total mean={total_st.mean_ms:.2f}ms p50={total_st.p50_ms:.2f}ms p95={total_st.p95_ms:.2f}ms"
        )
    return 0
