"""M3 Spatial and Motion Estimation public entry point (Day 10).

Combines:
- Camera calibration check (Day 8 ``CameraModel``)
- Lane-role association with hysteresis & lateral-band fallback (Day 9)
- Dual-cue monocular distance estimation & conservative fusion (Day 9)
- Direction classification separated by lane role (Day 9)
- 2-state constant-velocity Kalman filtering per track (Day 10)
- Relative speed (negative = closing), finite-difference check & TTC (Day 10)
- Per-vehicle estimation confidence ``est_conf`` in [0, 1] (Day 10)
- ``SceneSummary`` including ``recent_oncoming_lost`` safety flag (Day 10)
- ``EgoSpeed`` provider (manual / CSV file / optional NMEA GPS) (Day 10)

Never raises from :meth:`SpatialEstimation.process`: returns ``ok=False`` on
unexpected errors, and ``ok=True`` with ``calib_ok=False`` and conservative
values when M1/M2 fail or calibration is missing/mismatched.
"""

from __future__ import annotations

import logging
import math
import time
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from sova.config import M3Config, SovaConfig
from sova.io.sources import FileSource, create_source
from sova.m3_spatial.association import LaneAssociator
from sova.m3_spatial.calibration import CameraModel, try_load_camera_model
from sova.m3_spatial.direction import DirectionClassifier
from sova.m3_spatial.distance import estimate_vehicle_distance
from sova.m3_spatial.ego_speed import EgoSpeedProvider, create_ego_speed_provider
from sova.m3_spatial.ground_plane import calibrated_ego_ref_x_bottom
from sova.m3_spatial.kalman import KalmanResult, TrackKalmanBank
from sova.m3_spatial.motion import MotionEstimator
from sova.m3_spatial.overlay import draw_vehicles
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
from sova.types import (
    Direction,
    EgoSpeed,
    FramePacket,
    LaneRole,
    M1Output,
    M2Output,
    M3Output,
    SceneSummary,
    Track,
    TrackState,
    VehicleState,
)

logger = logging.getLogger(__name__)


def _box_area(xyxy: tuple[float, float, float, float]) -> float:
    return max(0.0, float(xyxy[2] - xyxy[0])) * max(0.0, float(xyxy[3] - xyxy[1]))


def _overlap_fraction_of_self(
    box: tuple[float, float, float, float],
    other: tuple[float, float, float, float],
) -> float:
    """Intersection area divided by ``box`` area."""
    self_area = _box_area(box)
    if self_area <= 1e-6:
        return 0.0
    ix1 = max(float(box[0]), float(other[0]))
    iy1 = max(float(box[1]), float(other[1]))
    ix2 = min(float(box[2]), float(other[2]))
    iy2 = min(float(box[3]), float(other[3]))
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    return ((ix2 - ix1) * (iy2 - iy1)) / self_area


def detect_occluded_track_ids(
    tracks: Sequence[Track],
    overlap_thresh: float,
) -> set[int]:
    """Return track IDs significantly overlapped by a strictly larger non-lost box."""
    active = [tr for tr in tracks if tr.state != TrackState.lost]
    areas = {tr.track_id: _box_area(tr.xyxy) for tr in active}
    occluded: set[int] = set()
    thresh = float(overlap_thresh)
    for tr in active:
        a_self = areas[tr.track_id]
        if a_self <= 1e-6:
            continue
        for other in active:
            if other.track_id == tr.track_id:
                continue
            if areas[other.track_id] <= a_self:
                continue
            if _overlap_fraction_of_self(tr.xyxy, other.xyxy) >= thresh:
                occluded.add(tr.track_id)
                break
    return occluded


def compute_est_conf(
    *,
    det_conf: float,
    hits: int,
    age: int,
    last_nis: float | None,
    consecutive_rejects: int,
    dist_m: float | None,
    sigma_m: float | None,
    role_stable_count: int,
    flags: Sequence[str],
    m3_cfg: M3Config,
    calib_ok: bool,
) -> float:
    """Compute monotonic per-vehicle estimation confidence in ``[0, 1]``.

    Formula documented in ``docs/ARCHITECTURE.md`` (M3 Day 10).
    """
    if not calib_ok or dist_m is None or not math.isfinite(dist_m) or dist_m <= 0.0:
        return 0.0

    c_cfg = m3_cfg.confidence
    c_det = max(0.0, min(1.0, float(det_conf)))
    c_hits = max(0.0, min(1.0, float(hits) / float(c_cfg.min_hits_full)))
    c_age = max(0.0, min(1.0, float(age) / float(c_cfg.min_age_full)))
    c_track = 0.5 * (c_hits + c_age)

    if last_nis is None or not math.isfinite(last_nis):
        c_innov = 0.5
    else:
        c_innov = math.exp(-max(0.0, float(last_nis)) / float(c_cfg.innov_nis_scale))
    if consecutive_rejects > 0:
        c_innov *= max(0.0, 1.0 - float(c_cfg.reject_penalty) * float(consecutive_rejects))

    if sigma_m is None or not math.isfinite(sigma_m) or sigma_m < 0.0:
        c_sigma = 0.0
    else:
        rel_sigma = float(sigma_m) / max(float(dist_m), 1e-3)
        c_sigma = math.exp(-rel_sigma / float(c_cfg.rel_sigma_scale))

    c_role = max(0.0, min(1.0, float(role_stable_count) / float(c_cfg.role_stable_full)))

    w_sum = c_cfg.w_det + c_cfg.w_track + c_cfg.w_innov + c_cfg.w_sigma + c_cfg.w_role
    base = (
        c_cfg.w_det * c_det
        + c_cfg.w_track * c_track
        + c_cfg.w_innov * c_innov
        + c_cfg.w_sigma * c_sigma
        + c_cfg.w_role * c_role
    ) / max(w_sum, 1e-9)

    score = base
    flag_set = set(flags)
    if "dist_inconsistent" in flag_set:
        score *= float(m3_cfg.inconsistent_conf_scale)
    if "lane_fallback" in flag_set:
        score *= float(m3_cfg.lane_fallback_conf_scale)
    if "box_truncated" in flag_set:
        score *= float(c_cfg.truncated_conf_scale)
    if "occluded" in flag_set:
        score *= float(c_cfg.occlusion_conf_scale)

    if not math.isfinite(score):
        return 0.0
    return float(max(0.0, min(1.0, score)))


def _best_dist_for_summary(vs: VehicleState) -> float | None:
    if vs.dist_filtered_m is not None and math.isfinite(vs.dist_filtered_m):
        return float(vs.dist_filtered_m)
    if vs.dist_m is not None and math.isfinite(vs.dist_m):
        return float(vs.dist_m)
    return None


def _empty_scene(recent_oncoming_lost: bool = False) -> SceneSummary:
    return SceneSummary(
        nearest_oncoming=None,
        lead_ahead=None,
        recent_oncoming_lost=recent_oncoming_lost,
        n_oncoming=0,
    )


class SpatialEstimation:
    """Full M3 Spatial and Motion Estimation module."""

    def __init__(
        self,
        cfg: SovaConfig,
        *,
        calib_path: str | Path | None = None,
        camera_model: CameraModel | None = None,
        ego_speed_provider: EgoSpeedProvider | None = None,
        gps_port_override: str | None = None,
        ego_speed_file_override: str | None = None,
        manual_kmh_override: float | None = None,
    ) -> None:
        self.cfg = cfg
        if camera_model is not None:
            self.cam: CameraModel | None = camera_model
        else:
            path = calib_path if calib_path is not None else cfg.m3.calibration.path
            self.cam = try_load_camera_model(path)

        if ego_speed_provider is not None:
            self.ego_speed_provider: EgoSpeedProvider = ego_speed_provider
        else:
            self.ego_speed_provider = create_ego_speed_provider(
                cfg.m3.ego_speed,
                gps_port_override=gps_port_override,
                file_path_override=ego_speed_file_override,
                manual_kmh_override=manual_kmh_override,
            )

        self.associator = LaneAssociator(
            cfg.m3,
            lane_conf_min=cfg.m2.lane_conf_min,
            traffic_side=cfg.traffic_side,
            road_type=cfg.road_type,
        )
        self.direction_clf = DirectionClassifier(cfg.m3)
        self.kf_bank = TrackKalmanBank(cfg.m3.kf)
        self.motion = MotionEstimator(
            eps_v_closing_mps=cfg.m3.eps_v_closing_mps,
            fd_window_s=cfg.m3.motion_fd_window_s,
        )

        # track_id -> last monotonic timestamp when confirmed AND (ONCOMING or OPPOSITE)
        self._oncoming_last_active_t: dict[int, float] = {}
        # Last finite-difference velocity cross-checks per track (diagnostic)
        self.last_fd_vel_mps: dict[int, float | None] = {}
        self.last_kf_results: dict[int, KalmanResult | None] = {}

    def reset(self) -> None:
        self.associator.reset()
        self.direction_clf.reset()
        self.kf_bank.reset()
        self.motion.reset()
        self._oncoming_last_active_t.clear()
        self.last_fd_vel_mps.clear()
        self.last_kf_results.clear()

    def close(self) -> None:
        self.ego_speed_provider.close()

    def _update_recent_oncoming_lost(
        self,
        current_t: float,
        active_confirmed_oncoming_ids: set[int],
    ) -> bool:
        window = float(self.cfg.m3.recent_lost_window_s)
        for tid in active_confirmed_oncoming_ids:
            self._oncoming_last_active_t[tid] = float(current_t)

        recent_lost = False
        for tid in list(self._oncoming_last_active_t.keys()):
            last_t = self._oncoming_last_active_t[tid]
            age = float(current_t) - last_t
            if age < 0.0:
                self._oncoming_last_active_t[tid] = float(current_t)
                continue
            if age > window:
                del self._oncoming_last_active_t[tid]
                continue
            if tid not in active_confirmed_oncoming_ids:
                recent_lost = True
        return recent_lost

    def process(
        self,
        packet: FramePacket,
        m1: M1Output | None,
        m2: M2Output | None,
    ) -> M3Output:
        """Estimate spatial/motion states and scene summary for one frame."""
        t0 = time.perf_counter()
        try:
            h, w = packet.image.shape[:2]
            frame_size = (int(w), int(h))
            calib_ok = self.cam is not None and self.cam.matches_size(w, h)
            ego_speed = self.ego_speed_provider.get(packet.t)

            if m1 is None or not m1.ok:
                recent_lost = self._update_recent_oncoming_lost(packet.t, set())
                latency_ms = (time.perf_counter() - t0) * 1000.0
                return M3Output(
                    frame_id=packet.frame_id,
                    t=packet.t,
                    vehicles=[],
                    scene=_empty_scene(recent_oncoming_lost=recent_lost),
                    ego_speed=ego_speed,
                    calib_ok=calib_ok,
                    image_quality=1.0,  # placeholder until Day 18
                    latency_ms=latency_ms,
                    ok=True,
                )

            m2_usable = m2 if (m2 is not None and m2.ok) else None
            tracks = m1.tracks
            active_ids = [tr.track_id for tr in tracks]
            self.associator.prune(active_ids)
            self.direction_clf.prune(active_ids)
            self.kf_bank.prune(active_ids)
            self.motion.prune(active_ids)
            self.last_fd_vel_mps.clear()
            self.last_kf_results.clear()

            occluded_ids = detect_occluded_track_ids(tracks, self.cfg.m3.occlusion_iou_thresh)

            vehicles: list[VehicleState] = []
            track_state_by_id: dict[int, TrackState] = {}
            confirmed_oncoming_active: set[int] = set()
            min_hits = int(self.cfg.m3.min_track_hits)

            for tr in tracks:
                track_state_by_id[tr.track_id] = tr.state
                is_lost = tr.state == TrackState.lost

                dist_est = estimate_vehicle_distance(tr, self.cam, self.cfg.m3, frame_size)
                role_assoc = self.associator.associate(
                    tr,
                    m2_usable,
                    self.cam,
                    frame_size=frame_size,
                    lateral_m=dist_est.lateral_m,
                )

                # Kalman update: lost tracks coast without assimilating stale boxes.
                if is_lost:
                    kf_res = self.kf_bank.update(
                        tr.track_id,
                        packet.t,
                        None,
                        None,
                        lost_frames=max(1, int(tr.time_since_update)),
                    )
                    motion_est = self.motion.estimate(
                        tr.track_id,
                        packet.t,
                        kf_res,
                        raw_dist_m=None,
                    )
                else:
                    kf_res = self.kf_bank.update(
                        tr.track_id,
                        packet.t,
                        dist_est.dist_m,
                        dist_est.sigma_m,
                        lost_frames=0,
                    )
                    motion_est = self.motion.estimate(
                        tr.track_id,
                        packet.t,
                        kf_res,
                        raw_dist_m=dist_est.dist_m,
                    )

                self.last_kf_results[tr.track_id] = kf_res
                self.last_fd_vel_mps[tr.track_id] = motion_est.v_rel_fd_mps

                dir_dist = (
                    motion_est.dist_filtered_m
                    if motion_est.dist_filtered_m is not None
                    else dist_est.dist_m
                )
                dir_res = self.direction_clf.update(tr, role_assoc.lane_role, dir_dist)

                extra_flags: list[str] = []
                if tr.track_id in occluded_ids:
                    extra_flags.append("occluded")
                if kf_res is not None and kf_res.rejected_last:
                    extra_flags.append("kf_outlier_rejected")
                if kf_res is not None and kf_res.was_reset:
                    extra_flags.append("kf_reset")
                if is_lost:
                    extra_flags.append("track_lost")

                flags = tuple(
                    dict.fromkeys((*role_assoc.flags, *dist_est.flags, *dir_res.flags, *extra_flags))
                )

                est_conf = compute_est_conf(
                    det_conf=tr.conf,
                    hits=tr.hits,
                    age=tr.age,
                    last_nis=None if kf_res is None else kf_res.last_nis,
                    consecutive_rejects=0 if kf_res is None else kf_res.consecutive_rejects,
                    dist_m=dist_est.dist_m,
                    sigma_m=dist_est.sigma_m,
                    role_stable_count=role_assoc.stable_count,
                    flags=flags,
                    m3_cfg=self.cfg.m3,
                    calib_ok=calib_ok,
                )

                vs = VehicleState(
                    track_id=tr.track_id,
                    cls_name=tr.cls_name,
                    lane_role=role_assoc.lane_role,
                    lateral_m=role_assoc.lateral_m,
                    dist_m=dist_est.dist_m,
                    dist_sigma_m=dist_est.sigma_m,
                    dist_filtered_m=motion_est.dist_filtered_m,
                    v_rel_mps=motion_est.v_rel_mps,
                    ttc_s=motion_est.ttc_s,
                    ttc_valid=motion_est.ttc_valid,
                    direction=dir_res.direction,
                    est_conf=est_conf,
                    flags=flags,
                )
                vehicles.append(vs)

                # Track confirmed ONCOMING / OPPOSITE vehicles so loss is never read as clear.
                is_confirmed = tr.state == TrackState.confirmed or tr.hits >= min_hits
                if (
                    not is_lost
                    and is_confirmed
                    and (
                        vs.direction == Direction.ONCOMING
                        or vs.lane_role == LaneRole.OPPOSITE
                    )
                ):
                    confirmed_oncoming_active.add(tr.track_id)

            recent_lost = self._update_recent_oncoming_lost(packet.t, confirmed_oncoming_active)

            # Build SceneSummary over active (non-lost) tracks.
            oncoming_candidates: list[VehicleState] = []
            lead_candidates: list[VehicleState] = []
            for vs in vehicles:
                if track_state_by_id.get(vs.track_id) == TrackState.lost:
                    continue
                if vs.lane_role == LaneRole.OPPOSITE and vs.direction == Direction.ONCOMING:
                    oncoming_candidates.append(vs)
                elif vs.lane_role == LaneRole.EGO_AHEAD:
                    lead_candidates.append(vs)

            def _nearest(items: list[VehicleState]) -> VehicleState | None:
                with_d = [(d, vs) for vs in items if (d := _best_dist_for_summary(vs)) is not None]
                if not with_d:
                    return None
                with_d.sort(key=lambda pair: pair[0])
                return with_d[0][1]

            scene = SceneSummary(
                nearest_oncoming=_nearest(oncoming_candidates),
                lead_ahead=_nearest(lead_candidates),
                recent_oncoming_lost=recent_lost,
                n_oncoming=len(oncoming_candidates),
            )

            latency_ms = (time.perf_counter() - t0) * 1000.0
            return M3Output(
                frame_id=packet.frame_id,
                t=packet.t,
                vehicles=vehicles,
                scene=scene,
                ego_speed=ego_speed,
                calib_ok=calib_ok,
                image_quality=1.0,  # placeholder until Day 18
                latency_ms=latency_ms,
                ok=True,
            )
        except Exception:
            logger.exception("SpatialEstimation.process failed on frame %d", packet.frame_id)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return M3Output(
                frame_id=packet.frame_id,
                t=packet.t,
                vehicles=[],
                scene=_empty_scene(recent_oncoming_lost=False),
                ego_speed=EgoSpeed(mps=None, t=packet.t, source="none", valid=False),
                calib_ok=False,
                image_quality=1.0,
                latency_ms=latency_ms,
                ok=False,
            )


def m3_demo_command(
    *,
    source_spec: str,
    cfg: SovaConfig,
    backend: str = "auto",
    calib_path: str | None = None,
    gps_port: str | None = None,
    ego_speed_file: str | None = None,
    ego_speed_kmh: float | None = None,
    show: bool = False,
    deterministic: bool = False,
    speed: float = 1.0,
    max_frames: int | None = None,
    save_screenshot: str | None = None,
) -> int:
    """CLI handler for ``python -m sova m3-demo`` (M1 + M2 + M3, no decision)."""
    from sova.m1_perception.module import VehiclePerception
    from sova.m2_lane.module import LaneUnderstanding, draw_m2_output

    if speed <= 0.0:
        logger.error("Invalid --speed %s: must be > 0", speed)
        return 2

    resolved_calib = calib_path or cfg.m3.calibration.path
    cam = try_load_camera_model(resolved_calib)
    if cam is None:
        logger.warning("Calibration not loaded from %s; calib_ok will be False.", resolved_calib)
    elif cam.is_low_accuracy_fallback:
        logger.warning(
            "Calibration %s uses lower-accuracy source=%s (%dx%d).",
            resolved_calib,
            cam.source,
            cam.width,
            cam.height,
        )

    ego_ref_provider = (
        (lambda w, h: calibrated_ego_ref_x_bottom(cam, img_width=w, img_height=h))
        if cam is not None
        else None
    )

    timers = StageTimers(window_size=120)
    fps_meter = FpsMeter(window_size=60)
    m1 = VehiclePerception(cfg, timers=timers, warmup=True)
    m2 = LaneUnderstanding(cfg, backend_override=backend, ego_ref_provider=ego_ref_provider)
    async_active = False
    if not deterministic:
        async_active = m2.enable_async_ufld()
    m3 = SpatialEstimation(
        cfg,
        camera_model=cam,
        gps_port_override=gps_port,
        ego_speed_file_override=ego_speed_file,
        manual_kmh_override=ego_speed_kmh,
    )

    # Use deterministic reads with manual wall-clock frame skipping for smooth 1x CPU playback.
    src = create_source(source_spec, cfg, mode="deterministic")
    window_name = "SOVA M3 Demo (Distance, v_rel, TTC)"
    paused = False
    frames = 0
    total_obs = 0
    with_ttc = 0
    n_oncoming_frames = 0
    n_lost_flag_frames = 0
    last_canvas = None
    start_wall: float | None = None
    pause_started: float | None = None
    last_video_t: float = 0.0
    use_wall_pacing = False

    def _render_canvas(
        packet: FramePacket,
        m1_out: M1Output,
        m2_out: M2Output,
        m3_out: M3Output,
        actual_speed: float,
    ) -> np.ndarray:
        canvas = packet.image.copy()
        h, w = canvas.shape[:2]
        draw_m2_output(canvas, m2_out)
        draw_vehicles(canvas, m1_out.tracks, m3_out.vehicles)
        if cam is not None and m3_out.calib_ok and cam.horizon_y is not None:
            hy = int(round(cam.horizon_y))
            if 0 <= hy < h:
                cv2.line(canvas, (0, hy), (w - 1, hy), (255, 255, 0), 1, cv2.LINE_AA)

        ego_txt = (
            f"{m3_out.ego_speed.mps * 3.6:.1f}km/h ({m3_out.ego_speed.source})"
            if m3_out.ego_speed.valid and m3_out.ego_speed.mps is not None
            else f"INVALID ({m3_out.ego_speed.source})"
        )
        mode_tag = "async" if async_active else ("det" if deterministic else "sync")
        speed_txt = (
            f"Speed: {actual_speed:.2f}x ({mode_tag}, target {speed:.2f}x, f={packet.frame_id})"
            if use_wall_pacing
            else f"Mode: deterministic (f={packet.frame_id})"
        )
        draw_fps_latency(
            canvas,
            fps_meter.fps,
            stage_stats=timers.summary(),
            extra_lines=[
                f"Veh: {len(m3_out.vehicles)}  Onc: {m3_out.scene.n_oncoming}  LostOnc: {m3_out.scene.recent_oncoming_lost}",
                f"CalibOK: {m3_out.calib_ok}  Ego: {ego_txt}",
                f"M2: {m2_out.backend} conf={m2_out.lane_conf:.2f} synth={m2_out.synthetic}",
                speed_txt,
                "Keys: q=quit  space=pause  .=step  s=snapshot",
            ],
        )
        draw_state_banner(
            canvas,
            label="UNCERTAIN",
            color=COLOR_WHITE,
            subtitle="M3 DEMO ONLY - NO OVERTAKING DECISION",
        )
        return canvas

    try:
        with src:
            props = src.properties()
            use_wall_pacing = (
                (not deterministic) and (not props.is_live) and isinstance(src, FileSource)
            )
            while True:
                if max_frames is not None and frames >= max_frames:
                    break

                if not paused or last_canvas is None:
                    if (
                        use_wall_pacing
                        and not paused
                        and start_wall is not None
                        and props.fps > 0.0
                    ):
                        elapsed_wall = time.monotonic() - start_wall
                        target_idx = int(elapsed_wall * float(speed) * props.fps)
                        if target_idx > src._frame_idx:
                            src.skip_to_frame(target_idx)

                    with timers.time("read"):
                        packet = src.read()
                    if packet is None:
                        break
                    if use_wall_pacing and start_wall is None:
                        start_wall = time.monotonic() - (packet.t / float(speed))
                    last_video_t = packet.t

                    m1_out = m1.process(packet)
                    m2_out = m2.process(packet)
                    with timers.time("m3"):
                        m3_out = m3.process(packet, m1_out, m2_out)

                    frames += 1
                    total_obs += len(m3_out.vehicles)
                    with_ttc += sum(1 for v in m3_out.vehicles if v.ttc_valid)
                    if m3_out.scene.n_oncoming > 0:
                        n_oncoming_frames += 1
                    if m3_out.scene.recent_oncoming_lost:
                        n_lost_flag_frames += 1
                    fps_meter.tick()

                    actual_speed = 0.0
                    if use_wall_pacing and start_wall is not None:
                        wall_dt = max(1e-6, time.monotonic() - start_wall)
                        actual_speed = packet.t / wall_dt

                    if show or save_screenshot:
                        last_canvas = _render_canvas(packet, m1_out, m2_out, m3_out, actual_speed)

                    wait_ms = 1
                    if (
                        use_wall_pacing
                        and not paused
                        and start_wall is not None
                        and props.fps > 0.0
                    ):
                        next_t = (packet.frame_id + 1) / props.fps
                        delay_s = (start_wall + next_t / float(speed)) - time.monotonic()
                        if delay_s > 0.002:
                            wait_ms = max(1, int(delay_s * 1000.0))

                    if show and last_canvas is not None:
                        cv2.imshow(window_name, last_canvas)
                        action, saved = handle_hud_key(
                            cv2.waitKey(wait_ms),
                            frame=last_canvas,
                            prefix="m3_demo",
                        )
                        if saved is not None:
                            logger.info("Saved snapshot: %s", saved)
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
                elif show and last_canvas is not None:
                    cv2.imshow(window_name, last_canvas)
                    action, saved = handle_hud_key(
                        cv2.waitKey(30),
                        frame=last_canvas,
                        prefix="m3_demo",
                    )
                    if saved is not None:
                        logger.info("Saved snapshot: %s", saved)
                    if action == ACTION_QUIT:
                        break
                    if action == ACTION_PAUSE:
                        paused = False
                        if start_wall is not None and pause_started is not None:
                            start_wall += time.monotonic() - pause_started
                        pause_started = None
                    elif action == ACTION_STEP:
                        last_canvas = None
    except KeyboardInterrupt:
        logger.info("m3-demo interrupted by user.")
    finally:
        m2.close()
        m3.close()
        if show:
            try:
                cv2.destroyWindow(window_name)
            except cv2.error:
                pass

    if save_screenshot and last_canvas is not None:
        out_p = Path(save_screenshot)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_p), last_canvas)
        logger.info("Saved m3-demo screenshot: %s", out_p)

    st = timers.summary()
    m3_st = st.get("m3")
    m3_str = (
        f"mean={m3_st.mean_ms:.2f}ms p50={m3_st.p50_ms:.2f}ms p95={m3_st.p95_ms:.2f}ms"
        if m3_st and m3_st.count > 0
        else "n/a"
    )
    playback_note = ""
    if use_wall_pacing and start_wall is not None:
        wall_total = max(1e-6, time.monotonic() - start_wall)
        playback_note = f", playback={last_video_t / wall_total:.2f}x"
    print(
        f"M3 demo complete: frames={frames}, vehicle_obs={total_obs}, "
        f"with_ttc={with_ttc}, oncoming_frames={n_oncoming_frames}, "
        f"recent_lost_frames={n_lost_flag_frames}, avg_fps={fps_meter.fps:.2f}"
        f"{playback_note}"
    )
    print(f"  m3: {m3_str}")
    return 0
