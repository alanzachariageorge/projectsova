"""Unit and synthetic-scenario tests for Day 10 M3 module.

Includes:
- Pinhole closing-at-15 m/s from 150 m with noise: TTC within +-15% after 1 s.
  (NOTE: real roads will be worse due to pitch bumps, vibration, non-flat
  terrain, occlusion, and calibration error.)
- Stationary object and vehicle moving away (ttc_s is None, ttc_valid is False).
- Never negative or infinite TTC.
- Kalman outlier rejection and filter reset (lost timeout & sustained large jump).
- Monotonicity of per-vehicle est_conf across all inputs and penalty flags.
- SceneSummary (nearest_oncoming, lead_ahead, n_oncoming, recent_oncoming_lost).
- EgoSpeed providers (manual staleness, CSV file, NMEA $GPRMC/$GPVTG parsing,
  graceful missing GPS).
- SpatialEstimation fault handling (M1 failed, M2 failed, missing calib, exception).
- Occlusion detection with larger overlapping box.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from sova.config import load_config
from sova.m3_spatial.calibration import CameraModel
from sova.m3_spatial.ego_speed import (
    FileEgoSpeed,
    ManualEgoSpeed,
    NMEAEgoSpeed,
    parse_nmea_speed_mps,
)
from sova.m3_spatial.ground_plane import ground_to_pixel
from sova.m3_spatial.kalman import DistanceVelocityKF
from sova.m3_spatial.module import (
    SpatialEstimation,
    compute_est_conf,
    detect_occluded_track_ids,
)
from sova.m3_spatial.motion import compute_ttc
from sova.m3_spatial.overlay import format_vehicle_label
from sova.types import (
    Direction,
    FramePacket,
    LaneRegion,
    LaneRole,
    M1Output,
    M2Output,
    Track,
    TrackState,
    VehicleState,
)


def _nmea_sentence(body: str) -> str:
    cs = 0
    for ch in body:
        cs ^= ord(ch)
    return f"${body}*{cs:02X}"


def _make_cam(
    *,
    width: int = 1280,
    height: int = 720,
    fx: float = 1200.0,
    fy: float = 1200.0,
    h_cam_m: float = 2.0,
    pitch_deg: float = 2.0,
) -> CameraModel:
    cx = (width - 1) / 2.0
    cy = (height - 1) / 2.0
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    return CameraModel(
        K=K,
        dist=np.zeros(5, dtype=np.float64),
        image_size=(width, height),
        h_cam_m=h_cam_m,
        pitch_rad=math.radians(pitch_deg),
        lateral_offset_m=0.0,
        source="chessboard",
        rms_reproj_err_px=0.2,
    )


def _make_packet(frame_id: int, t: float, cam: CameraModel) -> FramePacket:
    return FramePacket(
        frame_id=frame_id,
        t=t,
        image=np.zeros((cam.height, cam.width, 3), dtype=np.uint8),
        source_id="synthetic",
    )


def _project_track(
    cam: CameraModel,
    *,
    track_id: int,
    X_m: float,
    Z_m: float,
    width_m: float = 1.8,
    height_m: float = 1.5,
    t: float,
    frame_id: int,
    hits: int,
    pixel_noise_v: float = 0.0,
    pixel_noise_w: float = 0.0,
    conf: float = 0.9,
    state: TrackState | None = None,
    time_since_update: int = 0,
) -> Track:
    left_pt = ground_to_pixel(X_m - width_m / 2.0, Z_m, cam)
    right_pt = ground_to_pixel(X_m + width_m / 2.0, Z_m, cam)
    mid_pt = ground_to_pixel(X_m, Z_m, cam)
    assert left_pt is not None and right_pt is not None and mid_pt is not None

    x1 = min(left_pt[0], right_pt[0]) - 0.5 * pixel_noise_w
    x2 = max(left_pt[0], right_pt[0]) + 0.5 * pixel_noise_w
    if x2 <= x1 + 2.0:
        x2 = x1 + 2.0
    y2 = mid_pt[1] + pixel_noise_v
    h_px = max(4.0, cam.fy * height_m / Z_m)
    y1 = max(0.0, y2 - h_px)
    bc = ((x1 + x2) / 2.0, y2)
    st = state if state is not None else (TrackState.confirmed if hits >= 5 else TrackState.tentative)
    return Track(
        track_id=track_id,
        cls_name="car",
        conf=conf,
        xyxy=(x1, y1, x2, y2),
        bottom_center=bc,
        history=((t, bc[0], bc[1]),),
        state=st,
        age=hits,
        hits=hits,
        time_since_update=time_since_update,
        frame_id=frame_id,
        t=t,
    )


def test_synthetic_closing_15mps_from_150m_ttc_within_15pct() -> None:
    """Synthetic pinhole test: closing at 15 m/s from 150 m with pixel noise.

    After 1 s of observations at 15 Hz, estimated TTC must be within +-15% of
    the true TTC. REAL ROADS WILL BE WORSE (pitch bumps, non-flat terrain,
    calibration drift, partial occlusion, and detector jitter).
    """
    cfg = load_config()
    cam = _make_cam(fx=1600.0, fy=1600.0, h_cam_m=2.2, pitch_deg=1.5)
    m3 = SpatialEstimation(cfg, camera_model=cam)

    rng = np.random.default_rng(42)
    z0 = 150.0
    v_true = -15.0  # negative = closing
    fps = 15.0
    dt = 1.0 / fps
    n_frames = 25  # ~1.6 s

    vs_after_1s: VehicleState | None = None
    true_ttc_at_check: float | None = None
    for i in range(n_frames):
        t = i * dt
        z_true = z0 + v_true * t
        noise_v = float(rng.normal(0.0, 0.35))
        noise_w = float(rng.normal(0.0, 0.35))
        tr = _project_track(
            cam,
            track_id=1,
            X_m=3.0,  # OPPOSITE lane for traffic_side=left
            Z_m=z_true,
            t=t,
            frame_id=i,
            hits=i + 1,
            pixel_noise_v=noise_v,
            pixel_noise_w=noise_w,
        )
        pkt = _make_packet(i, t, cam)
        m1 = M1Output(frame_id=i, t=t, tracks=[tr], n_detections=1, latency_ms=1.0, ok=True)
        out = m3.process(pkt, m1, None)
        assert out.ok is True
        assert out.calib_ok is True
        if i == 15:  # 1.0 s elapsed
            vs_after_1s = out.vehicles[0]
            true_ttc_at_check = -z_true / v_true

    assert vs_after_1s is not None and true_ttc_at_check is not None
    assert vs_after_1s.lane_role == LaneRole.OPPOSITE
    assert vs_after_1s.direction == Direction.ONCOMING
    assert vs_after_1s.v_rel_mps is not None and vs_after_1s.v_rel_mps < -5.0
    assert vs_after_1s.ttc_valid is True
    assert vs_after_1s.ttc_s is not None and vs_after_1s.ttc_s > 0.0
    rel_err = abs(vs_after_1s.ttc_s - true_ttc_at_check) / true_ttc_at_check
    assert rel_err <= 0.15, (
        f"TTC={vs_after_1s.ttc_s:.2f}s vs true={true_ttc_at_check:.2f}s "
        f"(rel_err={rel_err*100:.1f}%, v_rel={vs_after_1s.v_rel_mps:.2f} m/s)"
    )
    # Finite-difference cross-check should also be negative (closing).
    v_fd = m3.last_fd_vel_mps.get(1)
    assert v_fd is not None and v_fd < -5.0
    # Label formatter includes v_rel and TTC.
    lbl = format_vehicle_label(vs_after_1s)
    assert "v=" in lbl and "TTC=" in lbl


def test_stationary_and_receding_have_no_ttc() -> None:
    cfg = load_config()
    cam = _make_cam()
    m3 = SpatialEstimation(cfg, camera_model=cam)

    # Track 1: stationary at 35 m. Track 2: moving away from 25 m at +10 m/s.
    for i in range(15):
        t = i * 0.1
        tr_stat = _project_track(cam, track_id=1, X_m=0.0, Z_m=35.0, t=t, frame_id=i, hits=i + 1)
        tr_away = _project_track(
            cam, track_id=2, X_m=0.0, Z_m=25.0 + 10.0 * t, t=t, frame_id=i, hits=i + 1
        )
        pkt = _make_packet(i, t, cam)
        m1 = M1Output(frame_id=i, t=t, tracks=[tr_stat, tr_away], n_detections=2, latency_ms=1.0, ok=True)
        out = m3.process(pkt, m1, None)

    by_id = {v.track_id: v for v in out.vehicles}
    assert by_id[1].ttc_s is None and by_id[1].ttc_valid is False
    assert by_id[2].ttc_s is None and by_id[2].ttc_valid is False
    assert by_id[2].v_rel_mps is not None and by_id[2].v_rel_mps > 5.0


def test_compute_ttc_never_negative_or_infinite() -> None:
    assert compute_ttc(30.0, 0.0, eps_v_closing_mps=0.5) == (None, None, False)
    assert compute_ttc(30.0, -0.4, eps_v_closing_mps=0.5) == (None, None, False)
    assert compute_ttc(30.0, 5.0, eps_v_closing_mps=0.5) == (None, None, False)
    assert compute_ttc(0.0, -10.0, eps_v_closing_mps=0.5) == (None, None, False)
    assert compute_ttc(-5.0, -10.0, eps_v_closing_mps=0.5) == (None, None, False)
    assert compute_ttc(30.0, float("nan"), eps_v_closing_mps=0.5) == (None, None, False)
    assert compute_ttc(30.0, float("-inf"), eps_v_closing_mps=0.5) == (None, None, False)

    ttc, sig, valid = compute_ttc(
        60.0, -15.0, eps_v_closing_mps=0.5, d_var=4.0, v_var=1.0, dv_cov=-0.5
    )
    assert valid is True
    assert ttc == pytest.approx(4.0)
    assert sig is not None and sig > 0.0 and math.isfinite(sig)


def test_kalman_outlier_rejection_and_resets() -> None:
    cfg = load_config()
    kf = DistanceVelocityKF(cfg.m3.kf)

    # Steady stream at 40 m with small sigma.
    for i in range(10):
        res = kf.update(i * 0.1, 40.0, 1.0)
        assert res is not None and not res.rejected_last

    # Single huge outlier must be gated (rejected), keeping filter near 40 m.
    out_res = kf.update(1.0, 95.0, 1.0)
    assert out_res is not None
    assert out_res.rejected_last is True
    assert out_res.total_rejections == 1
    assert out_res.dist_m == pytest.approx(40.0, abs=2.0)

    # Second consecutive large jump (>= reset_jump_m) triggers filter reset.
    jump_res = kf.update(1.1, 95.0, 1.0)
    assert jump_res is not None
    assert jump_res.was_reset is True
    assert jump_res.dist_m == pytest.approx(95.0, abs=0.5)

    # Reset when lost longer than reset_lost_frames.
    for k in range(cfg.m3.kf.reset_lost_frames + 1):
        lost_res = kf.predict(1.2 + k * 0.1, mark_lost=True)
    assert lost_res is None
    assert not kf.initialized


def test_est_conf_monotonicity_and_occlusion() -> None:
    cfg = load_config()
    m3_cfg = cfg.m3
    base_kwargs = dict(
        det_conf=0.9,
        hits=10,
        age=12,
        last_nis=0.5,
        consecutive_rejects=0,
        dist_m=30.0,
        sigma_m=1.5,
        role_stable_count=6,
        flags=(),
        m3_cfg=m3_cfg,
        calib_ok=True,
    )
    c_best = compute_est_conf(**base_kwargs)
    assert 0.0 < c_best <= 1.0

    # Worse values on every individual factor must never increase est_conf.
    assert compute_est_conf(**{**base_kwargs, "det_conf": 0.4}) < c_best
    assert compute_est_conf(**{**base_kwargs, "hits": 1}) < c_best
    assert compute_est_conf(**{**base_kwargs, "age": 1}) < c_best
    assert compute_est_conf(**{**base_kwargs, "last_nis": 8.0}) < c_best
    assert compute_est_conf(**{**base_kwargs, "consecutive_rejects": 2}) < c_best
    assert compute_est_conf(**{**base_kwargs, "sigma_m": 15.0}) < c_best
    assert compute_est_conf(**{**base_kwargs, "role_stable_count": 1}) < c_best
    assert compute_est_conf(**{**base_kwargs, "flags": ("dist_inconsistent",)}) < c_best
    assert compute_est_conf(**{**base_kwargs, "flags": ("lane_fallback",)}) < c_best
    assert compute_est_conf(**{**base_kwargs, "flags": ("box_truncated",)}) < c_best
    assert compute_est_conf(**{**base_kwargs, "flags": ("occluded",)}) < c_best
    assert compute_est_conf(**{**base_kwargs, "calib_ok": False}) == 0.0
    assert compute_est_conf(**{**base_kwargs, "dist_m": None}) == 0.0

    # Occlusion helper flags smaller box overlapped by larger box.
    big = Track(
        track_id=1, cls_name="truck", conf=0.9, xyxy=(100, 100, 400, 400),
        bottom_center=(250, 400), history=((0.0, 250, 400),),
        state=TrackState.confirmed, age=5, hits=5, time_since_update=0, frame_id=0, t=0.0,
    )
    small = Track(
        track_id=2, cls_name="car", conf=0.9, xyxy=(320, 200, 420, 300),
        bottom_center=(370, 300), history=((0.0, 370, 300),),
        state=TrackState.confirmed, age=5, hits=5, time_since_update=0, frame_id=0, t=0.0,
    )
    occ = detect_occluded_track_ids([big, small], m3_cfg.occlusion_iou_thresh)
    assert occ == {2}


def test_scene_summary_and_recent_oncoming_lost() -> None:
    cfg = load_config()
    cam = _make_cam()
    m3 = SpatialEstimation(cfg, camera_model=cam)

    # Confirm an oncoming vehicle in OPPOSITE lane and a lead vehicle in EGO_AHEAD.
    for i in range(6):
        t = i * 0.1
        tr_onc = _project_track(
            cam, track_id=1, X_m=3.0, Z_m=70.0 - 15.0 * t, t=t, frame_id=i, hits=i + 1
        )
        tr_lead = _project_track(
            cam, track_id=2, X_m=0.0, Z_m=30.0, t=t, frame_id=i, hits=i + 1
        )
        out = m3.process(
            _make_packet(i, t, cam),
            M1Output(frame_id=i, t=t, tracks=[tr_onc, tr_lead], n_detections=2, latency_ms=1.0, ok=True),
            None,
        )

    assert out.scene.n_oncoming == 1
    assert out.scene.nearest_oncoming is not None and out.scene.nearest_oncoming.track_id == 1
    assert out.scene.lead_ahead is not None and out.scene.lead_ahead.track_id == 2
    assert out.scene.recent_oncoming_lost is False

    # Oncoming track disappears at t=0.6s -> recent_oncoming_lost MUST be True within 2.0s window.
    out_lost = m3.process(
        _make_packet(6, 0.6, cam),
        M1Output(frame_id=6, t=0.6, tracks=[tr_lead], n_detections=1, latency_ms=1.0, ok=True),
        None,
    )
    assert out_lost.scene.n_oncoming == 0
    assert out_lost.scene.recent_oncoming_lost is True

    # After recent_lost_window_s (2.0s) expires -> flag clears.
    out_expired = m3.process(
        _make_packet(7, 3.0, cam),
        M1Output(frame_id=7, t=3.0, tracks=[tr_lead], n_detections=1, latency_ms=1.0, ok=True),
        None,
    )
    assert out_expired.scene.recent_oncoming_lost is False


def test_ego_speed_providers_and_staleness(tmp_path: Path) -> None:
    # Manual with auto_refresh=False goes stale.
    manual = ManualEgoSpeed(36.0, stale_s=2.0, set_at_t=10.0, auto_refresh=False)
    e_ok = manual.get(11.5)
    assert e_ok.valid is True and e_ok.mps == pytest.approx(10.0)
    e_stale = manual.get(12.5)
    assert e_stale.valid is False

    # File CSV provider.
    csv_path = tmp_path / "ego.csv"
    csv_path.write_text("t,speed_kmh\n0.0,36.0\n1.0,54.0\n", encoding="utf-8")
    fprov = FileEgoSpeed(csv_path, stale_s=1.5)
    assert fprov.get(0.5).mps == pytest.approx(10.0)
    assert fprov.get(0.5).valid is True
    assert fprov.get(1.2).mps == pytest.approx(15.0)
    assert fprov.get(5.0).valid is False

    # NMEA parsing ($GPRMC and $GPVTG).
    rmc = _nmea_sentence("GPRMC,123519,A,4807.038,N,01131.000,E,022.4,084.4,230394,003.1,W")
    assert parse_nmea_speed_mps(rmc) == pytest.approx(22.4 * 0.514444)
    vtg = _nmea_sentence("GPVTG,054.7,T,034.4,M,005.5,N,010.8,K")
    assert parse_nmea_speed_mps(vtg) == pytest.approx(10.8 / 3.6)
    # Void fix and bad checksum rejected.
    void_rmc = _nmea_sentence("GPRMC,123519,V,4807.038,N,01131.000,E,022.4,084.4,230394,003.1,W")
    assert parse_nmea_speed_mps(void_rmc) is None
    assert parse_nmea_speed_mps(rmc[:-2] + "00") is None

    # NMEAEgoSpeed degrades safely when port is absent / invalid.
    gps = NMEAEgoSpeed("COM_DOES_NOT_EXIST_99", stale_s=2.0)
    assert gps.get(1.0).valid is False
    assert gps.ingest_line(vtg, 2.0) is True
    assert gps.get(2.5).valid is True
    assert gps.get(5.0).valid is False
    gps.close()


def test_spatial_estimation_degrades_safely_on_missing_inputs() -> None:
    cfg = load_config()
    cam = _make_cam()

    # Missing calibration -> ok=True, calib_ok=False, est_conf=0.0.
    m3_nocal = SpatialEstimation(cfg, calib_path="does_not_exist_calib.yaml")
    tr = _project_track(cam, track_id=1, X_m=0.0, Z_m=25.0, t=0.0, frame_id=0, hits=5)
    out = m3_nocal.process(
        _make_packet(0, 0.0, cam),
        M1Output(frame_id=0, t=0.0, tracks=[tr], n_detections=1, latency_ms=1.0, ok=True),
        None,
    )
    assert out.ok is True
    assert out.calib_ok is False
    assert out.vehicles[0].dist_m is None
    assert out.vehicles[0].est_conf == 0.0

    # Failed M1 / M2 -> ok=True with conservative empty vehicles / lane_fallback.
    m3 = SpatialEstimation(cfg, camera_model=cam)
    m1_bad = M1Output(frame_id=0, t=0.0, tracks=[], n_detections=0, latency_ms=1.0, ok=False)
    m2_bad = M2Output(
        frame_id=0, t=0.0, boundaries=[], regions=[], ego_region_id=None,
        lane_conf=0.0, ego_ref_x_bottom=640.0, synthetic=True,
        backend="none", age_frames=0, latency_ms=0.0, ok=False,
    )
    out_m1bad = m3.process(_make_packet(0, 0.0, cam), m1_bad, m2_bad)
    assert out_m1bad.ok is True
    assert out_m1bad.vehicles == []
    assert out_m1bad.calib_ok is True

    out_m2bad = m3.process(
        _make_packet(1, 0.1, cam),
        M1Output(frame_id=1, t=0.1, tracks=[tr], n_detections=1, latency_ms=1.0, ok=True),
        m2_bad,
    )
    assert out_m2bad.ok is True
    assert "lane_fallback" in out_m2bad.vehicles[0].flags

    # Unexpected exception inside ego_speed_provider -> ok=False, never raises.
    class _BrokenSpeed:
        def get(self, t: float):
            raise RuntimeError("boom")

        def close(self) -> None:
            pass

    m3_boom = SpatialEstimation(cfg, camera_model=cam, ego_speed_provider=_BrokenSpeed())  # type: ignore[arg-type]
    out_boom = m3_boom.process(_make_packet(0, 0.0, cam), m1_bad, m2_bad)
    assert out_boom.ok is False
    assert out_boom.calib_ok is False
