"""Unit tests for Day 9 M3 association, fused distance, direction, and overlay."""

from __future__ import annotations

import math

import numpy as np
import pytest

from sova.config import load_config
from sova.m3_spatial.association import LaneAssociator, classify_lateral_band
from sova.m3_spatial.calibration import CameraModel
from sova.m3_spatial.direction import DirectionClassifier
from sova.m3_spatial.distance import (
    estimate_ground_plane_distance,
    estimate_size_prior_distance,
    estimate_vehicle_distance,
    fuse_distance_estimates,
)
from sova.m3_spatial.ground_plane import ground_to_pixel
from sova.m3_spatial.overlay import Day9SpatialEstimator, draw_vehicles, format_vehicle_label
from sova.types import Direction, LaneRegion, LaneRole, M1Output, M2Output, Track, TrackState


def _make_cam(
    *,
    width: int = 1280,
    height: int = 720,
    fx: float = 950.0,
    fy: float = 950.0,
    h_cam_m: float = 1.6,
    pitch_deg: float = 3.0,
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


def _project_vehicle_track(
    cam: CameraModel,
    *,
    track_id: int = 1,
    cls_name: str = "car",
    X_m: float,
    Z_m: float,
    width_m: float = 1.8,
    height_m: float = 1.5,
    t: float = 0.0,
    frame_id: int = 0,
    hits: int = 5,
    conf: float = 0.9,
) -> Track:
    """Project a 3D box at (X_m, Z_m) onto the pinhole camera image."""
    left_pt = ground_to_pixel(X_m - width_m / 2.0, Z_m, cam)
    right_pt = ground_to_pixel(X_m + width_m / 2.0, Z_m, cam)
    mid_pt = ground_to_pixel(X_m, Z_m, cam)
    assert left_pt is not None and right_pt is not None and mid_pt is not None

    x1 = min(left_pt[0], right_pt[0])
    x2 = max(left_pt[0], right_pt[0])
    y2 = mid_pt[1]
    h_px = cam.fy * height_m / Z_m
    y1 = max(0.0, y2 - h_px)
    bc = ((x1 + x2) / 2.0, y2)
    return Track(
        track_id=track_id,
        cls_name=cls_name,
        conf=conf,
        xyxy=(x1, y1, x2, y2),
        bottom_center=bc,
        history=((t, bc[0], bc[1]),),
        state=TrackState.confirmed if hits >= 5 else TrackState.tentative,
        age=hits,
        hits=hits,
        time_since_update=0,
        frame_id=frame_id,
        t=t,
    )


def _make_m2(
    *,
    ego_poly: np.ndarray,
    opp_poly: np.ndarray,
    adj_poly: np.ndarray | None = None,
    lane_conf: float = 0.85,
    synthetic: bool = False,
    ok: bool = True,
) -> M2Output:
    regions = [
        LaneRegion(region_id=0, polygon=ego_poly, left_boundary=0, right_boundary=1, role="EGO"),
        LaneRegion(region_id=1, polygon=opp_poly, left_boundary=1, right_boundary=2, role="OPPOSITE"),
    ]
    if adj_poly is not None:
        regions.append(
            LaneRegion(region_id=2, polygon=adj_poly, left_boundary=None, right_boundary=0, role="ADJACENT_SAME")
        )
    return M2Output(
        frame_id=0,
        t=0.0,
        boundaries=[],
        regions=regions,
        ego_region_id=0,
        lane_conf=lane_conf,
        ego_ref_x_bottom=640.0,
        synthetic=synthetic,
        backend="hybrid",
        age_frames=0,
        latency_ms=1.0,
        ok=ok,
    )


def test_dual_cue_distance_and_inverse_variance_fusion() -> None:
    cfg = load_config()
    cam = _make_cam()
    true_z = 30.0
    tr = _project_vehicle_track(cam, X_m=0.0, Z_m=true_z, width_m=cfg.m3.class_width_m["car"])

    lat, z_gp, sig_gp, gp_flags = estimate_ground_plane_distance(
        tr.bottom_center, cam, cfg.m3.pixel_sigma_px, frame_size=cam.image_size
    )
    assert gp_flags == ()
    assert lat == pytest.approx(0.0, abs=0.05)
    assert z_gp == pytest.approx(true_z, rel=0.01)
    assert sig_gp is not None and sig_gp > 0.0

    z_sz, sig_sz, sz_flags = estimate_size_prior_distance(tr, cam, cfg.m3, cam.image_size)
    assert sz_flags == ()
    assert z_sz == pytest.approx(true_z, rel=0.01)
    assert sig_sz is not None and sig_sz > 0.0

    est = estimate_vehicle_distance(tr, cam, cfg.m3, cam.image_size)
    assert est.source == "fused"
    assert est.dist_m == pytest.approx(true_z, rel=0.01)
    assert est.sigma_m is not None
    # Fused sigma must be strictly smaller than each individual sigma.
    assert est.sigma_m < sig_gp
    assert est.sigma_m < sig_sz
    assert "dist_inconsistent" not in est.flags
    assert est.conf_scale == pytest.approx(1.0)


def test_inconsistent_distance_reports_smaller_and_lowers_conf() -> None:
    cfg = load_config()
    est = fuse_distance_estimates(
        (25.0, 2.0),
        (45.0, 4.0),
        cfg.m3,
        lateral_m=3.0,
    )
    assert est.source == "fused_conservative"
    assert est.dist_m == pytest.approx(25.0)
    assert est.sigma_m == pytest.approx(2.0)
    assert "dist_inconsistent" in est.flags
    assert est.conf_scale == pytest.approx(cfg.m3.inconsistent_conf_scale)
    assert est.conf_scale < 1.0

    # Reverse order: size prior smaller than ground plane.
    est2 = fuse_distance_estimates((50.0, 5.0), (22.0, 3.0), cfg.m3)
    assert est2.dist_m == pytest.approx(22.0)
    assert est2.sigma_m == pytest.approx(3.0)
    assert "dist_inconsistent" in est2.flags

    # Also verify Day9SpatialEstimator lowers est_conf on inconsistency.
    cam = _make_cam()
    # Car placed at Z=30m ground plane, but rendered with wide truck width (3.0m -> Z_sz ~= 18m).
    tr_mismatch = _project_vehicle_track(cam, X_m=0.0, Z_m=30.0, width_m=3.2)
    tr_good = _project_vehicle_track(cam, track_id=2, X_m=0.0, Z_m=30.0, width_m=1.8)
    m1 = M1Output(frame_id=0, t=0.0, tracks=[tr_mismatch, tr_good], n_detections=2, latency_ms=1.0, ok=True)
    sp = Day9SpatialEstimator(cfg)
    states = sp.process_tracks(m1, None, cam, cam.image_size)
    s_bad, s_good = states[0], states[1]
    assert "dist_inconsistent" in s_bad.flags
    assert s_bad.dist_m is not None and s_bad.dist_m < 25.0
    assert s_bad.est_conf < s_good.est_conf
    # Velocity and TTC must stay None / False until Day 10.
    assert s_good.dist_filtered_m is None
    assert s_good.v_rel_mps is None
    assert s_good.ttc_s is None
    assert s_good.ttc_valid is False


def test_above_horizon_and_no_calibration_return_none() -> None:
    cfg = load_config()
    cam = _make_cam()
    tr_high = Track(
        track_id=10,
        cls_name="car",
        conf=0.8,
        xyxy=(600.0, 50.0, 660.0, 120.0),
        bottom_center=(630.0, 120.0),  # far above horizon (~310 px)
        history=((0.0, 630.0, 120.0),),
        state=TrackState.confirmed,
        age=5,
        hits=5,
        time_since_update=0,
        frame_id=0,
        t=0.0,
    )
    est_above = estimate_vehicle_distance(tr_high, cam, cfg.m3, cam.image_size)
    assert est_above.dist_m is None
    assert "above_horizon" in est_above.flags
    assert est_above.conf_scale == 0.0

    tr_ok = _project_vehicle_track(cam, X_m=0.0, Z_m=25.0)
    est_nocal = estimate_vehicle_distance(tr_ok, None, cfg.m3, cam.image_size)
    assert est_nocal.dist_m is None
    assert "no_calibration" in est_nocal.flags
    assert est_nocal.conf_scale == 0.0

    est_mismatch = estimate_vehicle_distance(tr_ok, cam, cfg.m3, (640, 360))
    assert est_mismatch.dist_m is None
    assert "calib_size_mismatch" in est_mismatch.flags


def test_truncated_bbox_disables_size_prior() -> None:
    cfg = load_config()
    cam = _make_cam()
    tr_edge = Track(
        track_id=11,
        cls_name="car",
        conf=0.85,
        xyxy=(0.0, 400.0, 180.0, 520.0),
        bottom_center=(90.0, 520.0),
        history=((0.0, 90.0, 520.0),),
        state=TrackState.confirmed,
        age=5,
        hits=5,
        time_since_update=0,
        frame_id=0,
        t=0.0,
    )
    z_sz, sig_sz, flags = estimate_size_prior_distance(tr_edge, cam, cfg.m3, cam.image_size)
    assert z_sz is None and sig_sz is None
    assert "box_truncated" in flags

    est = estimate_vehicle_distance(tr_edge, cam, cfg.m3, cam.image_size)
    assert est.source == "ground_plane"
    assert est.dist_m is not None
    assert "box_truncated" in est.flags


def test_role_association_hysteresis_and_both_traffic_sides() -> None:
    cfg = load_config()
    cam = _make_cam()

    # Lateral-band fallback for both traffic sides.
    assert classify_lateral_band(0.5, lane_width_m=3.0, off_road_half_width_lanes=1.5, traffic_side="left") == LaneRole.EGO_AHEAD
    assert classify_lateral_band(3.0, lane_width_m=3.0, off_road_half_width_lanes=1.5, traffic_side="left") == LaneRole.OPPOSITE
    assert classify_lateral_band(-3.0, lane_width_m=3.0, off_road_half_width_lanes=1.5, traffic_side="left") == LaneRole.ADJACENT_SAME
    assert classify_lateral_band(6.0, lane_width_m=3.0, off_road_half_width_lanes=1.5, traffic_side="left") == LaneRole.OFF_ROAD

    assert classify_lateral_band(-3.0, lane_width_m=3.0, off_road_half_width_lanes=1.5, traffic_side="right") == LaneRole.OPPOSITE
    assert classify_lateral_band(3.0, lane_width_m=3.0, off_road_half_width_lanes=1.5, traffic_side="right") == LaneRole.ADJACENT_SAME

    # Hysteresis with M2 polygons: switching OPPOSITE -> EGO_AHEAD requires lane_role_min_frames (3).
    ego_poly = np.array([[450, 350], [650, 350], [720, 719], [360, 719]], dtype=np.float32)
    opp_poly = np.array([[650, 350], [900, 350], [1050, 719], [720, 719]], dtype=np.float32)
    m2_good = _make_m2(ego_poly=ego_poly, opp_poly=opp_poly, lane_conf=0.85, synthetic=False)

    assoc = LaneAssociator(cfg.m3, lane_conf_min=cfg.m2.lane_conf_min, traffic_side="left")
    in_opp = Track(
        track_id=5, cls_name="car", conf=0.9, xyxy=(760, 420, 840, 520),
        bottom_center=(800, 520), history=((0.0, 800, 520),), state=TrackState.confirmed,
        age=5, hits=5, time_since_update=0, frame_id=0, t=0.0,
    )
    in_ego = Track(
        track_id=5, cls_name="car", conf=0.9, xyxy=(520, 420, 600, 520),
        bottom_center=(560, 520), history=((0.1, 560, 520),), state=TrackState.confirmed,
        age=6, hits=6, time_since_update=0, frame_id=1, t=0.1,
    )

    r0 = assoc.associate(in_opp, m2_good, cam, frame_size=cam.image_size)
    assert r0.lane_role == LaneRole.OPPOSITE
    assert "lane_fallback" not in r0.flags

    r1 = assoc.associate(in_ego, m2_good, cam, frame_size=cam.image_size)
    assert r1.lane_role == LaneRole.OPPOSITE  # held (1/3)
    r2 = assoc.associate(in_ego, m2_good, cam, frame_size=cam.image_size)
    assert r2.lane_role == LaneRole.OPPOSITE  # held (2/3)
    r3 = assoc.associate(in_ego, m2_good, cam, frame_size=cam.image_size)
    assert r3.lane_role == LaneRole.EGO_AHEAD  # switched (3/3)

    # Synthetic M2 triggers lane_fallback and respects right-hand traffic.
    m2_syn = _make_m2(ego_poly=ego_poly, opp_poly=opp_poly, lane_conf=0.15, synthetic=True)
    assoc_right = LaneAssociator(cfg.m3, lane_conf_min=cfg.m2.lane_conf_min, traffic_side="right")
    tr_left_lane = _project_vehicle_track(cam, track_id=9, X_m=-3.0, Z_m=25.0)
    res_fb = assoc_right.associate(tr_left_lane, m2_syn, cam, frame_size=cam.image_size)
    assert "lane_fallback" in res_fb.flags
    assert res_fb.lane_role == LaneRole.OPPOSITE


def test_direction_on_synthetic_trajectories() -> None:
    cfg = load_config()
    cam = _make_cam()

    # 1. Oncoming vehicle in OPPOSITE lane closing at 15 m/s -> UNKNOWN until min_track_hits, then ONCOMING.
    clf = DirectionClassifier(cfg.m3)
    results = []
    for i in range(6):
        t = i * 0.1
        z = 50.0 - 15.0 * t
        tr = _project_vehicle_track(cam, track_id=1, X_m=3.0, Z_m=z, t=t, frame_id=i, hits=i + 1)
        est = estimate_vehicle_distance(tr, cam, cfg.m3, cam.image_size)
        results.append(clf.update(tr, LaneRole.OPPOSITE, est.dist_m))
    assert all(r.direction == Direction.UNKNOWN for r in results[:4])
    assert results[4].direction == Direction.ONCOMING
    assert results[5].direction == Direction.ONCOMING
    assert results[5].dist_slope_mps is not None and results[5].dist_slope_mps < -10.0

    # 2. Slower vehicle closing in EGO_AHEAD MUST be SAME_DIR, NEVER ONCOMING.
    for i in range(6):
        t = i * 0.1
        z = 40.0 - 5.0 * t
        tr = _project_vehicle_track(cam, track_id=2, X_m=0.0, Z_m=z, t=t, frame_id=i, hits=i + 1)
        est = estimate_vehicle_distance(tr, cam, cfg.m3, cam.image_size)
        res = clf.update(tr, LaneRole.EGO_AHEAD, est.dist_m)
    assert res.direction == Direction.SAME_DIR

    # 3. Vehicle pulling away in ADJACENT_SAME -> SAME_DIR.
    for i in range(6):
        t = i * 0.1
        z = 25.0 + 6.0 * t
        tr = _project_vehicle_track(cam, track_id=3, X_m=-3.0, Z_m=z, t=t, frame_id=i, hits=i + 1)
        est = estimate_vehicle_distance(tr, cam, cfg.m3, cam.image_size)
        res_rec = clf.update(tr, LaneRole.ADJACENT_SAME, est.dist_m)
    assert res_rec.direction == Direction.SAME_DIR

    # 4. Constant distance -> STATIONARY.
    for i in range(6):
        t = i * 0.1
        tr = _project_vehicle_track(cam, track_id=4, X_m=0.0, Z_m=30.0, t=t, frame_id=i, hits=i + 1)
        est = estimate_vehicle_distance(tr, cam, cfg.m3, cam.image_size)
        res_stat = clf.update(tr, LaneRole.EGO_AHEAD, est.dist_m)
    assert res_stat.direction == Direction.STATIONARY

    # 5. Closing vehicle with UNKNOWN lane role -> UNKNOWN (cannot separate ego vs oncoming).
    for i in range(6):
        t = i * 0.1
        z = 45.0 - 10.0 * t
        tr = _project_vehicle_track(cam, track_id=5, X_m=0.0, Z_m=z, t=t, frame_id=i, hits=i + 1)
        est = estimate_vehicle_distance(tr, cam, cfg.m3, cam.image_size)
        res_unk = clf.update(tr, LaneRole.UNKNOWN, est.dist_m)
    assert res_unk.direction == Direction.UNKNOWN


def test_overlay_helper_draws_labels() -> None:
    cfg = load_config()
    cam = _make_cam()
    tr = _project_vehicle_track(cam, X_m=3.0, Z_m=28.0)
    m1 = M1Output(frame_id=0, t=0.0, tracks=[tr], n_detections=1, latency_ms=1.0, ok=True)
    sp = Day9SpatialEstimator(cfg)
    states = sp.process_tracks(m1, None, cam, cam.image_size)
    label = format_vehicle_label(states[0])
    assert "#1" in label
    assert "OPPOSITE" in label
    assert "+-" in label

    canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
    out = draw_vehicles(canvas, m1.tracks, states)
    assert out.shape == (720, 1280, 3)
    assert int(np.sum(out)) > 0


def test_classify_lateral_band_multi_lane() -> None:
    assert (
        classify_lateral_band(
            3.0,
            lane_width_m=3.0,
            off_road_half_width_lanes=1.5,
            traffic_side="left",
            road_type="two_lane",
        )
        == LaneRole.OPPOSITE
    )
    assert (
        classify_lateral_band(
            3.0,
            lane_width_m=3.0,
            off_road_half_width_lanes=1.5,
            traffic_side="left",
            road_type="multi_lane",
        )
        == LaneRole.ADJACENT_SAME
    )
    assert (
        classify_lateral_band(
            -3.0,
            lane_width_m=3.0,
            off_road_half_width_lanes=1.5,
            traffic_side="right",
            road_type="multi_lane",
        )
        == LaneRole.ADJACENT_SAME
    )


def test_m2_vertical_miss_extrapolates_using_lateral_m() -> None:
    cfg = load_config(overrides=["road_type=multi_lane"])
    cam = _make_cam()
    # M2 region covers only y in [280, 480]; vehicle sits below at y=600.
    poly = np.array([[500, 280], [780, 280], [820, 480], [460, 480]], dtype=np.float32)
    m2 = M2Output(
        frame_id=0,
        t=0.0,
        boundaries=[],
        regions=[LaneRegion(region_id=0, polygon=poly, left_boundary=None, right_boundary=None, role="EGO")],
        ego_region_id=0,
        lane_conf=0.85,
        ego_ref_x_bottom=640.0,
        synthetic=False,
        backend="stub",
        age_frames=0,
        latency_ms=1.0,
        ok=True,
    )
    assoc = LaneAssociator(
        cfg.m3,
        lane_conf_min=cfg.m2.lane_conf_min,
        traffic_side=cfg.traffic_side,
        road_type=cfg.road_type,
    )
    tr = Track(
        track_id=1,
        cls_name="car",
        conf=0.85,
        xyxy=(590.0, 480.0, 690.0, 600.0),
        bottom_center=(640.0, 600.0),
        history=((0.0, 640.0, 600.0),),
        state=TrackState.confirmed,
        age=5,
        hits=5,
        time_since_update=0,
        frame_id=0,
        t=0.0,
    )
    res = assoc.associate(tr, m2, cam, frame_size=cam.image_size, lateral_m=0.2)
    assert res.lane_role == LaneRole.EGO_AHEAD
    assert "lane_extrapolated" in res.flags
