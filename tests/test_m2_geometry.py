"""Unit tests for M2 geometry, roles, fallback, smoothing, and lane_conf (Day 7)."""

from __future__ import annotations

import numpy as np
import pytest

from sova.config import load_config
from sova.m2_lane.geometry import (
    LaneStructureEstimator,
    build_regions_with_roles,
    compute_lane_conf,
    fit_boundary_ransac,
)
from sova.m2_lane.ufld_backend import RawLanes
from sova.types import LaneBoundary


def _line_points(
    x_bot: float,
    x_top: float,
    *,
    y_bot: float = 710.0,
    y_top: float = 360.0,
    n: int = 20,
    curve_px: float = 0.0,
) -> np.ndarray:
    ys = np.linspace(y_top, y_bot, n, dtype=np.float64)
    frac = (ys - y_top) / max(1.0, y_bot - y_top)
    xs = x_top + frac * (x_bot - x_top) + curve_px * (frac - 0.5) ** 2
    return np.stack([xs, ys], axis=1).astype(np.float32)


def _make_raw(lanes: list[np.ndarray], confs: list[float], backend: str = "ufld_v2") -> RawLanes:
    return RawLanes(
        lanes=lanes,
        confidences=confs,
        lane_indices=list(range(len(lanes))),
        latency_ms=5.0,
        backend=backend,
    )


def test_fit_boundary_ransac_rejects_outliers() -> None:
    cfg = load_config()
    pts = _line_points(400.0, 580.0, n=24, curve_px=15.0)
    # Inject 4 gross outliers (> ransac_inlier_px = 12 px).
    pts[3, 0] += 180.0
    pts[8, 0] -= 210.0
    pts[14, 0] += 140.0
    pts[20, 0] -= 160.0

    fitted = fit_boundary_ransac(pts, img_height=720, img_width=1280, conf=0.85, cfg=cfg.m2)
    assert fitted is not None
    assert fitted.residual_px < 4.0
    assert fitted.points.shape == (cfg.m2.geometry.resample_points, 2)
    # Clean line x at ref_y = 0.70 * 719 = 503.3 is ~506 px.
    assert 495.0 < fitted.x_ref < 520.0


def test_fit_boundary_discards_short_and_sparse_lines() -> None:
    cfg = load_config()
    # Too few points (< min_points=5)
    few = _line_points(400.0, 500.0, n=4)
    assert fit_boundary_ransac(few, img_height=720, img_width=1280, conf=0.9, cfg=cfg.m2) is None

    # Too little vertical extent (< 0.12 * 720 = 86.4 px)
    short = _line_points(400.0, 420.0, y_top=500.0, y_bot=540.0, n=12)
    assert fit_boundary_ransac(short, img_height=720, img_width=1280, conf=0.9, cfg=cfg.m2) is None


@pytest.mark.parametrize(
    "traffic_side,expected_roles",
    [
        ("left", ["ADJACENT_SAME", "EGO", "OPPOSITE", "UNKNOWN"]),
        ("right", ["OPPOSITE", "EGO", "ADJACENT_SAME", "UNKNOWN"]),
    ],
)
def test_role_assignment_both_traffic_sides(traffic_side: str, expected_roles: list[str]) -> None:
    cfg = load_config(overrides=[f"traffic_side={traffic_side}"])
    # Five boundaries -> four regions across 1280px wide frame.
    # Regions at ref_y=647: [100,320], [320,660], [660,920], [920,1180], [1180..]
    xs_bot = [100.0, 360.0, 740.0, 980.0, 1200.0]
    xs_top = [340.0, 480.0, 680.0, 820.0, 960.0]
    boundaries: list[LaneBoundary] = []
    for idx, (xb, xt) in enumerate(zip(xs_bot, xs_top)):
        pts = _line_points(xb, xt)
        coeffs = tuple(float(c) for c in np.polyfit(pts[:, 1], pts[:, 0], 2))
        boundaries.append(LaneBoundary(idx=idx, points=pts, poly=coeffs, conf=0.8, synthetic=False))

    # Camera centre 639.5 lies inside region 1 ([360, 740] at bottom).
    regions, ego_id = build_regions_with_roles(
        boundaries,
        img_width=1280,
        img_height=720,
        ego_ref_x_bottom=639.5,
        traffic_side=traffic_side,
        cfg=cfg.m2,
    )
    assert ego_id == 1
    assert [r.role for r in regions] == expected_roles


def test_geometry_sorts_boundaries_left_to_right() -> None:
    cfg = load_config()
    est = LaneStructureEstimator(cfg.m2, traffic_side="left")
    # Pass right boundary first, then left boundary.
    right_lane = _line_points(950.0, 760.0)
    left_lane = _line_points(320.0, 520.0)
    out = est.update(
        _make_raw([right_lane, left_lane], [0.8, 0.85]),
        frame_id=0,
        t=0.0,
        img_width=1280,
        img_height=720,
    )
    assert out.ok is True
    assert out.synthetic is False
    assert len(out.boundaries) == 2
    assert out.boundaries[0].idx == 0
    assert out.boundaries[1].idx == 1
    assert out.boundaries[0].points[-1, 0] < out.boundaries[1].points[-1, 0]
    assert out.ego_region_id == 0
    assert out.regions[0].role == "EGO"


def test_missing_markings_give_synthetic_low_conf() -> None:
    cfg = load_config()
    est = LaneStructureEstimator(cfg.m2, traffic_side="left")
    out = est.update(
        _make_raw([], []),
        frame_id=0,
        t=0.0,
        img_width=1280,
        img_height=720,
    )
    assert out.ok is True
    assert out.synthetic is True
    assert out.lane_conf <= cfg.m2.synthetic.max_conf
    assert out.lane_conf < cfg.m2.lane_conf_min
    assert len(out.boundaries) == 2
    assert all(b.synthetic for b in out.boundaries)
    assert len(out.regions) == 1
    assert out.regions[0].role == "EGO"


def test_hold_and_decay_then_synthetic_fallback() -> None:
    cfg = load_config(overrides=["m2.hold_frames=3", "m2.geometry.hold_decay=0.8"])
    est = LaneStructureEstimator(cfg.m2, traffic_side="left")
    good = _make_raw([_line_points(300.0, 520.0), _line_points(960.0, 740.0)], [0.85, 0.85])
    empty = _make_raw([], [])

    out0 = est.update(good, frame_id=0, t=0.0, img_width=1280, img_height=720)
    assert not out0.synthetic
    assert out0.age_frames == 0

    prev_conf = out0.lane_conf
    for age in range(1, 4):
        held = est.update(empty, frame_id=age, t=age * 0.1, img_width=1280, img_height=720)
        assert not held.synthetic
        assert held.age_frames == age
        assert held.lane_conf < prev_conf
        prev_conf = held.lane_conf

    expired = est.update(empty, frame_id=4, t=0.4, img_width=1280, img_height=720)
    assert expired.synthetic is True
    assert expired.lane_conf <= cfg.m2.synthetic.max_conf


def test_smoothing_and_abrupt_scene_change_reset() -> None:
    cfg = load_config(overrides=["m2.geometry.ema_alpha=0.5", "m2.geometry.scene_change_px=100.0"])
    est = LaneStructureEstimator(cfg.m2, traffic_side="left")

    base = _make_raw([_line_points(300.0, 500.0), _line_points(900.0, 700.0)], [0.85, 0.85])
    out0 = est.update(base, frame_id=0, t=0.0, img_width=1280, img_height=720)
    x0 = float(out0.boundaries[0].points[-1, 0])

    # Small shift (40 px < 100 px) -> smoothed halfway between old and new.
    small = _make_raw([_line_points(340.0, 540.0), _line_points(940.0, 740.0)], [0.85, 0.85])
    out1 = est.update(small, frame_id=1, t=0.1, img_width=1280, img_height=720)
    x1 = float(out1.boundaries[0].points[-1, 0])
    assert x0 + 5.0 < x1 < 335.0

    # Large shift (> 100 px) -> reset immediately to new lane.
    jump = _make_raw([_line_points(520.0, 620.0), _line_points(1120.0, 820.0)], [0.85, 0.85])
    out2 = est.update(jump, frame_id=2, t=0.2, img_width=1280, img_height=720)
    x2 = float(out2.boundaries[0].points[-1, 0])
    assert abs(x2 - 520.0) < 5.0


def test_lane_conf_monotonicity() -> None:
    cfg = load_config()
    base = dict(
        mean_exist_conf=0.8,
        n_boundaries=3,
        mean_residual_px=5.0,
        mean_shift_px=5.0,
        hold_age=0,
        synthetic=False,
        cfg=cfg.m2,
    )

    # Lower existence confidence never increases lane_conf.
    c_hi = compute_lane_conf(**{**base, "mean_exist_conf": 0.9})
    c_mid = compute_lane_conf(**{**base, "mean_exist_conf": 0.6})
    c_lo = compute_lane_conf(**{**base, "mean_exist_conf": 0.2})
    assert c_hi >= c_mid >= c_lo

    # Fewer boundaries never increases lane_conf.
    b4 = compute_lane_conf(**{**base, "n_boundaries": 4})
    b3 = compute_lane_conf(**{**base, "n_boundaries": 3})
    b2 = compute_lane_conf(**{**base, "n_boundaries": 2})
    b1 = compute_lane_conf(**{**base, "n_boundaries": 1})
    b0 = compute_lane_conf(**{**base, "n_boundaries": 0})
    assert b4 >= b3 >= b2 >= b1 >= b0

    # Higher fit residual never increases lane_conf.
    r0 = compute_lane_conf(**{**base, "mean_residual_px": 0.0})
    r10 = compute_lane_conf(**{**base, "mean_residual_px": 10.0})
    r40 = compute_lane_conf(**{**base, "mean_residual_px": 40.0})
    assert r0 >= r10 >= r40

    # Larger temporal shift never increases lane_conf.
    s0 = compute_lane_conf(**{**base, "mean_shift_px": 0.0})
    s20 = compute_lane_conf(**{**base, "mean_shift_px": 20.0})
    s100 = compute_lane_conf(**{**base, "mean_shift_px": 100.0})
    assert s0 >= s20 >= s100

    # Older hold age never increases lane_conf.
    h0 = compute_lane_conf(**{**base, "hold_age": 0})
    h2 = compute_lane_conf(**{**base, "hold_age": 2})
    h5 = compute_lane_conf(**{**base, "hold_age": 5})
    assert h0 >= h2 >= h5

    # Raw UFLD-v2 existence prob alone (~0.8) with bad residual/shift stays honest.
    bad = compute_lane_conf(
        mean_exist_conf=0.8,
        n_boundaries=2,
        mean_residual_px=60.0,
        mean_shift_px=150.0,
        hold_age=0,
        synthetic=False,
        cfg=cfg.m2,
    )
    assert bad < cfg.m2.lane_conf_min


def test_geometry_suppresses_duplicate_overlapping_lanes() -> None:
    cfg = load_config()
    est = LaneStructureEstimator(cfg.m2, traffic_side="left")
    left = _line_points(300.0, 520.0)
    center_hi = _line_points(920.0, 700.0)
    center_dup = _line_points(938.0, 714.0)  # overlaps center_hi (< dup_merge_px=60)
    out = est.update(
        _make_raw([left, center_hi, center_dup], [0.85, 0.90, 0.65]),
        frame_id=0,
        t=0.0,
        img_width=1280,
        img_height=720,
    )
    assert out.synthetic is False
    assert len(out.boundaries) == 2
    assert out.boundaries[1].conf == pytest.approx(0.90)


def test_geometry_suppresses_crossing_lanes_in_near_field() -> None:
    cfg = load_config()
    est = LaneStructureEstimator(cfg.m2, traffic_side="left")
    strong = _line_points(320.0, 540.0)
    cross_weak = _line_points(620.0, 340.0)  # crosses strong inside [0.55*H, H]
    out = est.update(
        _make_raw([strong, cross_weak], [0.90, 0.60]),
        frame_id=0,
        t=0.0,
        img_width=1280,
        img_height=720,
    )
    # Only 1 non-crossing boundary survives -> synthetic low-confidence corridor.
    assert out.synthetic is True
    assert out.lane_conf <= cfg.m2.synthetic.max_conf


def test_fit_boundary_rejects_near_horizontal_and_wild_zigzag() -> None:
    cfg = load_config()
    # Near-horizontal line (dy=120, dx=800 -> slope=0.15 < min_abs_slope=0.22)
    horiz = _line_points(1000.0, 200.0, y_top=460.0, y_bot=580.0, n=20)
    assert fit_boundary_ransac(horiz, img_height=720, img_width=1280, conf=0.85, cfg=cfg.m2) is None

    # Wildly curved U-shape (chord deviation >> max_chord_dev_frac * 1280)
    wild = _line_points(600.0, 600.0, y_top=360.0, y_bot=710.0, n=24, curve_px=900.0)
    assert fit_boundary_ransac(wild, img_height=720, img_width=1280, conf=0.85, cfg=cfg.m2) is None

    # Alternating zigzag noise (fails inlier fraction)
    zigzag = _line_points(500.0, 550.0, y_top=360.0, y_bot=710.0, n=24)
    zigzag[::2, 0] += 55.0
    zigzag[1::2, 0] -= 55.0
    assert fit_boundary_ransac(zigzag, img_height=720, img_width=1280, conf=0.85, cfg=cfg.m2) is None


def test_fit_boundary_gates_low_ufld_loc_prob() -> None:
    cfg = load_config()
    pts = _line_points(400.0, 540.0, y_top=300.0, y_bot=550.0, n=20)
    assert (
        fit_boundary_ransac(
            pts,
            img_height=720,
            img_width=1280,
            conf=0.90,
            cfg=cfg.m2,
            loc_prob=0.03,
            source="ufld",
        )
        is None
    )
    assert (
        fit_boundary_ransac(
            pts,
            img_height=720,
            img_width=1280,
            conf=0.90,
            cfg=cfg.m2,
            loc_prob=0.30,
            source="ufld",
        )
        is not None
    )


def test_ego_region_surface_check_rejects_blue_shirt_and_dark_helmet() -> None:
    from sova.m2_lane.geometry import is_ego_region_road_like

    cfg = load_config().m2
    poly = np.array([[320, 680], [500, 380], [780, 380], [960, 680]], dtype=np.float32)

    asphalt = np.full((720, 1280, 3), (125, 125, 128), dtype=np.uint8)
    assert is_ego_region_road_like(asphalt, poly, cfg) is True

    blue_shirt = np.full((720, 1280, 3), (220, 120, 30), dtype=np.uint8)
    assert is_ego_region_road_like(blue_shirt, poly, cfg) is False

    dark_helmet = np.full((720, 1280, 3), (20, 20, 22), dtype=np.uint8)
    assert is_ego_region_road_like(dark_helmet, poly, cfg) is False


def test_build_regions_multi_lane_assigns_adjacent_same_both_sides() -> None:
    cfg = load_config()
    raw_lines = [
        _line_points(120.0, 250.0),
        _line_points(420.0, 500.0),
        _line_points(820.0, 760.0),
        _line_points(1120.0, 1020.0),
    ]
    raw = _make_raw(raw_lines, [0.9, 0.9, 0.9, 0.9])
    for side in ("left", "right"):
        est = LaneStructureEstimator(cfg.m2, traffic_side=side, road_type="multi_lane")
        out = est.update(raw, frame_id=0, t=0.0, img_width=1280, img_height=720)
        assert not out.synthetic
        assert out.ego_region_id == 1
        roles = [r.role for r in out.regions]
        assert roles == ["ADJACENT_SAME", "EGO", "ADJACENT_SAME"]
