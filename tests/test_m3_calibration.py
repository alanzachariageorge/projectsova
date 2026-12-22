"""Tests for Day 8 camera calibration, ground-plane projection, and M2 ego-ref wiring."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from sova.config import load_config
from sova.m2_lane.module import LaneUnderstanding
from sova.m2_lane.ufld_backend import RawLanes
from sova.m3_spatial.calib_cli import (
    calibrate_intrinsics_from_images,
    evaluate_markers,
    parse_board_size,
    parse_markers_arg,
    parse_points_arg,
    render_distance_overlay,
)
from sova.m3_spatial.calibration import (
    CalibrationError,
    CameraModel,
    horizon_y_from_pitch,
    pitch_from_horizon_y,
    try_load_camera_model,
)
from sova.m3_spatial.ground_plane import (
    calibrated_ego_ref_x_bottom,
    distance_uncertainty,
    ground_to_pixel,
    make_ego_ref_provider,
    pixel_to_ground,
    vanishing_point_from_two_lines,
)
from sova.types import FramePacket


def _make_pinhole(
    *,
    width: int = 1280,
    height: int = 720,
    fx: float = 950.0,
    fy: float = 950.0,
    h_cam_m: float = 1.6,
    pitch_deg: float = 0.0,
    lateral_offset_m: float = 0.0,
    dist: list[float] | None = None,
) -> CameraModel:
    cx = (width - 1) / 2.0
    cy = (height - 1) / 2.0
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    d = np.array(dist if dist is not None else [0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return CameraModel(
        K=K,
        dist=d,
        image_size=(width, height),
        h_cam_m=h_cam_m,
        pitch_rad=math.radians(pitch_deg),
        lateral_offset_m=lateral_offset_m,
        source="chessboard",
        rms_reproj_err_px=0.25,
    )


def test_camera_model_yaml_round_trip(tmp_path: Path) -> None:
    cam = _make_pinhole(pitch_deg=4.5, lateral_offset_m=0.3, dist=[-0.12, 0.03, 0.0, 0.0, -0.01])
    yaml_path = tmp_path / "calibration.yaml"
    cam.save_yaml(yaml_path)

    loaded = CameraModel.load_yaml(yaml_path)
    np.testing.assert_allclose(loaded.K, cam.K)
    np.testing.assert_allclose(loaded.dist, cam.dist)
    assert loaded.image_size == cam.image_size
    assert loaded.h_cam_m == pytest.approx(cam.h_cam_m)
    assert loaded.pitch_rad == pytest.approx(cam.pitch_rad)
    assert loaded.lateral_offset_m == pytest.approx(cam.lateral_offset_m)
    assert loaded.horizon_y == pytest.approx(cam.horizon_y)
    assert loaded.source == "chessboard"
    assert not loaded.is_low_accuracy_fallback


def test_camera_model_rejects_invalid_values(tmp_path: Path) -> None:
    with pytest.raises(CalibrationError, match="h_cam_m"):
        _make_pinhole(h_cam_m=0.0)
    with pytest.raises(CalibrationError, match="Focal lengths"):
        _make_pinhole(fx=-100.0)
    with pytest.raises(CalibrationError, match="pitch_rad"):
        _make_pinhole(pitch_deg=90.0)
    with pytest.raises(CalibrationError, match="inconsistent"):
        CameraModel(
            K=np.array([[900.0, 0.0, 640.0], [0.0, 900.0, 360.0], [0.0, 0.0, 1.0]]),
            dist=np.zeros(5),
            image_size=(1280, 720),
            h_cam_m=1.5,
            pitch_rad=0.0,
            horizon_y=200.0,
        )
    assert try_load_camera_model(tmp_path / "missing.yaml") is None

    nan_k = np.array([[float("nan"), 0.0, 640.0], [0.0, 900.0, 360.0], [0.0, 0.0, 1.0]])
    with pytest.raises(CalibrationError, match="finite"):
        CameraModel(K=nan_k, dist=np.zeros(5), image_size=(1280, 720), h_cam_m=1.5)


def test_nominal_hfov_fallback_flagged_low_accuracy() -> None:
    cam = CameraModel.from_nominal_hfov((1280, 720), 65.0, h_cam_m=1.5)
    assert cam.source == "nominal_hfov"
    assert cam.is_low_accuracy_fallback is True
    expected_fx = 1280.0 / (2.0 * math.tan(math.radians(65.0) / 2.0))
    assert cam.fx == pytest.approx(expected_fx)
    assert cam.fy == pytest.approx(expected_fx)


def test_closed_form_zero_pitch() -> None:
    cam = _make_pinhole(fx=950.0, fy=920.0, h_cam_m=1.8, pitch_deg=0.0, lateral_offset_m=0.0)
    test_pixels = [
        (639.5, 420.0),
        (500.0, 500.0),
        (820.0, 600.0),
        (900.0, 380.0),
    ]
    for u, v in test_pixels:
        expected_z = cam.fy * cam.h_cam_m / (v - cam.cy)
        expected_x = expected_z * (u - cam.cx) / cam.fx
        res = pixel_to_ground(u, v, cam)
        assert res is not None
        x_m, z_m = res
        assert z_m == pytest.approx(expected_z, rel=1e-6)
        assert x_m == pytest.approx(expected_x, rel=1e-6)


@pytest.mark.parametrize("pitch_deg", [0.0, 3.5, 8.0, -2.0])
@pytest.mark.parametrize("dist", [[0.0, 0.0, 0.0, 0.0, 0.0], [-0.15, 0.04, 0.001, -0.001, -0.005]])
def test_ground_pixel_round_trip(pitch_deg: float, dist: list[float]) -> None:
    cam = _make_pinhole(pitch_deg=pitch_deg, lateral_offset_m=0.35, dist=dist)
    for X, Z in [(-3.5, 12.0), (0.0, 20.0), (2.5, 35.0), (0.0, 60.0), (-1.2, 90.0)]:
        px = ground_to_pixel(X, Z, cam)
        assert px is not None
        g = pixel_to_ground(px[0], px[1], cam)
        assert g is not None
        assert g[0] == pytest.approx(X, abs=1e-3)
        assert g[1] == pytest.approx(Z, rel=1e-3)


def test_points_above_horizon_and_behind_camera_return_none() -> None:
    cam = _make_pinhole(pitch_deg=4.0)
    assert cam.horizon_y is not None
    assert pixel_to_ground(cam.cx, cam.horizon_y, cam) is None
    assert pixel_to_ground(cam.cx, cam.horizon_y - 25.0, cam) is None
    assert pixel_to_ground(float("nan"), 500.0, cam) is None
    assert ground_to_pixel(0.0, 0.0, cam) is None
    assert ground_to_pixel(0.0, -5.0, cam) is None


def test_distance_uncertainty_matches_closed_form_and_numerical() -> None:
    cam_zero = _make_pinhole(pitch_deg=0.0, fy=950.0, h_cam_m=1.5)
    for z in (10.0, 30.0, 60.0, 100.0):
        expected = (z * z * 3.0) / (cam_zero.fy * cam_zero.h_cam_m)
        got = distance_uncertainty(z, 3.0, cam_zero)
        assert got == pytest.approx(expected, rel=1e-6)

    cam_pitched = _make_pinhole(pitch_deg=5.0, fy=950.0, h_cam_m=1.5)
    for z in (10.0, 30.0, 60.0):
        analytic_approx = ((z * z + cam_pitched.h_cam_m**2) * 3.0) / (
            cam_pitched.fy * cam_pitched.h_cam_m
        )
        got = distance_uncertainty(z, 3.0, cam_pitched)
        assert got is not None
        assert got == pytest.approx(analytic_approx, rel=2e-2)
    assert distance_uncertainty(-5.0, 3.0, cam_pitched) is None


def test_horizon_pitch_and_vanishing_point() -> None:
    cy, fy = 359.5, 900.0
    for deg in (-3.0, 0.0, 5.5, 12.0):
        hy = horizon_y_from_pitch(cy, fy, math.radians(deg))
        p_back = pitch_from_horizon_y(cy, fy, hy)
        assert math.degrees(p_back) == pytest.approx(deg, abs=1e-6)

    vp = vanishing_point_from_two_lines(((200.0, 700.0), (500.0, 400.0)), ((1000.0, 700.0), (700.0, 400.0)))
    assert vp is not None
    assert vp[0] == pytest.approx(600.0, abs=1e-6)
    assert vp[1] == pytest.approx(300.0, abs=1e-6)
    assert vanishing_point_from_two_lines(((0.0, 0.0), (10.0, 0.0)), ((0.0, 5.0), (10.0, 5.0))) is None


def test_calibrated_ego_ref_x_and_m2_wiring(tmp_path: Path) -> None:
    # Camera mounted 0.4 m RIGHT of truck centre -> truck centre (X=0) projects LEFT of cx.
    cam_offset = _make_pinhole(width=1280, height=720, lateral_offset_m=0.4, pitch_deg=3.0)
    ego_x = calibrated_ego_ref_x_bottom(cam_offset)
    assert ego_x is not None
    assert ego_x < cam_offset.cx

    # Mismatched resolution returns None so M2 falls back to camera centre.
    assert calibrated_ego_ref_x_bottom(cam_offset, img_width=640, img_height=360) is None

    calib_file = tmp_path / "calib.yaml"
    cam_offset.save_yaml(calib_file)
    provider = make_ego_ref_provider(str(calib_file))
    assert provider is not None

    class _DummyBackend:
        backend_name = "dummy"

        def detect(self, _img: np.ndarray) -> RawLanes:
            return RawLanes(lanes=[], confidences=[], lane_indices=[], latency_ms=1.0, backend="dummy")

    cfg = load_config()
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    pkt = FramePacket(frame_id=0, t=0.0, image=frame, source_id="test")

    m2_cal = LaneUnderstanding(cfg, backend_override="classical", classical_backend=_DummyBackend(), ego_ref_provider=provider)
    out_cal = m2_cal.process(pkt)
    assert out_cal.ego_ref_x_bottom == pytest.approx(ego_x, abs=1e-3)

    # Without calibration provider -> Day 7 camera centre fallback.
    m2_fb = LaneUnderstanding(cfg, backend_override="classical", classical_backend=_DummyBackend(), ego_ref_provider=None)
    out_fb = m2_fb.process(pkt)
    assert out_fb.ego_ref_x_bottom == pytest.approx((1280 - 1) / 2.0)


def test_marker_validation_and_overlay_render() -> None:
    cam = _make_pinhole(pitch_deg=3.0, h_cam_m=1.6)
    markers = [10.0, 20.0, 30.0, 40.0, 50.0]
    pts = [ground_to_pixel(0.0, z, cam) for z in markers]
    assert all(p is not None for p in pts)
    rows = evaluate_markers(cam, markers, [p for p in pts if p is not None], sigma_px=3.0)
    assert len(rows) == 5
    for r in rows:
        assert r.est_z_m is not None
        assert r.abs_err_m is not None and r.abs_err_m < 0.05
        assert r.sigma_z_m is not None and r.sigma_z_m > 0.0

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    vis = render_distance_overlay(frame, cam, [10.0, 20.0, 30.0, 50.0, 80.0, 100.0])
    assert vis.shape == frame.shape
    assert np.any(vis > 0)


def test_chessboard_intrinsics_synthetic_round_trip(tmp_path: Path) -> None:
    # Render 8 tilted views of a 9x6 inner-corner (10x7 squares) chessboard with known K.
    cols, rows = 9, 6
    square_px = 44
    board_img = np.full(((rows + 1) * square_px, (cols + 1) * square_px), 240, dtype=np.uint8)
    for r in range(rows + 1):
        for c in range(cols + 1):
            if (r + c) % 2 == 0:
                y0, x0 = r * square_px, c * square_px
                board_img[y0 : y0 + square_px, x0 : x0 + square_px] = 15
    board_bgr = cv2.cvtColor(board_img, cv2.COLOR_GRAY2BGR)
    bh, bw = board_img.shape[:2]

    w, h = 640, 480
    K_true = np.array([[560.0, 0.0, 319.5], [0.0, 560.0, 239.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    src_corners = np.array([[0, 0], [bw, 0], [bw, bh], [0, bh]], dtype=np.float32)

    poses = [
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.9),
        (0.25, -0.15, 0.05, -0.12, 0.08, 0.95),
        (-0.22, 0.18, -0.08, 0.10, -0.05, 0.92),
        (0.30, 0.12, 0.10, -0.06, -0.08, 1.05),
        (-0.18, -0.25, 0.12, 0.08, 0.06, 1.00),
        (0.10, 0.28, -0.15, 0.02, -0.02, 0.88),
        (-0.28, -0.05, -0.05, 0.14, 0.04, 1.02),
        (0.05, -0.22, 0.18, -0.05, 0.09, 0.96),
    ]
    paths: list[Path] = []
    scale = 0.001  # 1 px -> 1 mm for perspective warp convenience
    obj_corners = np.array(
        [[(x - bw / 2) * scale, (y - bh / 2) * scale, 0.0] for x, y in src_corners],
        dtype=np.float64,
    )
    for idx, (rx, ry, rz, tx, ty, tz) in enumerate(poses):
        rvec = np.array([[rx], [ry], [rz]], dtype=np.float64)
        tvec = np.array([[tx], [ty], [tz]], dtype=np.float64)
        proj, _ = cv2.projectPoints(obj_corners, rvec, tvec, K_true, np.zeros(5))
        dst_corners = proj.reshape(4, 2).astype(np.float32)
        H_mat = cv2.getPerspectiveTransform(src_corners, dst_corners)
        warped = cv2.warpPerspective(board_bgr, H_mat, (w, h), borderValue=(200, 200, 200))
        out_p = tmp_path / f"cb_{idx:02d}.png"
        cv2.imwrite(str(out_p), warped)
        paths.append(out_p)

    res = calibrate_intrinsics_from_images(paths, (cols, rows), 25.0, h_cam_m=1.5)
    assert len(res.used_images) >= 6
    assert res.rms_px < 1.5
    assert res.camera_model.fx == pytest.approx(560.0, rel=0.08)
    assert res.camera_model.fy == pytest.approx(560.0, rel=0.08)


def test_cli_parsers() -> None:
    assert parse_board_size("9x6") == (9, 6)
    assert parse_points_arg("10,20;30.5,40") == [(10.0, 20.0), (30.5, 40.0)]
    assert parse_markers_arg("10,20,30,40,50") == [10.0, 20.0, 30.0, 40.0, 50.0]
    with pytest.raises(CalibrationError):
        parse_board_size("bad")
    with pytest.raises(CalibrationError):
        parse_markers_arg("10,-5")
