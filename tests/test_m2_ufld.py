"""Unit and integration tests for M2 UFLD-v2 lane backend (Day 6)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sova.m2_lane.ufld_backend import (
    RawLanes,
    UFLDv2Backend,
    load_ufld_config,
    pred2coords_raw,
    preprocess_frame,
    resolve_weights_path,
    to_network_coords,
    to_original_coords,
)


def test_load_ufld_config_reads_vendored_files() -> None:
    cfg = load_ufld_config()
    assert cfg.dataset == "CULane"
    assert cfg.backbone == "18"
    assert cfg.train_width == 1600
    assert cfg.train_height == 320
    assert cfg.crop_ratio == pytest.approx(0.6)
    assert cfg.num_lanes == 4
    assert cfg.num_row == 72
    assert cfg.num_col == 81
    assert cfg.num_cell_row == 200
    assert cfg.num_cell_col == 100
    assert cfg.fc_norm is True
    assert cfg.use_aux is False
    assert cfg.row_anchor.shape == (72,)
    assert cfg.col_anchor.shape == (81,)
    assert cfg.row_anchor[0] == pytest.approx(0.42)
    assert cfg.row_anchor[-1] == pytest.approx(1.0)
    assert cfg.norm_mean == pytest.approx((0.485, 0.456, 0.406))
    assert cfg.norm_std == pytest.approx((0.229, 0.224, 0.225))
    assert cfg.local_width == 1
    assert cfg.row_lane_idx == (1, 2)
    assert cfg.col_lane_idx == (0, 3)
    assert cfg.resize_height == 533
    assert cfg.crop_top == 213


@pytest.mark.parametrize(
    "orig_size",
    [(1640, 590), (1280, 720), (848, 478), (1920, 1080), (640, 480)],
)
def test_to_original_coords_round_trip(orig_size: tuple[int, int]) -> None:
    cfg = load_ufld_config()
    orig_w, orig_h = orig_size

    # Sample points across the uncropped bottom band of the frame.
    pts_orig = np.array(
        [
            [0.0, 0.42 * orig_h],
            [orig_w * 0.5, 0.5 * orig_h],
            [orig_w * 0.25, 0.75 * orig_h],
            [orig_w * 0.9, orig_h - 1.0],
        ],
        dtype=np.float32,
    )
    pts_net = to_network_coords(pts_orig, orig_size, cfg)
    assert np.all(pts_net[:, 0] >= 0.0)
    assert np.all(pts_net[:, 0] <= cfg.train_width)
    assert np.all(pts_net[:, 1] >= 0.0)
    assert np.all(pts_net[:, 1] <= cfg.train_height)

    recovered = to_original_coords(pts_net, orig_size, cfg)
    np.testing.assert_allclose(recovered, pts_orig, atol=1e-3)


def test_to_original_coords_empty_and_validation() -> None:
    cfg = load_ufld_config()
    empty = to_original_coords(np.empty((0, 2), dtype=np.float32), (1280, 720), cfg)
    assert empty.shape == (0, 2)
    with pytest.raises(ValueError):
        to_original_coords(np.array([[10.0, 20.0]]), (0, 720), cfg)
    with pytest.raises(ValueError):
        to_original_coords(np.array([10.0, 20.0]), (1280, 720), cfg)


def test_to_original_coords_direct_roi_mapping() -> None:
    cfg = load_ufld_config()
    roi = (0, 260, 1280, 516)
    pts_net = np.array([[0.0, 0.0], [cfg.train_width / 2.0, cfg.train_height / 2.0], [cfg.train_width, cfg.train_height]], dtype=np.float32)
    orig = to_original_coords(pts_net, (1280, 720), cfg, roi=roi)
    expected = np.array([[0.0, 260.0], [640.0, 388.0], [1280.0, 516.0]], dtype=np.float32)
    np.testing.assert_allclose(orig, expected, atol=1e-3)
    with pytest.raises(ValueError):
        to_original_coords(pts_net, (1280, 720), cfg, roi=(0, 600, 1280, 800))


def test_preprocess_frame_shape_and_dtype() -> None:
    cfg = load_ufld_config()
    frame = np.full((720, 1280, 3), 128, dtype=np.uint8)
    tensor = preprocess_frame(frame, cfg)
    assert tensor.shape == (1, 3, cfg.train_height, cfg.train_width)
    assert tensor.dtype == np.float32
    assert np.isfinite(tensor).all()


def test_pred2coords_raw_synthetic_logits() -> None:
    cfg = load_ufld_config()
    orig_w, orig_h = 1640, 590

    loc_row = np.zeros((1, cfg.num_cell_row, cfg.num_row, cfg.num_lanes), dtype=np.float32)
    loc_col = np.zeros((1, cfg.num_cell_col, cfg.num_col, cfg.num_lanes), dtype=np.float32)
    exist_row = np.zeros((1, 2, cfg.num_row, cfg.num_lanes), dtype=np.float32)
    exist_col = np.zeros((1, 2, cfg.num_col, cfg.num_lanes), dtype=np.float32)

    # Default to absent everywhere.
    exist_row[:, 0, :, :] = 5.0
    exist_col[:, 0, :, :] = 5.0

    # Turn on row lane 1 (center grid ~100) for all anchors.
    exist_row[:, 0, :, 1] = -5.0
    exist_row[:, 1, :, 1] = 5.0
    loc_row[:, 100, :, 1] = 20.0

    # Turn on col lane 3 (center grid ~50) for first 30 anchors (> num_col / 4).
    exist_col[:, 0, :30, 3] = -5.0
    exist_col[:, 1, :30, 3] = 5.0
    loc_col[:, 50, :30, 3] = 20.0

    raw = pred2coords_raw(
        {"loc_row": loc_row, "loc_col": loc_col, "exist_row": exist_row, "exist_col": exist_col},
        (orig_w, orig_h),
        cfg,
    )
    assert isinstance(raw, RawLanes)
    assert raw.lane_indices == [1, 3]
    assert len(raw.lanes) == 2
    assert len(raw.confidences) == 2
    for c in raw.confidences:
        assert 0.99 < c <= 1.0

    # Row lane 1: x should match (100.5 / 199) * 1640, y should match row_anchor * 590.
    expected_x = (100.5 / (cfg.num_cell_row - 1)) * orig_w
    expected_y = cfg.row_anchor * orig_h
    np.testing.assert_allclose(raw.lanes[0][:, 0], expected_x, atol=0.5)
    np.testing.assert_allclose(raw.lanes[0][:, 1], expected_y, atol=0.5)

    # Col lane 3: x should match col_anchor[:30] * 1640, y should match (50.5 / 99) * 590.
    expected_cx = cfg.col_anchor[:30] * orig_w
    expected_cy = (50.5 / (cfg.num_cell_col - 1)) * orig_h
    np.testing.assert_allclose(raw.lanes[1][:, 0], expected_cx, atol=0.5)
    np.testing.assert_allclose(raw.lanes[1][:, 1], expected_cy, atol=0.5)


def test_pred2coords_raw_empty_when_below_threshold() -> None:
    cfg = load_ufld_config()
    loc_row = np.zeros((1, cfg.num_cell_row, cfg.num_row, cfg.num_lanes), dtype=np.float32)
    loc_col = np.zeros((1, cfg.num_cell_col, cfg.num_col, cfg.num_lanes), dtype=np.float32)
    exist_row = np.zeros((1, 2, cfg.num_row, cfg.num_lanes), dtype=np.float32)
    exist_col = np.zeros((1, 2, cfg.num_col, cfg.num_lanes), dtype=np.float32)
    exist_row[:, 0, :, :] = 1.0
    exist_col[:, 0, :, :] = 1.0

    raw = pred2coords_raw(
        {"loc_row": loc_row, "loc_col": loc_col, "exist_row": exist_row, "exist_col": exist_col},
        (1280, 720),
        cfg,
    )
    assert raw.lanes == []
    assert raw.confidences == []
    assert raw.lane_indices == []


def test_ufld_backend_real_weights_smoke() -> None:
    weights = resolve_weights_path("models/culane_res18.pth")
    if not weights.is_file():
        pytest.skip(f"Weights not present: {weights}")
    backend = UFLDv2Backend(weights, device="cpu", warmup=False)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    raw = backend.detect(frame)
    assert isinstance(raw, RawLanes)
    assert raw.backend == "ufld_v2"
    assert raw.latency_ms >= 0.0
    assert len(raw.lanes) == len(raw.confidences) == len(raw.lane_indices)
    for conf in raw.confidences:
        assert 0.0 <= conf <= 1.0
