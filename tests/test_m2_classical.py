"""Unit tests for M2 classical lane backend (HSV bilateral ridge, Day 7)."""

from __future__ import annotations

import cv2
import numpy as np

from sova.config import load_config
from sova.m2_lane.classical_backend import ClassicalLaneBackend
from sova.m2_lane.ufld_backend import RawLanes


def _make_synthetic_road_image(
    width: int = 1280,
    height: int = 720,
    *,
    draw_lanes: bool = True,
    lane_color: tuple[int, int, int] = (240, 240, 240),
    thickness: int = 10,
) -> np.ndarray:
    img = np.full((height, width, 3), 65, dtype=np.uint8)
    # Horizon sky band
    img[: int(height * 0.42), :] = (160, 140, 120)
    if draw_lanes:
        # Left ego lane line (/)
        cv2.line(img, (260, height - 1), (560, int(height * 0.50)), lane_color, thickness=thickness)
        # Right ego lane line (\)
        cv2.line(img, (1020, height - 1), (720, int(height * 0.50)), lane_color, thickness=thickness)
    return img


def test_classical_backend_detects_synthetic_white_lanes() -> None:
    cfg = load_config()
    backend = ClassicalLaneBackend(cfg.m2.classical)
    img = _make_synthetic_road_image(draw_lanes=True)
    raw = backend.detect(img)

    assert isinstance(raw, RawLanes)
    assert raw.backend == "classical"
    assert raw.latency_ms >= 0.0
    assert len(raw.lanes) >= 2
    assert len(raw.lanes) == len(raw.confidences) == len(raw.lane_indices)
    for conf in raw.confidences:
        assert 0.0 < conf <= cfg.m2.classical.max_conf

    # Expect one lane left of centre and one right of centre at the bottom.
    bottom_xs = [float(lane[-1, 0]) for lane in raw.lanes]
    assert min(bottom_xs) < 640.0
    assert max(bottom_xs) > 640.0


def test_classical_backend_detects_synthetic_yellow_lanes() -> None:
    cfg = load_config()
    backend = ClassicalLaneBackend(cfg.m2.classical)
    # BGR yellow painted markings
    img = _make_synthetic_road_image(draw_lanes=True, lane_color=(30, 210, 235), thickness=10)
    raw = backend.detect(img)
    assert len(raw.lanes) >= 2


def test_classical_backend_ignores_dark_step_edge_occlusion() -> None:
    cfg = load_config()
    backend = ClassicalLaneBackend(cfg.m2.classical)
    img = _make_synthetic_road_image(draw_lanes=False)
    # Simulate a large dark helmet/visor covering the right half of the frame.
    pts = np.array([[740, 0], [1279, 0], [1279, 719], [900, 719]], dtype=np.int32)
    cv2.fillPoly(img, [pts], (18, 18, 18))
    raw = backend.detect(img)
    assert raw.lanes == []


def test_classical_backend_returns_empty_on_blank_road() -> None:
    cfg = load_config()
    backend = ClassicalLaneBackend(cfg.m2.classical)
    img = _make_synthetic_road_image(draw_lanes=False)
    raw = backend.detect(img)

    assert raw.backend == "classical"
    assert raw.lanes == []
    assert raw.confidences == []
    assert raw.lane_indices == []
