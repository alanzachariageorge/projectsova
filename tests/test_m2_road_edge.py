"""Unit tests for M2 integrated CIE-Lab road-edge detector."""

from __future__ import annotations

import cv2
import numpy as np

from sova.config import load_config
from sova.m2_lane.road_edge import detect_road_edges


def test_road_edge_detects_unmarked_asphalt_trapezoid() -> None:
    cfg = load_config().m2.road_edge
    # Green grass background with a clean grey asphalt road trapezoid.
    img = np.full((720, 1280, 3), (40, 130, 50), dtype=np.uint8)
    road_poly = np.array([[180, 719], [500, 250], [780, 250], [1100, 719]], dtype=np.int32)
    cv2.fillPoly(img, [road_poly], (110, 110, 112))

    res = detect_road_edges(img, cfg)
    assert res.seed_rejected is False
    assert len(res.lanes) == 2
    assert res.road_mask is not None
    for conf in res.confidences:
        assert 0.0 < conf <= cfg.max_conf
    # Left edge should sit left of centre; right edge right of centre.
    assert float(res.lanes[0][-1, 0]) < 640.0
    assert float(res.lanes[1][-1, 0]) > 640.0


def test_road_edge_rejects_saturated_occlusion_seed() -> None:
    cfg = load_config().m2.road_edge
    # Bright saturated blue shirt covering the entire lower center seed patch.
    img = np.full((720, 1280, 3), (220, 110, 20), dtype=np.uint8)
    res = detect_road_edges(img, cfg)
    assert res.seed_rejected is True
    assert res.lanes == []
    assert res.confidences == []


def test_road_edge_respects_disabled_flag() -> None:
    cfg = load_config(overrides=["m2.road_edge.enabled=false"]).m2.road_edge
    img = np.full((720, 1280, 3), (110, 110, 112), dtype=np.uint8)
    res = detect_road_edges(img, cfg)
    assert res.lanes == []
    assert res.road_mask is None
