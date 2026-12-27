"""Unit tests for M1 VehicleDetector, class resolution, clipping, far-ROI, and overlay."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from sova.config import load_config
from sova.m1_perception.detector import (
    VehicleDetector,
    clip_xyxy,
    compute_far_roi_rect,
    draw_detections,
    nms_detections,
    resolve_class_ids,
    resolve_model_path,
)
from sova.types import Detection


class _FakeBoxes:
    def __init__(
        self,
        xyxy: list[list[float]],
        conf: list[float],
        cls: list[float],
    ) -> None:
        self.xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
        self.conf = np.asarray(conf, dtype=np.float32).reshape(-1)
        self.cls = np.asarray(cls, dtype=np.float32).reshape(-1)

    def __len__(self) -> int:
        return int(self.conf.shape[0])


class _FakeModel:
    def __init__(
        self,
        names: dict[int, str],
        responses: list[tuple[list[list[float]], list[float], list[float]]],
    ) -> None:
        self.names = names
        self._responses = responses
        self.calls: list[dict[str, Any]] = []

    def predict(self, **kwargs: Any) -> list[Any]:
        self.calls.append(kwargs)
        idx = min(len(self.calls) - 1, len(self._responses) - 1)
        xyxy, conf, cls = self._responses[idx]
        return [SimpleNamespace(boxes=_FakeBoxes(xyxy, conf, cls))]


def test_resolve_class_ids_uses_model_names_not_hardcoded() -> None:
    shuffled = {10: "person", 42: "Car", 7: "TRUCK", 3: "bus", 99: "motorcycle"}
    resolved = resolve_class_ids(shuffled, ("car", "motorcycle", "bus", "truck"))
    assert resolved == {42: "Car", 99: "motorcycle", 3: "bus", 7: "TRUCK"}


def test_resolve_class_ids_rejects_missing_class() -> None:
    with pytest.raises(ValueError, match="not found"):
        resolve_class_ids({0: "person", 1: "bicycle"}, ("car", "truck"))


def test_clip_xyxy_bounds_and_degenerate() -> None:
    assert clip_xyxy((-10.0, -5.0, 120.0, 80.0), 100, 60) == (0.0, 0.0, 100.0, 60.0)
    assert clip_xyxy((120.0, 10.0, 150.0, 40.0), 100, 60) is None
    assert clip_xyxy((10.0, 20.0, 10.0, 40.0), 100, 60) is None


def test_nms_detections_class_aware() -> None:
    d1 = Detection(cls_id=2, cls_name="car", conf=0.90, xyxy=(10.0, 10.0, 50.0, 50.0))
    d2 = Detection(cls_id=2, cls_name="car", conf=0.70, xyxy=(12.0, 12.0, 52.0, 52.0))
    d3 = Detection(cls_id=5, cls_name="bus", conf=0.80, xyxy=(10.0, 10.0, 50.0, 50.0))
    kept = nms_detections([d2, d3, d1], iou_thresh=0.5)
    assert [d.conf for d in kept] == [0.90, 0.80]


def test_detector_filters_conf_and_clips_with_mock() -> None:
    cfg = load_config()
    m1_cfg = replace(cfg.m1, device="cpu", conf=0.40, far_roi=replace(cfg.m1.far_roi, enabled=False))
    names = {0: "person", 2: "car", 5: "bus", 7: "truck", 3: "motorcycle"}
    fake = _FakeModel(
        names=names,
        responses=[
            (
                [
                    [-15.0, -10.0, 80.0, 90.0],   # car, high conf, clipped
                    [10.0, 10.0, 40.0, 40.0],     # car, below conf -> filtered
                    [20.0, 20.0, 60.0, 60.0],     # person, non-target -> filtered
                    [150.0, 10.0, 190.0, 50.0],   # truck, outside frame -> dropped
                ],
                [0.85, 0.39, 0.99, 0.90],
                [2.0, 2.0, 0.0, 7.0],
            )
        ],
    )
    det = VehicleDetector(m1_cfg, model=fake, warmup=False)
    img = np.zeros((100, 120, 3), dtype=np.uint8)
    out = det.detect(img)
    assert len(out) == 1
    assert out[0].cls_id == 2
    assert out[0].cls_name == "car"
    assert out[0].conf == pytest.approx(0.85)
    assert out[0].xyxy == (0.0, 0.0, 80.0, 90.0)
    assert det.latency_stats.count == 1
    assert "half" not in fake.calls[0]
    assert fake.calls[0]["classes"] == [2, 3, 5, 7]


def test_detector_far_roi_maps_and_merges() -> None:
    cfg = load_config()
    m1_cfg = replace(
        cfg.m1,
        device="cpu",
        imgsz=400,
        conf=0.40,
        iou=0.50,
        far_roi=replace(cfg.m1.far_roi, enabled=True, x=0.25, y=0.25, w=0.50, h=0.50),
    )
    # Full frame = 400x400; ROI rect = (100, 100, 300, 300), size 200x200 -> upscaled 2.0x to 400x400.
    names = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
    fake = _FakeModel(
        names=names,
        responses=[
            # Call 1: full frame has one car near (120, 120, 180, 180)
            ([[120.0, 120.0, 180.0, 180.0]], [0.60], [2.0]),
            # Call 2: upscaled crop (2x) detects same car (higher conf) + a new distant truck
            (
                [
                    [40.0, 40.0, 160.0, 160.0],    # -> full (120, 120, 180, 180)
                    [200.0, 200.0, 240.0, 240.0],  # -> full (200, 200, 220, 220)
                ],
                [0.92, 0.75],
                [2.0, 7.0],
            ),
        ],
    )
    det = VehicleDetector(m1_cfg, model=fake, warmup=False)
    img = np.zeros((400, 400, 3), dtype=np.uint8)
    out = det.detect(img)
    assert len(fake.calls) == 2
    assert det.last_far_roi_rect == (100, 100, 300, 300)
    assert len(out) == 2
    assert out[0].cls_name == "car"
    assert out[0].conf == pytest.approx(0.92)
    assert out[0].xyxy == pytest.approx((120.0, 120.0, 180.0, 180.0))
    assert out[1].cls_name == "truck"
    assert out[1].xyxy == pytest.approx((200.0, 200.0, 220.0, 220.0))


def test_draw_detections_and_far_roi_overlay() -> None:
    cfg = load_config()
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    roi = compute_far_roi_rect(320, 240, cfg.m1.far_roi)
    dets = [Detection(cls_id=2, cls_name="car", conf=0.88, xyxy=(50.0, 60.0, 140.0, 150.0))]
    out = draw_detections(frame, dets, far_roi_rect=roi)
    assert out.shape == frame.shape
    assert np.any(out > 0)


def test_real_yolov8n_on_synthetic_image() -> None:
    cfg = load_config()
    weights = resolve_model_path(cfg.m1.model)
    if not weights.is_file():
        pytest.skip(f"Model weights not present at {weights}")
    det = VehicleDetector(replace(cfg.m1, imgsz=320), warmup=True, auto_download=False)
    synthetic = np.full((320, 480, 3), 128, dtype=np.uint8)
    result = det.detect(synthetic)
    assert isinstance(result, list)
    assert det.latency_stats.count == 1


def test_self_mask_filters_ego_hood_keeps_real_truck() -> None:
    cfg = load_config()
    fake = _FakeModel(
        names={2: "car", 3: "motorcycle", 5: "bus", 7: "truck"},
        responses=[
            # Ego hood: w=0.96, h=0.30, y2=0.99 -> must be dropped
            (
                [
                    [20.0, 276.0, 388.0, 396.0],
                    [10.0, 80.0, 370.0, 396.0],  # tall truck w=0.90, h=0.79 -> must be kept
                    [150.0, 150.0, 230.0, 230.0],  # normal car -> must be kept
                ],
                [0.65, 0.80, 0.70],
                [2.0, 7.0, 2.0],
            )
        ],
    )
    det = VehicleDetector(cfg.m1, model=fake, warmup=False)
    img = np.zeros((400, 400, 3), dtype=np.uint8)
    out = det.detect(img)
    assert [d.cls_name for d in out] == ["truck", "car"]
