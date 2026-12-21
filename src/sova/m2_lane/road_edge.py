"""M2 integrated drivable road-edge detector (CIE Lab seed + connected components).

Adapted from the road-edge fallback in the reference SOVA repository
(``amalh918/SOVA``, ``m2_experimental/classical_lane.py``) with an added
HSV-saturation seed guard so strongly coloured foreground occlusions (e.g. a
rider's blue shirt covering the lower center) are NOT segmented as asphalt.

Returns left and right road-edge polylines tagged ``source="classical_road_edge"``
and capped at ``config.m2.road_edge.max_conf`` (< ``lane_conf_min`` by default)
so road-edge-only detections remain conservative.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from sova.config import M2RoadEdgeConfig
from sova.m2_lane.ufld_backend import RawLanes


@dataclass(frozen=True)
class RoadEdgeResult:
    """Extracted road-edge boundaries and optional drivable mask in work space."""

    lanes: list[np.ndarray]
    confidences: list[float]
    road_mask: np.ndarray | None
    seed_rejected: bool


def detect_road_edges(
    image_bgr: np.ndarray,
    cfg: M2RoadEdgeConfig,
    *,
    roi: tuple[int, int, int, int] | None = None,
) -> RoadEdgeResult:
    """Segment drivable pavement from a lower-center seed and return edge polylines."""
    if not cfg.enabled:
        return RoadEdgeResult(lanes=[], confidences=[], road_mask=None, seed_rejected=False)
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError(f"Expected BGR image (H, W, 3), got {image_bgr.shape}")

    h, w = image_bgr.shape[:2]
    if roi is None:
        rx1 = 0
        rx2 = w
        ry1 = int(np.clip(cfg.roi_top_y_frac * h, 0, h - 2))
        ry2 = int(np.clip(cfg.roi_bottom_y_frac * h, ry1 + 2, h))
    else:
        rx1, ry1, rx2, ry2 = roi
    roi_bgr = image_bgr[ry1:ry2, rx1:rx2]
    roi_h, roi_w = roi_bgr.shape[:2]
    if roi_h < 16 or roi_w < 32:
        return RoadEdgeResult(lanes=[], confidences=[], road_mask=None, seed_rejected=False)

    proc_w = min(int(cfg.proc_width), roi_w)
    scale = float(proc_w) / float(roi_w)
    proc_h = max(32, int(round(float(roi_h) * scale)))
    sx = float(roi_w) / float(proc_w)
    sy = float(roi_h) / float(proc_h)

    work = (
        roi_bgr
        if proc_w == roi_w
        else cv2.resize(roi_bgr, (proc_w, proc_h), interpolation=cv2.INTER_AREA)
    )

    sy1 = int(np.clip(cfg.seed_y1_frac * proc_h, 0, proc_h - 2))
    sy2 = int(np.clip(cfg.seed_y2_frac * proc_h, sy1 + 1, proc_h))
    sx1 = int(np.clip(cfg.seed_x1_frac * proc_w, 0, proc_w - 2))
    sx2 = int(np.clip(cfg.seed_x2_frac * proc_w, sx1 + 1, proc_w))

    # Safety guard: reject heavily saturated seeds (e.g. bright blue shirt / vehicle).
    seed_bgr = work[sy1:sy2, sx1:sx2]
    if seed_bgr.size == 0:
        return RoadEdgeResult(lanes=[], confidences=[], road_mask=None, seed_rejected=True)
    seed_hsv = cv2.cvtColor(seed_bgr, cv2.COLOR_BGR2HSV)
    if float(np.mean(seed_hsv[:, :, 1])) > float(cfg.seed_max_mean_sat):
        return RoadEdgeResult(lanes=[], confidences=[], road_mask=None, seed_rejected=True)

    lab = cv2.cvtColor(work, cv2.COLOR_BGR2LAB).astype(np.float32)
    seed_lab = lab[sy1:sy2, sx1:sx2]
    med = np.median(seed_lab.reshape(-1, 3), axis=0)
    mad = np.median(np.abs(seed_lab.reshape(-1, 3) - med), axis=0) + 4.0

    denom = np.array(
        [max(14.0, float(mad[0]) * 3.0), max(8.0, float(mad[1]) * 2.5), max(8.0, float(mad[2]) * 2.5)],
        dtype=np.float32,
    )
    diff = np.abs(lab - med) / denom
    asphalt = (np.max(diff, axis=2) < float(cfg.lab_dist_thresh)).astype(np.uint8) * 255
    close_k = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 5))
    asphalt = cv2.morphologyEx(asphalt, cv2.MORPH_CLOSE, close_k)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(asphalt)
    if num_labels <= 1:
        return RoadEdgeResult(lanes=[], confidences=[], road_mask=None, seed_rejected=False)
    seed_labels = labels[sy1:sy2, sx1:sx2]
    nonzero = seed_labels[seed_labels > 0]
    if nonzero.size == 0:
        return RoadEdgeResult(lanes=[], confidences=[], road_mask=None, seed_rejected=False)
    vals, counts = np.unique(nonzero, return_counts=True)
    road_label = int(vals[int(np.argmax(counts))])
    if int(stats[road_label, cv2.CC_STAT_AREA]) < int(float(cfg.min_area_frac) * proc_h * proc_w):
        return RoadEdgeResult(lanes=[], confidences=[], road_mask=None, seed_rejected=False)

    road_cc = labels == road_label
    step = max(2, proc_h // 20)
    min_row_w = max(8, int(float(cfg.min_row_width_frac) * proc_w))
    left_pts: list[tuple[float, float]] = []
    right_pts: list[tuple[float, float]] = []

    for py in range(int(0.10 * proc_h), proc_h - 2, step):
        xs = np.where(road_cc[py])[0]
        if xs.size < min_row_w:
            continue
        left_pts.append((float(xs[0]), float(py)))
        right_pts.append((float(xs[-1]), float(py)))

    out_lanes: list[np.ndarray] = []
    out_confs: list[float] = []
    max_conf = float(cfg.max_conf)

    for side_pts in (left_pts, right_pts):
        if len(side_pts) < 5:
            continue
        arr = np.asarray(side_pts, dtype=np.float64)
        # Skip edges hugging the ROI frame border completely (no real boundary observed).
        x_med = float(np.median(arr[:, 0]))
        if x_med <= 2.0 or x_med >= float(proc_w - 3):
            continue
        p1 = np.polyfit(arr[:, 1], arr[:, 0], deg=1)
        resid = np.abs(arr[:, 0] - np.polyval(p1, arr[:, 1]))
        inliers = resid < max(8.0, 0.04 * float(proc_w))
        if int(np.sum(inliers)) < 4:
            continue
        arr_in = arr[inliers]
        deg = 2 if len(arr_in) >= 7 else 1
        p2 = np.polyfit(arr_in[:, 1], arr_in[:, 0], deg=deg)
        y_eval = np.linspace(float(arr_in[:, 1].min()), float(proc_h - 1), 16)
        x_eval = np.polyval(p2, y_eval)
        pts_orig = [
            (float(rx1) + float(px) * sx, float(ry1) + float(py) * sy)
            for px, py in zip(x_eval, y_eval)
            if 0.0 <= px < float(proc_w)
        ]
        if len(pts_orig) >= 4:
            out_lanes.append(np.asarray(pts_orig, dtype=np.float32))
            conf = float(np.clip((len(arr_in) / 14.0) * max_conf, 0.0, max_conf))
            out_confs.append(conf)

    return RoadEdgeResult(
        lanes=out_lanes,
        confidences=out_confs,
        road_mask=road_cc.astype(np.uint8) * 255,
        seed_rejected=False,
    )


def road_edges_to_raw_lanes(result: RoadEdgeResult, *, latency_ms: float = 0.0) -> RawLanes:
    """Wrap :class:`RoadEdgeResult` into internal :class:`RawLanes`."""
    return RawLanes(
        lanes=result.lanes,
        confidences=result.confidences,
        lane_indices=list(range(len(result.lanes))),
        latency_ms=max(0.0, float(latency_ms)),
        backend="classical_road_edge",
        loc_probs=[1.0] * len(result.lanes),
        sources=["classical_road_edge"] * len(result.lanes),
    )
